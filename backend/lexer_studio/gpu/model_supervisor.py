"""Keeps the model server running while retrieval needs it (docs/model-server.md, managed mode). The server is
lexer-studio-models on Modal (models_app.py): a request starts its container when none runs, and the container stops
about a minute after the last request. So the supervisor only sends requests: GET /health on the model URL, every
KEEP_ALIVE_S while the server is wanted, and none once it is not. A supervisor that dies stops sending, and the
container stops by itself: nothing to delete, no watchdog. Requests carry the proxy token (model_api_key) and no
document text."""

import logging
import signal
import time

import httpx
from sqlalchemy import func, text, update

from lexer_studio.config import settings
from lexer_studio.db import ModelServer, SessionLocal, engine, init_db
from lexer_studio.gpu import model_server, models

log = logging.getLogger("lexer_studio.gpu.model_supervisor")

LOCK = 7_243_001  # Postgres advisory lock: one supervisor per database
TICK_S = 5.0
KEEP_ALIVE_S = 30.0  # the container's scaledown_window is 60 s
START_S = 1200.0  # the first request, until models.check() passes: a start that saves a snapshot took up to 12 min
RETRY_S = 60.0  # after a failed start, while demand lasts
PING_TIMEOUT_S = 30.0


class StartFailed(Exception):
    """A start failed or ran out of time. The message is shown to API clients: no log lines in it."""


def ping() -> bool:
    """One keep-alive request: True when the container answers, False while there is none yet (Modal answers 503
    while it starts one) or the network fails. A refused proxy token is a StartFailed: retrying won't fix it."""
    try:
        reply = httpx.get(f"{settings.embedding_url.rstrip('/')}/health", timeout=PING_TIMEOUT_S,
                          headers={"Authorization": f"Bearer {settings.model_api_key}"})
    except httpx.HTTPError as e:
        log.info("keep-alive request failed: %s", type(e).__name__)
        return False
    if reply.status_code in (401, 403):
        raise StartFailed(f"The model server refused the model API key (HTTP {reply.status_code}).")
    return reply.status_code == 200


class Supervisor:
    """The state machine: down → starting (starting_container, checking) → ready → down, or failed. tick()
    advances it one step; nothing in it blocks for longer than one request."""

    def __init__(self, ping=ping, check=models.check, clock=time.monotonic):
        self.ping, self.check, self.clock = ping, check, clock
        self.state = "down"
        self.phase: str | None = None
        self.started = self.deadline = self.retry_at = self.ping_at = 0.0

    def reset(self) -> None:
        """At startup nothing is being kept: a container left by an earlier run stops by itself."""
        self._save("down", phase=None, error=None)

    def tick(self) -> None:
        with SessionLocal() as session:
            wanted = model_server.wanted(session)
        try:
            if self.state == "ready":
                if wanted:
                    self._keep()
                else:
                    self.stop("idle")
            elif self.state == "starting":
                self._advance()
            elif wanted:
                if self.clock() >= self.retry_at:
                    self._start()
            elif self.state == "failed":
                self._save("down", error=None)  # nothing waits for the server any more: nothing to retry for
        except StartFailed as e:
            self._fail(str(e))

    def stop(self, reason: str) -> None:
        """Stop keeping the server: idle, or the supervisor is exiting. Its container stops about a minute later."""
        if self.state in ("starting", "ready"):
            log.info("releasing the model server (%s): its container stops about a minute after the last request",
                     reason)
        self._save("down", phase=None, error=None)

    def _start(self) -> None:
        log.info("starting the model server")
        self.started = self.clock()
        self.deadline = self.started + START_S
        self._save("starting", phase="starting_container", started_at=func.now(), error=None)
        self._advance()  # the first request asks Modal for a container

    def _advance(self) -> None:
        now = self.clock()
        if self.phase == "starting_container":
            if self.ping():
                self._save("starting", phase="checking")
            elif now > self.deadline:
                raise StartFailed(f"The model server did not start within {START_S / 60:.0f} minutes.")
            return
        try:
            self.check()
        except models.ModelServerUnavailable as e:
            if now > self.deadline:
                raise StartFailed("The model server started but its models do not answer.") from e
            return
        except AssertionError as e:
            log.warning("models-check failed: %s", e)
            raise StartFailed("The models answer, but not as search needs (see the supervisor's log).") from e
        took = now - self.started
        log.info("model server ready in %.0f s", took)
        self.ping_at = now + KEEP_ALIVE_S
        self._save("ready", phase=None, ready_at=func.now(), last_start_s=took)

    def _keep(self) -> None:
        """Ready: a request every KEEP_ALIVE_S. One that fails means the container is gone (or going): start again,
        which the failed request has already asked Modal for."""
        now = self.clock()
        if now < self.ping_at:
            return
        if self.ping():
            self.ping_at = now + KEEP_ALIVE_S
            return
        log.warning("the model server stopped answering: starting it again")
        self._start()

    def _fail(self, reason: str) -> None:
        log.warning("start failed after %.0f s: %s", self.clock() - self.started, reason)
        self.retry_at = self.clock() + RETRY_S
        self._save("failed", phase=None, error=reason)

    def _save(self, state: str, **values) -> None:
        self.state = state
        phase = values.pop("phase", self.phase if state == "starting" else None)
        if state == "starting" and phase != self.phase:
            log.info("starting: %s at %.0f s", phase, self.clock() - self.started)
        self.phase = phase
        with SessionLocal() as session:
            model_server.get(session)
            session.execute(
                update(ModelServer)
                .where(ModelServer.id == model_server.ID)
                .values(state=state, phase=self.phase, **values)
            )
            session.commit()


def run(supervisor: Supervisor | None = None) -> None:
    needed = ("model_api_key", "embedding_url", "reranker_url")
    missing = [f"LEXER_STUDIO_{name.upper()}" for name in needed if not getattr(settings, name)]
    if missing:
        raise SystemExit(f"models-supervisor needs {', '.join(missing)} (docs/model-server.md)")
    init_db()
    with engine.connect() as lock:
        if not lock.scalar(text("SELECT pg_try_advisory_lock(:key)"), {"key": LOCK}):
            raise SystemExit("another models-supervisor is running on this database")
        lock.commit()  # the lock belongs to the connection, not the transaction
        try:
            _serve(supervisor or Supervisor())
        finally:  # the pool keeps the connection open: release the lock explicitly
            lock.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": LOCK})
            lock.commit()


def _serve(supervisor: Supervisor) -> None:
    stopping = False

    def stop(*_):  # only the flag: logging here can interrupt a log write in progress, and raise
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    supervisor.reset()
    log.info("models-supervisor ready: the model server is kept while wanted and released after %.0f s idle",
             settings.pod_idle_s)
    try:
        while not stopping:
            try:
                supervisor.tick()
            except Exception:  # the database briefly unreachable: no keep-alive, so the container may stop
                log.exception("tick failed")
            time.sleep(TICK_S)
    finally:
        log.info("shutting down: releasing the model server")
        supervisor.stop("exit")
