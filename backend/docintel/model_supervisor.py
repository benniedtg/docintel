"""Runs the model server's pod on demand (docs/model-server.md, managed mode): creates it when indexing or search
needs it, deletes it after pod_idle_s without demand, and on exit. RunPod's API sees pod settings only. The models'
API key and all document text travel over SSH, to a pod whose host key must match the one pinned in
pod_known_hosts."""

import logging
import signal
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

from sqlalchemy import func, text, update

from docintel import model_server, models, runpod
from docintel.config import settings
from docintel.db import ModelServer, SessionLocal, engine, init_db

log = logging.getLogger("docintel.model_supervisor")

LOCK = 7_243_001  # Postgres advisory lock: one supervisor per database
TICK_S = 5.0
POD_IP_S = 600.0  # created, until RunPod gives the pod an address
SSH_S = 180.0  # address, until SSH answers
MODELS_S = 1800.0  # SSH, until both models answer models.check(): the first start on a new volume took over 15 min
RETRY_S = 60.0  # after a failed start, while demand lasts
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "model_server.sh"
POD_SCRIPT = "/workspace/docintel-models/model_server.sh"  # replaced on every start, so the pod runs this version
HEARTBEAT = "/tmp/docintel-models/heartbeat"  # model_server.sh's watchdog removes the pod when it goes stale
POD_PORTS = (18001, 18002, 18003)  # embedding, reranker, VLM: where model_server.sh serves them on the pod
HOST_ALIAS = "docintel-model-pod"


class StartFailed(Exception):
    """A start step failed or ran out of time. The message is shown to API clients: no log lines in it."""


class Ssh:
    """One pod over SSH. Every pod must present the host key pinned under HOST_ALIAS, whatever its address: a new pod
    needs no new trust, a different key is refused."""

    def __init__(self, host: str, port: int):
        self.target = [
            "-p", str(port), "-i", str(settings.pod_ssh_key), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
            "-o", f"HostKeyAlias={HOST_ALIAS}", "-o", f"UserKnownHostsFile={settings.pod_known_hosts}",
            "-o", "StrictHostKeyChecking=yes", "-o", "HostKeyAlgorithms=ssh-ed25519", "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", f"root@{host}",
        ]

    def run(self, command: str, stdin: bytes = b"", timeout: float = 30) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["ssh", *self.target, command], input=stdin, capture_output=True, timeout=timeout, check=False
        )

    def spawn(self, command: str, stdin: bytes = b"") -> subprocess.Popen:
        """A long command (starting the models), polled rather than waited on."""
        proc = subprocess.Popen(
            ["ssh", *self.target, command], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        proc.stdin.write(stdin)
        proc.stdin.close()
        return proc

    def tunnel(self) -> subprocess.Popen:
        """The model URLs' ports, listening on tunnel_bind and forwarded to the models on the pod: embedding and
        reranker, and the VLM when vlm_url is set."""
        urls = [settings.embedding_url, settings.reranker_url, *([settings.vlm_url] if settings.vlm_url else [])]
        forwards = []
        for url, pod_port in zip(urls, POD_PORTS[: len(urls)], strict=True):
            forwards += ["-L", f"{settings.tunnel_bind}:{urlsplit(url).port}:127.0.0.1:{pod_port}"]
        return subprocess.Popen(
            ["ssh", "-N", "-o", "ExitOnForwardFailure=yes", *forwards, *self.target],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )


class Supervisor:
    """The state machine: down → starting (creating_pod, booting, starting_models, checking) → ready → stopping →
    down, or failed. tick() advances it one step; nothing in it blocks for longer than one SSH command."""

    def __init__(self, api=runpod, ssh=Ssh, check=models.check, clock=time.monotonic):
        self.api, self.ssh, self.check, self.clock = api, ssh, check, clock
        self.state = "down"
        self.phase: str | None = None
        self.pod_id: str | None = None
        self.shell: Ssh | None = None
        self.starter: subprocess.Popen | None = None
        self.tunnel: subprocess.Popen | None = None
        self.started = self.deadline = self.retry_at = self.beat_at = 0.0
        self.leftover: set[str] = set()  # pods whose deletion failed: tried again every tick, as they bill

    def reset(self) -> None:
        """At startup no pod is ours yet: any under our name was left by a crash."""
        for pod in self.api.find_pods():
            log.info("deleting pod %s, left by an earlier run", pod.id)
            self._delete(pod.id)
        self._save("down", phase=None, pod_id=None, ssh_host=None, ssh_port=None, error=None)

    def tick(self) -> None:
        for pod_id in list(self.leftover):
            self._delete(pod_id)
        with SessionLocal() as session:
            wanted = model_server.wanted(session)
        if self.state == "ready":
            if wanted:
                self._keep()
            else:
                self.stop("idle")
        elif self.state == "starting":
            try:
                self._advance()
            except (StartFailed, runpod.RunPodError) as e:
                self._fail(str(e))
        elif wanted:
            if self.clock() >= self.retry_at:
                self._start()
        elif self.state == "failed":
            self._save("down", error=None)  # nothing waits for the server any more: nothing to retry for

    def stop(self, reason: str) -> None:
        """Delete the pod: idle, or the supervisor is exiting."""
        if self.pod_id is not None:
            log.info("removing pod %s (%s)", self.pod_id, reason)
            self._save("stopping")
        self._teardown()
        self._save("down", pod_id=None, ssh_host=None, ssh_port=None, error=None)

    def _start(self) -> None:
        log.info("starting the model server")
        self.started = self.clock()
        self._save("starting", phase="creating_pod", started_at=func.now(), error=None)
        try:
            pod = self.api.create_pod()
        except runpod.RunPodError as e:
            log.warning("creating the pod failed: %s", e)
            self._fail(f"No GPU pod could be created in {settings.runpod_data_center} (none free, or RunPod refused).")
            return
        log.info("pod %s created, $%s/hr", pod.id, pod.cost_per_hr)
        self.pod_id = pod.id
        self.deadline = self.started + POD_IP_S
        self._save("starting", phase="booting", pod_id=pod.id)

    def _advance(self) -> None:
        now = self.clock()
        if self.phase == "booting":
            self._boot(now)
        elif self.phase == "starting_models":
            self._beat(now)
            code = self.starter.poll()
            if code is None:
                if now > self.deadline:
                    raise StartFailed(f"The models did not start within {MODELS_S / 60:.0f} minutes.")
                return
            out = self.starter.stdout.read().decode(errors="replace").strip().splitlines()
            self.starter = None
            if code != 0:
                log.warning("model_server.sh start exited %d: %s", code, " | ".join(out[-5:]))
                raise StartFailed("The models failed to start on the pod (see the supervisor's log).")
            self.tunnel = self.shell.tunnel()
            self._save("starting", phase="checking")
        elif self.phase == "checking":
            self._beat(now)
            try:
                self.check()
            except models.ModelServerUnavailable as e:  # the tunnel may still be connecting
                if now > self.deadline:
                    raise StartFailed("The models started but do not answer through the tunnel.") from e
                return
            except AssertionError as e:
                log.warning("models-check failed: %s", e)
                raise StartFailed("The models answer, but not as search needs (see the supervisor's log).") from e
            took = now - self.started
            log.info("model server ready in %.0f s", took)
            self._save("ready", phase=None, ready_at=func.now(), last_start_s=took)

    def _boot(self, now: float) -> None:
        pod = self.api.get_pod(self.pod_id)
        if pod is None or pod.status in ("EXITED", "ERROR", "TERMINATED"):
            raise StartFailed("The pod stopped while booting.")
        if pod.ssh_host is None or pod.ssh_port is None:
            if now > self.deadline:
                raise StartFailed(f"The pod had no address after {POD_IP_S / 60:.0f} minutes.")
            return
        if self.shell is None:
            self.shell = self.ssh(pod.ssh_host, pod.ssh_port)
            self.deadline = now + SSH_S
            self._save("starting", phase="booting", ssh_host=pod.ssh_host, ssh_port=pod.ssh_port)
        try:
            reply = self.shell.run(f"cat > {POD_SCRIPT}", stdin=SCRIPT.read_bytes())
        except subprocess.TimeoutExpired:
            reply = subprocess.CompletedProcess([], 255, b"", b"timed out")
        if reply.returncode == 255:  # ssh's own failure: not up yet, or refused
            if b"Host key verification failed" in reply.stderr:
                raise StartFailed("The pod's SSH host key is not the pinned one (pod_known_hosts): refused.")
            if now > self.deadline:
                raise StartFailed(f"SSH did not answer within {SSH_S / 60:.0f} minutes.")
            return
        if reply.returncode != 0:
            log.warning("writing %s failed: %s", POD_SCRIPT, reply.stderr.decode(errors="replace")[-300:])
            raise StartFailed("The pod's volume is not as expected (see the supervisor's log).")
        key = f"{settings.model_api_key}\n".encode()
        self.starter = self.shell.spawn(f"bash {POD_SCRIPT} start --watchdog", stdin=key)
        self.deadline = now + MODELS_S
        self._save("starting", phase="starting_models")

    def _keep(self) -> None:
        """Ready: reopen a closed tunnel, notice a pod that is gone, keep the pod's watchdog fed."""
        if self.tunnel.poll() is not None:
            try:
                pod = self.api.get_pod(self.pod_id)
            except runpod.RunPodError as e:
                log.warning("tunnel closed and the pod cannot be looked up (%s): trying again", e)
                return
            if pod is None or pod.status != "RUNNING":
                log.warning("pod %s is gone", self.pod_id)
                self.stop("gone")  # the next tick starts another if it is still wanted
                return
            log.warning("tunnel closed (exit %s): reopening", self.tunnel.returncode)
            self.tunnel = self.shell.tunnel()
        self._beat(self.clock())

    def _beat(self, now: float) -> None:
        if now < self.beat_at:
            return
        self.beat_at = now + settings.pod_heartbeat_s
        try:
            reply = self.shell.run(f"mkdir -p {Path(HEARTBEAT).parent} && touch {HEARTBEAT}")
            if reply.returncode != 0:
                log.warning("heartbeat failed (exit %d)", reply.returncode)
        except subprocess.TimeoutExpired:
            log.warning("heartbeat timed out")

    def _fail(self, reason: str) -> None:
        log.warning("start failed after %.0f s: %s", self.clock() - self.started, reason)
        self._teardown()
        self.retry_at = self.clock() + RETRY_S
        self._save("failed", phase=None, pod_id=None, ssh_host=None, ssh_port=None, error=reason)

    def _teardown(self) -> None:
        for proc in (self.tunnel, self.starter):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        self.tunnel = self.starter = self.shell = None
        if self.pod_id is not None:
            self._delete(self.pod_id)
        self.pod_id = None

    def _delete(self, pod_id: str) -> None:
        try:
            self.api.delete_pod(pod_id)
            self.leftover.discard(pod_id)
        except runpod.RunPodError as e:
            log.error("deleting pod %s failed (%s); it bills until deleted: retrying", pod_id, e)
            self.leftover.add(pod_id)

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
    needed = ("runpod_api_key", "runpod_network_volume_id", "runpod_image", "model_api_key", "embedding_url",
              "reranker_url")
    missing = [f"DOCINTEL_{name.upper()}" for name in needed if not getattr(settings, name)]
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
    log.info("models-supervisor ready: a pod starts on demand and is removed after %.0f s idle", settings.pod_idle_s)
    try:
        while not stopping:
            try:
                supervisor.tick()
            except Exception:  # the database or RunPod briefly unreachable: no heartbeat, so the watchdog still acts
                log.exception("tick failed")
            time.sleep(TICK_S)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a second Ctrl+C must not cut the pod's deletion short
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        log.info("shutting down: removing the pod")
        supervisor.stop("exit")
