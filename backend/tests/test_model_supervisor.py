import signal
from datetime import timedelta
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import func, update

from lexer_studio import jobs
from lexer_studio.config import settings
from lexer_studio.db import Job, ModelServer
from lexer_studio.gpu import model_server, model_supervisor, models
from lexer_studio.gpu.model_supervisor import KEEP_ALIVE_S, RETRY_S, START_S, StartFailed, Supervisor
from tests.conftest import add_document


class FakeContainer:
    """Modal's side of the keep-alive requests: a request starts a container when none runs, and it answers 503
    (ping() is False) until it is up, `starting` requests later."""

    def __init__(self, starting: int = 2):
        self.starting = starting
        self.pings = 0
        self.up = False
        self.refused = False  # a proxy token Modal does not accept

    def __call__(self) -> bool:
        self.pings += 1
        if self.refused:
            raise StartFailed("The model server refused the model API key (HTTP 401).")
        if not self.up:
            self.starting -= 1
            self.up = self.starting < 0
            return False
        return True


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def rig(session, monkeypatch):
    managed = {"model_api_key": "wk-id.ws-secret", "embedding_url": "https://models.example",
               "reranker_url": "https://models.example"}
    for name, value in managed.items():
        monkeypatch.setattr(settings, name, value)
    container, clock, checks = FakeContainer(), Clock(), []
    supervisor = Supervisor(ping=container, check=lambda: checks.append(clock.now), clock=clock)
    supervisor.reset()
    return SimpleNamespace(supervisor=supervisor, container=container, clock=clock, checks=checks)


def _row(session) -> ModelServer:
    server = model_server.get(session)
    session.commit()
    return server


def _tick(rig, times: int = 1, step: float = 5) -> None:
    for _ in range(times):
        rig.clock.now += step
        rig.supervisor.tick()


def _ready(rig, session) -> None:
    model_server.demand(session)
    _tick(rig, 5)  # 503, 503, 503, 200; check
    assert _row(session).state == "ready"


def _idle(session, seconds: float = 400) -> None:
    ago = func.now() - timedelta(seconds=seconds)
    session.execute(update(ModelServer).values(demand_at=ago, ready_at=ago))
    session.commit()


def test_nothing_starts_without_demand(rig, session):
    _tick(rig, 3)
    assert rig.container.pings == 0 and _row(session).state == "down"


def test_demand_sends_requests_until_the_container_answers_then_checks_it(rig, session):
    model_server.demand(session)
    _tick(rig)
    row = _row(session)
    assert (row.state, row.phase, rig.container.pings) == ("starting", "starting_container", 1)
    assert row.started_at is not None

    _tick(rig, 3)  # 503, 503, then 200
    assert _row(session).phase == "checking" and rig.checks == []

    _tick(rig)
    row = _row(session)
    assert (row.state, row.phase, row.error) == ("ready", None, None)
    assert row.last_start_s == 20 and row.ready_at is not None and len(rig.checks) == 1


def test_while_wanted_a_request_every_30_seconds_keeps_the_container(rig, session):
    _ready(rig, session)
    pings = rig.container.pings
    _tick(rig, 24)  # two minutes, demand within pod_idle_s
    assert _row(session).state == "ready"
    assert rig.container.pings - pings == 120 // KEEP_ALIVE_S


def test_idle_for_the_period_stops_the_requests(rig, session):
    _ready(rig, session)
    _idle(session)
    _tick(rig)
    pings = rig.container.pings
    _tick(rig, 30)
    row = _row(session)
    assert (row.state, row.phase, row.error) == ("down", None, None)
    assert rig.container.pings == pings  # Modal stops the container about a minute after the last request


def test_a_running_parse_with_retrieval_on_keeps_the_server(rig, session, org):
    doc = add_document(session, org[0])
    doc.retrieval = {"enabled": True, "chunking": {"mode": "variable", "size": 1000}}
    parse = jobs.enqueue(session, org[0], doc.id)
    session.commit()
    _ready(rig, session)
    _idle(session)

    _tick(rig, 3)
    assert _row(session).state == "ready"

    session.execute(update(Job).where(Job.id == parse.id).values(status="succeeded"))
    session.commit()
    _tick(rig)
    assert _row(session).state == "down"


def test_a_container_that_stops_answering_is_started_again(rig, session):
    _ready(rig, session)
    rig.container.up, rig.container.starting = False, 1
    _tick(rig, 6)  # the next keep-alive fails
    row = _row(session)
    assert (row.state, row.phase) == ("starting", "starting_container")

    _tick(rig, 3)
    assert _row(session).state == "ready" and len(rig.checks) == 2


def test_a_start_past_its_time_limit_fails_and_is_retried_while_demand_lasts(rig, session):
    rig.container.starting = 10**6  # no container comes up
    model_server.demand(session)
    _tick(rig, int(START_S // 5) + 2)  # the first request, then past the limit
    row = _row(session)
    assert row.state == "failed" and row.error == f"The model server did not start within {START_S / 60:.0f} minutes."

    model_server.demand(session)
    pings = rig.container.pings
    _tick(rig, int(RETRY_S // 5) - 1)  # under a minute: no request
    assert rig.container.pings == pings and _row(session).state == "failed"
    _tick(rig)
    row = _row(session)
    assert rig.container.pings == pings + 1 and (row.state, row.error) == ("starting", None)


def test_a_failure_with_no_demand_left_goes_down(rig, session):
    rig.container.refused = True
    model_server.demand(session)
    _tick(rig)
    assert _row(session).state == "failed"
    _idle(session)
    _tick(rig, 20)
    assert rig.container.pings == 1 and (_row(session).state, _row(session).error) == ("down", None)


def test_a_refused_key_fails_at_once_with_the_reason(rig, session):
    rig.container.refused = True
    model_server.demand(session)
    _tick(rig)
    row = _row(session)
    assert (row.state, row.error) == ("failed", "The model server refused the model API key (HTTP 401).")


def test_models_that_answer_wrong_fail_the_start(rig, session):
    def wrong():
        raise AssertionError("reranker: answer 0.1 is not above other 0.2")

    rig.supervisor.check = wrong
    model_server.demand(session)
    _tick(rig, 5)
    row = _row(session)
    assert row.state == "failed" and "0.1" not in row.error
    assert row.error == "The models answer, but not as search needs (see the supervisor's log)."


def test_models_still_loading_are_checked_again_until_the_time_limit(rig, session):
    def unavailable():
        raise models.ModelServerUnavailable("embedding: 503")

    rig.supervisor.check = unavailable
    model_server.demand(session)
    _tick(rig, 8)
    assert (_row(session).state, _row(session).phase) == ("starting", "checking")
    _tick(rig, int(START_S // 5))
    assert _row(session).error == "The model server started but its models do not answer."


def test_sigterm_releases_the_server_and_a_second_supervisor_will_not_run(rig, session, monkeypatch):
    handlers = {}
    monkeypatch.setattr(signal, "signal", lambda sig, handler: handlers.setdefault(sig, handler))
    refused = []

    def sleep(_):
        rig.clock.now += 5
        if rig.supervisor.state == "ready":
            with pytest.raises(SystemExit) as second:
                model_supervisor.run(Supervisor(ping=rig.container, clock=rig.clock))
            refused.append(str(second.value))
            handlers[signal.SIGTERM](signal.SIGTERM, None)

    monkeypatch.setattr(model_supervisor.time, "sleep", sleep)
    model_server.demand(session)

    model_supervisor.run(rig.supervisor)

    assert refused == ["another models-supervisor is running on this database"]
    assert _row(session).state == "down"


def test_the_supervisor_refuses_to_run_without_its_settings(session, monkeypatch):
    for name in ("model_api_key", "embedding_url", "reranker_url"):
        monkeypatch.setattr(settings, name, "")
    with pytest.raises(SystemExit) as e:
        model_supervisor.run()
    assert "LEXER_STUDIO_MODEL_API_KEY" in str(e.value) and "LEXER_STUDIO_EMBEDDING_URL" in str(e.value)


@pytest.mark.parametrize(("reply", "expected"), [
    (httpx.Response(200, text="ok"), True),
    (httpx.Response(503), False),  # Modal is starting a container
    (httpx.ConnectError("refused"), False),
])
def test_a_keep_alive_request_asks_health_with_the_proxy_token(monkeypatch, reply, expected):
    monkeypatch.setattr(settings, "embedding_url", "https://models.example/")
    monkeypatch.setattr(settings, "model_api_key", "wk-id.ws-secret")
    sent = []

    def get(url, timeout, headers):
        sent.append((url, headers))
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(model_supervisor.httpx, "get", get)
    assert model_supervisor.ping() is expected
    assert sent == [("https://models.example/health", {"Authorization": "Bearer wk-id.ws-secret"})]


def test_a_refused_proxy_token_is_not_retried_as_a_start(monkeypatch):
    monkeypatch.setattr(settings, "embedding_url", "https://models.example")
    monkeypatch.setattr(model_supervisor.httpx, "get", lambda url, timeout, headers: httpx.Response(401))
    with pytest.raises(StartFailed, match="HTTP 401"):
        model_supervisor.ping()
