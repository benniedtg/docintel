import io
import signal
import subprocess
from datetime import timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import func, update

from docintel import jobs, model_server, model_supervisor
from docintel.config import settings
from docintel.db import Job, ModelServer
from docintel.model_supervisor import HEARTBEAT, POD_SCRIPT, SCRIPT, Supervisor
from docintel.runpod import Pod, RunPodError
from tests.conftest import add_document


class FakeRunPod:
    def __init__(self):
        self.pods: dict[str, Pod] = {}
        self.attempts = 0
        self.deleted: list[str] = []
        self.free = True  # a GPU is free in the data center
        self.boot_polls = 0  # lookups before the pod has an address

    def create_pod(self) -> Pod:
        self.attempts += 1
        if not self.free:
            raise RunPodError("POST /pods: HTTP 500: no instances available")
        pod = Pod(id=f"pod{self.attempts}", status="RUNNING", ssh_host=None, ssh_port=None, cost_per_hr=0.27)
        self.pods[pod.id] = pod
        return pod

    def get_pod(self, pod_id: str) -> Pod | None:
        pod = self.pods.get(pod_id)
        if pod is None or self.boot_polls > 0:
            self.boot_polls -= 1
            return pod
        return Pod(pod.id, pod.status, "194.68.245.209", 22008, pod.cost_per_hr)

    def find_pods(self) -> list[Pod]:
        return list(self.pods.values())

    def delete_pod(self, pod_id: str) -> None:
        self.deleted.append(pod_id)
        self.pods.pop(pod_id, None)


class FakeProc:
    def __init__(self, code: int | None = 0, out: bytes = b""):
        self.returncode = code
        self.stdout = io.BytesIO(out)
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def wait(self, timeout=None):
        return self.returncode


class FakeSsh:
    """Stands for the Ssh class (called with the pod's address) and the shell it returns."""

    def __init__(self):
        self.address = None
        self.commands: list[tuple[str, bytes]] = []
        self.refused: bytes | None = None  # ssh's stderr when the connection fails (exit 255)
        self.starter = FakeProc()
        self.tunnels: list[FakeProc] = []

    def __call__(self, host, port):
        self.address = (host, port)
        return self

    def run(self, command, stdin=b"", timeout=30):
        self.commands.append((command, stdin))
        if self.refused is not None:
            return subprocess.CompletedProcess([], 255, b"", self.refused)
        return subprocess.CompletedProcess([], 0, b"", b"")

    def spawn(self, command, stdin=b""):
        self.commands.append((command, stdin))
        return self.starter

    def tunnel(self):
        self.tunnels.append(FakeProc(code=None))
        return self.tunnels[-1]

    def beats(self) -> int:
        return sum(HEARTBEAT in command for command, _ in self.commands)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def rig(session, monkeypatch):
    managed = {
        "runpod_api_key": "rp-key", "runpod_network_volume_id": "vol", "runpod_image": "runpod/pytorch",
        "model_api_key": "model-key", "embedding_url": "http://127.0.0.1:8001", "reranker_url": "http://127.0.0.1:8002",
    }
    for name, value in managed.items():
        monkeypatch.setattr(settings, name, value)
    api, ssh, clock, checks = FakeRunPod(), FakeSsh(), Clock(), []
    supervisor = Supervisor(api=api, ssh=ssh, check=lambda: checks.append(clock.now), clock=clock)
    supervisor.reset()
    return SimpleNamespace(supervisor=supervisor, api=api, ssh=ssh, clock=clock, checks=checks)


def _row(session) -> ModelServer:
    server = model_server.get(session)
    session.commit()
    return server


def _tick(rig, times: int = 1, step: float = 5) -> None:
    for _ in range(times):
        rig.clock.now += step
        rig.supervisor.tick()


def _ready(rig, session) -> str:
    model_server.demand(session)
    _tick(rig, 4)  # create; address, script, models starting; models up, tunnel; check
    assert _row(session).state == "ready"
    return rig.supervisor.pod_id


def _idle(session, seconds: float = 400) -> None:
    ago = func.now() - timedelta(seconds=seconds)
    session.execute(update(ModelServer).values(demand_at=ago, ready_at=ago))
    session.commit()


def test_nothing_starts_without_demand(rig, session):
    _tick(rig, 3)
    assert rig.api.attempts == 0 and _row(session).state == "down"


def test_demand_creates_a_pod_and_it_is_ready_after_the_check(rig, session):
    rig.api.boot_polls = 1
    rig.ssh.starter = FakeProc(code=None)
    model_server.demand(session)

    _tick(rig)
    assert (_row(session).state, _row(session).phase, _row(session).pod_id) == ("starting", "booting", "pod1")
    _tick(rig)  # no address yet
    assert rig.ssh.address is None
    _tick(rig)
    row = _row(session)
    assert (row.phase, row.ssh_host, row.ssh_port) == ("starting_models", "194.68.245.209", 22008)
    upload, start = rig.ssh.commands[:2]
    assert upload == (f"cat > {POD_SCRIPT}", SCRIPT.read_bytes())  # the pod runs this version of the script
    assert start == (f"bash {POD_SCRIPT} start --watchdog", b"model-key\n")  # the key on stdin, not in argv
    _tick(rig, 2)
    assert _row(session).phase == "starting_models" and not rig.ssh.tunnels

    rig.ssh.starter.returncode = 0
    _tick(rig)
    assert _row(session).phase == "checking" and len(rig.ssh.tunnels) == 1 and not rig.checks
    _tick(rig)
    row = _row(session)
    assert (row.state, row.phase, row.error) == ("ready", None, None)
    assert row.ready_at is not None and row.last_start_s == 30  # six ticks of five seconds after the create
    assert model_server.status(session)["eta_s"] == 0
    assert rig.api.attempts == 1 and rig.api.deleted == []


def test_idle_for_the_period_deletes_the_pod(rig, session):
    pod_id = _ready(rig, session)
    _tick(rig)
    assert _row(session).state == "ready"  # just ready: the idle period starts now

    _idle(session)
    _tick(rig)

    row = _row(session)
    assert (row.state, row.pod_id, row.ssh_host) == ("down", None, None)
    assert rig.api.deleted == [pod_id] and rig.ssh.tunnels[0].terminated


def test_a_running_parse_with_retrieval_on_keeps_the_pod(rig, session, org):
    doc = add_document(session, org[0])
    doc.retrieval = {"enabled": True, "chunking": {"mode": "variable", "size": 1000}}
    parse = jobs.enqueue(session, org[0], doc.id)
    session.commit()
    _ready(rig, session)
    _idle(session)

    _tick(rig, 3)
    assert _row(session).state == "ready" and rig.api.deleted == []

    session.execute(update(Job).where(Job.id == parse.id).values(status="succeeded"))
    session.commit()
    _tick(rig)
    assert _row(session).state == "down" and rig.api.deleted == ["pod1"]


def test_heartbeats_feed_the_pods_watchdog_while_it_is_kept(rig, session, monkeypatch):
    monkeypatch.setattr(settings, "pod_heartbeat_s", 60)
    _ready(rig, session)
    beats = rig.ssh.beats()
    assert beats >= 1  # from the moment the models start: their start outlasts nothing

    _tick(rig, 24)  # two minutes
    assert rig.ssh.beats() - beats == 2
    _idle(session)
    _tick(rig, 24)
    assert rig.ssh.beats() - beats == 2  # deleted: nothing to feed


def test_stray_pods_are_deleted_at_startup(rig, session):
    for pod_id in ("old1", "old2"):
        rig.api.pods[pod_id] = Pod(pod_id, "RUNNING", "1.2.3.4", 22, 0.27)
    session.execute(update(ModelServer).values(state="ready", pod_id="old2"))
    session.commit()

    Supervisor(api=rig.api, ssh=rig.ssh, clock=rig.clock).reset()

    assert sorted(rig.api.deleted) == ["old1", "old2"]
    assert (_row(session).state, _row(session).pod_id) == ("down", None)


def test_no_free_gpu_fails_and_is_retried_while_demand_lasts(rig, session):
    rig.api.free = False
    model_server.demand(session)
    _tick(rig)
    row = _row(session)
    assert row.state == "failed" and "No GPU pod could be created in EU-RO-1" in row.error
    assert "HTTP 500" not in row.error  # RunPod's own text goes to the log only

    _tick(rig, 11)  # under a minute
    assert rig.api.attempts == 1
    rig.api.free = True
    _tick(rig, 2)
    assert rig.api.attempts == 2 and _row(session).state == "starting" and _row(session).error is None


def test_a_failure_with_no_demand_left_goes_down(rig, session):
    rig.api.free = False
    model_server.demand(session)
    _tick(rig)
    _idle(session)
    _tick(rig, 20)
    assert rig.api.attempts == 1 and (_row(session).state, _row(session).error) == ("down", None)


def test_a_failed_start_step_deletes_the_pod(rig, session):
    rig.ssh.starter = FakeProc(code=1, out=b"embedding failed to start\n")
    model_server.demand(session)
    _tick(rig, 3)
    row = _row(session)
    assert row.state == "failed" and "failed to start" in row.error and "embedding" not in row.error
    assert rig.api.deleted == ["pod1"] and not rig.ssh.tunnels


@pytest.mark.parametrize(
    ("setup", "ticks", "error"),
    [
        (lambda rig: setattr(rig.api, "boot_polls", 10_000), 122, "no address after 10 minutes"),
        (lambda rig: setattr(rig.ssh, "refused", b"Connection refused"), 39, "SSH did not answer within 3 minutes"),
        (lambda rig: setattr(rig.ssh, "starter", FakeProc(code=None)), 363, "did not start within 30 minutes"),
    ],
    ids=["no-address", "no-ssh", "models-slow"],
)
def test_each_start_step_has_a_time_limit(rig, session, setup, ticks, error):
    setup(rig)
    model_server.demand(session)
    _tick(rig, ticks - 1)
    assert _row(session).state == "starting"
    _tick(rig)
    assert _row(session).state == "failed" and error in _row(session).error
    assert rig.api.deleted == ["pod1"]


def test_a_different_host_key_is_refused_at_once(rig, session):
    rig.ssh.refused = b"@@@ WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED! @@@\nHost key verification failed.\n"
    model_server.demand(session)
    _tick(rig, 2)
    row = _row(session)
    assert row.state == "failed" and "host key" in row.error
    assert rig.api.deleted == ["pod1"] and len(rig.ssh.commands) == 1  # the key never left this machine


def test_a_closed_tunnel_is_reopened_and_a_vanished_pod_replaced(rig, session):
    _ready(rig, session)
    rig.ssh.tunnels[0].returncode = 255
    _tick(rig)
    assert len(rig.ssh.tunnels) == 2 and _row(session).state == "ready"

    rig.api.pods.clear()  # the watchdog, or someone in the console, removed it
    rig.ssh.tunnels[1].returncode = 255
    _tick(rig)
    assert _row(session).state == "down"
    _tick(rig)
    assert rig.api.attempts == 2 and _row(session).state == "starting"  # still wanted


def test_a_pod_that_could_not_be_deleted_is_tried_again(rig, session):
    pod_id = _ready(rig, session)
    delete = rig.api.delete_pod

    def unreachable(_):
        raise RunPodError(f"DELETE /pods/{pod_id}: ConnectError")

    rig.api.delete_pod = unreachable
    _idle(session)
    _tick(rig)
    assert _row(session).state == "down" and rig.supervisor.leftover == {pod_id}

    rig.api.delete_pod = delete
    _tick(rig)
    assert rig.api.deleted == [pod_id] and not rig.supervisor.leftover


def test_sigterm_deletes_the_pod_and_a_second_supervisor_will_not_run(rig, session, monkeypatch):
    handlers = {}
    monkeypatch.setattr(signal, "signal", lambda sig, handler: handlers.setdefault(sig, handler))
    refused = []

    def sleep(_):
        rig.clock.now += 5
        if rig.supervisor.state == "ready":
            with pytest.raises(SystemExit) as second:
                model_supervisor.run(Supervisor(api=rig.api, ssh=rig.ssh, clock=rig.clock))
            refused.append(str(second.value))
            handlers[signal.SIGTERM](signal.SIGTERM, None)

    monkeypatch.setattr(model_supervisor.time, "sleep", sleep)
    model_server.demand(session)

    model_supervisor.run(rig.supervisor)

    assert refused == ["another models-supervisor is running on this database"]
    assert rig.api.deleted == ["pod1"] and _row(session).state == "down"


def test_the_supervisor_refuses_to_run_without_its_settings(session):
    with pytest.raises(SystemExit) as e:
        model_supervisor.run()
    assert "DOCINTEL_RUNPOD_API_KEY" in str(e.value) and "DOCINTEL_RUNPOD_IMAGE" in str(e.value)


@pytest.mark.parametrize(("vlm_url", "forwards"), [
    ("http://127.0.0.1:8003", ["127.0.0.1:8001:127.0.0.1:18001", "127.0.0.1:8002:127.0.0.1:18002",
                               "127.0.0.1:8003:127.0.0.1:18003"]),
    ("", ["127.0.0.1:8001:127.0.0.1:18001", "127.0.0.1:8002:127.0.0.1:18002"]),
])
def test_the_tunnel_forwards_each_configured_model(monkeypatch, vlm_url, forwards):
    monkeypatch.setattr(settings, "embedding_url", "http://127.0.0.1:8001")
    monkeypatch.setattr(settings, "reranker_url", "http://127.0.0.1:8002")
    monkeypatch.setattr(settings, "vlm_url", vlm_url)
    started = []
    monkeypatch.setattr(model_supervisor.subprocess, "Popen", lambda args, **kwargs: started.append(args))

    model_supervisor.Ssh("pod.example", 22).tunnel()

    (args,) = started
    assert [args[i + 1] for i, a in enumerate(args) if a == "-L"] == forwards


def test_in_its_own_container_the_tunnel_listens_on_the_compose_network(monkeypatch):
    monkeypatch.setattr(settings, "tunnel_bind", "0.0.0.0")
    for name, port in (("embedding_url", 8001), ("reranker_url", 8002), ("vlm_url", 8003)):
        monkeypatch.setattr(settings, name, f"http://models:{port}")
    started = []
    monkeypatch.setattr(model_supervisor.subprocess, "Popen", lambda args, **kwargs: started.append(args))

    model_supervisor.Ssh("pod.example", 22).tunnel()

    (args,) = started
    assert [args[i + 1] for i, a in enumerate(args) if a == "-L"] == [
        "0.0.0.0:8001:127.0.0.1:18001", "0.0.0.0:8002:127.0.0.1:18002", "0.0.0.0:8003:127.0.0.1:18003",
    ]
