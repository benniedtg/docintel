"""A worker killed mid-parse loses nothing: the job is re-claimed and finishes (SPEC.md §4, M1 DoD 1)."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from lexer_studio.db import Job, SessionLocal
from lexer_studio.procs import process_started_at
from tests.conftest import auth, upload

LEASE_S = 5


def _start_worker(log: Path, **extra_env: str) -> subprocess.Popen:
    env = {**os.environ, "LEXER_STUDIO_LEASE_S": str(LEASE_S), "LEXER_STUDIO_POLL_INTERVAL_S": "0.2", **extra_env}
    return subprocess.Popen(
        [sys.executable, "-m", "lexer_studio.cli", "worker"],
        env=env, stdout=log.open("w"), stderr=subprocess.STDOUT, start_new_session=True,
    )


def _job(job_id: str) -> Job:
    with SessionLocal() as s:
        return s.get(Job, job_id)


def _wait(job_id: str, done, timeout: float) -> Job:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = _job(job_id)
        if done(job):
            return job
        time.sleep(0.2)
    raise AssertionError(f"timed out; job is {job.status} after {job.attempts} attempts")


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def test_worker_exits_when_its_startup_fails(tmp_path):
    """A startup failure after the converter started ends the worker and its converter, so the process manager
    restarts it. Here `ps` is missing, as it was in the slim container image: the worker used to hang instead,
    waiting at exit for its converter, which waited for requests."""
    no_tools = tmp_path / "bin"
    no_tools.mkdir()
    log = tmp_path / "worker.log"
    worker = _start_worker(log, PATH=str(no_tools))
    try:
        worker.wait(timeout=120)
    except subprocess.TimeoutExpired:
        raise AssertionError("the worker hung after its startup failed:\n" + log.read_text()[-2000:]) from None
    finally:
        if _group_alive(worker.pid):
            os.killpg(worker.pid, signal.SIGKILL)

    assert worker.returncode != 0
    assert "FileNotFoundError" in log.read_text()
    deadline = time.monotonic() + 5
    while _group_alive(worker.pid) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not _group_alive(worker.pid), "the converter process outlived the worker"


def test_job_survives_worker_killed_mid_parse(client, orgs, tmp_path):
    key, _ = orgs
    body = upload(client, key, "long.pdf").json()  # 12 pages
    job_id = body["job"]["id"]

    first = _start_worker(tmp_path / "worker1.log")
    try:
        converter_pid = _wait(job_id, lambda j: j.writer_pid is not None, timeout=120).writer_pid
        time.sleep(1.5)  # mid-parse
        os.kill(first.pid, signal.SIGKILL)  # the worker only: its converter process must notice and stop
        first.wait()
        deadline = time.monotonic() + 5
        while process_started_at(converter_pid) is not None and time.monotonic() < deadline:
            time.sleep(0.2)
        assert process_started_at(converter_pid) is None, "the converter kept running without its worker"
    finally:
        try:
            os.killpg(first.pid, signal.SIGKILL)  # whatever is left of its process group
        except ProcessLookupError:
            pass

    killed = _job(job_id)
    assert (killed.status, killed.attempts) == ("running", 1), "worker was killed before finishing"

    second = _start_worker(tmp_path / "worker2.log")
    try:
        job = _wait(job_id, lambda j: j.status not in ("queued", "running"), timeout=240)
    finally:
        os.killpg(second.pid, signal.SIGTERM)
        second.wait(timeout=60)

    assert (job.status, job.attempts) == ("succeeded", 2), (tmp_path / "worker2.log").read_text()[-2000:]
    parsed = client.get(f"/v1/documents/{body['document']['id']}/parse", headers=auth(key)).json()
    assert parsed["usage"]["num_pages"] == 12
