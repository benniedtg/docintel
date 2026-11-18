"""Conversions run in a child process that holds the models and is the only writer of attempt artifacts.

Stopping that process is proof the attempt stopped writing, so the worker kills it when the job is canceled
(for example because its document is being deleted) instead of waiting for the conversion to finish.
"""

import logging
import multiprocessing as mp
import os
import resource
import signal
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from multiprocessing.connection import Connection

from docintel import jobs
from docintel.db import RESULT_FILES, SessionLocal, new_id
from docintel.errors import ErrorCode, ProcessingError
from docintel.parse.budget import Deadline, timeout_for
from docintel.parse.pipeline import parse_document
from docintel.procs import hold_writer_lock, process_started_at
from docintel.schema import ParseResponse
from docintel.storage import doc_key, storage

log = logging.getLogger(__name__)

STOP_GRACE_S = 5.0
_devices: dict | None = None  # the device each model stage runs on, set in the converter process


def _peak_rss_mb() -> float:
    """Peak resident memory of this process so far (ru_maxrss is bytes on macOS, KiB on Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1 << 20 if sys.platform == "darwin" else 1 << 10), 1)


def _deadline_for(job: jobs.ClaimedJob, claimed: float):
    """The job's deadline, measured from its first start: the first attempt sets and persists the budget
    once it knows the page count; a recovery attempt inherits the budget and the time already spent."""

    def deadline_for(pages: int) -> Deadline:
        budget = job.budget_s
        if budget is None:
            budget = timeout_for(pages)
            with SessionLocal() as session:
                jobs.set_budget(session, job, budget)
        return Deadline(pages, started=claimed - job.elapsed_s, budget_s=budget)

    return deadline_for


def request(job: jobs.ClaimedJob, claimed: float, content_type: str, prefix: str) -> dict:
    """What the converter needs for one attempt. `claimed` is time.monotonic() at the claim (the clock is
    system-wide, so it means the same in the converter process)."""
    return {"job": asdict(job), "claimed": claimed, "content_type": content_type, "prefix": prefix}


def _write(prefix: str, result: ParseResponse) -> None:
    result.parse_result_id = new_id("pr")
    storage.write_new(f"{prefix}/{RESULT_FILES[result.phase]}", result.model_dump_json().encode())


def convert(req: dict, notify: Callable[[dict], None] | None = None) -> dict:
    """Run one attempt and write its artifacts under req["prefix"]; returns what the parent publishes.
    A preliminary result (text before tables) is written first and announced through notify() as
    {"preliminary": {"parse_result_id", "status", "pages"}}; each stage is announced as {"progress": {"stage",
    "work"}} as it starts (eta.py).
    Failures come back as {"ok": False, "code", "message"}, never with document content."""
    job = jobs.ClaimedJob(**req["job"])
    prefix = req["prefix"]

    def preliminary(result: ParseResponse) -> None:
        _write(prefix, result)
        if notify is not None:
            notify({"preliminary": {
                "parse_result_id": result.parse_result_id, "status": result.status, "pages": result.usage.num_pages,
            }})

    try:
        data = storage.read_bytes(doc_key(job.org_id, job.document_id, "original"))
        workdir = storage.new_dir(prefix)  # raises if it exists: an attempt never writes over another's files
        result = parse_document(
            data, req["content_type"], workdir, document_id=job.document_id, job_id=job.id,
            deadline_for=_deadline_for(job, req["claimed"]), on_preliminary=preliminary,
            on_progress=(lambda stage, work: notify({"progress": {"stage": stage, "work": work}})) if notify else None,
        )
        _write(prefix, result)
    except ProcessingError as e:
        return {"ok": False, "code": e.code, "message": e.message}
    except Exception as e:
        # The type only: exception messages can quote document content, and logs must not.
        log.error("job %s attempt %d crashed: %s", job.id, job.attempt, type(e).__name__)
        return {"ok": False, "code": ErrorCode.INTERNAL, "message": f"Unexpected error while parsing. Reference: {job.id}"}

    blocks = result.result.chunks[0].blocks
    return {
        "ok": True,
        "parse_result_id": result.parse_result_id,
        "status": result.status,
        "pages": result.usage.num_pages,
        "stats": {
            "pages": result.usage.num_pages,
            "duration_s": result.duration,
            "seconds_per_page": round(result.duration / result.usage.num_pages, 3),
            "blocks": len(blocks),
            "low_confidence_blocks": sum(b.confidence == "low" for b in blocks),
            "failed_pages": [p.page for p in result.pages if p.error],
            "processing": result.processing.model_dump(),
            "devices": _devices,
            "converter_peak_rss_mb": _peak_rss_mb(),
        },
    }


def _exit_with_parent(parent_pid: int) -> None:
    while os.getppid() == parent_pid:
        time.sleep(0.5)
    os._exit(1)  # the worker died: stop writing now rather than finish an attempt nobody owns


def _serve(conn: Connection, parent_pid: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C reaches the whole group; the worker decides when to stop
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    writer_lock = hold_writer_lock()  # before it is named as a writer: the worker records it from the reply below
    threading.Thread(target=_exit_with_parent, args=(parent_pid,), daemon=True).start()
    from docintel.parse import engine

    global _devices
    for full_page in (False, True):
        engine.converter(full_page).initialize_pipeline(engine.PDF)
    _devices = engine.devices()
    conn.send({"devices": _devices, "writer_lock": writer_lock})
    while True:
        try:
            req = conn.recv()
        except EOFError:
            return
        if req is None:
            return
        conn.send(convert(req, notify=conn.send))


class Converter:
    """The converter process, seen from the worker. One conversion at a time."""

    def __init__(self):
        self._ctx = mp.get_context("spawn")
        self._proc: mp.process.BaseProcess | None = None
        self.devices: dict | None = None

    def ensure(self) -> None:
        """Start the process (loading the models) unless it is running."""
        if self._proc is not None and self._proc.is_alive():
            return
        self._conn, child = self._ctx.Pipe()
        self._proc = self._ctx.Process(target=_serve, args=(child, os.getpid()), name="docintel-converter")
        self._proc.start()
        child.close()
        ready = self._conn.recv()
        self.devices, self.writer_lock = ready["devices"], ready["writer_lock"]
        self.pid = self._proc.pid
        self.started = process_started_at(self.pid)

    def run(
        self, req: dict, cancel: threading.Event, on_preliminary: Callable[[dict], None],
        on_progress: Callable[[dict], None],
    ) -> dict | None:
        """Run one attempt; on_preliminary gets the preliminary result's details when it is written, on_progress
        each stage as it starts. Returns
        None if `cancel` was set: the process was then killed and reaped, so it writes nothing more (the next
        ensure() starts a new one)."""
        self._conn.send(req)
        while True:
            while not self._conn.poll(0.2):
                if cancel.is_set():
                    self.stop()
                    return None
                if not self._proc.is_alive():
                    self._proc = None
                    return {"ok": False, "code": ErrorCode.INTERNAL, "message": "The converter process exited unexpectedly."}
            reply = self._conn.recv()
            if "progress" in reply:
                on_progress(reply["progress"])
            elif "preliminary" in reply:
                on_preliminary(reply["preliminary"])
            else:
                return reply

    def stop(self) -> None:
        """Terminate the process and wait until it is gone."""
        if self._proc is None:
            return
        self._proc.terminate()
        self._proc.join(STOP_GRACE_S)
        if self._proc.is_alive():
            self._proc.kill()
            self._proc.join()
        self._proc = None


class InlineConverter:
    """Runs conversions in the calling process, for tests and debugging. It cannot be stopped mid-conversion,
    so a cancellation takes effect only when the conversion ends."""

    devices = None

    def __init__(self):
        self.pid = os.getpid()
        self.started = process_started_at(self.pid)
        self.writer_lock = hold_writer_lock()

    def ensure(self) -> None:
        pass

    def run(
        self, req: dict, cancel: threading.Event, on_preliminary: Callable[[dict], None],
        on_progress: Callable[[dict], None],
    ) -> dict | None:
        def notify(message: dict) -> None:
            if "progress" in message:
                on_progress(message["progress"])
            else:
                on_preliminary(message["preliminary"])

        return convert(req, notify=notify)

    def stop(self) -> None:
        pass
