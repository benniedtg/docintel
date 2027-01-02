"""Conversions run in a child process that holds the models and is the only writer of attempt artifacts.

Stopping that process is proof the attempt stopped writing, so the worker kills it when the job is canceled
(for example because its document is being deleted) instead of waiting for the conversion to finish.

With a GPU parse service configured (settings.parse_service), that process sends each document there first
(gpu/remote.py) and writes what comes back; when the service can't take it, it parses the document itself, in
the same attempt. A document whose identical file has a published result (worker.py) gets a copy of that result
instead, written like any other attempt's.
"""

import logging
import multiprocessing as mp
import os
import resource
import shutil
import signal
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from multiprocessing.connection import Connection

from lexer_studio import jobs
from lexer_studio.config import settings
from lexer_studio.db import RESULT_FILES, ParseResult, SessionLocal, new_id
from lexer_studio.errors import ErrorCode, ProcessingError
from lexer_studio.gpu import remote
from lexer_studio.parse import ingest, version, vlm_pass
from lexer_studio.parse.budget import Deadline
from lexer_studio.parse.pipeline import parse_document
from lexer_studio.procs import hold_writer_lock, process_started_at
from lexer_studio.schema import EnhanceConfig, ParseConfig, ParseResponse
from lexer_studio.sheets.book import SheetBook
from lexer_studio.sheets.source import SheetFile
from lexer_studio.storage import doc_key, storage

log = logging.getLogger(__name__)

STOP_GRACE_S = 5.0
_devices: dict | None = None  # the device each model stage runs on, set in the converter process


def _peak_rss_mb() -> float:
    """Peak resident memory of this process so far (ru_maxrss is bytes on macOS, KiB on Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1 << 20 if sys.platform == "darwin" else 1 << 10), 1)


def _deadline_for(job: jobs.ClaimedJob, claimed: float):
    """The job's deadline, measured from its first start: the first attempt sets and persists the job's cap; a
    recovery attempt inherits it and the time already spent."""

    def deadline_for(pages: int) -> Deadline:
        budget = job.budget_s
        if budget is None:
            budget = settings.max_timeout_s
            with SessionLocal() as session:
                jobs.set_budget(session, job, budget)
        return Deadline(pages, started=claimed - job.elapsed_s, budget_s=budget)

    return deadline_for


def request(
    job: jobs.ClaimedJob, claimed: float, content_type: str, prefix: str, reuse: dict | None = None, *,
    enhance: dict | None = None, parsing: ParseConfig | None = None,
) -> dict:
    """What the converter needs for one attempt. `claimed` is time.monotonic() at the claim (the clock is
    system-wide, so it means the same in the converter process). reuse: {"id", "prefix", "version"} of a published
    result of an identical file, to copy instead of parsing. parsing: the document's parse settings."""
    return {"job": asdict(job), "claimed": claimed, "content_type": content_type, "prefix": prefix, "reuse": reuse,
            "enhance": enhance, "parsing": (parsing or ParseConfig()).model_dump()}


def _write(prefix: str, result: ParseResponse) -> None:
    result.parse_result_id = new_id("pr")
    storage.write_new(f"{prefix}/{RESULT_FILES[result.phase]}", result.model_dump_json().encode())


def _copied(source: str, prefix: str, workdir, job: jobs.ClaimedJob, mode: str) -> ParseResponse | None:
    """A published result of an identical file (its files under `source`), copied under this attempt's prefix: its
    page images and normalized PDF, and the result with this job's and document's ids (_write gives it its own id).
    None, with the workdir emptied, when the source is gone (its document is being deleted)."""
    try:
        result = ParseResponse.model_validate_json(storage.read_bytes(f"{source}/{RESULT_FILES['final']}"))
        for key in storage.list_files(source):
            name = key[len(source) + 1 :]
            if name not in RESULT_FILES.values():
                storage.copy(key, f"{prefix}/{name}")
    except (OSError, ValueError) as e:  # moved away or fenced while copying; ValueError: not a result
        log.warning("job %s attempt %d: parsing, not reusing: %s", job.id, job.attempt, type(e).__name__)
        shutil.rmtree(workdir)
        workdir.mkdir()
        return None
    result.job_id, result.document_id = job.id, job.document_id
    if result.processing is not None:
        result.processing.mode = mode  # a spreadsheet's result is the same in two modes
    return result


def _on_service(
    data: bytes, content_type: str, workdir, job: jobs.ClaimedJob, deadline_for, notify, *,
    classify_figures: bool,
) -> tuple[ParseResponse | None, dict]:
    """The document parsed on the GPU parse service, its files written into workdir; None if the service couldn't
    take it (the reason is in the stats). Raises ProcessingError if the parser rejected the document."""
    deadline = deadline_for(ingest.page_count(data, content_type) or 0)
    try:
        reply, archive = remote.call(
            data, content_type, document_id=job.document_id, job_id=job.id, budget_s=deadline.budget_s,
            elapsed_s=deadline.elapsed(),
            on_progress=(lambda progress: notify({"progress": progress})) if notify else None,
            **({"classify_figures": True} if classify_figures else {}),
        )
        if not reply["ok"]:
            raise ProcessingError(ErrorCode(reply["code"]), reply["message"])
        try:
            result = remote.unpack(archive, workdir, data, content_type)
        except Exception as e:
            raise remote.Unavailable(f"archive unreadable: {type(e).__name__}") from None
    except remote.Unavailable as e:
        log.warning("job %s attempt %d: parsing here, not on the GPU service: %s", job.id, job.attempt, e)
        shutil.rmtree(workdir)  # whatever an unpacking that failed left
        workdir.mkdir()
        return None, {"path": "here", "reason": str(e)}
    summary = reply["summary"]
    return result, {
        "path": "service",
        **reply["client"],
        "parse_s": summary["parse_s"],
        "archive_mb": summary["archive_mb"],
        "devices": reply["container"]["devices"],
        "parse_version": summary.get("parse_version"),
    }


def convert(req: dict, notify: Callable[[dict], None] | None = None) -> dict:
    """Run one attempt and write its artifacts under req["prefix"]; returns what the parent publishes.
    Each stage is announced through notify() as {"progress": {"stage", "work"}} as it starts (eta.py).
    Failures come back as {"ok": False, "code", "message"}, never with document content."""
    job = jobs.ClaimedJob(**req["job"])
    prefix = req["prefix"]
    service = None
    warm = None
    parsing = ParseConfig.model_validate(req["parsing"])
    mode, sheet = parsing.mode, req["content_type"] in SheetFile.TYPES
    identity = req.get("enhance") or {}
    config = EnhanceConfig.model_validate(identity)
    enhance = bool(identity.get("model"))
    classifier = enhance and config.classify_figures
    progress = (lambda stage, work: notify({"progress": {"stage": stage, "work": work}})) if notify else None
    try:
        data = storage.read_bytes(doc_key(job.org_id, job.document_id, "original"))
        workdir = storage.new_dir(prefix)  # raises if it exists: an attempt never writes over another's files
        deadline_for = _deadline_for(job, req["claimed"])
        result = reused = None
        if req.get("reuse"):
            copying = time.monotonic()
            result = _copied(req["reuse"]["prefix"], prefix, workdir, job, mode)
            if result is not None:
                reused = {"from": req["reuse"]["id"], "seconds": round(time.monotonic() - copying, 3)}
        if result is None and enhance:
            warm = ThreadPoolExecutor(max_workers=1)
            warmed = warm.submit(vlm_pass.probe, min(5.0, settings.vlm_wait_s))
        # Agentic is parsed here, never on the GPU parse service: its pages are read by the document VLM's own GPU, and
        # the service's GPU would only wait on it (docs/m4-plan.md, B5). Fast and spreadsheets need no GPU.
        if result is None and settings.parse_service and mode == "standard" and not sheet:
            result, service = _on_service(data, req["content_type"], workdir, job, deadline_for, notify,
                                          classify_figures=classifier)
        if result is None:
            result = parse_document(
                data, req["content_type"], workdir, document_id=job.document_id, job_id=job.id,
                deadline_for=deadline_for,
                on_progress=progress,
                **({"classify_figures": True} if classifier else {}),
                **({"mode": mode} if mode != "standard" else {}),
                **({"spreadsheet": parsing.spreadsheet} if sheet else {}),
            )
        on_service = service is not None and service["path"] == "service"
        made_by = (
            req["reuse"]["version"] if reused
            else service["parse_version"] if on_service
            else version.document_version(req["content_type"], parsing)
        )
        if enhance and on_service and made_by != version.parse_version(mode):
            log.warning("job %s attempt %d: not enhanced: the GPU service runs another parse version",
                        job.id, job.attempt)
            enhance, identity = False, {**identity, "model": None, "revision": None}
        if warm is not None and enhance:
            deadline = deadline_for(result.usage.num_pages)
            if result.processing is not None:
                result.processing.preliminary_s = round(deadline.elapsed(), 2)
            preliminary = result.model_copy(update={"phase": "preliminary"})
            _write(prefix, preliminary)
            with SessionLocal() as session:
                published = jobs.publish_preliminary(session, job, ParseResult(
                    id=preliminary.parse_result_id, org_id=job.org_id, document_id=job.document_id, job_id=job.id,
                    attempt=job.attempt, status=preliminary.status, phase=preliminary.phase, storage_prefix=prefix,
                    parse_version=made_by, enhance_identity=identity,
                ), page_count=result.usage.num_pages)
            if not published:
                raise ProcessingError(ErrorCode.WORKER_LOST, "The parse attempt no longer owns the job.")
            vlm_pass.run(result, workdir / "normalized.pdf", prefix, config, deadline, warmed, progress)
        _write(prefix, result)
    except ProcessingError as e:
        return {"ok": False, "code": e.code, "message": e.message}
    except Exception as e:
        # The type only: exception messages can quote document content, and logs must not.
        log.error("job %s attempt %d crashed: %s", job.id, job.attempt, type(e).__name__)
        return {"ok": False, "code": ErrorCode.INTERNAL, "message": f"Unexpected error while parsing. Reference: {job.id}"}
    finally:
        if warm is not None:
            warm.shutdown(wait=False, cancel_futures=True)

    blocks = result.result.chunks[0].blocks
    stats = {
        "pages": result.usage.num_pages,
        "blocks": len(blocks),
        "low_confidence_blocks": sum(b.confidence == "low" for b in blocks),
        "tables": SheetBook.count(result),  # the history offers a spreadsheet by it
        "failed_pages": [p.page for p in result.pages if p.error],
    }
    if reused:  # no "processing": the time per page of a copy says nothing about parsing (eta.rates skips it)
        stats |= {"duration_s": reused["seconds"], "reused_from": reused["from"]}
    else:
        stats |= {
            "duration_s": result.duration,
            "seconds_per_page": round(result.duration / result.usage.num_pages, 3),
            "processing": result.processing.model_dump(),
            "devices": service["devices"] if on_service else _devices,
            "converter_peak_rss_mb": _peak_rss_mb(),
            "parse_service": service,
        }
        if warm is not None and enhance:
            stats["vlm"] = {
                "figures_described": sum(b.description is not None for b in blocks),
                "blocks_reread": sum(b.vlm is not None and b.vlm.scope != "figure" for b in blocks),
                "tables_replaced": sum(b.vlm is not None and b.vlm.scope == "table" for b in blocks),
                "seconds": round(sum(p.elapsed_s for p in result.processing.passes if p.stage == "vlm"), 2)
                if result.processing is not None else None,
            }
    return {
        "ok": True,
        "parse_result_id": result.parse_result_id,
        "status": result.status,
        "pages": result.usage.num_pages,
        "parse_version": made_by,
        "enhance_identity": identity,
        "stats": stats,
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
    from lexer_studio.parse import engine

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
        self._proc = self._ctx.Process(target=_serve, args=(child, os.getpid()), name="lexer-studio-converter")
        self._proc.start()
        child.close()
        ready = self._conn.recv()
        self.devices, self.writer_lock = ready["devices"], ready["writer_lock"]
        self.pid = self._proc.pid
        self.started = process_started_at(self.pid)

    def run(self, req: dict, cancel: threading.Event, on_progress: Callable[[dict], None]) -> dict | None:
        """Run one attempt; on_progress gets each stage as it starts. Returns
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
            if "progress" not in reply:
                return reply
            on_progress(reply["progress"])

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

    def run(self, req: dict, cancel: threading.Event, on_progress: Callable[[dict], None]) -> dict | None:
        return convert(req, notify=lambda message: on_progress(message["progress"]))

    def stop(self) -> None:
        pass
