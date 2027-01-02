"""Job worker: claim -> convert (in the converter process) -> publish. Run several for throughput; each has
one converter process holding the models.

A document's first parse reuses a published result of an identical file in the same organization (same SHA256),
made by the current parse version (parse/version.py) and succeeded on every page: the converter copies it under
the document's own prefix instead of parsing, so each copy is deleted with its own document. A re-parse, which a
caller asks for, always parses again."""

import logging
import signal
import threading
import time
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from lexer_studio import deletion, eta, jobs, processes
from lexer_studio.config import settings
from lexer_studio.conversion import Converter, InlineConverter  # noqa: F401 (InlineConverter: tests, debugging)
from lexer_studio.conversion import request as conversion_request
from lexer_studio.db import Document, ParseResult, SessionLocal, init_db
from lexer_studio.errors import ErrorCode
from lexer_studio.extract import job as extract_job
from lexer_studio.parse import version
from lexer_studio.procs import HOST
from lexer_studio.retrieval import indexing
from lexer_studio.schema import EnhanceConfig, ParseConfig
from lexer_studio.sheets.source import SheetFile
from lexer_studio.split.job import SplitJob
from lexer_studio.storage import attempt_key

log = logging.getLogger(__name__)

# How often the heartbeat renews the lease, which also notices quickly that a job was canceled.
HEARTBEAT_S = 2.0


class Heartbeat(threading.Thread):
    """Renews a job's lease from its own thread, so a long blocking conversion keeps the job.

    If the lease can't be renewed (re-claimed, expired, or canceled because the document is being deleted),
    `lost` is set and renewal stops: the worker then kills the conversion and publishes nothing.
    """

    def __init__(self, job: jobs.ClaimedJob):
        super().__init__(name=f"heartbeat-{job.id}", daemon=True)
        self.job = job
        self.lost = threading.Event()
        self._done = threading.Event()

    def run(self) -> None:
        while not self._done.wait(min(HEARTBEAT_S, settings.lease_s / 3)):
            try:
                with SessionLocal() as session:
                    owned = jobs.renew(session, self.job, settings.lease_s)
                    # A renewal that waited on the job's row while this attempt finished it sees it ended, not lost.
                    finished = not owned and jobs.finished_by(session, self.job)
            except Exception as e:  # a database blip: try again next beat; the lease covers several more
                log.warning("job %s: lease renewal failed: %s", self.job.id, type(e).__name__)
                continue
            if not owned:
                if not finished:
                    log.warning("job %s attempt %d lost its lease", self.job.id, self.job.attempt)
                self.lost.set()
                return

    def __enter__(self) -> "Heartbeat":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self._done.set()
        self.join()


def reusable(session: Session, doc: Document) -> dict | None:
    """A published result to copy for this document instead of parsing it (see the module docstring): the newest,
    as {"id", "prefix", "version"}; None if there is none or the document has a result already."""
    if doc.latest_parse_result_id is not None:
        return None
    parsing = ParseConfig.model_validate(doc.parsing)
    identity = enhance_identity(EnhanceConfig.model_validate(doc.enhance), parsing.mode, doc.content_type)
    row = session.execute(
        select(ParseResult.id, ParseResult.storage_prefix, ParseResult.parse_version)
        .join(Document, Document.id == ParseResult.document_id)
        .where(
            Document.org_id == doc.org_id, Document.sha256 == doc.sha256, Document.id != doc.id,
            Document.lifecycle == "active", ParseResult.status == "succeeded", ParseResult.phase == "final",
            ParseResult.parse_version == version.document_version(doc.content_type, parsing),
            ParseResult.enhance_identity == identity,
        )
        .order_by(ParseResult.created_at.desc())
        .limit(1)
    ).first()
    return {"id": row.id, "prefix": row.storage_prefix, "version": row.parse_version} if row else None


def enhance_identity(config: EnhanceConfig, mode: str = "standard", content_type: str = "") -> dict:
    """Compare the settings that made the immutable result, including whether a VLM actually ran. In fast mode and on a
    spreadsheet none does, whatever the settings say."""
    active = bool(settings.vlm_url) and config.enabled and mode != "fast" and content_type not in SheetFile.TYPES
    return {
        "summarize_figures": config.summarize_figures,
        "correct": sorted(set(config.correct)),
        "model": settings.vlm_model if active else None,
        "revision": settings.vlm_revision if active else None,
    }


def process(job: jobs.ClaimedJob, converter: Converter | InlineConverter | None) -> None:
    if job.kind == "index":  # DB rows only, written in one fenced transaction: no converter, no writer to record
        with Heartbeat(job) as heartbeat:
            indexing.process(job, heartbeat.lost)
        return
    if job.kind == "extract":  # DB rows and one storage file, finished in one fenced transaction: no converter
        with Heartbeat(job) as heartbeat:
            extract_job.process(job, heartbeat.lost)
        return
    if job.kind == "split":  # DB rows only, finished in one fenced transaction: no converter
        with Heartbeat(job) as heartbeat:
            SplitJob.process(job, heartbeat.lost)
        return
    claimed = time.monotonic()
    with SessionLocal() as session, Heartbeat(job) as heartbeat:
        doc = session.get(Document, job.document_id)
        if doc is None:  # fail the job, not the worker loop
            jobs.finish(
                session, job, "failed", error_code=ErrorCode.INTERNAL,
                error_message=f"Document {job.document_id} no longer exists.",
            )
            return
        content_type = doc.content_type
        reuse = reusable(session, doc)
        parsing = ParseConfig.model_validate(doc.parsing)
        enhancement = enhance_identity(EnhanceConfig.model_validate(doc.enhance), parsing.mode, content_type)
        pages = doc.page_count or 0
        # End the read transaction before the long conversion: Postgres now() is the transaction's start time,
        # and the lease checks and timestamps in jobs must see the time of the write.
        session.commit()
        prefix = attempt_key(job.org_id, job.document_id, job.id, job.attempt)
        rates = eta.rates(session)
        session.commit()

        converter.ensure()
        if not jobs.record_writer(session, job, HOST, converter.pid, converter.started, converter.writer_lock):
            log.info("job %s attempt %d: no longer owned; not started", job.id, job.attempt)
            return
        def on_progress(progress: dict) -> None:
            work = progress["work"]
            if enhancement["model"] and progress["stage"] != "vlm":  # the parse reports its own work only
                work = [*work, ("vlm", pages)]
            jobs.progress(session, job, progress["stage"], rates.seconds(work))

        req = conversion_request(job, claimed, content_type, prefix, reuse, enhance=enhancement, parsing=parsing)
        reply = converter.run(req, heartbeat.lost, on_progress)
        jobs.writer_stopped(session, job)  # the converter finished this attempt, or was killed and reaped
        if reply is None:
            log.info("job %s attempt %d: canceled; conversion stopped", job.id, job.attempt)
            return
        if not reply["ok"]:
            log.info("job %s failed: %s", job.id, reply["code"])
            if reply["code"] == ErrorCode.MODEL_SERVER_UNAVAILABLE:
                delay = jobs.MODEL_RETRY_DELAYS_S[min(job.attempt, len(jobs.MODEL_RETRY_DELAYS_S)) - 1]
                jobs.retry_later(session, job, delay, settings.max_attempts, error_code=reply["code"],
                                 error_message=reply["message"])
            else:
                jobs.finish(session, job, "failed", error_code=reply["code"], error_message=reply["message"])
            return

        published = ParseResult(
            id=reply["parse_result_id"], org_id=job.org_id, document_id=job.document_id, job_id=job.id,
            attempt=job.attempt, status=reply["status"], storage_prefix=prefix, parse_version=reply["parse_version"],
            enhance_identity=reply["enhance_identity"],
        )
        if not jobs.publish(session, job, published, page_count=reply["pages"], stats=reply["stats"]):
            log.warning("job %s attempt %d lost its lease; its result is unreferenced", job.id, job.attempt)
            return
        log.info("job %s %s: %d pages, %.1f s, %s", job.id, reply["status"], reply["pages"],
                 reply["stats"]["duration_s"], ran_on(reply["stats"]))


def ran_on(stats: dict) -> str:
    """Where an attempt was parsed, for the log (users aren't shown it): the GPU service, the CPU here and why, the
    document VLM (agentic mode; the pages it could not read are parsed on the CPU here), or nowhere (a copy of an
    identical file's result)."""
    if "reused_from" in stats:
        return f"copied from {stats['reused_from']}"
    processing = stats.get("processing") or {}
    if processing.get("spreadsheet") is not None:
        return "CPU (spreadsheet: no model)"
    if processing.get("mode") == "fast":
        return "CPU (fast: rules, no model)"
    if processing.get("mode") == "agentic":
        read = [p for p in processing.get("passes", []) if p["stage"] == "vlm_parse"]
        count = sum(p["pages"][1] - p["pages"][0] + 1 for p in read)
        if not count:
            return "CPU (agentic: the document VLM read no page)"
        rest = "" if count == stats["pages"] else "; the rest on the CPU"
        return f"document VLM ({read[0]['model']}, {count} of {stats['pages']} pages{rest})"
    service = stats.get("parse_service")
    if service and service["path"] == "service":
        return f"GPU ({service.get('gpu') or 'parse service'})"
    return f"CPU ({service['reason']})" if service else "CPU (no parse service set)"


def run(kinds: Sequence[str] | None = None) -> None:
    """Claim and process jobs. With `kinds` (the main worker passes none: every kind) only those are claimed, and the
    converter process, which holds the parse models, starts only if parse is one of them."""
    stopping = False

    def stop(*_):
        nonlocal stopping
        log.info("shutting down after the current job")
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    init_db()
    deletion.apply_ledger()
    processes.reconcile()
    started = time.monotonic()
    converter = Converter() if kinds is None or "parse" in kinds else None
    # Inside the try: a failure after the converter process started must stop it, or exit would wait for it
    # forever and the worker would hang instead of exiting for its process manager to restart.
    try:
        if converter is not None:
            converter.ensure()
            log.info("worker ready; models loaded in %.1fs; devices: %s", time.monotonic() - started,
                     converter.devices)
        else:
            log.info("worker ready; kinds: %s; no parse models", ", ".join(kinds))
        while not stopping:
            processes.reconcile()
            with SessionLocal() as session:
                job = jobs.claim(session, settings.lease_s, settings.max_attempts, kinds=kinds)
            if job is None:
                time.sleep(settings.poll_interval_s)
                continue
            log.info("job %s attempt %d: %s %s", job.id, job.attempt, job.kind, job.document_id)
            process(job, converter)
    finally:
        if converter is not None:
            converter.stop()
