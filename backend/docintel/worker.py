"""Job worker: claim -> convert (in the converter process) -> publish. Run several for throughput; each has
one converter process holding the models."""

import logging
import signal
import threading
import time

from docintel import deletion, eta, jobs
from docintel.config import settings
from docintel.conversion import Converter, InlineConverter  # noqa: F401 (InlineConverter: tests, debugging)
from docintel.conversion import request as conversion_request
from docintel.db import Document, ParseResult, SessionLocal, init_db
from docintel.errors import ErrorCode
from docintel.procs import HOST
from docintel.retrieval import indexing
from docintel.storage import attempt_key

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
            except Exception as e:  # a database blip: try again next beat; the lease covers several more
                log.warning("job %s: lease renewal failed: %s", self.job.id, type(e).__name__)
                continue
            if not owned:
                log.warning("job %s attempt %d lost its lease", self.job.id, self.job.attempt)
                self.lost.set()
                return

    def __enter__(self) -> "Heartbeat":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self._done.set()
        self.join()


def process(job: jobs.ClaimedJob, converter: Converter | InlineConverter) -> None:
    if job.kind == "index":  # DB rows only, written in one fenced transaction: no converter, no writer to record
        with Heartbeat(job) as heartbeat:
            indexing.process(job, heartbeat.lost)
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
        def on_preliminary(preliminary: dict) -> None:
            published = ParseResult(
                id=preliminary["parse_result_id"], org_id=job.org_id, document_id=job.document_id, job_id=job.id,
                attempt=job.attempt, status=preliminary["status"], phase="preliminary", storage_prefix=prefix,
            )
            if not jobs.publish_preliminary(session, job, published, page_count=preliminary["pages"]):
                log.info("job %s attempt %d: no longer owned; preliminary result unreferenced", job.id, job.attempt)

        def on_progress(progress: dict) -> None:
            jobs.progress(session, job, progress["stage"], rates.seconds(progress["work"]))

        req = conversion_request(job, claimed, content_type, prefix)
        reply = converter.run(req, heartbeat.lost, on_preliminary, on_progress)
        jobs.writer_stopped(session, job)  # the converter finished this attempt, or was killed and reaped
        if reply is None:
            log.info("job %s attempt %d: canceled; conversion stopped", job.id, job.attempt)
            return
        if not reply["ok"]:
            log.info("job %s failed: %s", job.id, reply["code"])
            jobs.finish(session, job, "failed", error_code=reply["code"], error_message=reply["message"])
            return

        published = ParseResult(
            id=reply["parse_result_id"], org_id=job.org_id, document_id=job.document_id, job_id=job.id,
            attempt=job.attempt, status=reply["status"], storage_prefix=prefix,
        )
        if not jobs.publish(session, job, published, page_count=reply["pages"], stats=reply["stats"]):
            log.warning("job %s attempt %d lost its lease; its result is unreferenced", job.id, job.attempt)


def run() -> None:
    stopping = False

    def stop(*_):
        nonlocal stopping
        log.info("shutting down after the current job")
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    init_db()
    deletion.apply_ledger()
    started = time.monotonic()
    converter = Converter()
    # Inside the try: a failure after the converter process started must stop it, or exit would wait for it
    # forever and the worker would hang instead of exiting for its process manager to restart.
    try:
        converter.ensure()
        log.info("worker ready; models loaded in %.1fs; devices: %s", time.monotonic() - started, converter.devices)
        while not stopping:
            with SessionLocal() as session:
                job = jobs.claim(session, settings.lease_s, settings.max_attempts)
            if job is None:
                time.sleep(settings.poll_interval_s)
                continue
            log.info("job %s attempt %d: %s %s", job.id, job.attempt, job.kind, job.document_id)
            process(job, converter)
    finally:
        converter.stop()
