"""Persisted FIFO batches. The process row serializes every transition; jobs keep their normal leases."""

import hashlib
import json
import logging

from sqlalchemy import and_, case, func, or_, select
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.orm import Session, aliased

from lexer_studio import jobs
from lexer_studio.db import Document, Extraction, Job, ParseResult, Process, ProcessItem, SessionLocal, new_id
from lexer_studio.errors import ErrorCode
from lexer_studio.extract.job import enqueue_extraction, extraction_settings
from lexer_studio.extract.schema import SchemaError, compile_schema
from lexer_studio.schema import EnhanceConfig, ParseConfig, RetrievalConfig

log = logging.getLogger(__name__)

STATUSES = ("queued", "processing", "succeeded", "partial", "failed", "unavailable")
PENDING = ("queued", "processing")
PENDING_JOBS = ("queued", "running")
RESULTS = ("succeeded", "partial")
MAX_DOCUMENTS = 1000


class ProcessError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def fingerprint(value: object) -> str:
    # Order matters for both document IDs and JSON Schema properties.
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def lock_submission(session: Session, namespace: str, org_id: str, key: str) -> None:
    # The row doesn't exist on the first request. Serialize just this key, including the original upload write.
    lock = fingerprint([namespace, org_id, key])
    session.execute(select(func.pg_advisory_xact_lock(func.hashtextextended(lock, 0))))


def _active_document():
    return and_(Document.id.is_not(None), Document.lifecycle == "active")


def _document(session: Session, org_id: str, document_id: str | None, *, lock: bool = False) -> Document | None:
    query = select(Document).where(
        Document.id == document_id, Document.org_id == org_id, _active_document(),
    )
    if lock:
        query = query.with_for_update()
    return session.scalar(query.execution_options(populate_existing=True))


def get_process(session: Session, org_id: str, process_id: str, *, lock: bool = False) -> Process:
    query = select(Process).where(Process.id == process_id, Process.org_id == org_id)
    if lock:
        query = query.with_for_update()
    process = session.scalar(query.execution_options(populate_existing=True))
    if process is None:
        raise ProcessError(404, "not_found", f"Process {process_id} not found.")
    return process


def pending_documents(session: Session, document_ids: list[str]) -> bool:
    return session.scalar(
        select(ProcessItem.id)
        .where(ProcessItem.document_id.in_(document_ids), ProcessItem.status.in_(PENDING))
        .limit(1)
    ) is not None


def _documents_busy(session: Session, org_id: str, document_ids: list[str]) -> bool:
    return pending_documents(session, document_ids) or session.scalar(
        select(Job.id)
        .where(
            Job.org_id == org_id, Job.document_id.in_(document_ids), Job.kind.in_(("parse", "extract")),
            Job.status.in_(PENDING_JOBS),
        )
        .limit(1)
    ) is not None


def find_submission(session: Session, org_id: str, key: str | None, fingerprint: str) -> Process | None:
    if key is None:
        return None
    lock_submission(session, "process", org_id, key)
    existing = session.scalar(select(Process).where(Process.org_id == org_id, Process.submission_key == key))
    if existing is not None and existing.fingerprint != fingerprint:
        raise ProcessError(409, "idempotency_conflict", "This key was already used for another process.")
    return existing


def create(
    session: Session, org_id: str, kind: str, document_ids: list[str], settings: dict,
    submission_key: str | None, submission_fingerprint: str,
) -> Process:
    locked = set(session.scalars(
        select(Document.id)
        .where(Document.id.in_(document_ids), Document.org_id == org_id, _active_document())
        .order_by(Document.id)
        .with_for_update()
    ))
    for document_id in document_ids:
        if document_id not in locked:
            raise ProcessError(404, "not_found", f"Document {document_id} not found.")
    if session.scalar(select(Document.id).where(Document.id.in_(document_ids), Document.notebook_id.is_not(None)).limit(1)):
        raise ProcessError(409, "notebook_file", "The settings of a notebook file follow its notebook.")
    if _documents_busy(session, org_id, document_ids):
        raise ProcessError(409, "already_running", "One of these documents is already queued for processing.")

    process = Process(
        id=new_id("proc"), org_id=org_id, kind=kind, settings=settings, submission_key=submission_key,
        fingerprint=submission_fingerprint,
    )
    session.add(process)
    session.flush()
    session.add_all(
        ProcessItem(
            id=new_id("pi"), process_id=process.id, position=position, queue_position=position,
            document_id=document_id, status="queued",
        )
        for position, document_id in enumerate(document_ids)
    )
    _start_next(session, process)
    session.commit()
    return process


def _parse_result(session: Session, process: Process, item: ProcessItem) -> ParseResult | None:
    return session.scalar(select(ParseResult).where(
        ParseResult.org_id == process.org_id, ParseResult.document_id == item.document_id,
        ParseResult.job_id == item.parse_job_id, ParseResult.phase == "final",
    ))


def _start_next(session: Session, process: Process) -> None:
    for item in session.scalars(
        select(ProcessItem).where(ProcessItem.process_id == process.id, ProcessItem.status == "queued")
        .order_by(ProcessItem.queue_position)
    ):
        doc = _document(session, process.org_id, item.document_id, lock=True)
        if doc is None:
            item.status = "unavailable"
            continue

        if item.parse_job_id is None:
            # Absent: the document keeps its saved mode and retrieval settings, so a re-parse is still indexed.
            parsing = process.settings.get("parsing")
            retrieval = process.settings.get("retrieval")
            job = jobs.enqueue_parse(
                session, doc, enhance=EnhanceConfig.model_validate(process.settings["enhance"]),
                parsing=ParseConfig.model_validate(parsing) if parsing else None,
                retrieval=RetrievalConfig.model_validate(retrieval) if retrieval else None,
            )
            session.flush()
            item.parse_job_id = job.id
        else:  # Retry of the Extract stage. Its Parse job and exact final result are unchanged.
            result = _parse_result(session, process, item)
            if result is None:
                item.status = "failed"
                continue
            if not _start_extract(session, process, item, doc, result):
                continue

        item.status = "processing"
        process.active_item_id = item.id
        return


def _start_extract(
    session: Session, process: Process, item: ProcessItem, doc: Document, result: ParseResult
) -> bool:
    # Rebuild from the stored schema: the creation-time hash, compiler version and model can be stale by now.
    stored = process.settings["extraction"]
    try:
        config = extraction_settings(compile_schema(stored["schema"]), stored["instructions"])
    except SchemaError:
        item.status = "failed"
        return False
    job, _ = enqueue_extraction(session, doc, result.id, config)
    item.extract_job_id = job.id
    return True


def _read_job(session: Session, process: Process, item: ProcessItem) -> Job | None:
    return session.scalar(select(Job).where(
        Job.id == (item.extract_job_id or item.parse_job_id), Job.org_id == process.org_id,
        Job.document_id == item.document_id,
    ))


def _advance(session: Session, process: Process) -> None:
    if process.active_item_id is not None:
        item = session.get(ProcessItem, process.active_item_id, populate_existing=True)
        job = _read_job(session, process, item)
        if job is not None and (job.status in PENDING_JOBS or jobs.writer_may_be_running(job)):
            return

        if _document(session, process.org_id, item.document_id) is None:
            item.status = "unavailable"
        elif job is None or job.status not in RESULTS:
            item.status = "failed"
        elif item.extract_job_id is None:
            result = _parse_result(session, process, item)
            if result is None:
                item.status = "failed"
            elif process.kind == "parse":
                item.status = result.status
            else:
                doc = _document(session, process.org_id, item.document_id, lock=True)
                if doc is None:
                    item.status = "unavailable"
                elif _start_extract(session, process, item, doc, result):
                    return
        else:
            result = _parse_result(session, process, item)
            item.status = "partial" if result is not None and result.status == "partial" else job.status
        process.active_item_id = None
        # Keep this outcome even if starting the next item fails, then take the process lock again.
        session.commit()
        session.expire_all()  # A Retry may have changed items while the lock was free; don't keep stale rows.
        session.refresh(process, with_for_update=True)
        if process.active_item_id is not None:
            return

    _start_next(session, process)


def reconcile() -> None:
    """Resume work after any worker restart, including a crash after committing a job's final outcome."""
    active = aliased(ProcessItem)
    queued = select(ProcessItem.id).where(ProcessItem.process_id == Process.id, ProcessItem.status == "queued").exists()
    with SessionLocal() as session:
        ready = list(session.scalars(
            select(Process.id)
            .outerjoin(active, active.id == Process.active_item_id)
            .outerjoin(Job, Job.id == func.coalesce(active.extract_job_id, active.parse_job_id))
            .where(or_(
                and_(Process.active_item_id.is_(None), queued),
                and_(Process.active_item_id.is_not(None), or_(Job.id.is_(None), Job.status.not_in(PENDING_JOBS))),
            ))
        ))
    for process_id in ready:
        try:
            with SessionLocal() as session:  # Leaving the block rolls back anything uncommitted.
                process = session.scalar(
                    select(Process).where(Process.id == process_id).with_for_update(skip_locked=True)
                )
                if process is not None:
                    _advance(session, process)
                    session.commit()
        except (OperationalError, InterfaceError) as e:
            # Deadlock, serialization or lost connection: the next poll retries. Other database errors repeat.
            log.warning("process %s not advanced: %s", process_id, type(e).__name__)
        except Exception as e:  # noqa: BLE001 (the message can hold document text)
            log.error("process %s cannot advance: %s", process_id, type(e).__name__)
            _fail_working_item(process_id)


def _fail_working_item(process_id: str) -> None:
    """A deterministic error would repeat on every poll and stop the worker's other jobs: fail the item instead."""
    try:
        with SessionLocal() as session:
            process = session.scalar(select(Process).where(Process.id == process_id).with_for_update(skip_locked=True))
            if process is None:
                return
            if process.active_item_id is not None:
                item = session.get(ProcessItem, process.active_item_id)
            else:
                item = session.scalar(
                    select(ProcessItem).where(ProcessItem.process_id == process.id, ProcessItem.status == "queued")
                    .order_by(ProcessItem.queue_position).limit(1)
                )
            if item is not None:
                item.status = "failed"
            process.active_item_id = None
            session.commit()
    except Exception as e:  # noqa: BLE001
        log.error("process %s item could not be failed: %s", process_id, type(e).__name__)


def retry(session: Session, org_id: str, process_id: str, item_id: str, failed_job_id: str) -> Process:
    process = get_process(session, org_id, process_id, lock=True)
    query = select(ProcessItem).where(ProcessItem.id == item_id, ProcessItem.process_id == process.id)
    item = session.scalar(query)
    # Match the janitor's lock order (document before the dependent item).
    if item is None or _document(session, org_id, item.document_id, lock=True) is None:
        raise ProcessError(404, "not_found", f"Process item {item_id} not found.")
    item = session.scalar(query.with_for_update().execution_options(populate_existing=True))
    if failed_job_id in item.retried_job_ids:
        return process
    if item.status != "failed" or failed_job_id != (item.extract_job_id or item.parse_job_id):
        raise ProcessError(409, "attempt_changed", "This is no longer the failed attempt for this document.")

    if _documents_busy(session, org_id, [item.document_id]):
        raise ProcessError(409, "already_running", "This document is already queued for processing.")

    next_position = session.scalar(select(func.max(ProcessItem.queue_position)).where(ProcessItem.process_id == process.id))
    item.queue_position = next_position + 1
    item.retried_job_ids = [*item.retried_job_ids, failed_job_id]
    item.status = "queued"
    if item.extract_job_id is None:
        item.parse_job_id = None
    item.extract_job_id = None
    # Release the retried document lock before considering a different document at the head of the queue.
    session.commit()
    return process


def _document_join(process: Process):
    return and_(Document.id == ProcessItem.document_id, Document.org_id == process.org_id)


def items_query(process: Process):
    parse_job = aliased(Job)
    extract_job = aliased(Job)
    return (
        select(ProcessItem, Document, parse_job, extract_job, ParseResult.id, Extraction.id)
        .outerjoin(Document, _document_join(process))
        .outerjoin(parse_job, and_(
            parse_job.id == ProcessItem.parse_job_id, parse_job.org_id == process.org_id,
            parse_job.document_id == Document.id,
        ))
        .outerjoin(extract_job, and_(
            extract_job.id == ProcessItem.extract_job_id, extract_job.org_id == process.org_id,
            extract_job.document_id == Document.id,
        ))
        .outerjoin(ParseResult, and_(
            ParseResult.job_id == parse_job.id, ParseResult.org_id == process.org_id,
            ParseResult.document_id == Document.id, ParseResult.phase == "final",
        ))
        .outerjoin(Extraction, and_(
            Extraction.job_id == extract_job.id, Extraction.org_id == process.org_id,
            Extraction.document_id == Document.id,
        ))
        .where(ProcessItem.process_id == process.id)
        .order_by(ProcessItem.position)
    )


def item_summary(
    item: ProcessItem, doc: Document | None, parse_job: Job | None, extract_job: Job | None,
    parse_result_id: str | None, extraction_id: str | None,
) -> dict:
    available = doc is not None and doc.lifecycle == "active"
    status = item.status if available else "unavailable"
    job = (extract_job or parse_job) if available else None
    failed = status == "failed"
    error = None
    if job is not None and job.error_code:
        error = {"code": job.error_code, "message": job.error_message or "Processing failed."}
    elif failed:
        error = {"code": ErrorCode.INTERNAL, "message": "The job did not produce a usable result."}
    return {
        "id": item.id,
        "document_id": doc.id if available else None,
        "filename": doc.filename if available else None,
        "status": status,
        "stage": (job.stage or job.kind) if job is not None and status != "queued" else None,
        "failed_stage": job.kind if job is not None and failed else None,
        "parse_job_id": item.parse_job_id if available else None,
        "extract_job_id": item.extract_job_id if available else None,
        "parse_result_id": parse_result_id if available else None,
        "extraction_id": extraction_id if available else None,
        "failed_job_id": job.id if job is not None and failed else None,
        "error": error if available else None,
    }


def detail(session: Session, process: Process, limit: int, offset: int) -> dict:
    # One statement gives the page and its counts the same snapshot even while a worker commits.
    status = case((_active_document(), ProcessItem.status), else_="unavailable").label("status")
    totals = (
        select(status, func.count().label("count")).select_from(ProcessItem)
        .outerjoin(Document, _document_join(process))
        .where(ProcessItem.process_id == process.id).group_by(status).subquery()
    )
    counts_query = select(func.json_object_agg(totals.c.status, totals.c.count)).scalar_subquery()
    page = session.execute(items_query(process).add_columns(counts_query).limit(limit).offset(offset)).all()
    counts = dict.fromkeys(STATUSES, 0)
    counts.update((page[0][-1] if page else session.scalar(select(counts_query))) or {})
    config = process.settings
    return {
        "id": process.id, "kind": process.kind, "created_at": process.created_at,
        "settings": {
            "enhance": config["enhance"],
            **({"parsing": config["parsing"]} if "parsing" in config else {}),
            **({key: config["extraction"][key] for key in ("schema", "schema_hash", "instructions")}
               if process.kind == "extract" else {}),
        },
        "counts": counts, "total": sum(counts.values()), "limit": limit, "offset": offset,
        "items": [item_summary(*row[:-1]) for row in page],
    }
