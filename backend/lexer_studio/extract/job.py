"""Extract job: run one extraction (the `extractions` row the request made) on a parse result, store its result.json
and finish the row with the job in one fenced transaction (M3 plan, Phase 7; D2, D5, D8). A failure writes the row's
error in the same transaction as the job's, so the two never disagree.

Logs hold ids, counts, tokens and seconds only: never a value, a quote, the schema or the instructions."""

import json
import logging
import threading
import time
from collections import Counter
from dataclasses import asdict

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from lexer_studio import jobs
from lexer_studio.config import settings
from lexer_studio.db import ChunkSet, Document, Extraction, Job, ParseResult, SessionLocal, new_id
from lexer_studio.errors import ErrorCode
from lexer_studio.extract import identity, run
from lexer_studio.extract.groups import group_leaves
from lexer_studio.extract.schema import CompiledSchema, compile_schema
from lexer_studio.gpu import models
from lexer_studio.retrieval import indexing
from lexer_studio.schema import ParseResponse, RetrievalConfig
from lexer_studio.sheets.address import SheetAddress
from lexer_studio.storage import doc_key, storage

log = logging.getLogger(__name__)

# The job's budget bounds a legitimate run (docs/m3-eval.md, "Time per document by page count": p95 63 s for 51-150
# pages, ~11 s a call): a group's call may take run.TIMEOUT_S, and a search document's chunk set is built first
# (10.5 s at most measured). Calls keep run.TIMEOUT_S, not settings.vlm_timeout_s (30 s): Phase 6 measured that a
# full reply needs up to 89 s. A reply cut off is asked again in two halves, so a group may need three calls.
CALLS_PER_GROUP = 3
SET_ALLOWANCE_S = 120.0
SET_ESTIMATE_S = 10.5  # building the chunk set, at most as measured
CALL_ESTIMATE_S = 11.0  # a group's call at p50, for the progress estimate
PICTURED_PAGES = 4  # of a scan, whose pictures are read one after another: the most tested


def extraction_settings(compiled: CompiledSchema, instructions: str | None) -> dict:
    return {
        "schema": compiled.submitted,
        "schema_hash": compiled.schema_hash,
        "normalized_schema": compiled.normalized,
        "schema_compiler_version": compiled.compiler_version,
        "schema_size": asdict(compiled.size),
        "instructions": instructions,
        "instructions_hash": identity.instructions_hash(instructions),
        "model": identity.model_id(),
        "extractor_version": identity.EXTRACTOR_VERSION,
    }


def extraction_identity(document_id: str, result_id: str | None, config: dict) -> str:
    return identity.identity(
        result_id, document_id, config["schema_hash"], config["schema_compiler_version"],
        config["instructions"], config["model"], config["extractor_version"],
    )


def enqueue_extraction(
    session: Session, doc: Document, result_id: str | None, config: dict
) -> tuple[Job, Extraction]:
    job = jobs.enqueue(session, doc.org_id, doc.id, kind="extract")
    # Both rows commit with the caller's transaction. Insert the FK target first.
    session.flush()
    row = Extraction(
        id=new_id("ex"), org_id=doc.org_id, document_id=doc.id, parse_result_id=result_id,
        job_id=job.id, status="queued", identity=extraction_identity(doc.id, result_id, config), **config,
    )
    session.add(row)
    return job, row


def budget_s(groups: int, search: bool) -> float:
    return (SET_ALLOWANCE_S if search else 0.0) + groups * CALLS_PER_GROUP * run.TIMEOUT_S


def counts_of(extraction: run.Extraction) -> dict:
    """What the row and the job's stats record about a run: field counts by status and confidence, never values."""
    fields = extraction.fields.values()
    return {
        "fields": {
            "total": len(extraction.fields),
            "status": dict(Counter(f["status"] for f in fields)),
            "confidence": dict(Counter(f["confidence"] for f in fields)),
        },
        "lists": {"total": len(extraction.lists), "items": sum(r["items"] for r in extraction.lists.values())},
        "schema_valid": extraction.schema_valid,
        "usage": extraction.usage,
        "processing": extraction.processing,
    }


def _mine(job: jobs.ClaimedJob):
    return (Extraction.job_id == job.id, Extraction.org_id == job.org_id)


def _fail(session: Session, job: jobs.ClaimedJob, code: ErrorCode, message: str) -> bool:
    """Fail the row and the job in one transaction: finish() commits both, or rolls both back if not owned."""
    session.rollback()
    session.execute(
        update(Extraction).where(*_mine(job))
        .values(status="failed", error={"code": code.value, "message": message}, finished_at=func.now())
    )
    return jobs.finish(session, job, "failed", error_code=code, error_message=message)


def _retry(session: Session, job: jobs.ClaimedJob, error: models.ModelServerUnavailable) -> bool:
    delay = jobs.MODEL_RETRY_DELAYS_S[min(job.attempt, len(jobs.MODEL_RETRY_DELAYS_S)) - 1]
    message = f"The model server is unavailable: {error}"
    code = ErrorCode.MODEL_SERVER_UNAVAILABLE
    retry = job.attempt < settings.max_attempts  # retry_later decides the same way
    if retry:
        log.warning("job %s attempt %d: %s; retrying in %ds", job.id, job.attempt, error, delay)
    else:
        log.warning("job %s attempt %d: %s; no attempts left", job.id, job.attempt, error)
    session.rollback()
    session.execute(
        update(Extraction).where(*_mine(job))
        .values(status="queued" if retry else "failed", error={"code": code.value, "message": message},
                finished_at=None if retry else func.now())
    )
    return jobs.retry_later(session, job, delay, settings.max_attempts, error_code=code, error_message=message)


def _save_set(session: Session, job: jobs.ClaimedJob, chunk_set: ChunkSet) -> ChunkSet | None:
    """Store a chunk set this attempt built, only while it still owns the job. A concurrent index job may have stored
    the same set first (uq_chunk_sets_identity_fc): then that one. None when the attempt lost the job."""
    if session.scalar(select(Job.id).where(jobs._owned(job)).with_for_update()) is None:
        session.rollback()
        return None
    session.add(chunk_set)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        existing = indexing.find_set(session, chunk_set.parse_result_id, _set_config(chunk_set))
        if existing is None:
            raise
        return existing
    return chunk_set


def _set_config(chunk_set: ChunkSet) -> RetrievalConfig:
    return RetrievalConfig.model_validate({"chunking": {"mode": chunk_set.mode, "size": chunk_set.chunk_size}})


def _chunk_set(
    session: Session, job: jobs.ClaimedJob, doc: Document, result: ParseResult, lost: threading.Event
) -> ChunkSet | None:
    """The set the search strategy reads (D5): the document's own when retrieval is on and it exists, else the
    default settings' set, built here when missing (never by queueing an index job). None if the attempt was lost."""
    own = RetrievalConfig.model_validate(doc.retrieval)
    default = RetrievalConfig()
    for config in (own, default) if own.enabled else (default,):
        if (found := indexing.find_set(session, result.id, config)) is not None:
            return found
    session.commit()  # end the read transaction before the long build
    built = indexing.build_set(job.org_id, job.document_id, result, default, lost)
    return None if built is None else _save_set(session, job, built.chunk_set)


def process(job: jobs.ClaimedJob, lost: threading.Event) -> None:
    started = time.monotonic()
    with SessionLocal() as session:
        try:
            _run(session, job, lost, started)
        except models.ModelServerUnavailable as e:
            _retry(session, job, e)
        except Exception as e:  # fail the job, not the worker loop
            # The type only: a message (an SQL error's parameters, say) can hold document text.
            log.error("job %s: extraction failed: %s", job.id, type(e).__name__)
            _fail(session, job, ErrorCode.INTERNAL, "Extraction failed.")


def _run(session: Session, job: jobs.ClaimedJob, lost: threading.Event, started: float) -> None:
    row = session.scalar(select(Extraction).where(*_mine(job)))
    if row is None:
        _fail(session, job, ErrorCode.INTERNAL, f"Job {job.id} has no extraction.")
        return
    extraction_id, document_id = row.id, row.document_id
    schema, instructions, schema_hash = row.schema, row.instructions, row.schema_hash

    result = session.get(ParseResult, row.parse_result_id) if row.parse_result_id else session.scalar(
        select(ParseResult)
        .where(ParseResult.document_id == document_id, ParseResult.phase == "final")
        .order_by(ParseResult.created_at.desc(), ParseResult.id.desc())
        .limit(1)
    )
    if result is None:
        _fail(session, job, ErrorCode.PARSE_FAILED, "The document's parse failed: nothing to extract from.")
        return
    if row.parse_result_id is None:  # so a later identical request matches this row directly
        row.parse_result_id = result.id
        row.identity = identity.identity(
            result.id, document_id, schema_hash, row.schema_compiler_version, instructions, row.model,
            row.extractor_version,
        )
    image = session.scalar(select(Document.content_type).where(Document.id == document_id)).startswith("image/")
    row.status = "running"
    session.commit()

    compiled: CompiledSchema = compile_schema(schema)
    if compiled.schema_hash != schema_hash:
        _fail(session, job, ErrorCode.INTERNAL,
              "The schema compiler changed since this extraction was requested: run it again.")
        return
    response = ParseResponse.model_validate_json(storage.read_bytes(result.result_key))

    search = run.needs_search(response, compiled, instructions)
    # Extract looks at the pictures of what a vision model parsed, too (extract/photo.py): one page, or a few scanned
    # ones. Of several pages with a text layer it reads no more that way, in twice the time.
    mode = response.processing.mode if response.processing else None
    scanned = len(response.pages) <= PICTURED_PAGES and all(page.text_source != "native" for page in response.pages)
    looks = (
        not search and mode not in (None, "fast", "standard") and (len(response.pages) == 1 or scanned)
        and not any(page.sheet for page in response.pages)  # a spreadsheet has no pictures
    )
    pages = len(response.pages) if looks else 0
    groups = len(group_leaves(compiled)) + 2 * len(compiled.arrays)  # a list takes up to two calls
    jobs.set_budget(session, job, budget_s(groups + pages, search))
    jobs.progress(session, job, "extract", (SET_ESTIMATE_S if search else 0) + groups * CALL_ESTIMATE_S)

    chunk_set = None
    if search:
        chunk_set = _chunk_set(session, job, session.get(Document, document_id), result, lost)
        if chunk_set is None:
            log.info("job %s attempt %d: canceled; nothing extracted", job.id, job.attempt)
            return
    session.commit()  # end the read transaction before the long calls

    extraction = run.extract(
        response, compiled, instructions, session=session, chunk_set=chunk_set, image=image,
        pictures=[storage.read_bytes(f"{result.storage_prefix}/pages/{n}.webp") for n in range(1, pages + 1)],
    )
    if lost.is_set():
        log.info("job %s attempt %d: canceled; nothing recorded", job.id, job.attempt)
        return
    SheetAddress(response).add_to(extraction.fields)

    prefix = doc_key(job.org_id, document_id, f"extractions/{extraction_id}")
    storage.write_bytes(f"{prefix}/result.json", json.dumps(asdict(extraction), ensure_ascii=False).encode())
    counts = counts_of(extraction)
    session.rollback()  # end the read transaction: the fenced finish below must see the time of the write
    session.execute(
        update(Extraction).where(Extraction.id == extraction_id)
        .values(status=extraction.status, counts=counts, storage_prefix=prefix, error=None, finished_at=func.now())
    )
    if not jobs.finish(session, job, extraction.status, stats=counts):
        log.info("job %s attempt %d: no longer owned; extraction %s recorded nothing", job.id, job.attempt,
                 extraction_id)
        return
    usage = extraction.usage
    log.info("job %s %s: extraction %s, %d fields, %s, %d calls, %d tokens, %.1f s", job.id, extraction.status,
             extraction_id, counts["fields"]["total"], extraction.processing["strategy"], usage["calls"],
             usage["prompt_tokens"] + usage["completion_tokens"], time.monotonic() - started)


def purge_extractions(session: Session, org_id: str, document_id: str) -> int:
    """Deletion: the document's extraction rows (deletion.PURGERS). Their result.json files go with the storage
    prefix."""
    return session.execute(
        delete(Extraction).where(Extraction.org_id == org_id, Extraction.document_id == document_id)
    ).rowcount
