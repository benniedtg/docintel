"""Index job: chunk a document's latest final result with the document's retrieval settings (with its tables
summarized by the VLM when `table_summaries` is on), embed the entries on our model server, and store them as one chunk
set. Also the reindex sweep and the deletion purger."""

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from docintel import jobs
from docintel.gpu import models
from docintel.config import settings
from docintel.db import ChunkRow, ChunkSet, Document, Job, ParseResult, SessionLocal, new_id
from docintel.errors import ErrorCode
from docintel.retrieval.chunking import VERSION, entries, table_texts
from docintel.schema import ParseResponse, RetrievalConfig
from docintel.storage import storage

log = logging.getLogger(__name__)

RETRY_DELAYS_S = (30, 120)  # after the first and second failed attempt to reach the model server
SUMMARY_PROMPT = (
    "Here is a table from a document: its caption if it has one, its column names, and its rows as records.\n\n"
    "{table}\n\n"
    "Summarize in one to three sentences what the table shows: what it lists or compares, for which items, and over "
    "which periods or units. Use only what is given above. Write the summary only."
)
SUMMARY_TOKENS = 200
SUMMARY_REQUESTS = 8  # at a time: the VLM runs up to 16 sequences, and search and answers share it


def embedding_model() -> str:
    """The model a chunk set's vectors come from; a set made with another model or revision counts as missing."""
    rev = settings.embedding_revision
    return f"{settings.embedding_model}@{rev}" if rev else settings.embedding_model


def summary_model(retrieval: RetrievalConfig) -> str | None:
    """The model a chunk set's table summaries come from: None when they are off or no VLM is configured. A set made
    with another model, or without summaries, counts as missing."""
    if not (retrieval.table_summaries and settings.vlm_url):
        return None
    rev = settings.vlm_revision
    return f"{settings.vlm_model}@{rev}" if rev else settings.vlm_model


def target(session: Session, doc: Document) -> tuple[ParseResult | None, RetrievalConfig]:
    """What the document's index is built from: its latest result if final and retrieval is on (else None), and
    its retrieval settings."""
    retrieval = RetrievalConfig.model_validate(doc.retrieval)
    result = session.get(ParseResult, doc.latest_parse_result_id) if doc.latest_parse_result_id else None
    final = result is not None and result.phase == "final" and retrieval.enabled
    return (result if final else None), retrieval


def find_set(session: Session, result_id: str, retrieval: RetrievalConfig) -> ChunkSet | None:
    return session.scalar(
        select(ChunkSet).where(
            ChunkSet.parse_result_id == result_id,
            ChunkSet.mode == retrieval.chunking.mode,
            ChunkSet.chunk_size == retrieval.chunking.size,
            ChunkSet.embedding_model == embedding_model(),
            ChunkSet.chunker == VERSION,  # a set from another chunker version has stale entries
            ChunkSet.summary_model.is_not_distinct_from(summary_model(retrieval)),
        )
    )


def summarize(response: ParseResponse, lost: threading.Event | None = None) -> dict[str, str] | None:
    """Table block id -> a summary of one to three sentences: one text-only VLM request per table with cells
    (`chunking.table_texts`), SUMMARY_REQUESTS at a time. None when `lost` is set first. Raises
    models.ModelServerUnavailable. The summaries are document text: never log them."""
    out: dict[str, str] = {}
    with ThreadPoolExecutor(SUMMARY_REQUESTS) as pool:
        futures = {
            pool.submit(models.chat, None, SUMMARY_PROMPT.format(table=text), max_tokens=SUMMARY_TOKENS): block_id
            for block_id, text in table_texts(response).items()
        }
        try:
            for future in as_completed(futures):
                if lost is not None and lost.is_set():
                    return None
                if summary := " ".join(future.result().text.split()):
                    out[futures[future]] = summary
        finally:
            pool.shutdown(cancel_futures=True)  # after a failure or cancel, send no more
    return out


def process(job: jobs.ClaimedJob, lost: threading.Event) -> None:
    started = time.monotonic()
    with SessionLocal() as session:
        try:
            _index(session, job, lost, started)
        except Exception as e:  # fail the job, not the worker loop
            # The type only: a message (an SQL error's parameters, say) can hold document text.
            log.error("job %s: indexing failed: %s", job.id, type(e).__name__)
            session.rollback()
            jobs.finish(session, job, "failed", error_code=ErrorCode.INTERNAL, error_message="Indexing failed.")


def _index(session: Session, job: jobs.ClaimedJob, lost: threading.Event, started: float) -> None:
    doc = session.get(Document, job.document_id)
    result, retrieval = target(session, doc) if doc is not None else (None, None)
    if result is None or find_set(session, result.id, retrieval) is not None:
        # Nothing final, retrieval turned off, or already indexed.
        jobs.finish(session, job, "succeeded", stats={"skipped": True})
        return
    # End the read transaction before the long work: the fenced writes below must see the time of the write.
    session.commit()

    chunking, summarizer = retrieval.chunking, summary_model(retrieval)
    response = ParseResponse.model_validate_json(storage.read_bytes(result.result_key))
    vectors: list[list[float]] = []
    tokens = 0
    try:
        summaries = summarize(response, lost) if summarizer else {}
        if summaries is None:
            log.info("job %s attempt %d: canceled; nothing indexed", job.id, job.attempt)
            return
        out = entries(response, chunking.size, summaries)
        for start in range(0, len(out), models.BATCH):
            if lost.is_set():
                log.info("job %s attempt %d: canceled; nothing indexed", job.id, job.attempt)
                return
            embedded = models.embed([e.embed for e in out[start : start + models.BATCH]])
            vectors += embedded.vectors
            tokens += embedded.tokens
    except models.ModelServerUnavailable as e:
        delay = RETRY_DELAYS_S[min(job.attempt, len(RETRY_DELAYS_S)) - 1]
        log.warning("job %s attempt %d: %s; retrying in %ds", job.id, job.attempt, e, delay)
        jobs.retry_later(
            session, job, delay, settings.max_attempts,
            error_code=ErrorCode.MODEL_SERVER_UNAVAILABLE, error_message=f"The model server is unavailable: {e}",
        )
        return

    chunk_set = ChunkSet(
        id=new_id("cs"), org_id=job.org_id, document_id=job.document_id, parse_result_id=result.id,
        mode=chunking.mode, chunk_size=chunking.size, embedding_model=embedding_model(), chunker=VERSION,
        summary_model=summarizer,
        chunks=[
            ChunkRow(
                id=new_id("ch"), org_id=job.org_id, ordinal=e.ordinal, kind=e.kind, content=e.content,
                embed=e.embed, block_ids=e.block_ids, pages=e.pages,
                cites=[c.model_dump(exclude_none=True) for c in e.cites], embedding=v,
            )
            for e, v in zip(out, vectors, strict=True)
        ],
    )
    stats = {
        "chunk_set_id": chunk_set.id, "mode": chunking.mode, "size": chunking.size,
        "chunks": sum(e.kind == "chunk" for e in out), "table_rows": sum(e.kind == "table_row" for e in out),
        "tokens": tokens, "seconds": round(time.monotonic() - started, 2), "embedding_model": embedding_model(),
    }
    if summarizer:
        stats |= {"summary_model": summarizer, "table_summaries": len(summaries)}
    if not jobs.finish(session, job, "succeeded", stats=stats, rows=[chunk_set]):
        log.info("job %s attempt %d: no longer owned; nothing indexed", job.id, job.attempt)


def reindex(session: Session, document_id: str | None = None) -> list[str]:
    """Queue an index job for each active document with retrieval on whose latest final result has no chunk set for
    its current settings and model, and that has no index job queued or running. Returns those document ids."""
    query = select(Document).where(Document.lifecycle == "active", Document.latest_parse_result_id.is_not(None))
    if document_id is not None:
        query = query.where(Document.id == document_id)
    queued = []
    for doc in session.scalars(query.order_by(Document.created_at)):
        result, retrieval = target(session, doc)
        if result is None or find_set(session, result.id, retrieval) is not None:
            continue
        pending = select(Job.id).where(
            Job.document_id == doc.id, Job.kind == "index", Job.status.in_(("queued", "running"))
        )
        if session.scalar(pending) is not None:
            continue
        jobs.enqueue(session, doc.org_id, doc.id, kind="index")
        queued.append(doc.id)
    session.commit()
    return queued


def purge_index(session: Session, org_id: str, document_id: str) -> int:
    """Deletion: the document's chunk sets and their chunks (deletion.PURGERS)."""
    sets = select(ChunkSet.id).where(ChunkSet.org_id == org_id, ChunkSet.document_id == document_id)
    rows = session.execute(delete(ChunkRow).where(ChunkRow.chunk_set_id.in_(sets))).rowcount
    rows += session.execute(delete(ChunkSet).where(ChunkSet.document_id == document_id)).rowcount
    return rows
