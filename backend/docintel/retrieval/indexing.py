"""Index job: chunk a document's latest final result with the document's retrieval settings (with its tables
summarized by the VLM when `table_summaries` is on, and a notebook file's pages always), embed the entries on our model
server, and store them as one chunk set. Also the reindex sweep and the deletion purger."""

import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import httpx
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

RETRY_DELAYS_S = jobs.MODEL_RETRY_DELAYS_S
SUMMARY_PROMPT = (
    "Here is a table from a document: its caption if it has one, its column names, and its rows as records.\n\n"
    "{table}\n\n"
    "Summarize in one to three sentences what the table shows: what it lists or compares, for which items, and over "
    "which periods or units. Use only what is given above. Write the summary only."
)
SUMMARY_TOKENS = 200
SUMMARY_REQUESTS = 8  # at a time: the VLM runs up to 16 sequences, and search and answers share it
PAGE_PROMPT = (
    "Below is the text of one page of \"{title}\"{under}. Summarize the page in two or three sentences: what it is about, "
    "and the names, terms, results and numbers that matter on it. Use only the page's text. Write the summary only."
    "\n\n{text}"
)
PAGE_TOKENS = 220
PAGE_CHARS = 16_000  # of a page's text: with dense tables, inside the model's 8,192 tokens
PAGE_MIN_CHARS = 200  # a page shorter than this is its own summary
# A page of a report rarely says whose report it is: 8 to 17% of the chunks of two annual reports named the organization,
# and their titles were "Annual report" (docs/notebook-plan.md, N10).
GUIDE_PROMPT = (
    "Below is the beginning of a file. Its pages will be shown one at a time to someone who must know what each belongs to. "
    "Write one line of at most 30 words that says what the file is: its title if it has one, what kind of document it is, "
    "the full name of the person, company or organization it is from or about, and the period, date or version it covers. "
    "Use only what the text says, and leave out what it does not say. Write the line only.\n\n{text}"
)
GUIDE_TOKENS = 120
GUIDE_READ = 8_000  # characters of the file's beginning
GUIDE_CHARS = 200  # the longest guide kept: it starts every entry's embed text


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


def page_model(retrieval: RetrievalConfig) -> str | None:
    """The model a chunk set's page summaries and guide come from, as summary_model: a notebook's files (those with file
    context) have them when a VLM is configured. "+guide" tells these sets from those made before guides."""
    model = summary_model(RetrievalConfig(table_summaries=retrieval.file_context))
    return model and f"{model}+guide"


def target(session: Session, doc: Document) -> tuple[ParseResult | None, RetrievalConfig]:
    """What the document's index is built from: its latest result if final and retrieval is on (else None), and
    its retrieval settings."""
    retrieval = RetrievalConfig.model_validate(doc.retrieval)
    result = session.get(ParseResult, doc.latest_parse_result_id) if doc.latest_parse_result_id else None
    final = result is not None and result.phase == "final" and retrieval.enabled
    return (result if final else None), retrieval


TITLE_PAGES = 2  # a title is looked for on these first pages
TITLE_CHARS = 300


def document_title(response: ParseResponse, filename: str) -> str:
    """A file's title: its first Title block on the first two pages, else its name without the extension."""
    for chunk in response.result.chunks:
        for block in chunk.blocks:
            title = " ".join(block.content.split())  # a title can wrap over lines
            if block.type == "Title" and block.bbox.page <= TITLE_PAGES and title:
                return title[:TITLE_CHARS]
    return filename_title(filename)


def filename_title(filename: str) -> str:
    """The file's name without its folder and extension."""
    name = re.split(r"[\\/]", filename)[-1]
    return os.path.splitext(name)[0][:TITLE_CHARS]


def file_prefix(response: ParseResponse, filename: str, path: str | None, guide: str = "") -> str:
    """The file context of a document's index: its guide, else its title (document_title), and its notebook path, else its
    name. Postgres full text reads `a/b.pdf` as one token, so the path is written to be split into words, with spaces
    around each `/` and the extension in parentheses, and the name as it is follows, for a question that gives it:
    `animals / zebra-notes / digital (pdf), digital.pdf`."""
    folders, _, name = (path or filename).rpartition("/")
    stem, dot, extension = name.rpartition(".")
    leaf = f"{stem} ({extension}), {name}" if dot and stem else name
    return f"{guide or document_title(response, filename)} — {' / '.join([*folders.split('/'), leaf]) if folders else leaf}"


def write_guide(response: ParseResponse) -> str:
    """One line that says what the file is and whose, written by the VLM from the file's beginning, running headers and
    footers included (a report's name can stand nowhere else). "" when the file has no text or the model refuses the
    prompt (HTTP 400). Raises models.ModelServerUnavailable. It is document text: never log it."""
    seen: dict[str, None] = {}  # a running header once
    for chunk in response.result.chunks:
        for block in chunk.blocks:
            seen.setdefault(" ".join(block.content.split()))
    text = "\n".join(t for t in seen if t)[:GUIDE_READ]
    if not text:
        return ""
    made = _summaries({"guide": GUIDE_PROMPT.format(text=text)}, GUIDE_TOKENS, None)
    return shorten(made.get("guide", ""), GUIDE_CHARS)


def shorten(text: str, chars: int) -> str:
    """At most `chars` characters of it, cut between words."""
    return text if len(text) <= chars else text[: chars + 1].rpartition(" ")[0] or text[:chars]


# What makes a chunk set the one a document's settings call for, besides its parse result: the columns, and their
# values for given settings, and for a set already stored (identity_of). find_set, serving_sets and the notebook
# status query all use them, so the rule lives here only. The file context joins as present or not: for a given
# result and document its text never differs.
IDENTITY_COLUMNS = (
    ChunkSet.mode, ChunkSet.chunk_size, ChunkSet.embedding_model, ChunkSet.chunker, ChunkSet.summary_model,
    ChunkSet.page_model, ChunkSet.file_context.is_not(None),
)


def set_identity(retrieval: RetrievalConfig) -> tuple:
    # A set from another chunker version or embedding model has stale entries: it counts as missing.
    return (
        retrieval.chunking.mode, retrieval.chunking.size, embedding_model(), VERSION, summary_model(retrieval),
        page_model(retrieval), retrieval.file_context,
    )


def identity_of(chunk_set: ChunkSet) -> tuple:
    """What a stored set was made with, in set_identity's form."""
    return (
        chunk_set.mode, chunk_set.chunk_size, chunk_set.embedding_model, chunk_set.chunker, chunk_set.summary_model,
        chunk_set.page_model, chunk_set.file_context is not None,
    )


def find_set(session: Session, result_id: str, retrieval: RetrievalConfig) -> ChunkSet | None:
    return session.scalar(
        select(ChunkSet).where(
            ChunkSet.parse_result_id == result_id,
            *(c.is_not_distinct_from(v) for c, v in zip(IDENTITY_COLUMNS, set_identity(retrieval), strict=True)),
        )
    )


def summarize(response: ParseResponse, lost: threading.Event | None = None) -> dict[str, str] | None:
    """Table block id -> a summary of one to three sentences: one text-only VLM request per table with cells
    (`chunking.table_texts`). None when `lost` is set first. Raises models.ModelServerUnavailable."""
    tables = {block_id: SUMMARY_PROMPT.format(table=text) for block_id, text in table_texts(response).items()}
    return _summaries(tables, SUMMARY_TOKENS, lost)


def summarize_pages(response: ParseResponse, title: str, lost: threading.Event | None = None) -> dict[int, str] | None:
    """Page number -> a summary of two or three sentences, for each page with text, in page order; as `summarize`. The
    model is told the heading the page starts under, as a page can begin in the middle of a section. Running headers and
    footers are left out."""
    under: dict[int, str] = {}
    texts: dict[int, list[str]] = {}
    heading = ""
    for chunk in response.result.chunks:
        for block in chunk.blocks:
            if block.type in ("Header", "Footer") or not block.content.strip():
                continue
            under.setdefault(block.bbox.page, heading)
            texts.setdefault(block.bbox.page, []).append(block.content)
            if block.type in ("Title", "Section Header"):
                heading = " ".join(block.content.split())[:120]
    pages = {page: "\n\n".join(parts) for page, parts in sorted(texts.items())}
    made = _summaries({
        page: PAGE_PROMPT.format(
            title=title, under=f', under the heading "{under[page]}"' if under[page] else "", text=text[:PAGE_CHARS],
        )
        for page, text in pages.items() if len(text) >= PAGE_MIN_CHARS
    }, PAGE_TOKENS, lost)
    if made is None:
        return None
    return {page: made[page] if page in made else " ".join(text.split()) for page, text in pages.items()
            if page in made or len(text) < PAGE_MIN_CHARS}


def _summaries[K](prompts: dict[K, str], max_tokens: int, lost: threading.Event | None) -> dict[K, str] | None:
    """The reply to each prompt, SUMMARY_REQUESTS at a time, without the empty ones. A prompt too long for the model (a
    page of dense figures: HTTP 400) gets none, rather than failing the file's index. None when `lost` is set first.
    Raises models.ModelServerUnavailable. The summaries are document text: never log them."""
    out: dict[K, str] = {}
    with ThreadPoolExecutor(SUMMARY_REQUESTS) as pool:
        futures = {pool.submit(models.chat, None, prompt, max_tokens=max_tokens): key for key, prompt in prompts.items()}
        try:
            for future in as_completed(futures):
                if lost is not None and lost.is_set():
                    return None
                try:
                    summary = " ".join(future.result().text.split())
                except httpx.HTTPStatusError as e:
                    if e.response.status_code != 400:
                        raise
                    log.warning("the model server refused a summary prompt (HTTP 400): no summary")
                    continue
                if summary:
                    out[futures[future]] = summary
        finally:
            pool.shutdown(cancel_futures=True)  # after a failure or cancel, send no more
    return out


@dataclass
class Built:
    """An unsaved chunk set, with what the index job's stats need."""

    chunk_set: ChunkSet
    response: ParseResponse
    tokens: int  # embedding tokens
    summaries: int  # table summaries made
    pages: int  # page summaries made


def build_set(
    org_id: str, document_id: str, result: ParseResult, retrieval: RetrievalConfig,
    lost: threading.Event | None = None, doc: Document | None = None,
) -> Built | None:
    """Chunk a result with `retrieval`'s settings, summarize its tables when asked and a notebook file's pages, and embed
    the entries: the unsaved chunk set. Its page summaries are entries of kind "page", after the others: only a detailed
    answer searches them (search.run). None when `lost` is set first. Raises models.ModelServerUnavailable. Never writes to the database or
    queues a job, so an extract job can build the default set for a document whose retrieval is off. `doc` is needed
    with file context: its name and path make the prefix."""
    chunking, summarizer = retrieval.chunking, summary_model(retrieval)
    response = ParseResponse.model_validate_json(storage.read_bytes(result.result_key))
    prefix, pager = None, page_model(retrieval)
    guide = write_guide(response) if pager else None
    if retrieval.file_context:
        if doc is None:
            raise ValueError("file context needs the document")
        prefix = file_prefix(response, doc.filename, doc.notebook_path, guide or "")
    summaries = summarize(response, lost) if summarizer else {}
    pages = summarize_pages(response, document_title(response, doc.filename), lost) if pager else {}
    if summaries is None or pages is None:
        return None
    embedded = embed_entries(org_id, response, chunking.size, summaries, prefix, pages, lost)
    if embedded is None:
        return None
    rows, tokens = embedded
    chunk_set = ChunkSet(
        id=new_id("cs"), org_id=org_id, document_id=document_id, parse_result_id=result.id,
        mode=chunking.mode, chunk_size=chunking.size, embedding_model=embedding_model(), chunker=VERSION,
        summary_model=summarizer, page_model=pager, guide=guide, file_context=prefix, chunks=rows,
    )
    return Built(chunk_set, response, tokens, len(summaries), len(pages))


def embed_entries(
    org_id: str, response: ParseResponse, size: int, summaries: dict[str, str] | None, prefix: str | None,
    pages: dict[int, str], lost: threading.Event | None = None,
) -> tuple[list[ChunkRow], int] | None:
    """A chunk set's rows with their vectors, and the embedding tokens used: the chunker's entries, then one of kind
    "page" per page summary. None when `lost` is set first. Raises models.ModelServerUnavailable."""
    out = entries(response, size, summaries, prefix)
    rows = [
        ChunkRow(
            id=new_id("ch"), org_id=org_id, ordinal=e.ordinal, kind=e.kind, content=e.content, embed=e.embed,
            block_ids=e.block_ids, pages=e.pages, cites=[c.model_dump(exclude_none=True) for c in e.cites],
        )
        for e in out
    ] + [
        ChunkRow(
            id=new_id("ch"), org_id=org_id, ordinal=len(out) + n, kind="page", content=summary,
            embed=f"{prefix}\n{summary}", block_ids=[], pages=[page], cites=[],
        )
        for n, (page, summary) in enumerate(pages.items())
    ]
    tokens = 0
    for start in range(0, len(rows), models.BATCH):
        if lost is not None and lost.is_set():
            return None
        batch = rows[start : start + models.BATCH]
        embedded = models.embed([row.embed for row in batch])
        for row, vector in zip(batch, embedded.vectors, strict=True):
            row.embedding = vector
        tokens += embedded.tokens
    return rows, tokens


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
        if result is not None and doc.notebook_id and not doc.title:
            _write_title(doc, result)  # a notebook file indexed before titles existed
        if jobs.finish(session, job, "succeeded", stats={"skipped": True}):
            _indexed(session, job.document_id)
        return
    # End the read transaction before the long work: the fenced writes below must see the time of the write.
    session.commit()

    try:
        built = build_set(job.org_id, job.document_id, result, retrieval, lost, doc)
    except models.ModelServerUnavailable as e:
        delay = RETRY_DELAYS_S[min(job.attempt, len(RETRY_DELAYS_S)) - 1]
        log.warning("job %s attempt %d: %s; retrying in %ds", job.id, job.attempt, e, delay)
        jobs.retry_later(
            session, job, delay, settings.max_attempts,
            error_code=ErrorCode.MODEL_SERVER_UNAVAILABLE, error_message=f"The model server is unavailable: {e}",
        )
        return
    if built is None:
        log.info("job %s attempt %d: canceled; nothing indexed", job.id, job.attempt)
        return

    chunk_set, chunking = built.chunk_set, retrieval.chunking
    doc.title = document_title(built.response, doc.filename)  # a re-parse can find another title
    summarizer = chunk_set.summary_model
    stats = {
        "chunk_set_id": chunk_set.id, "mode": chunking.mode, "size": chunking.size,
        "chunks": sum(r.kind == "chunk" for r in chunk_set.chunks), "table_rows": sum(r.kind == "table_row" for r in chunk_set.chunks),
        "tokens": built.tokens, "seconds": round(time.monotonic() - started, 2), "embedding_model": embedding_model(),
    }
    if summarizer:
        stats |= {"summary_model": summarizer, "table_summaries": built.summaries}
    if chunk_set.page_model:
        stats |= {"page_model": chunk_set.page_model, "page_summaries": built.pages}
    if jobs.finish(session, job, "succeeded", stats=stats, rows=[chunk_set]):
        _indexed(session, job.document_id)
    else:
        log.info("job %s attempt %d: no longer owned; nothing indexed", job.id, job.attempt)


def _indexed(session: Session, document_id: str) -> None:
    """The document has a chunk set for its settings: a notebook's file records the configuration it serves, and a
    replacement takes its path. The job has succeeded either way, so a failure here is logged, not the job's."""
    from docintel import notebooks  # here, not at the top: notebooks imports this module

    try:
        notebooks.index_finished(session, document_id)
    except Exception as e:  # noqa: BLE001 (the message could hold document text)
        session.rollback()
        log.error("document %s: notebook update failed: %s", document_id, type(e).__name__)


def _write_title(doc: Document, result: ParseResult) -> None:
    """Set the title from a result already indexed. It never fails the job."""
    try:
        response = ParseResponse.model_validate_json(storage.read_bytes(result.result_key))
        doc.title = document_title(response, doc.filename)
    except Exception as e:  # noqa: BLE001 (a title is a convenience; the message could hold text)
        log.warning("document %s: title not written: %s", doc.id, type(e).__name__)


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
