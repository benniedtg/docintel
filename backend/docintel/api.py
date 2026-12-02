import hashlib
import logging
import re
import time
from contextlib import asynccontextmanager

from fastapi import Body, Depends, FastAPI, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import ValidationError
from sqlalchemy import select, tuple_
from sqlalchemy.orm import Session
from starlette.exceptions import HTTPException

from docintel import deletion, eta
from docintel.auth import SCOPE_DELETE, Caller, require_caller, require_org, require_scope
from docintel.config import settings
from docintel.db import ChunkSet, Deletion, Document, Job, ParseResult, get_session, init_db, new_id
from docintel.errors import ErrorCode
from docintel.jobs import enqueue
from docintel.gpu import model_server
from docintel.gpu.models import ModelServerUnavailable
from docintel.parse.ingest import SUPPORTED_TYPES, page_count, sniff
from docintel.retrieval import answer, indexing, search
from docintel.retrieval.chunking import entries
from docintel.schema import (
    AskIn, AskOut, ChunkList, DocumentList, DocumentOut, EnhanceConfig, ErrorOut, JobOut, ModelServerOut, ParseIn,
    ParseResponse, RetrievalConfig, SearchIn, SearchOut, UploadOut,
)
from docintel.storage import doc_key, storage

log = logging.getLogger(__name__)


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, **extra):
        self.status, self.code, self.message, self.extra = status, code, message, extra


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    deletion.apply_ledger()  # before serving: a restored backup must not bring deleted documents back
    yield


app = FastAPI(title="docintel", version="0.1.0", lifespan=lifespan)

_HTTP_CODES = {401: "unauthorized", 403: "forbidden", 404: "not_found", 405: "method_not_allowed", 422: "invalid_request"}


@app.middleware("http")
async def _no_store(request: Request, call_next):
    # Nothing is cached by browsers or proxies, so a deleted document's content does not outlive its deletion.
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(ApiError)
async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse({"error": {"code": exc.code, "message": exc.message, **exc.extra}}, status_code=exc.status)


@app.exception_handler(HTTPException)
async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
    code = _HTTP_CODES.get(exc.status_code, "http_error")
    return JSONResponse({"error": {"code": code, "message": exc.detail}}, status_code=exc.status_code)


def _job_out(
    job: Job | None, estimates: dict[str, tuple[str, int | None]] | None = None,
    preliminaries: dict[str, str] | None = None,
) -> JobOut | None:
    if job is None:
        return None
    error = ErrorOut(code=job.error_code, message=job.error_message or "") if job.error_code else None
    stage, eta_s = (estimates or {}).get(job.id, (None, None))
    return JobOut(
        id=job.id, document_id=job.document_id, kind=job.kind, status=job.status, attempts=job.attempts, error=error,
        stats=job.stats, created_at=job.created_at, started_at=job.started_at, finished_at=job.finished_at,
        stage=stage, eta_s=eta_s, preliminary_parse_result_id=(preliminaries or {}).get(job.id),
    )


def _doc_out(
    doc: Document, job: Job | None, estimates: dict[str, tuple[str, int | None]] | None = None,
    preliminaries: dict[str, str] | None = None,
) -> DocumentOut:
    return DocumentOut(
        id=doc.id, filename=doc.filename, content_type=doc.content_type, size_bytes=doc.size_bytes,
        page_count=doc.page_count, created_at=doc.created_at, job=_job_out(job, estimates, preliminaries),
        retrieval=RetrievalConfig.model_validate(doc.retrieval), enhance=EnhanceConfig.model_validate(doc.enhance),
    )


def _latest_jobs(session: Session, doc_ids: list[str], kind: str = "parse") -> dict[str, Job]:
    latest: dict[str, Job] = {}
    query = select(Job).where(Job.document_id.in_(doc_ids), Job.kind == kind).order_by(Job.created_at)
    for job in session.scalars(query):
        latest[job.document_id] = job
    return latest


def _preliminaries(session: Session, job_ids: list[str]) -> dict[str, str]:
    if not job_ids:
        return {}
    rows = session.execute(
        select(ParseResult.job_id, ParseResult.id)
        .where(ParseResult.job_id.in_(job_ids), ParseResult.phase == "preliminary")
    )
    return {job_id: result_id for job_id, result_id in rows}


def _get_doc(session: Session, org_id: str, doc_id: str, *, lock: bool = False) -> Document:
    """The org's document, unless it is being deleted: from then on every route treats it as unknown."""
    query = select(Document).where(Document.id == doc_id, Document.org_id == org_id, Document.lifecycle == "active")
    doc = session.scalar(query.with_for_update() if lock else query)
    if doc is None:
        raise ApiError(404, "not_found", f"Document {doc_id} not found.")
    return doc


@app.post("/v1/documents", status_code=202, response_model=UploadOut)
async def upload_document(
    file: UploadFile,
    parse: bool = Query(True, description="Start parsing right away. False: upload only; start with POST .../parse."),
    retrieval: str | None = Form(None, description="JSON RetrievalConfig: chunking settings for indexing and search."),
    enhance: str | None = Form(None, description="JSON EnhanceConfig: figure summaries and low-confidence re-reads."),
    org_id: str = Depends(require_org),
    session: Session = Depends(get_session),
) -> UploadOut:
    try:
        config = RetrievalConfig.model_validate_json(retrieval) if retrieval else RetrievalConfig()
    except ValidationError as e:
        raise ApiError(422, "invalid_request", f"retrieval: {e.errors()[0]['msg']}") from None
    try:
        enhancement = EnhanceConfig.model_validate_json(enhance) if enhance is not None else EnhanceConfig()
    except ValidationError as e:
        raise ApiError(422, "invalid_request", f"enhance: {e.errors()[0]['msg']}") from None
    limit = settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise ApiError(413, ErrorCode.FILE_TOO_LARGE, f"Files are limited to {settings.max_upload_mb} MB.")
    content_type = sniff(data[:2048])
    if content_type not in SUPPORTED_TYPES:
        raise ApiError(415, ErrorCode.UNSUPPORTED_TYPE, "Supported types are PDF, PNG, JPEG and TIFF.")

    doc = Document(
        id=new_id("doc"), org_id=org_id, filename=file.filename or "upload", content_type=content_type,
        size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), retrieval=config.model_dump(),
        enhance=enhancement.model_dump(),
        page_count=page_count(data, content_type),  # for the estimate until parsed; the worker sets the final count
    )
    # The file is durable before the job exists, so a worker never sees a job without its input.
    storage.write_bytes(doc_key(org_id, doc.id, "original"), data)
    try:
        session.add(doc)
        session.flush()
        job = enqueue(session, org_id, doc.id) if parse else None
        session.commit()
    except Exception:
        storage.delete_prefix(doc_key(org_id, doc.id))
        raise
    if job is not None and config.enabled and model_server.managed():
        model_server.demand(session)  # start the model server now: it can take minutes, the parse may take less
    session.refresh(doc)
    if job is None:
        return UploadOut(document=_doc_out(doc, None), job=None)
    session.refresh(job)
    estimates = eta.estimates(session, [job])
    return UploadOut(document=_doc_out(doc, job, estimates), job=_job_out(job, estimates))


@app.post("/v1/documents/{doc_id}/parse", status_code=202, response_model=JobOut)
def start_parse(
    doc_id: str,
    body: ParseIn | None = Body(None),
    org_id: str = Depends(require_org),
    session: Session = Depends(get_session),
) -> JobOut:
    """Queue a parse of an uploaded document. Omitted settings keep their saved values."""
    doc = _get_doc(session, org_id, doc_id, lock=True)
    latest = _latest_jobs(session, [doc.id]).get(doc.id)
    if latest is not None and latest.status in ("queued", "running"):
        raise ApiError(409, "already_running", "This document is already being parsed.")
    if body is not None and body.retrieval is not None:
        doc.retrieval = body.retrieval.model_dump()
    if body is not None and body.enhance is not None:
        doc.enhance = body.enhance.model_dump()
    job = enqueue(session, org_id, doc.id)
    session.commit()
    if RetrievalConfig.model_validate(doc.retrieval).enabled and model_server.managed():
        model_server.demand(session)  # start the model server now: it can take minutes, the parse may take less
    session.refresh(job)
    return _job_out(job, eta.estimates(session, [job]))


@app.get("/v1/model-server", response_model=ModelServerOut)
def get_model_server(org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    """The model server behind indexing and search: whether it is ready, or how long until it is."""
    return model_server.status(session)


@app.post("/v1/model-server/warm", response_model=ModelServerOut)
def warm_model_server(org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    """Retrieval is about to be used (Studio's switch was turned on): start the managed model server if it is
    down, so it is ready sooner. It is removed again after a few idle minutes."""
    if model_server.managed():
        model_server.demand(session)
    return model_server.status(session)


@app.get("/v1/documents", response_model=DocumentList)
def list_documents(
    limit: int = Query(50, ge=1, le=200),
    cursor: str | None = None,
    org_id: str = Depends(require_org),
    session: Session = Depends(get_session),
) -> DocumentList:
    query = select(Document).where(Document.org_id == org_id, Document.lifecycle == "active")
    if cursor:
        after = _get_doc(session, org_id, cursor)
        query = query.where(tuple_(Document.created_at, Document.id) < tuple_(after.created_at, after.id))
    docs = list(session.scalars(query.order_by(Document.created_at.desc(), Document.id.desc()).limit(limit + 1)))
    page, more = docs[:limit], len(docs) > limit
    jobs = _latest_jobs(session, [d.id for d in page])
    estimates = eta.estimates(session, jobs.values())
    previews = _preliminaries(session, [job.id for job in jobs.values()])
    documents = [_doc_out(d, jobs.get(d.id), estimates, previews) for d in page]
    return DocumentList(documents=documents, next_cursor=page[-1].id if more else None)


@app.get("/v1/documents/{doc_id}", response_model=DocumentOut)
def get_document(doc_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    doc = _get_doc(session, org_id, doc_id)
    job = _latest_jobs(session, [doc.id]).get(doc.id)
    return _doc_out(doc, job, eta.estimates(session, [job] if job else []),
                    _preliminaries(session, [job.id] if job else []))


def _read_result(result: ParseResult) -> ParseResponse:
    response = ParseResponse.model_validate_json(storage.read_bytes(result.result_key))
    response.pdf_url = f"{settings.public_api_url}/v1/parse_results/{result.id}/pdf"
    response.studio_link = f"{settings.studio_url}/documents/{result.document_id}"
    for chunk in response.result.chunks:
        for block in chunk.blocks:
            if block.type == "Figure" and block.vlm is not None:
                block.image_url = f"{settings.public_api_url}/v1/parse_results/{result.id}/blocks/{block.id}/image"
    return response


def _get_result(session: Session, org_id: str, result_id: str) -> ParseResult:
    result = session.scalar(
        select(ParseResult)
        .join(Document, Document.id == ParseResult.document_id)
        .where(ParseResult.id == result_id, ParseResult.org_id == org_id, Document.lifecycle == "active")
    )
    if result is None:
        raise ApiError(404, "not_found", f"Parse result {result_id} not found.")
    return result


def _latest_result(session: Session, org_id: str, doc: Document) -> ParseResult:
    if doc.latest_parse_result_id is None:
        raise ApiError(404, "not_found", f"Document {doc.id} has no parse result yet.")
    return _get_result(session, org_id, doc.latest_parse_result_id)


@app.get("/v1/documents/{doc_id}/parse", response_model=ParseResponse)
def get_parse(doc_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    """The document's latest published result. While a re-parse runs, or after one fails, this is still the
    previous result (its job_id says which job made it). Each result stays available by its parse_result_id.
    During a document's first parse this can be a preliminary base result while VLM enhancement runs."""
    doc = _get_doc(session, org_id, doc_id)
    if doc.latest_parse_result_id is None:
        job = _latest_jobs(session, [doc.id]).get(doc.id)
        if job is not None and job.status == "failed":
            raise ApiError(409, job.error_code or ErrorCode.INTERNAL, job.error_message or "Parsing failed.")
        raise ApiError(409, "not_ready", "Parsing has not finished yet. Poll the job and retry.")
    return _read_result(_latest_result(session, org_id, doc))


@app.get("/v1/parse_results/{result_id}", response_model=ParseResponse)
def get_parse_result(result_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    """One published result, unchanged by later parses of the same document: citations resolve here."""
    return _read_result(_get_result(session, org_id, result_id))


def _serve(key: str, media_type: str, filename: str | None = None) -> FileResponse:
    if not storage.exists(key):
        raise ApiError(404, "not_found", f"{key.rsplit('/', 1)[-1]} is not available.")
    return FileResponse(storage.path(key), media_type=media_type, filename=filename)


@app.get("/v1/parse_results/{result_id}/pages/{page}/image")
def get_result_page_image(
    result_id: str, page: int, org_id: str = Depends(require_org), session: Session = Depends(get_session)
):
    return _serve(f"{_get_result(session, org_id, result_id).storage_prefix}/pages/{page}.webp", "image/webp")


@app.get("/v1/parse_results/{result_id}/pdf")
def get_result_pdf(result_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    """The processed PDF (images converted, pages turned upright, scans deskewed) that this result's bboxes refer to."""
    return _serve(f"{_get_result(session, org_id, result_id).storage_prefix}/normalized.pdf", "application/pdf")


@app.get("/v1/parse_results/{result_id}/blocks/{block_id}/image")
def get_result_block_image(
    result_id: str, block_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)
):
    result = _get_result(session, org_id, result_id)
    if result.phase != "final" or not re.fullmatch(r"p[0-9]+-b[0-9]+", block_id):
        raise ApiError(404, "not_found", "Block image not found.")
    return _serve(f"{result.storage_prefix}/figures/{block_id}.webp", "image/webp")


@app.get("/v1/parse_results/{result_id}/chunks", response_model=ChunkList)
def get_chunks(
    result_id: str,
    size: int | None = Query(None, ge=200, le=8000, description="Characters per chunk; default: the document's."),
    org_id: str = Depends(require_org),
    session: Session = Depends(get_session),
):
    """The result's chunks for a chunking setting, computed on request (table rows are search entries only)."""
    result = _get_result(session, org_id, result_id)
    chunking = RetrievalConfig.model_validate(session.get(Document, result.document_id).retrieval).chunking
    size = size or chunking.size
    chunks = [e for e in entries(_read_result(result), size) if e.kind == "chunk"]
    return ChunkList(parse_result_id=result.id, mode=chunking.mode, size=size, chunks=chunks)


def _unavailable(feature: str) -> ApiError:
    return ApiError(503, ErrorCode.MODEL_SERVER_UNAVAILABLE, f"{feature}: the model server cannot be reached.")


def _index_target(
    session: Session, org_id: str, doc_id: str, feature: str, urls: tuple[str, ...]
) -> tuple[Document, ParseResult, ChunkSet]:
    """The checks search and ask share: the org's document, with retrieval on, the model URLs it needs set, and
    (managed) the model server ready, then the chunk set for its settings. `feature` starts a 503's message."""
    doc = _get_doc(session, org_id, doc_id)
    if not RetrievalConfig.model_validate(doc.retrieval).enabled:
        raise ApiError(
            409, "retrieval_disabled",
            "Retrieval is off for this document. Re-parse it with retrieval.enabled set to search it.",
        )
    if not all(urls):
        raise _unavailable(feature)
    result, retrieval = indexing.target(session, doc)
    chunk_set = indexing.find_set(session, result.id, retrieval) if result is not None else None
    # Only a pending job is worth polling: a finished one means indexing failed or never ran.
    job_id = None if chunk_set is not None else session.scalar(
        select(Job.id).where(Job.document_id == doc.id, Job.status.in_(("queued", "running")))
        .order_by(Job.created_at.desc()).limit(1)
    )
    if model_server.managed() and (chunk_set is not None or job_id is not None):
        model_server.demand(session)  # starts the model server if it is down, and keeps it for another idle period
        server = model_server.status(session)
        if server["state"] == "failed":
            raise ApiError(503, ErrorCode.MODEL_SERVER_UNAVAILABLE, f"{feature}: {server['error']}")
        if server["state"] != "ready":
            raise ApiError(
                503, ErrorCode.MODEL_SERVER_STARTING,
                "The search server is starting. Retry after eta_s seconds.", eta_s=server["eta_s"],
            )
    if chunk_set is None:
        raise ApiError(
            409, "not_indexed",
            "The document is not indexed for search yet. Poll the job and retry." if job_id else
            "The document is not indexed and no job is pending: indexing failed or did not run. "
            "Re-parse it to index it.",
            job_id=job_id,
        )
    return doc, result, chunk_set


@app.post("/v1/documents/{doc_id}/search", response_model=SearchOut)
def search_document(
    doc_id: str, body: SearchIn, org_id: str = Depends(require_org), session: Session = Depends(get_session)
):
    """Hybrid search over the document's latest final result, chunked with the document's settings. Each hit cites
    the blocks (and for a table row, the cells) it came from."""
    feature = "Search is unavailable"
    _, result, chunk_set = _index_target(
        session, org_id, doc_id, feature, (settings.embedding_url, settings.reranker_url)
    )
    try:
        hits = search.run(session, chunk_set, body.query, limit=body.limit)
    except ModelServerUnavailable:
        raise _unavailable(feature) from None
    return SearchOut(parse_result_id=result.id, chunk_set_id=chunk_set.id, hits=hits)


@app.post("/v1/documents/{doc_id}/ask", response_model=AskOut)
def ask_document(doc_id: str, body: AskIn, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    """An answer from the document's own text: each quote checked against its passage and located in its blocks,
    `not_found` when the passages don't answer. Synchronous; stores nothing, and logs no text."""
    feature = "Answers are unavailable"
    doc, result, chunk_set = _index_target(
        session, org_id, doc_id, feature, (settings.embedding_url, settings.reranker_url, settings.vlm_url)
    )
    started = time.perf_counter()
    try:
        out = answer.run(session, chunk_set, body.question, lambda: _read_result(result))
    except ModelServerUnavailable:
        raise _unavailable(feature) from None
    except answer.AnswerFailed as e:
        raise ApiError(502, ErrorCode.ANSWER_FAILED, str(e)) from None
    reply = out.reply
    log.info(
        "ask %s: %s, %s context, %d passages, %d prompt and %d completion tokens, %.2f s", doc.id, out.status,
        out.context, len(out.passages), reply.prompt_tokens if reply else 0, reply.completion_tokens if reply else 0,
        time.perf_counter() - started,
    )
    model = f"{settings.vlm_model}@{settings.vlm_revision}" if settings.vlm_revision else settings.vlm_model
    return AskOut(
        parse_result_id=result.id, chunk_set_id=chunk_set.id, status=out.status, answer=out.answer,
        confidence=out.confidence, citations=out.citations, passages=out.passages, context=out.context, model=model,
    )


@app.get("/v1/documents/{doc_id}/pages/{page}/image")
def get_page_image(doc_id: str, page: int, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    """A page image of the latest result."""
    result = _latest_result(session, org_id, _get_doc(session, org_id, doc_id))
    return _serve(f"{result.storage_prefix}/pages/{page}.webp", "image/webp")


@app.get("/v1/documents/{doc_id}/file")
def get_original(doc_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    doc = _get_doc(session, org_id, doc_id)
    return _serve(doc_key(org_id, doc.id, "original"), doc.content_type, filename=doc.filename)


@app.get("/v1/documents/{doc_id}/pdf")
def get_processed_pdf(doc_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    """The processed PDF of the latest result."""
    result = _latest_result(session, org_id, _get_doc(session, org_id, doc_id))
    return _serve(f"{result.storage_prefix}/normalized.pdf", "application/pdf")


@app.delete("/v1/documents/{doc_id}", status_code=202)
def delete_document(
    doc_id: str, caller: Caller = Depends(require_scope(SCOPE_DELETE)), session: Session = Depends(get_session)
):
    """Permanently delete a document, its processed outputs and every result. The document is inaccessible
    at once; cleanup continues in the background (poll the receipt). 202 with the receipt while in progress,
    the same one on repeats (a failed cleanup is retried); 204 once completely deleted."""
    try:
        rec = deletion.request(session, caller, doc_id)
    except deletion.NotFound:
        raise ApiError(404, "not_found", f"Document {doc_id} not found.") from None
    if rec is None:
        return Response(status_code=204)
    return JSONResponse(deletion.receipt(rec), status_code=202)


@app.get("/v1/deletions")
def list_deletions(
    limit: int = Query(50, ge=1, le=200), org_id: str = Depends(require_org), session: Session = Depends(get_session)
):
    """Deletion activity: ids, states and timestamps only."""
    recs = session.scalars(
        select(Deletion).where(Deletion.org_id == org_id).order_by(Deletion.requested_at.desc()).limit(limit)
    )
    return {"deletions": [deletion.receipt(r) for r in recs]}


@app.get("/v1/deletions/{deletion_id}")
def get_deletion(deletion_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    try:
        return deletion.receipt(deletion.get(session, org_id, deletion_id))
    except deletion.NotFound:
        raise ApiError(404, "not_found", f"Deletion {deletion_id} not found.") from None


@app.get("/v1/me")
def me(caller: Caller = Depends(require_caller)):
    """The calling key's organization and extra permissions (Studio shows Delete only when allowed)."""
    return {"org_id": caller.org_id, "scopes": sorted(caller.scopes)}


@app.get("/v1/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    job = session.scalar(
        select(Job)
        .join(Document, Document.id == Job.document_id)
        .where(Job.id == job_id, Job.org_id == org_id, Document.lifecycle == "active")
    )
    if job is None:
        raise ApiError(404, "not_found", f"Job {job_id} not found.")
    return _job_out(job, eta.estimates(session, [job]), _preliminaries(session, [job.id]))
