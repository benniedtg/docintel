import hashlib
import json
import logging
import re
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal
from urllib.parse import quote
from zoneinfo import ZoneInfo

from fastapi import Body, Depends, FastAPI, Form, Header, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import ValidationError
from sqlalchemy import and_, func, or_, select, tuple_
from sqlalchemy.orm import Session
from starlette.exceptions import HTTPException

from lexer_studio import deletion, eta, processes
from lexer_studio.auth import SCOPE_DELETE, Caller, require_caller, require_org, require_scope
from lexer_studio.config import settings
from lexer_studio.db import (
    ChunkSet, Deletion, Document, Extraction, Job, Notebook, ParseResult, Process, ProcessItem, SessionLocal, Split,
    get_session, init_db, new_id,
)
from lexer_studio.errors import ErrorCode, ProcessingError
from lexer_studio.extract.job import enqueue_extraction, extraction_identity, extraction_settings
from lexer_studio.extract.schema import (
    ArrayNode,
    CompiledSchema,
    LeafNode,
    ObjectNode,
    SchemaError,
    compile_schema,
    load_schema_json,
)
from lexer_studio.gpu import model_server
from lexer_studio.gpu.models import ModelServerUnavailable
from lexer_studio.history.page_counts import PageCounts
from lexer_studio.history.runs import BadCursor, Feature, Runs
from lexer_studio.history.views import CountView, PageCountsView, RunList, RunView
from lexer_studio.jobs import enqueue_parse
from lexer_studio.notebooks.chat import Chat, Posted
from lexer_studio.notebooks.configuration import NotebookConfig
from lexer_studio.notebooks.conversations import Conversations
from lexer_studio.notebooks.errors import NotebookError
from lexer_studio.notebooks.files import NotebookFiles
from lexer_studio.notebooks.notebook import Notebooks
from lexer_studio.notebooks.removal import NotebookRemoval
from lexer_studio.notebooks.replacements import Replacements
from lexer_studio.notebooks.search import FoundFile, Scope, SearchRequest
from lexer_studio.notebooks.status import FileState, FileStatus
from lexer_studio.notebooks.tags import FileTags
from lexer_studio.parse.ingest import SUPPORTED_TYPES, page_count, sniff
from lexer_studio.result import JobResult, result_job, result_pages
from lexer_studio.retrieval import answer, indexing, search
from lexer_studio.retrieval.chunking import entries
from lexer_studio.schema import (
    AskIn, AskOut, ChunkList, DocumentList, DocumentOut, EnhanceConfig, ErrorOut, ExtractionList, ExtractionOut,
    ExtractionSummary, ExtractOut, JobOut, ModelServerOut, ParseConfig, ParseIn, ParseResponse, RetrievalConfig, SchemaFieldOut,
    SchemaIssueOut, SchemaSizeOut, SearchIn, SearchOut, UploadOut, ValidateSchemaOut,
)
from lexer_studio.sheets.batch import BatchBook, TooManyCells
from lexer_studio.sheets.book import SheetBook, Spreadsheet
from lexer_studio.sheets.excel import ExcelFile
from lexer_studio.sheets.extraction import ExtractionBook
from lexer_studio.sheets.source import SheetFile
from lexer_studio.split.errors import SplitError
from lexer_studio.split.move import Move
from lexer_studio.split.request import SplitRequest
from lexer_studio.split.splits import Splits
from lexer_studio.split.views import SplitList, SplitSummary, SplitView, StartedSplit
from lexer_studio.storage import doc_key, storage

log = logging.getLogger(__name__)


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, **extra):
        self.status, self.code, self.message, self.extra = status, code, message, extra


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    deletion.apply_ledger()  # before serving: a restored backup must not bring deleted documents back
    yield


app = FastAPI(title="Lexer Studio API", version="0.1.0", lifespan=lifespan)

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


@app.exception_handler(processes.ProcessError)
async def _process_error(_: Request, exc: processes.ProcessError) -> JSONResponse:
    return await _api_error(_, ApiError(exc.status, exc.code, exc.message))


@app.exception_handler(NotebookError)
async def _notebook_error(_: Request, exc: NotebookError) -> JSONResponse:
    return await _api_error(_, ApiError(exc.status, exc.code, exc.message))


@app.exception_handler(SplitError)
async def _split_error(_: Request, exc: SplitError) -> JSONResponse:
    return await _api_error(_, ApiError(exc.status, exc.code, exc.message, **exc.extra))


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
        id=job.id, document_id=job.document_id, kind=job.kind, mode=job.mode, status=job.status,
        attempts=job.attempts, error=error, stats=job.stats, created_at=job.created_at, started_at=job.started_at, finished_at=job.finished_at,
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
        parsing=ParseConfig.model_validate(doc.parsing), expires_at=doc.expires_at,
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


def _require_agentic_available(parsing: ParseConfig | None) -> None:
    """Agentic mode needs the document VLM's server: refused here, not parsed by Docling without a word."""
    if parsing is not None and parsing.mode == "agentic" and not settings.vlm_parser_url:
        raise ApiError(
            422, "agentic_unavailable", "Agentic parsing is not available on this server (no document VLM is configured)."
        )


@app.post("/v1/documents", status_code=202, response_model=UploadOut)
async def upload_document(
    file: UploadFile,
    parse: bool = Query(True, description="Start parsing right away. False: upload only; start with POST .../parse."),
    retrieval: str | None = Form(None, description="JSON RetrievalConfig: chunking settings for indexing and search."),
    enhance: str | None = Form(None, description="JSON EnhanceConfig: figure summaries and low-confidence re-reads."),
    parsing: str | None = Form(None, description='JSON ParseConfig: {"mode": "fast" | "standard" | "agentic"}.'),
    user_metadata: str | None = Form(None, description="A JSON object of your own, returned with the job's result."),
    idempotency_key: str | None = Header(None, min_length=1, max_length=200),
    org_id: str = Depends(require_org),
    session: Session = Depends(get_session),
) -> UploadOut:
    try:
        config = RetrievalConfig.model_validate_json(retrieval) if retrieval else RetrievalConfig()
    except ValidationError as e:
        raise ApiError(422, "invalid_request", f"retrieval: {e.errors()[0]['msg']}") from None
    if config.file_context:
        raise ApiError(400, "invalid_request", "file_context is set by notebooks.")
    try:
        enhancement = EnhanceConfig.model_validate_json(enhance) if enhance is not None else EnhanceConfig()
    except ValidationError as e:
        raise ApiError(422, "invalid_request", f"enhance: {e.errors()[0]['msg']}") from None
    try:
        parse_config = ParseConfig.model_validate_json(parsing) if parsing is not None else ParseConfig()
    except ValidationError as e:
        raise ApiError(422, "invalid_request", f"parsing: {e.errors()[0]['msg']}") from None
    _require_agentic_available(parse_config)
    metadata = _user_metadata(user_metadata) if user_metadata is not None else None
    data, content_type = await _read_upload(file, spreadsheets=True)
    if parse:
        _refuse_fast_sheet(content_type, parse_config)

    if idempotency_key is not None and (parse or config.enabled):
        raise ApiError(422, "invalid_request", "An upload key requires parse=false and retrieval disabled.")
    return await run_in_threadpool(
        _store_document, session, org_id, data, file.filename or "upload", content_type,
        parse, config, enhancement, parse_config, idempotency_key, user_metadata=metadata,
    )


MAX_USER_METADATA = 4096  # bytes


def _user_metadata(raw: str) -> dict:
    """The upload's user_metadata: any JSON object the database can store, within the size limit."""
    if len(raw.encode(errors="replace")) > MAX_USER_METADATA:
        raise ApiError(422, "invalid_request", f"user_metadata is limited to {MAX_USER_METADATA} bytes.")
    try:
        value = json.loads(raw)
        json.dumps(value, allow_nan=False, ensure_ascii=False).encode()  # no NaN, infinity or lone surrogate
    except (ValueError, RecursionError):
        raise ApiError(422, "invalid_request", "user_metadata must be valid JSON.") from None
    if not isinstance(value, dict):
        raise ApiError(422, "invalid_request", "user_metadata must be a JSON object.")
    if "\\u0000" in json.dumps(value).replace("\\\\", ""):
        raise ApiError(422, "invalid_request", "user_metadata must not contain null characters.")
    return value


async def _read_upload(file: UploadFile, *, spreadsheets: bool) -> tuple[bytes, str]:
    """The upload's bytes and content type, within the size limit and a supported type."""
    limit = settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise ApiError(413, ErrorCode.FILE_TOO_LARGE, f"Files are limited to {settings.max_upload_mb} MB.")
    content_type = sniff(data[:2048])
    if content_type not in SUPPORTED_TYPES:
        try:
            content_type = await run_in_threadpool(SheetFile.type_of, data, file.filename or "")
        except ProcessingError as e:
            raise ApiError(415, e.code, e.message) from None
        if content_type is None:
            names = "PDF, PNG, JPEG, TIFF, Excel (.xlsx, .xlsm) and CSV" if spreadsheets else "PDF, PNG, JPEG and TIFF"
            raise ApiError(415, ErrorCode.UNSUPPORTED_TYPE, f"Supported types are {names}.")
        if not spreadsheets:
            raise ApiError(415, ErrorCode.UNSUPPORTED_TYPE, "Notebooks can't read spreadsheets. Use Parse or Extract.")
    return data, content_type


def _parsing_key(parsing: ParseConfig) -> dict:
    """The parse settings in a submission's fingerprint. Switches that are off are left out: they came after the mode."""
    return {"mode": parsing.mode, **parsing.model_dump(include={"spreadsheet"}, exclude_defaults=True)}


def _refuse_fast_sheet(content_type: str, parsing: ParseConfig) -> None:
    if parsing.mode == "fast" and content_type in SheetFile.TYPES:
        raise ApiError(422, ErrorCode.UNSUPPORTED_TYPE, SheetFile.NOT_FAST)


def _store_document(
    session: Session, org_id: str, data: bytes, filename: str, content_type: str, parse: bool,
    config: RetrievalConfig, enhancement: EnhanceConfig, parse_config: ParseConfig, upload_key: str | None,
    notebook: Notebook | None = None, notebook_path: str | None = None, tags: dict | None = None,
    replaces_id: str | None = None, user_metadata: dict | None = None,
) -> UploadOut:
    """Store an upload and queue its parse. A notebook's file (notebook given) never expires."""
    sha256 = hashlib.sha256(data).hexdigest()
    upload_fingerprint = None
    if upload_key is not None:
        processes.lock_submission(session, "upload", org_id, upload_key)
        upload_fingerprint = processes.fingerprint([
            sha256, filename, config.model_dump(), enhancement.model_dump(),
            *([_parsing_key(parse_config)] if parse_config != ParseConfig() else []),  # a key without a mode is what it was
            *([{"user_metadata": user_metadata}] if user_metadata is not None else []),
        ])
        existing = session.scalar(select(Document).where(Document.org_id == org_id, Document.upload_key == upload_key))
        if existing is not None:
            if existing.lifecycle != "active":
                raise ApiError(404, "not_found", "The staged document is unavailable.")
            if existing.upload_fingerprint != upload_fingerprint:
                raise ApiError(409, "idempotency_conflict", "This key was already used for another upload.")
            return UploadOut(document=_doc_out(existing, None), job=None)

    doc = Document(
        id=new_id("doc"), org_id=org_id, filename=filename, content_type=content_type, size_bytes=len(data),
        sha256=sha256, retrieval=config.model_dump(), enhance=enhancement.model_dump(),
        parsing=parse_config.model_dump(), upload_key=upload_key, upload_fingerprint=upload_fingerprint,
        retention_hours=None if notebook is not None else settings.document_retention_hours or None,
        # For the estimate until parsed; the worker sets the final count.
        page_count=(SheetFile.sheet_count if content_type in SheetFile.TYPES else page_count)(data, content_type),
        # A notebook file's title until the index job writes the result's: filters and listings agree before indexing.
        title=indexing.filename_title(filename) if notebook is not None else None,
        notebook_id=notebook.id if notebook is not None else None, notebook_path=notebook_path,
        notebook_config_version=notebook.config_version if notebook is not None else None, tags=tags or {},
        replaces_id=replaces_id, user_metadata=user_metadata,
    )
    # The file is durable before the job exists, so a worker never sees a job without its input.
    storage.write_bytes(doc_key(org_id, doc.id, "original"), data)
    try:
        session.add(doc)
        session.flush()
        job = enqueue_parse(session, doc) if parse else None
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
    if (latest is not None and latest.status in ("queued", "running")) or processes.pending_documents(session, [doc.id]):
        raise ApiError(409, "already_running", "This document is already being parsed.")
    body = body or ParseIn()
    if body.retrieval is not None and body.retrieval.file_context:
        raise ApiError(400, "invalid_request", "file_context is set by notebooks.")
    if doc.notebook_id is not None and any(v is not None for v in (body.retrieval, body.enhance, body.parsing)):
        raise ApiError(409, "notebook_file", "The settings of a notebook file follow its notebook.")
    _require_agentic_available(body.parsing)
    _refuse_fast_sheet(doc.content_type, body.parsing or ParseConfig.model_validate(doc.parsing))
    job = enqueue_parse(session, doc, retrieval=body.retrieval, enhance=body.enhance, parsing=body.parsing)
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


# Here and not in schema.py, which is part of the parse version (parse/version.py): a change here is no new parse.
class ListedDocument(DocumentOut):
    last_process: Literal["parse", "extract", "split"]  # what the document was last run through


class ListedDocuments(DocumentList):
    documents: list[ListedDocument]


def _last_processes(session: Session, doc_ids: list[str], parses: dict[str, Job]) -> dict[str, str]:
    """What each document was last run through: the kind of its newest job, or extract when an extract batch is waiting
    for it or started its latest parse."""
    newest = dict(parses)
    for kind in ("extract", "split"):
        for doc_id, job in _latest_jobs(session, doc_ids, kind).items():
            if doc_id not in newest or job.created_at > newest[doc_id].created_at:
                newest[doc_id] = job
    found = {doc_id: job.kind for doc_id, job in newest.items()}
    batches = session.execute(
        select(ProcessItem.document_id, ProcessItem.status).join(Process, Process.id == ProcessItem.process_id)
        .where(Process.kind == "extract", ProcessItem.document_id.in_(doc_ids), or_(
            ProcessItem.status.in_(processes.PENDING), ProcessItem.parse_job_id.in_([job.id for job in parses.values()]),
        ))
    )
    for doc_id, status in batches:
        if status in processes.PENDING or found.get(doc_id) != "split":  # a split ran after a batch that is done
            found[doc_id] = "extract"
    return found


@app.get("/v1/documents", response_model=ListedDocuments)
def list_documents(
    limit: int = Query(50, ge=1, le=200),
    cursor: str | None = None,
    org_id: str = Depends(require_org),
    session: Session = Depends(get_session),
) -> ListedDocuments:
    # Loose documents only: a notebook's files (and their pending replacements) are listed by the notebook.
    query = select(Document).where(Document.org_id == org_id, Document.lifecycle == "active", Document.notebook_id.is_(None))
    if cursor:
        after = _get_doc(session, org_id, cursor)
        query = query.where(tuple_(Document.created_at, Document.id) < tuple_(after.created_at, after.id))
    docs = list(session.scalars(query.order_by(Document.created_at.desc(), Document.id.desc()).limit(limit + 1)))
    page, more = docs[:limit], len(docs) > limit
    jobs = _latest_jobs(session, [d.id for d in page])
    estimates = eta.estimates(session, jobs.values())
    previews = _preliminaries(session, [job.id for job in jobs.values()])
    last = _last_processes(session, [d.id for d in page], jobs)
    documents = [
        ListedDocument(**dict(_doc_out(d, jobs.get(d.id), estimates, previews)),
                       last_process=last.get(d.id, "parse"))
        for d in page
    ]
    return ListedDocuments(documents=documents, next_cursor=page[-1].id if more else None)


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


@app.get("/v1/parse_results/{result_id}/spreadsheet", response_model=Spreadsheet)
def get_result_spreadsheet(result_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    """The result's tables as sheets, a table that goes on over several pages as one. Empty for a result without tables,
    as every fast one is."""
    return Spreadsheet(sheets=SheetBook(_read_result(_get_result(session, org_id, result_id))).sheets)


@app.get("/v1/parse_results/{result_id}/spreadsheet.xlsx")
def get_result_excel(result_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    """The same sheets as an Excel file. A printed number is a number in it, shown as the document prints it."""
    result = _get_result(session, org_id, result_id)
    book = SheetBook(_read_result(result))
    if not book.sheets:
        raise ApiError(404, "no_table", "This result has no table.")
    return _excel(ExcelFile.of_tables(book), session.get(Document, result.document_id).filename)


def _excel(file: ExcelFile, document_name: str, suffix: str = "") -> Response:
    name = quote(f"{Path(document_name).stem}{suffix}.xlsx")
    return Response(file.data(), media_type=ExcelFile.MEDIA_TYPE,
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}"})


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


def _want_model_server(session: Session, feature: str) -> None:
    """Managed mode: start the model server if it is down and keep it for another idle period; 503 until it is ready."""
    if not model_server.managed():
        return
    model_server.demand(session)
    server = model_server.status(session)
    if server["state"] == "failed":
        raise ApiError(503, ErrorCode.MODEL_SERVER_UNAVAILABLE, f"{feature}: {server['error']}")
    if server["state"] != "ready":
        raise ApiError(
            503, ErrorCode.MODEL_SERVER_STARTING,
            "The search server is starting. Retry after eta_s seconds.", eta_s=server["eta_s"],
        )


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
    if chunk_set is not None or job_id is not None:
        _want_model_server(session, feature)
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
    # A notebook's current file goes as DELETE /v1/notebooks/{id}/files/{id} does, with its pending replacement.
    notebook_id = session.scalar(
        select(Document.notebook_id).join(Notebook, Notebook.id == Document.notebook_id)
        .where(Document.id == doc_id, Document.org_id == caller.org_id, Document.replaces_id.is_(None), Notebook.lifecycle == "active")
    )
    try:
        rec = (
            NotebookFiles(session, caller.org_id, notebook_id).remove(caller, doc_id) if notebook_id
            else deletion.request(session, caller, doc_id)
        )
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
    """The calling key's organization and extra permissions (Studio shows Delete only when allowed), and whether this
    deployment has a server for Split (Studio offers it only then)."""
    return {"org_id": caller.org_id, "scopes": sorted(caller.scopes), "split": bool(settings.split_url)}


def _get_job(session: Session, org_id: str, job_id: str) -> Job:
    job = session.scalar(
        select(Job)
        .join(Document, Document.id == Job.document_id)
        .where(Job.id == job_id, Job.org_id == org_id, Document.lifecycle == "active")
    )
    if job is None:
        raise ApiError(404, "not_found", f"Job {job_id} not found.")
    return job


@app.get("/v1/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    job = _get_job(session, org_id, job_id)
    return _job_out(job, eta.estimates(session, [job]), _preliminaries(session, [job.id]))


@app.get("/v1/jobs/{job_id}/result", response_model=JobResult, response_model_exclude_unset=True)
def get_job_result(job_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    """A parse job and what it read, page by page. The job is always there; the content is null until it has a result.
    While figures are still being read, the content is the preliminary result's."""
    job = _get_job(session, org_id, job_id)
    if job.kind != "parse":
        raise ApiError(404, "not_found", f"Job {job_id} is not a parse job.")
    found = {r.phase: r for r in session.scalars(select(ParseResult).where(ParseResult.job_id == job.id))}
    result = found.get("final") or found.get("preliminary")
    doc = session.get(Document, job.document_id)
    if result is None:
        return JobResult(job=result_job(job, doc, None), markdown=None, items=None)
    response = _read_result(result)
    markdown, items = result_pages(response)
    return JobResult(job=result_job(job, doc, SheetBook.count(response) > 0), markdown=markdown, items=items)


# --- history and page counts (docs/home-plan.md) -------------------------------------------------------------------


@app.get("/v1/history/{feature}", response_model=RunList)
def list_runs(
    feature: Feature, limit: int = Query(50, ge=1, le=200), cursor: str | None = None,
    org_id: str = Depends(require_org), session: Session = Depends(get_session),
) -> RunList:
    """What was run in one feature, newest first, until its documents are deleted. The parse behind an extraction, a
    split or a notebook's file is in no history."""
    try:
        runs, next_cursor = Runs(session, org_id, feature).page(limit, cursor)
    except BadCursor:
        raise _bad_request("The cursor is not one this endpoint returned.") from None
    estimates = eta.estimates(session, [run.job for run in runs if run.job is not None])
    return RunList(runs=[RunView.of(run, feature, estimates) for run in runs], next_cursor=next_cursor)


@app.get("/v1/page-counts", response_model=PageCountsView)
def page_counts(
    tz: str = Query("UTC", description="The IANA time zone that decides where a day and the month begin."),
    org_id: str = Depends(require_org), session: Session = Depends(get_session),
) -> PageCountsView:
    """The pages parsed and extracted this month, in total and by day. They outlive the documents."""
    try:
        zone = ZoneInfo(tz)
    except (KeyError, ValueError, OSError):  # an unknown name, one that is a path, or a folder of zones
        raise _bad_request("tz must be an IANA time zone, such as Australia/Sydney.") from None
    counts = PageCounts(session, org_id).this_month(zone)
    return PageCountsView(parsed=CountView.of(counts["parse"]), extracted=CountView.of(counts["extract"]))


# --- field extraction (M3) ------------------------------------------------------------------------------------------

MAX_INSTRUCTIONS = 2000
REUSABLE = ("queued", "running", "succeeded")  # a partial or failed extraction is run again, not returned


def _schema_error(e: SchemaError) -> ApiError:
    """400 with every issue: paths and keywords, never schema text."""
    what = "unsupported" if e.code == "unsupported_schema" else "invalid"
    return ApiError(400, e.code, f"The schema is {what}: see issues.", issues=[asdict(i) for i in e.issues])


def _bad_request(message: str) -> ApiError:
    return ApiError(422, "invalid_request", message)


async def _json_body(request: Request, allowed: set[str]) -> dict:
    """The raw body as a JSON object, parsed so that a duplicate key anywhere is rejected, not silently kept.
    Malformed JSON and duplicate keys are 400 invalid_schema (the same error the schema compiler gives, with
    body-relative pointers); a body that is not an object, or has unknown keys, is 422."""
    try:
        body = load_schema_json(await request.body())
    except SchemaError as e:
        if e.issues[0].path == "" and e.issues[0].keyword == "type":
            raise _bad_request("The request body must be a JSON object.") from None
        raise _schema_error(e) from None
    unknown = sorted(set(body) - allowed)
    if unknown:
        raise _bad_request(f"Unknown fields: {', '.join(unknown)}.")
    return body


def _compile(schema) -> CompiledSchema:
    try:
        return compile_schema(schema)
    except SchemaError as e:
        raise _schema_error(e) from None


def _schema_fields(compiled: CompiledSchema) -> list[SchemaFieldOut]:
    """Scalar leaves outside lists in schema order; each list's own entry is followed by its item leaves, and then
    by each list inside its items the same way."""

    def leaf_out(leaf: LeafNode) -> SchemaFieldOut:
        return SchemaFieldOut(
            path=leaf.path, type=leaf.type, format=leaf.format,
            enum=None if leaf.enum is None else list(leaf.enum), required=leaf.required, nullable=leaf.nullable,
        )

    def list_out(array: ArrayNode) -> list[SchemaFieldOut]:
        out = [SchemaFieldOut(path=array.path, type="array", format=None, enum=None,
                              required=array.required, nullable=array.nullable)]
        out += [leaf_out(leaf) for leaf in array.leaves]
        for inner in array.arrays:
            out += list_out(inner)
        return out

    def walk(node: ObjectNode) -> list[SchemaFieldOut]:
        out: list[SchemaFieldOut] = []
        for child in node.children:
            if isinstance(child, ObjectNode):
                out += walk(child)
            elif isinstance(child, ArrayNode):
                out += list_out(child)
            else:
                out.append(leaf_out(child))
        return out

    return walk(compiled.root)


@app.post("/v1/extract/validate-schema", response_model=ValidateSchemaOut)
async def validate_schema(request: Request, org_id: str = Depends(require_org)) -> ValidateSchemaOut:
    """The shared compiler on a schema, nothing else: no row, no model server, no document."""
    body = await _json_body(request, {"schema"})
    if "schema" not in body:
        raise _bad_request("schema is required.")
    compiled = _compile(body["schema"])
    return ValidateSchemaOut(
        normalized_schema=compiled.normalized, schema_hash=compiled.schema_hash,
        compiler_version=compiled.compiler_version, size=SchemaSizeOut(**asdict(compiled.size)),
        fields=_schema_fields(compiled),
        warnings=[SchemaIssueOut(**asdict(w)) for w in compiled.warnings],
    )


def _newest_final(session: Session, doc_id: str) -> ParseResult | None:
    return session.scalar(
        select(ParseResult).where(ParseResult.document_id == doc_id, ParseResult.phase == "final")
        .order_by(ParseResult.created_at.desc(), ParseResult.id.desc()).limit(1)
    )


def _stale_flags(session: Session, doc_id: str, rows: Sequence[Extraction | Split]) -> dict[str, bool]:
    """D9: an extraction (and a split) is stale when its document has a final parse result created after the one it read."""
    ids = {r.parse_result_id for r in rows if r.parse_result_id}
    if not ids:
        return {}
    newest = session.scalar(
        select(func.max(ParseResult.created_at)).where(ParseResult.document_id == doc_id, ParseResult.phase == "final")
    )
    made = dict(
        session.execute(select(ParseResult.id, ParseResult.created_at).where(ParseResult.id.in_(ids))).all()
    )
    return {
        r.id: newest is not None and r.parse_result_id in made and made[r.parse_result_id] < newest for r in rows
    }


def _summary(row: Extraction, stale: bool) -> ExtractionSummary:
    return ExtractionSummary(
        extraction_id=row.id, job_id=row.job_id, document_id=row.document_id, parse_result_id=row.parse_result_id,
        status=row.status, error=None if row.error is None else ErrorOut(**row.error), stale=stale,
        schema_hash=row.schema_hash, instructions_hash=row.instructions_hash, model=row.model,
        extractor_version=row.extractor_version, counts=row.counts, created_at=row.created_at,
        finished_at=row.finished_at,
    )


def _read_instructions(body: dict) -> str | None:
    instructions = body.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise _bad_request("instructions must be a string.")
    if instructions is not None and len(instructions) > MAX_INSTRUCTIONS:
        raise _bad_request(f"instructions are limited to {MAX_INSTRUCTIONS} characters.")
    return instructions or None


def _require_extract_model() -> None:
    if not settings.vlm_url:
        raise ApiError(
            503, ErrorCode.MODEL_SERVER_UNAVAILABLE, "Extraction is unavailable: no model server is configured."
        )


def _extract_request(body: dict) -> tuple[str | None, str | None, str | None, bool]:
    """(document_id, parse_result_id, instructions, force) from a body whose keys are known."""
    ids = {k: body.get(k) for k in ("document_id", "parse_result_id")}
    for name, value in ids.items():
        if value is not None and not isinstance(value, str):
            raise _bad_request(f"{name} must be a string.")
    if (ids["document_id"] is None) == (ids["parse_result_id"] is None):
        raise _bad_request("Give exactly one of document_id and parse_result_id.")
    if "schema" not in body:
        raise _bad_request("schema is required.")
    instructions = _read_instructions(body)
    force = body.get("force", False)
    if not isinstance(force, bool):
        raise _bad_request("force must be a boolean.")
    return ids["document_id"], ids["parse_result_id"], instructions or None, force


@app.post("/v1/extract", status_code=202, response_model=ExtractOut)
async def start_extract(
    request: Request, response: Response, org_id: str = Depends(require_org),
    session: Session = Depends(get_session),
) -> ExtractOut:
    """Queue an extraction of the schema's fields, or return the identical one already queued, running or done
    (200, `reused`). A document with no final parse result yet is accepted: the job waits for one."""
    body = await _json_body(request, {"document_id", "parse_result_id", "schema", "instructions", "force"})
    # Everything after the body is blocking database work (and a row lock wait): off the event loop.
    status, out = await run_in_threadpool(_start_extract, session, org_id, body)
    response.status_code = status
    return out


def _start_extract(session: Session, org_id: str, body: dict) -> tuple[int, ExtractOut]:
    document_id, parse_result_id, instructions, force = _extract_request(body)

    pinned = None
    if parse_result_id is not None:
        pinned = _get_result(session, org_id, parse_result_id)
        if pinned.phase != "final":
            raise ApiError(409, "not_final", f"Parse result {pinned.id} is preliminary: pin a final result.")
        document_id = pinned.document_id
    _get_doc(session, org_id, document_id)
    compiled = _compile(body["schema"])
    _require_extract_model()

    doc = _get_doc(session, org_id, document_id, lock=True)  # two identical requests must not both create
    result = pinned or _newest_final(session, doc.id)
    config = extraction_settings(compiled, instructions)

    def identity_for(result_id: str | None) -> str:
        return extraction_identity(doc.id, result_id, config)

    row = None
    if not force:
        same = Extraction.identity == identity_for(result.id if result else None)
        if result is not None and pinned is None:
            # A queued row that has not resolved its result yet will run on this newest final one.
            same = or_(same, and_(
                Extraction.identity == identity_for(None), Extraction.document_id == doc.id,
                Extraction.parse_result_id.is_(None), Extraction.status == "queued",
            ))
        row = session.scalar(
            select(Extraction).where(Extraction.org_id == org_id, Extraction.status.in_(REUSABLE), same)
            .order_by(Extraction.created_at.desc()).limit(1)
        )
    reused = row is not None
    if row is None:
        if processes.pending_documents(session, [doc.id]):
            raise ApiError(409, "already_running", "This document is already queued for processing.")
        job, row = enqueue_extraction(session, doc, result.id if result else None, config)
        session.commit()
    else:
        session.rollback()  # release the document lock
        job = session.get(Job, row.job_id)
    session.refresh(row)
    session.refresh(job)
    log.info(
        "extract %s: document %s, job %s, %d fields, %s", row.id, doc.id, job.id, len(compiled.leaves),
        "reused" if reused else "queued",
    )
    return (200 if reused else 202), ExtractOut(
        extraction=_summary(row, _stale_flags(session, doc.id, [row]).get(row.id, False)), job=_job_out(job),
        warnings=[SchemaIssueOut(**asdict(w)) for w in compiled.warnings], reused=reused,
    )


def _get_extraction(session: Session, org_id: str, extraction_id: str) -> Extraction:
    row = session.scalar(
        select(Extraction).join(Document, Document.id == Extraction.document_id)
        .where(Extraction.id == extraction_id, Extraction.org_id == org_id, Document.lifecycle == "active")
    )
    if row is None:
        raise ApiError(404, "not_found", f"Extraction {extraction_id} not found.")
    return row


@app.get("/v1/extractions/{extraction_id}", response_model=ExtractionOut, response_model_exclude_unset=True)
def get_extraction(
    extraction_id: str, expand: str | None = Query(None, pattern="^(context|schema)(,(context|schema))*$"),
    org_id: str = Depends(require_org), session: Session = Depends(get_session),
) -> ExtractionOut:
    """The extraction's status and, once the job has stored it, its result, fields with evidence and usage. A
    field's `context_blocks` (what the model saw) is left out unless `expand` has `context`; `schema` adds the
    schema as submitted and the instructions (which are otherwise absent, not null)."""
    expanded = set((expand or "").split(","))
    row = _get_extraction(session, org_id, extraction_id)
    return _extraction_out(session, row, expanded)


def _extraction_out(session: Session, row: Extraction, expanded: set[str]) -> ExtractionOut:
    stored = json.loads(storage.read_bytes(f"{row.storage_prefix}/result.json")) if row.storage_prefix else {}
    fields = stored.get("fields")
    if fields is not None and "context" not in expanded:
        fields = {path: {k: v for k, v in f.items() if k != "context_blocks"} for path, f in fields.items()}
    job = session.get(Job, row.job_id)
    submitted = {"schema": row.schema, "instructions": row.instructions} if "schema" in expanded else {}
    return ExtractionOut(
        extraction_id=row.id, job_id=row.job_id, document_id=row.document_id, parse_result_id=row.parse_result_id,
        status=row.status, error=None if row.error is None else ErrorOut(**row.error),
        stale=_stale_flags(session, row.document_id, [row]).get(row.id, False), schema_hash=row.schema_hash,
        model=row.model, extractor_version=row.extractor_version, schema_valid=stored.get("schema_valid"),
        schema_issues=stored.get("schema_issues"), result=stored.get("result"), fields=fields,
        lists=stored.get("lists"), usage=stored.get("usage"), processing=stored.get("processing"), job=_job_out(job),
        **submitted,
    )


@app.get("/v1/extractions/{extraction_id}/spreadsheet.xlsx")
def get_extraction_excel(
    extraction_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)
):
    """The extraction's verified values as an Excel file: a sheet of its fields, and one per list."""
    row = _get_extraction(session, org_id, extraction_id)
    file = ExtractionBook(_extraction_out(session, row, set()).result or {}).file()
    if file is None:
        raise ApiError(404, "no_values", "This extraction has no values.")
    return _excel(file, session.get(Document, row.document_id).filename, "-extract")


@app.get("/v1/documents/{doc_id}/extractions", response_model=ExtractionList)
def list_extractions(
    doc_id: str,
    limit: int = Query(50, ge=1, le=200),
    cursor: str | None = None,
    org_id: str = Depends(require_org),
    session: Session = Depends(get_session),
) -> ExtractionList:
    """The document's extractions, newest first: ids, status, hashes and counts, never values."""
    doc = _get_doc(session, org_id, doc_id)
    query = select(Extraction).where(Extraction.org_id == org_id, Extraction.document_id == doc.id)
    if cursor:
        after = session.scalar(select(Extraction).where(Extraction.id == cursor, Extraction.document_id == doc.id,
                                                         Extraction.org_id == org_id))
        if after is None:
            raise ApiError(404, "not_found", f"Extraction {cursor} not found.")
        query = query.where(tuple_(Extraction.created_at, Extraction.id) < tuple_(after.created_at, after.id))
    rows = list(session.scalars(query.order_by(Extraction.created_at.desc(), Extraction.id.desc()).limit(limit + 1)))
    page, more = rows[:limit], len(rows) > limit
    stale = _stale_flags(session, doc.id, page)
    return ExtractionList(
        extractions=[_summary(r, stale.get(r.id, False)) for r in page], next_cursor=page[-1].id if more else None
    )


# --- split (M6) -------------------------------------------------------------------------------------------------


@app.post("/v1/split", status_code=202, response_model=StartedSplit)
async def start_split(
    request: Request, response: Response, org_id: str = Depends(require_org), session: Session = Depends(get_session)
) -> StartedSplit:
    """Queue a split of the document into the documents inside it, or return the identical one already queued, running
    or done (200, `reused`). `categories` holds 1 to 20 objects with a `name` and a `description`; pages that match
    none are `uncategorized`, unless `allow_uncategorized` is false. A document with no final parse result yet is
    accepted: the job waits for one."""
    body = await request.body()
    status, out = await run_in_threadpool(_start_split, session, org_id, body)
    response.status_code = status
    return out


def _start_split(session: Session, org_id: str, body: bytes) -> tuple[int, StartedSplit]:
    request = SplitRequest.read(body)
    _get_doc(session, org_id, request.document_id)
    if not settings.split_url:
        raise ApiError(
            503, ErrorCode.MODEL_SERVER_UNAVAILABLE, "Split is unavailable: its model server is not configured."
        )
    splits = Splits(session, org_id)
    doc = _get_doc(session, org_id, request.document_id, lock=True)
    row, reused = splits.start(doc, _newest_final(session, doc.id), request)
    stale = _stale_flags(session, row.document_id, [row]).get(row.id, False)
    job = splits.job(row)
    log.info("split %s: document %s, job %s, %d categories, %s", row.id, row.document_id, job.id,
             len(request.categories), "reused" if reused else "queued")
    return (200 if reused else 202), StartedSplit(split=SplitSummary.of(row, stale), job=_job_out(job), reused=reused)


@app.get("/v1/splits/{split_id}", response_model=SplitView, response_model_exclude_unset=True)
def get_split(split_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)) -> SplitView:
    """The split's status and, once it is done, its segments: one per document found, every page in exactly one."""
    splits = Splits(session, org_id)
    return _split_out(session, splits, splits.get(split_id))


def _split_out(session: Session, splits: Splits, row: Split) -> SplitView:
    job = splits.job(row)
    stale = _stale_flags(session, row.document_id, [row]).get(row.id, False)
    return SplitView.of(row, stale, job=_job_out(job, eta.estimates(session, [job])))


@app.post("/v1/splits/{split_id}/moves", response_model=SplitView, response_model_exclude_unset=True)
async def move_split_page(
    split_id: str, request: Request, org_id: str = Depends(require_org), session: Session = Depends(get_session)
) -> SplitView:
    """Put a page where it belongs by hand: `page` joins the document that holds `with_page`, or becomes a new document
    of `category`. Returns the split with the move, as every later read of it does."""
    move = Move.read(await request.body())
    return await run_in_threadpool(_change_split, session, org_id, lambda splits: splits.move(split_id, move))


@app.delete("/v1/splits/{split_id}/moves", response_model=SplitView, response_model_exclude_unset=True)
def undo_split_moves(
    split_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)
) -> SplitView:
    """Put every page moved by hand back where the split had it."""
    return _change_split(session, org_id, lambda splits: splits.undo_moves(split_id))


def _change_split(session: Session, org_id: str, change: Callable[[Splits], Split]) -> SplitView:
    splits = Splits(session, org_id)
    row = change(splits)
    log.info("split %s: pages moved by hand", row.id)
    return _split_out(session, splits, row)


@app.get("/v1/documents/{doc_id}/splits", response_model=SplitList)
def list_splits(
    doc_id: str, limit: int = Query(50, ge=1, le=200), cursor: str | None = None,
    org_id: str = Depends(require_org), session: Session = Depends(get_session),
) -> SplitList:
    """The document's splits, newest first, without their segments."""
    rows, next_cursor = Splits(session, org_id).page(_get_doc(session, org_id, doc_id), limit, cursor)
    stale = _stale_flags(session, doc_id, rows)
    return SplitList(splits=[SplitSummary.of(r, stale.get(r.id, False)) for r in rows], next_cursor=next_cursor)


# --- batch processes --------------------------------------------------------------------------------------------


@app.post("/v1/processes", status_code=202)
async def create_process(
    request: Request, idempotency_key: str | None = Header(None, min_length=1, max_length=200),
    org_id: str = Depends(require_org), session: Session = Depends(get_session),
):
    body = await _json_body(request, {"kind", "document_ids", "enhance", "parsing", "retrieval", "schema", "instructions"})
    return await run_in_threadpool(_create_process, session, org_id, idempotency_key, body)


def _create_process(session: Session, org_id: str, key: str | None, body: dict) -> dict:
    kind = body.get("kind")
    if kind not in ("parse", "extract"):
        raise _bad_request("kind must be parse or extract.")
    document_ids = body.get("document_ids")
    if not isinstance(document_ids, list) or not document_ids or any(
        not isinstance(doc_id, str) or not 1 <= len(doc_id) <= 40 for doc_id in document_ids
    ):
        raise _bad_request("document_ids must be a nonempty list of document IDs.")
    if len(document_ids) > processes.MAX_DOCUMENTS:
        raise _bad_request(f"A process takes at most {processes.MAX_DOCUMENTS} documents.")
    if len(set(document_ids)) != len(document_ids):
        raise _bad_request("Each document ID can appear only once.")
    try:
        enhance = EnhanceConfig.model_validate(body.get("enhance", {})).model_dump()
    except ValidationError as e:
        raise _bad_request(f"enhance: {e.errors()[0]['msg']}") from None
    parsing = None
    if body.get("parsing") is not None:
        try:
            parsing = ParseConfig.model_validate(body["parsing"])
        except ValidationError as e:
            raise _bad_request(f"parsing: {e.errors()[0]['msg']}") from None
        _require_agentic_available(parsing)
    retrieval = None
    if body.get("retrieval") is not None:
        try:
            retrieval = RetrievalConfig.model_validate(body["retrieval"])
        except ValidationError as e:
            raise _bad_request(f"retrieval: {e.errors()[0]['msg']}") from None
        if retrieval.file_context:
            raise _bad_request("file_context is set by notebooks.")
    if kind == "parse" and ("schema" in body or "instructions" in body):
        raise _bad_request("Only Extract processes accept schema and instructions.")
    if kind == "extract" and "schema" not in body:
        raise _bad_request("schema is required.")
    instructions = _read_instructions(body)

    signature = processes.fingerprint(
        [kind, document_ids, enhance, body.get("schema"), instructions, *([_parsing_key(parsing)] if parsing else []),
         *([retrieval.model_dump()] if retrieval else [])]
    )
    existing = processes.find_submission(session, org_id, key, signature)
    if existing is not None:
        return processes.detail(session, existing, 50, 0)

    config = {
        "enhance": enhance, **({"parsing": parsing.model_dump()} if parsing else {}),
        **({"retrieval": retrieval.model_dump()} if retrieval else {}),
    }
    if kind == "extract":
        compiled = _compile(body["schema"])
        _require_extract_model()
        config["extraction"] = extraction_settings(compiled, instructions)
    process = processes.create(session, org_id, kind, document_ids, config, key, signature)
    return processes.detail(session, process, 50, 0)


@app.get("/v1/processes/{process_id}")
def process_detail(
    process_id: str, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
    org_id: str = Depends(require_org), session: Session = Depends(get_session),
):
    return processes.detail(session, processes.get_process(session, org_id, process_id), limit, offset)


@app.post("/v1/processes/{process_id}/items/{item_id}/retry", status_code=202)
async def retry_process_item(
    process_id: str, item_id: str, request: Request,
    org_id: str = Depends(require_org), session: Session = Depends(get_session),
):
    body = await _json_body(request, {"failed_job_id"})
    failed_job_id = body.get("failed_job_id")
    if not isinstance(failed_job_id, str) or not 1 <= len(failed_job_id) <= 40:
        raise _bad_request("failed_job_id is required.")

    def retry() -> dict:
        process = processes.retry(session, org_id, process_id, item_id, failed_job_id)
        return processes.detail(session, process, 50, 0)

    return await run_in_threadpool(retry)


@app.get("/v1/processes/{process_id}/export")
def export_process(process_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    process = processes.get_process(session, org_id, process_id)

    def stream():
        head = json.dumps({"id": process.id, "kind": process.kind})
        yield head[:-1] + ',"items":['
        for n, item in enumerate(_exported_items(org_id, process)):
            yield ("," if n else "") + json.dumps(item, ensure_ascii=False)
        yield "]}"

    return StreamingResponse(
        stream(), media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{process.id}.json"'},
    )


@app.get("/v1/processes/{process_id}/spreadsheet.xlsx")
def get_process_excel(process_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)):
    """An Extract batch as one Excel file: a row per document with its fields, and a sheet per list with the items of all
    documents."""
    process = processes.get_process(session, org_id, process_id)
    if process.kind != "extract":
        raise ApiError(422, "invalid_request", "Only an Extract batch can be downloaded as an Excel file.")
    book = BatchBook()
    try:
        for item in _exported_items(org_id, process):
            book.add(item)
    except TooManyCells as e:
        raise ApiError(422, "too_many_cells", str(e)) from None
    return _excel(book.file(), process.id)


def _exported_items(org_id: str, process: Process) -> Iterator[dict]:
    """The batch's documents in order, each with its `result`."""
    position = 0
    while True:
        with SessionLocal() as page_session:
            page = page_session.execute(
                processes.items_query(process).where(ProcessItem.position >= position).limit(50)
            ).all()
        if not page:
            return
        for row in page:
            summary = processes.item_summary(*row)
            try:
                with SessionLocal() as read_session:
                    summary["result"] = _export_process_item(read_session, org_id, process.kind, summary)
            except Exception as e:  # noqa: BLE001 (raising now would truncate the JSON; the message can hold text)
                log.error("export %s item %s unreadable: %s", process.id, summary["id"], type(e).__name__)
                summary["result"] = None
                summary["error"] = {"code": ErrorCode.INTERNAL, "message": "The result could not be read."}
            yield summary
            position = row[0].position + 1


def _export_process_item(session: Session, org_id: str, kind: str, item: dict) -> dict | None:
    doc_id = item["document_id"]
    if doc_id is None:
        return None
    try:
        _get_doc(session, org_id, doc_id, lock=True)
    except ApiError as e:
        if e.status != 404:
            raise
        item.update({key: None for key in item if key not in ("id", "status")})
        item["status"] = "unavailable"
        return None

    if item["status"] not in processes.RESULTS:
        return None
    if kind == "parse" and item["parse_result_id"] is not None:
        return _read_result(_get_result(session, org_id, item["parse_result_id"])).model_dump(mode="json")
    if kind == "extract" and item["extraction_id"] is not None:
        row = _get_extraction(session, org_id, item["extraction_id"])
        return _extraction_out(session, row, set()).model_dump(mode="json", exclude_unset=True)
    return None


# --- notebooks --------------------------------------------------------------------------------------------------


async def _notebook_body(request: Request, allowed: set[str]) -> dict:
    """A JSON object body whose keys are all in `allowed` (400 invalid_request otherwise)."""
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise NotebookError(400, "invalid_request", "The request body must be a JSON object.")
    unknown = sorted(set(body) - allowed)
    if unknown:
        raise NotebookError(400, "invalid_request", f"Unknown fields: {', '.join(unknown)}.")
    return body


def _require_indexing(feature: str) -> None:
    """A notebook's files are always indexed: without the embedding server no index job would be queued."""
    if not settings.embedding_url:
        raise _unavailable(feature)


def _file_states(session: Session, docs: list[Document]) -> dict[str, FileState]:
    pending = Replacements(session).pending(docs)
    ids = [d.id for d in [*docs, *pending.values()]]
    parse_jobs = _latest_jobs(session, ids)
    return FileStatus(session).states(
        docs, pending, parse_jobs, _latest_jobs(session, ids, "index"), eta.estimates(session, parse_jobs.values())
    )


def _file_out(doc: Document, state: FileState) -> dict:
    return {
        "document_id": doc.id, "path": doc.notebook_path, "filename": doc.filename,
        "title": doc.title or indexing.filename_title(doc.filename),  # the index job writes the real title
        "file": {
            "type": doc.content_type, "pages": doc.page_count, "uploaded_at": doc.created_at,
            "mode": ParseConfig.model_validate(doc.parsing).mode,
        },
        "tags": doc.tags, "status": state.status, "job_id": state.job_id, "error_code": state.error_code,
        "stage": state.stage, "eta_s": state.eta_s, "update_error": state.update_error, "replacement": state.replacement,
    }


def _files_out(session: Session, docs: list[Document]) -> list[dict]:
    states = _file_states(session, docs)
    return [_file_out(d, states[d.id]) for d in docs]


def _notebooks_out(session: Session, org_id: str, rows: list[Notebook]) -> list[dict]:
    docs = list(session.scalars(select(Document).where(Notebooks.current_files(org_id, *(n.id for n in rows)))))
    states = _file_states(session, docs)
    return [
        {
            "id": n.id, "name": n.name, "config": n.config, "config_version": n.config_version,
            "created_at": n.created_at, "updated_at": n.updated_at,
            "file_counts": FileStatus.counts([states[d.id] for d in docs if d.notebook_id == n.id]),
        }
        for n in rows
    ]


@app.post("/v1/notebooks", status_code=201)
async def create_notebook(
    request: Request, org_id: str = Depends(require_org), session: Session = Depends(get_session)
) -> dict:
    body = await _notebook_body(request, {"name", "config"})
    name = Notebooks.valid_name(body.get("name"))
    config = NotebookConfig.read(body.get("config"))
    _require_indexing("Notebooks")
    _require_agentic_available(config.parsing)
    notebook = await run_in_threadpool(Notebooks(session, org_id).create, name, config)
    return await run_in_threadpool(lambda: _notebooks_out(session, org_id, [notebook])[0])


@app.get("/v1/notebooks")
def list_notebooks(
    limit: int = Query(50, ge=1, le=200), cursor: str | None = None,
    org_id: str = Depends(require_org), session: Session = Depends(get_session),
) -> dict:
    query = select(Notebook).where(Notebook.org_id == org_id, Notebook.lifecycle == "active")
    if cursor:
        after = Notebooks(session, org_id).get(cursor)
        query = query.where(tuple_(Notebook.created_at, Notebook.id) < tuple_(after.created_at, after.id))
    rows = list(session.scalars(query.order_by(Notebook.created_at.desc(), Notebook.id.desc()).limit(limit + 1)))
    page = rows[:limit]
    return {"notebooks": _notebooks_out(session, org_id, page), "next_cursor": page[-1].id if len(rows) > limit else None}


@app.get("/v1/notebooks/{notebook_id}")
def get_notebook(notebook_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)) -> dict:
    return _notebooks_out(session, org_id, [Notebooks(session, org_id).get(notebook_id)])[0]


@app.patch("/v1/notebooks/{notebook_id}")
async def patch_notebook(
    notebook_id: str, request: Request, org_id: str = Depends(require_org), session: Session = Depends(get_session)
) -> dict:
    body = await _notebook_body(request, {"name", "config"})
    if not body:
        raise NotebookError(400, "invalid_request", "Give a name or a config to change.")
    name = Notebooks.valid_name(body["name"]) if "name" in body else None
    if "config" in body:
        notebook = await run_in_threadpool(_change_config, session, org_id, notebook_id, body["config"], name)
    else:
        notebook = await run_in_threadpool(Notebooks(session, org_id).rename, notebook_id, name)
    return await run_in_threadpool(lambda: _notebooks_out(session, org_id, [notebook])[0])


def _change_config(session: Session, org_id: str, notebook_id: str, raw, name: str | None) -> Notebook:
    """`raw` may leave sections out: they keep their stored values (NotebookConfig.merged). The server's abilities are
    checked only when the config differs: the same one is a no-op, whatever the server can do now."""
    notebooks = Notebooks(session, org_id)
    stored = NotebookConfig(notebooks.get(notebook_id).config)
    config = stored.merged(raw)
    if config != stored:
        _require_indexing("Notebooks")
        _require_agentic_available(config.parsing)
    notebook, queued = notebooks.change_config(notebook_id, raw, name)
    if queued and model_server.managed():
        model_server.demand(session)  # start the model server now: it can take minutes, the parse may take less
    return notebook


@app.delete("/v1/notebooks/{notebook_id}", status_code=202)
def delete_notebook(
    notebook_id: str, caller: Caller = Depends(require_scope(SCOPE_DELETE)), session: Session = Depends(get_session)
) -> dict:
    """The notebook is unknown at once; each file is deleted as a document is, and the janitor removes the notebook
    once they are gone. Repeating the call is safe."""
    return NotebookRemoval(session).request(caller, notebook_id)


@app.post("/v1/notebooks/{notebook_id}/files", status_code=202)
async def add_notebook_file(
    notebook_id: str, file: UploadFile, response: Response,
    path: str | None = Form(None, description="The file's relative path in the notebook, `/`-separated (required)."),
    tags: str | None = Form(None, description="JSON object of tags: string, number or boolean values."),
    caller: Caller = Depends(require_caller), session: Session = Depends(get_session),
) -> dict:
    """Add a file to the notebook (the notebook's config applies). Same path, same bytes: 200 and the file already
    there, nothing queued. Same path, other bytes: a replacement is parsed and indexed beside the file, which keeps
    answering until the replacement is ready (202, the file showing its replacement)."""
    path = NotebookFiles.valid_path(path)
    _require_indexing("Notebooks")
    try:
        tag_values = FileTags.valid(json.loads(tags)) if tags else None
    except ValueError:
        raise NotebookError(400, "invalid_tags", "tags must be a JSON object.") from None
    data, content_type = await _read_upload(file, spreadsheets=False)
    created, body = await run_in_threadpool(
        _add_notebook_file, session, caller, notebook_id, path, tag_values, data, content_type, file.filename or "upload"
    )
    if not created:
        response.status_code = 200
    return body


def _add_notebook_file(
    session: Session, caller: Caller, notebook_id: str, path: str, tags: dict | None, data: bytes, content_type: str,
    filename: str,
) -> tuple[bool, dict]:
    org_id = caller.org_id
    # Before the lock, which may delete a pending replacement: a refused upload deletes nothing.
    _require_agentic_available(NotebookConfig(Notebooks(session, org_id).get(notebook_id).config).parsing)
    session.rollback()
    notebook, existing, replace = NotebookFiles(session, org_id, notebook_id).lock_for_add(
        caller, path, hashlib.sha256(data).hexdigest()
    )
    if existing is not None and not replace:
        if tags is not None:  # the same file with its tags: a row update, no job
            FileTags(session, org_id, notebook_id).replace(existing.id, tags)
        session.commit()  # releases the notebook lock
        return False, {"file": _files_out(session, [existing])[0]}
    retrieval, enhance, parsing = NotebookConfig(notebook.config).document_settings()
    stored = _store_document(
        session, org_id, data, filename, content_type, True, retrieval, enhance, parsing, None, notebook, path,
        tags if tags is not None or existing is None else existing.tags,  # a replacement keeps its file's tags
        existing.id if replace else None,
    )
    log.info("notebook %s: file %s %s", notebook_id, stored.document.id, "queued as a replacement" if replace else "added")
    doc = existing if replace else session.get(Document, stored.document.id)
    return True, {"file": _files_out(session, [doc])[0], "job": stored.job}


@app.get("/v1/notebooks/{notebook_id}/files")
def list_notebook_files(
    notebook_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)
) -> dict:
    files = NotebookFiles(session, org_id, notebook_id)
    files.notebook()  # 404 for one that is not there
    return {"files": _files_out(session, files.all())}


@app.patch("/v1/notebooks/{notebook_id}/files/{document_id}")
async def patch_notebook_file(
    notebook_id: str, document_id: str, request: Request,
    org_id: str = Depends(require_org), session: Session = Depends(get_session),
) -> dict:
    body = await _notebook_body(request, {"tags"})
    if "tags" not in body:
        raise NotebookError(400, "invalid_request", "tags is required.")
    doc = await run_in_threadpool(FileTags(session, org_id, notebook_id).replace, document_id, body["tags"])
    return {"file": (await run_in_threadpool(_files_out, session, [doc]))[0]}


@app.post("/v1/notebooks/{notebook_id}/search")
async def search_notebook(
    notebook_id: str, request: Request, org_id: str = Depends(require_org), session: Session = Depends(get_session)
) -> dict:
    """Search the notebook's files, or those ticked in `document_ids` that pass every filter. `scope` counts the files
    searched and those of them that are ready; hits come from the ready ones, each with its file."""
    body = await _notebook_body(request, {"query", "document_ids", "filters", "limit"})
    return await run_in_threadpool(_search_notebook, session, org_id, notebook_id, SearchRequest.read(body))


def _search_notebook(session: Session, org_id: str, notebook_id: str, wanted: SearchRequest) -> dict:
    feature = "Search is unavailable"
    started = time.perf_counter()
    Notebooks(session, org_id).get(notebook_id)
    in_scope = Scope.of(session, org_id, notebook_id, wanted.scope)
    files, ready = len(in_scope.files), len(in_scope.sets)
    hits = []
    if files and not ready:
        raise ApiError(409, "notebook_not_ready", "No file in scope is ready for search yet.")
    if ready:
        if not (settings.embedding_url and settings.reranker_url):
            raise _unavailable(feature)
        _want_model_server(session, feature)
        try:
            hits = in_scope.search(wanted.query, wanted.limit)
        except ModelServerUnavailable:
            raise _unavailable(feature) from None
    # Ids and counts only: never the query, the filters or a file's name.
    log.info(
        "notebook %s search: %d filters, %d files, %d ready, %d hits, %.2f s", notebook_id,
        len(wanted.scope.filters), files, ready, len(hits), time.perf_counter() - started,
    )
    return {"scope": {"files": files, "ready": ready}, "hits": hits}


@app.delete("/v1/notebooks/{notebook_id}/files/{document_id}", status_code=202)
def delete_notebook_file(
    notebook_id: str, document_id: str,
    caller: Caller = Depends(require_scope(SCOPE_DELETE)), session: Session = Depends(get_session),
):
    """Remove a file: its document is deleted as by DELETE /v1/documents/{id} (a receipt to poll), and so is its
    pending replacement, if it has one."""
    try:
        rec = NotebookFiles(session, caller.org_id, notebook_id).remove(caller, document_id)
    except deletion.NotFound:
        raise ApiError(404, "not_found", f"File {document_id} not found.") from None
    if rec is None:
        return Response(status_code=204)
    return JSONResponse(deletion.receipt(rec), status_code=202)


@app.post("/v1/notebooks/{notebook_id}/sync-plan")
async def notebook_sync_plan(
    notebook_id: str, request: Request, org_id: str = Depends(require_org), session: Session = Depends(get_session)
) -> dict:
    """From a folder's manifest (path, size, sha256 of each file): the paths to upload, the unchanged ones and the
    paths the folder lacks. Changes nothing."""
    body = await _notebook_body(request, {"files"})
    manifest = NotebookFiles.valid_manifest(body.get("files"))
    return await run_in_threadpool(NotebookFiles(session, org_id, notebook_id).sync_plan, manifest)


@app.post("/v1/notebooks/{notebook_id}/files/tags")
async def edit_notebook_tags(
    notebook_id: str, request: Request, org_id: str = Depends(require_org), session: Session = Depends(get_session)
) -> dict:
    body = await _notebook_body(request, {"document_ids", "set", "unset"})
    ids, set_, unset = body.get("document_ids"), body.get("set", {}), body.get("unset", [])
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
        raise NotebookError(400, "invalid_request", "document_ids must be a nonempty list of IDs.")
    if not isinstance(unset, list) or not all(isinstance(k, str) for k in unset):
        raise NotebookError(400, "invalid_request", "unset must be a list of tag keys.")
    if not isinstance(set_, dict) or not (set_ or unset):
        raise NotebookError(400, "invalid_request", "Give set (an object) or unset (a list) to change.")
    docs = await run_in_threadpool(FileTags(session, org_id, notebook_id).edit, ids, set_, unset)
    return {"files": await run_in_threadpool(_files_out, session, docs)}


@app.get("/v1/notebooks/{notebook_id}/tags")
def notebook_tags(notebook_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)) -> dict:
    return {"tags": FileTags(session, org_id, notebook_id).counts()}


# --- chat -------------------------------------------------------------------------------------------------------


@app.post("/v1/notebooks/{notebook_id}/conversations", status_code=201)
async def create_conversation(
    notebook_id: str, request: Request, org_id: str = Depends(require_org), session: Session = Depends(get_session)
) -> dict:
    await _notebook_body(request, set())
    conversation = await run_in_threadpool(Conversations(session, org_id, notebook_id).create)
    return Conversations.out(conversation, 0)


@app.get("/v1/notebooks/{notebook_id}/conversations")
def list_conversations(
    notebook_id: str, limit: int = Query(50, ge=1, le=200), cursor: str | None = None,
    org_id: str = Depends(require_org), session: Session = Depends(get_session),
) -> dict:
    rows, next_cursor = Conversations(session, org_id, notebook_id).page(limit, cursor)
    return {"conversations": rows, "next_cursor": next_cursor}


@app.get("/v1/notebooks/{notebook_id}/conversations/{conversation_id}")
def get_conversation(
    notebook_id: str, conversation_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)
) -> dict:
    return Conversations(session, org_id, notebook_id).detail(conversation_id)


@app.delete("/v1/notebooks/{notebook_id}/conversations/{conversation_id}", status_code=204)
def delete_conversation(
    notebook_id: str, conversation_id: str, org_id: str = Depends(require_org), session: Session = Depends(get_session)
) -> Response:
    Conversations(session, org_id, notebook_id).delete(conversation_id)
    return Response(status_code=204)


@app.post("/v1/notebooks/{notebook_id}/conversations/{conversation_id}/messages")
async def post_message(
    notebook_id: str, conversation_id: str, request: Request, org_id: str = Depends(require_org),
    session: Session = Depends(get_session),
) -> dict:
    """Answer a message from the notebook's files, ticked in `document_ids` and passing every `filters`, as notebook
    search selects them. A follow-up is first rewritten into a standalone question. Synchronous; the question and its
    answer are stored (not the rewritten question or the passages), and a failure stores nothing."""
    body = await _notebook_body(request, {"content", "document_ids", "filters"})
    posted = Posted.read(body)
    return await run_in_threadpool(_post_message, session, org_id, notebook_id, conversation_id, posted)


def _post_message(session: Session, org_id: str, notebook_id: str, conversation_id: str, posted: Posted) -> dict:
    started = time.perf_counter()
    try:
        return _answer_message(session, org_id, notebook_id, conversation_id, posted, started)
    except BaseException as e:
        session.rollback()  # at once: the conversation's lock is not held while the error is sent
        log.info(  # ids, the error and seconds only
            "notebook %s conversation %s message failed: %s, %.2f s", notebook_id, conversation_id,
            getattr(e, "code", type(e).__name__), time.perf_counter() - started,
        )
        raise


def _answer_message(
    session: Session, org_id: str, notebook_id: str, conversation_id: str, posted: Posted, started: float
) -> dict:
    feature = "Answers are unavailable"
    conversations = Conversations(session, org_id, notebook_id)
    conversations.get(conversation_id)
    in_scope = Scope.of(session, org_id, notebook_id, posted.scope)
    files, ready = len(in_scope.files), len(in_scope.sets)
    if files and not ready:
        raise ApiError(409, "notebook_not_ready", "No file in scope is ready for search yet.")
    if ready:
        if not all((settings.embedding_url, settings.reranker_url, settings.vlm_url)):
            raise _unavailable(feature)
        _want_model_server(session, feature)  # commits: so the conversation is locked after it, never before
    chat = Chat(session, org_id, notebook_id, conversation_id)  # held until the answer's commit

    def read(chunk_set: ChunkSet) -> ParseResponse:
        return _read_result(session.get(ParseResult, chunk_set.parse_result_id))

    try:
        sent = chat.post(in_scope, posted, read)
    except ModelServerUnavailable:
        raise _unavailable(feature) from None
    except answer.AnswerFailed as e:
        raise ApiError(502, ErrorCode.ANSWER_FAILED, str(e)) from None
    out, message = sent.out, sent.message
    replies = [r for r in (sent.rewrite, out.reply) if r is not None]
    log.info(  # ids and counts only: never the message, the question, the answer, a quote, a filter or a title
        "notebook %s conversation %s message %s: %s, %d passages, %d prompt and %d completion tokens, rewrite %s, %.2f s",
        notebook_id, conversation_id, message.id, out.status, len(out.passages), sum(r.prompt_tokens for r in replies),
        sum(r.completion_tokens for r in replies), "yes" if sent.rewrite else "no", time.perf_counter() - started,
    )
    return {
        **Conversations.message_out(message, conversations.current_ids()), "question": sent.question,
        "passages": [FoundFile(sent.by_set[p.chunk_set_id][0]).hit_out(p) for p in out.passages],
        "scope": {"files": files, "ready": ready},
    }
