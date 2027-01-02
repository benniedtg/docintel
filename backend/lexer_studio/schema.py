"""Public response contracts."""

from datetime import datetime
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

BlockType = Literal[
    "Title", "Section Header", "Header", "Footer", "Text", "Table", "Figure", "Key Value", "List Item", "Checkbox",
    "Signature",
]
TextSource = Literal["native", "ocr", "mixed", "none"]
TableFormat = Literal["markdown", "html"]
EnhanceScope = Literal["text", "table", "figure"]
PassStage = Literal["primary", "tables", "ocr_fallback", "vlm", "vlm_parse", "text", "sheet"]
# How a document's pages are read. fast: rules over the PDF's own characters, no model (fastmode/). standard: Docling.
# agentic: a document VLM. It was called "vision" until 2027-01-01: stored results and API clients may still say so.
_Mode = Literal["fast", "standard", "agentic"]
PARSE_MODES = get_args(_Mode)
RENAMED_MODES = {"vision": "agentic"}
ParseMode = Annotated[_Mode, BeforeValidator(lambda mode: RENAMED_MODES.get(mode, mode) if isinstance(mode, str) else mode)]
ChunkKind = Literal["chunk", "table_row", "figure"]


class BBox(BaseModel):
    """Normalized to [0, 1], top-left origin, in the page's display frame (after rotation)."""

    left: float
    top: float
    width: float
    height: float
    page: int  # 1-indexed page in the processed output
    original_page: int  # 1-indexed page in the source document (two pages share one when a spread was cut in two)


class GranularConfidence(BaseModel):
    parse_confidence: float | None
    extract_confidence: float | None = None  # set by Extract (M3+)
    weakest_source: Literal["layout", "text", "table"] | None = None
    text_source: Literal["native", "ocr"] | None = None  # which source supplied the original text score


class TableCell(BaseModel):
    row: int
    col: int
    row_span: int
    col_span: int
    text: str
    is_column_header: bool
    is_row_header: bool
    bbox: BBox | None


class VLMReading(BaseModel):
    scope: EnhanceScope
    model: str
    revision: str
    before: str
    agreement: float | None = None
    mean_logprob: float | None = None


class ChartData(BaseModel):
    columns: list[str]
    rows: list[list[str]]


class Block(BaseModel):
    type: BlockType
    # Tables: Markdown when simple (30 cells or fewer and 4 merged cells or fewer; merged cells flattened), otherwise
    # HTML (spans kept); table_format says which. A table without recognized structure (preliminary): its plain text.
    content: str
    bbox: BBox
    confidence: Literal["high", "low"]
    granular_confidence: GranularConfidence
    image_url: str | None = None
    # Lexer Studio extensions
    id: str  # stable within a document, e.g. "p1-b3"; Extract cites it as evidence
    level: int | None = None  # Section Header depth, 1 = top
    cells: list[TableCell] | None = None  # Table only; None until its structure is recognized
    table_format: TableFormat | None = None  # Table only: how `content` is written; None until structure is recognized
    font_size: float | None = None  # estimated from text-line heights, points; text blocks only
    vlm: VLMReading | None = None
    description: str | None = None
    figure_text: str | None = None
    chart: ChartData | None = None
    figure_class: str | None = None
    signer: str | None = None  # Signature only: the name printed with it, else as read from the strokes (low)


class Chunk(BaseModel):
    content: str  # Markdown (each table as its block content: Markdown or HTML)
    embed: str
    blocks: list[Block]
    enriched: str | None = None
    enrichment_success: bool = False


class CellRef(BaseModel):
    row: int
    col: int
    bbox: BBox | None = None  # stored without it (exclude_none) for a cell the parse could not place


class Cite(BaseModel):
    """A block that a chunk or search hit cites, and where to highlight it. Ids and boxes only, never text."""

    id: str
    type: BlockType
    page: int
    bbox: BBox
    rows: list[int] | None = None  # a split table's part: [first, last] row of that part
    cells: list[CellRef] | None = None  # a table row entry: that row's cells


class ChunkOut(BaseModel):
    """One index entry: a chunk of the document, or one table row (for exact lookups)."""

    kind: ChunkKind
    ordinal: int
    content: str  # Markdown; Header and Footer blocks are left out
    embed: str  # what is embedded and keyword-searched: heading path, text, tables as row records
    block_ids: list[str]  # every block in the chunk, in reading order, Header and Footer included
    pages: list[int]
    cites: list[Cite]


class ChunkList(BaseModel):
    parse_result_id: str
    mode: str
    size: int
    chunks: list[ChunkOut]


ChunkingMode = Literal["variable"]  # page, section and block: not yet


class ChunkingConfig(BaseModel):
    mode: ChunkingMode = "variable"
    size: int = Field(1000, ge=200, le=8000)  # characters; chunks fall within ±25% where the rules allow


class RetrievalConfig(BaseModel):
    """Per-document settings for indexing and search."""

    enabled: bool = False  # RAG on: each final result is chunked, embedded and searchable. Off: nothing is indexed.
    chunking: ChunkingConfig = ChunkingConfig()
    # A summary of each table, by the VLM, in the embed text of the chunks holding it (when a VLM is configured).
    table_summaries: bool = False
    # Each entry's embed text starts with the file's title and path (chunking.entries `prefix`). A notebook's files
    # always have it on; it is not part of the notebook's own configuration.
    file_context: bool = False


class EnhanceConfig(BaseModel):
    summarize_figures: bool = True
    # Promote scopes to the default only after the benchmark shows a gain.
    correct: list[EnhanceScope] = Field(default_factory=list)

    @property
    def enabled(self) -> bool:
        return self.summarize_figures or bool(self.correct)

    @property
    def classify_figures(self) -> bool:
        return self.summarize_figures or "figure" in self.correct


class SpreadsheetConfig(BaseModel):
    """How an Excel or CSV file is read. No other file is affected."""

    detect_subtables: bool = False  # several tables on a sheet, cut at its empty rows and columns. Off: one table a sheet.
    include_hidden: bool = False  # hidden sheets, rows and columns too


class ParseConfig(BaseModel):
    """How a document's pages are read. fast: by rules from the PDF's own characters; a scan is refused (no_text).
    standard: the Docling pipeline. agentic: a document VLM reads every page (a page it cannot read falls back to
    Docling). An Excel or CSV file's cells are read as they are, the same in standard and agentic, and refused in fast."""

    mode: ParseMode = "standard"
    spreadsheet: SpreadsheetConfig = SpreadsheetConfig()


class ParseIn(BaseModel):
    retrieval: RetrievalConfig | None = None  # None keeps the document's saved settings
    enhance: EnhanceConfig | None = None
    parsing: ParseConfig | None = None


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    limit: int = Field(10, ge=1, le=50)


class ModelServerOut(BaseModel):
    """The model server behind indexing and search. "unmanaged" when it is run by hand (LEXER_STUDIO_MODELS_MANAGED off)."""

    state: Literal["unmanaged", "down", "starting", "ready", "stopping", "failed"]
    phase: str | None = None  # while starting: starting_container | checking
    eta_s: int = 0  # estimated seconds until ready
    error: str | None = None


class SearchHit(BaseModel):
    chunk_id: str
    kind: ChunkKind
    score: float  # reranker relevance, 0-1
    content: str
    pages: list[int]
    blocks: list[Cite]
    # The chunk set the hit came from, so a search over many sets can say which document: for code, never serialized.
    chunk_set_id: str | None = Field(None, exclude=True)


class SearchOut(BaseModel):
    parse_result_id: str
    chunk_set_id: str
    hits: list[SearchHit]


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class AskCitation(BaseModel):
    passage: int  # the passage's number as the model saw it: 1 is the first of `passages`
    quote: str
    match: Literal["exact", "fuzzy"] | None  # None: not verified against the passage
    blocks: list[Cite]  # where the quote is; empty when it is not verified


class AskOut(BaseModel):
    """An answer from the document's own text. Nothing about the question is stored."""

    parse_result_id: str
    chunk_set_id: str
    status: Literal["verified", "unverified", "not_found"]
    answer: str | None  # None when not_found
    confidence: Literal["high", "low"]  # high: verified, and every cited block's confidence is high
    citations: list[AskCitation]
    passages: list[SearchHit]  # what the model read, in prompt order
    context: Literal["document", "search"]  # the whole document, or the reranked hits for the question
    model: str


class FullResult(BaseModel):
    type: Literal["full"] = "full"
    chunks: list[Chunk]


class Usage(BaseModel):
    num_pages: int
    credits: float | None = None  # no billing in v1


class PageError(BaseModel):
    code: str
    message: str


class PageScores(BaseModel):
    native_text: float | None  # Docling parse_score: quality of the PDF text layer
    layout: float | None
    ocr: float | None


class SheetInfo(BaseModel):
    """A page that is a sheet of an Excel or CSV file. Rows and columns are counted from 1, as in Excel."""

    name: str | None  # None: a CSV file's only sheet
    hidden_rows: list[tuple[int, int]] = []  # left out: the first and last of each run
    hidden_columns: list[tuple[int, int]] = []
    unsaved_formulas: int = 0  # cells left empty: the file holds their formulas and no results


class PageInfo(BaseModel):
    """Lexer Studio extension: per-page facts the block list does not carry."""

    page: int
    # The source document's page (1-indexed): a spread cut in two gives two pages with the same one. None in
    # results made before spreads were cut (SPEC rev 3.5).
    original_page: int | None = None
    width: float  # points, display frame; a sheet's columns and rows, so that a box says which cells it covers
    height: float
    rotation: int  # final /Rotate, including auto-orientation
    text_source: TextSource
    error: PageError | None = None
    scores: PageScores
    text: str | None = None  # fast mode: the whole page as fixed-width text, laid out as printed
    sheet: SheetInfo | None = None  # an Excel or CSV file's sheet


class RunError(BaseModel):
    """An error reported for a whole conversion pass, not for any one page."""

    code: str
    message: str
    stage: PassStage
    pages: list[int]  # [first, last] page of that pass


class PassInfo(BaseModel):
    stage: PassStage
    pages: list[int]  # [first, last]
    full_page_ocr: bool
    tables: bool = True  # whether this pass recognized table structure
    timeout_s: float
    elapsed_s: float
    completed_pages: int
    timed_out: bool
    model: str | None = None  # vlm_parse: the document VLM that read these pages, "<id>@<revision>"


class Processing(BaseModel):
    """How the time budget was spent."""

    mode: ParseMode = "standard"  # the parse mode that made this result (the document's setting can change)
    budget_s: float
    page_count: int
    elapsed_s: float
    preparation_s: float  # ingest, orient, deskew (page images are rendered alongside the passes)
    preliminary_s: float | None = None  # when the preliminary result was ready, if there was one
    server_wait_s: float = 0  # waiting for the model server before the vlm pass, apart from the pass's own time
    tables_turned: int = 0  # tables printed sideways on their page, recognized again with the page turned
    table_text_rebuilt: int = 0  # tables whose text was stored out of reading order, cell text read again by position
    spreads_split: int = 0  # two-page spreads cut into their pages (ingest.split_spreads)
    spreadsheet: SpreadsheetConfig | None = None  # an Excel or CSV file: the switches it was read with
    hidden_sheets: int = 0  # the workbook's hidden sheets that were left out
    passes: list[PassInfo]
    timeout_stage: str | None  # the first pass that ran out of time, e.g. "primary pages 1-206"

    @model_validator(mode="after")
    def _docling_was_called_fast(self) -> "Processing":
        """Until 2026-12-29 "fast" named the Docling pipeline: results stored before then say so."""
        if self.mode == "fast" and any(p.stage != "text" for p in self.passes):
            self.mode = "standard"
        return self


class ParseResponse(BaseModel):
    parse_result_id: str = ""  # set when published: names this immutable result (for citations)
    job_id: str
    duration: float
    result: FullResult
    usage: Usage
    pdf_url: str = ""  # filled in by the API at read time
    studio_link: str = ""
    # Lexer Studio extensions
    document_id: str
    status: Literal["succeeded", "partial"]
    # "preliminary": the base result before VLM enhancement, or a legacy text-first result without table cells.
    phase: Literal["preliminary", "final"] = "final"
    pages: list[PageInfo]
    errors: list[RunError] = []
    processing: Processing | None = None


class ErrorOut(BaseModel):
    code: str
    message: str


class JobOut(BaseModel):
    id: str
    document_id: str
    kind: str
    mode: ParseMode | None = None  # parse jobs: the parse mode they were queued with
    status: str
    attempts: int
    error: ErrorOut | None
    stats: dict | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    # While a parse job is queued or running: what it is doing (queued, preparing, reading, tables, ocr, finishing)
    # and the estimated seconds until its final result (null until it can be estimated). Estimates come from this
    # deployment's recent jobs, and a queued job's include the jobs ahead of it.
    stage: str | None = None
    eta_s: int | None = None
    preliminary_parse_result_id: str | None = None


class DocumentOut(BaseModel):
    id: str
    filename: str
    content_type: str
    size_bytes: int
    page_count: int | None
    created_at: datetime
    job: JobOut | None  # the latest parse job
    retrieval: RetrievalConfig
    enhance: EnhanceConfig
    parsing: ParseConfig
    # When the document is permanently deleted: its first parse's finish plus the retention it was uploaded with.
    # None: it has no retention, or its first parse has not finished yet.
    expires_at: datetime | None = None


class UploadOut(BaseModel):
    document: DocumentOut
    job: JobOut | None  # None when uploaded with parse=false


class DocumentList(BaseModel):
    documents: list[DocumentOut]
    next_cursor: str | None


class SchemaIssueOut(BaseModel):
    path: str  # JSON Pointer into the submitted schema
    keyword: str
    code: str
    message: str


class SchemaSizeOut(BaseModel):
    leaf_fields: int
    properties: int
    object_depth: int
    string_characters: int
    raw_schema_bytes: int


class SchemaFieldOut(BaseModel):
    path: str  # dotted, in schema order; a list is its own entry (type "array"), then its items as `a[].b` or `a[]`
    type: str
    format: str | None
    enum: list | None
    required: bool
    nullable: bool


class ValidateSchemaOut(BaseModel):
    normalized_schema: dict
    schema_hash: str
    compiler_version: int
    size: SchemaSizeOut
    fields: list[SchemaFieldOut]
    warnings: list[SchemaIssueOut]


class ExtractionSummary(BaseModel):
    """One extraction without its values, schema or instructions: ids, status, hashes and counts."""

    extraction_id: str
    job_id: str
    document_id: str
    parse_result_id: str | None  # null until the job resolves the document's first final result
    status: str
    error: ErrorOut | None
    stale: bool  # the document has a final parse result newer than this extraction's
    schema_hash: str
    instructions_hash: str | None
    model: str
    extractor_version: int
    counts: dict | None
    created_at: datetime
    finished_at: datetime | None


class ExtractOut(BaseModel):
    extraction: ExtractionSummary
    job: JobOut
    warnings: list[SchemaIssueOut]
    reused: bool  # an existing extraction answered the request


class ExtractionList(BaseModel):
    extractions: list[ExtractionSummary]
    next_cursor: str | None


class ExtractionOut(BaseModel):
    extraction_id: str
    job_id: str
    document_id: str
    parse_result_id: str | None
    status: str
    error: ErrorOut | None
    stale: bool
    schema_hash: str
    model: str
    extractor_version: int
    # Null until the job has stored its result.
    schema_valid: bool | None
    schema_issues: list[SchemaIssueOut] | None
    result: dict | None  # verified values only
    fields: dict[str, dict] | None  # every leaf by dotted path; context_blocks only with ?expand=context
    lists: dict[str, dict] | None  # per list path: route, tables, columns, items, truncated, error, checks
    usage: dict | None
    processing: dict | None
    job: JobOut
    # Only with ?expand=schema (left out of the JSON otherwise): the schema as submitted, key order kept, and the
    # instructions. Aliased because `schema` shadows a BaseModel attribute.
    submitted_schema: dict | None = Field(None, alias="schema")
    instructions: str | None = None

    model_config = ConfigDict(populate_by_name=True)
