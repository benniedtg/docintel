// Mirrors backend/lexer_studio/schema.py.

export type BlockType =
  | "Title"
  | "Section Header"
  | "Header"
  | "Footer"
  | "Text"
  | "Table"
  | "Figure"
  | "Key Value"
  | "List Item"
  | "Checkbox";

export interface BBox {
  left: number;
  top: number;
  width: number;
  height: number;
  page: number;
  original_page: number;
}

export interface TableCell {
  row: number;
  col: number;
  row_span: number;
  col_span: number;
  text: string;
  is_column_header: boolean;
  is_row_header: boolean;
  bbox: BBox | null;
}

export interface Block {
  id: string;
  type: BlockType;
  content: string;
  bbox: BBox;
  confidence: "high" | "low";
  granular_confidence: { parse_confidence: number | null; extract_confidence: number | null };
  image_url: string | null;
  level: number | null;
  cells: TableCell[] | null;
  /** Tables: how `content` is written. Markdown for simple tables (30 cells or fewer, 4 merged or fewer), else HTML. */
  table_format?: "markdown" | "html" | null;
  font_size: number | null; // estimated, points
  vlm?: {
    scope: EnhanceScope;
    model: string;
    revision: string;
    before: string;
    agreement: number | null;
    mean_logprob: number | null;
  } | null;
  description?: string | null;
  figure_text?: string | null;
  chart?: { columns: string[]; rows: string[][] } | null;
  figure_class?: string | null;
}

export interface PageInfo {
  page: number;
  /** The source document's page; a two-page spread cut in two gives two pages with the same one. Null in older results. */
  original_page: number | null;
  width: number;
  height: number;
  rotation: number;
  text_source: "native" | "ocr" | "mixed" | "none";
  error: { code: string; message: string } | null;
  scores: { native_text: number | null; layout: number | null; ocr: number | null };
}

export interface ParseResponse {
  parse_result_id: string;
  job_id: string;
  duration: number;
  result: { type: "full"; chunks: { content: string; embed: string; blocks: Block[] }[] };
  usage: { num_pages: number; credits: number | null };
  pdf_url: string;
  studio_link: string;
  document_id: string;
  status: "succeeded" | "partial";
  /** "preliminary": base parse while enhancement runs, or a legacy text-first result. */
  phase: "preliminary" | "final";
  pages: PageInfo[];
  /** Which parse mode made this result; absent on older results (fast). */
  processing?: {
    mode?: ParseMode;
    preparation_s?: number;
    passes?: { stage: string; pages: [number, number]; elapsed_s: number; completed_pages: number; timed_out: boolean; model?: string | null }[];
  } | null;
  /** Errors for a whole conversion pass, not tied to one page. */
  errors: { code: string; message: string; stage: "primary" | "tables" | "ocr_fallback" | "vlm"; pages: [number, number] }[];
}

/** GET /v1/jobs/{id}/result. Shown and saved as it is, so only what Studio reads is typed. */
export interface JobResult {
  job: object;
  markdown: { pages: { page_number: number }[] } | null;
  items: { pages: { page_number: number }[] } | null;
}

export type JobStatus = "queued" | "running" | "succeeded" | "partial" | "failed" | "canceled";

export interface Job {
  id: string;
  document_id: string;
  kind: string;
  mode?: ParseMode | null;
  status: JobStatus;
  attempts: number;
  error: { code: string; message: string } | null;
  stats: {
    pages: number;
    duration_s: number;
    seconds_per_page: number;
    blocks: number;
    low_confidence_blocks: number;
    failed_pages: number[];
    /** Set when the result is a copy of an identical file's, not parsed again: that result's id. */
    reused_from?: string;
  } | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  /** While queued or running: what the parse is doing, and the estimated seconds until its final result. */
  stage?: "queued" | "preparing" | "reading" | "tables" | "ocr" | "vlm" | "finishing" | null;
  eta_s?: number | null;
  preliminary_parse_result_id?: string | null;
}

/** Per-document settings for indexing and search. Off: the document is parsed only. */
export interface RetrievalConfig {
  enabled: boolean;
  chunking: { mode: "variable"; size: number }; // size in characters; chunks fall within ±25%
  /** A summary of each table, written by the VLM, in the text search embeds. */
  table_summaries: boolean;
}

export type EnhanceScope = "text" | "table" | "figure";

export interface EnhanceConfig {
  summarize_figures: boolean;
  correct: EnhanceScope[];
}

export type ParseMode = "fast" | "vision";
export interface ParseConfig {
  mode: ParseMode;
}

export type BatchKind = "parse" | "extract";
export type BatchItemStatus = "queued" | "processing" | "succeeded" | "partial" | "failed" | "unavailable";

export interface BatchItem {
  id: string;
  document_id: string | null;
  filename: string | null;
  status: BatchItemStatus;
  stage: string | null;
  parse_result_id: string | null;
  extraction_id: string | null;
  failed_job_id: string | null;
  failed_stage: BatchKind | null;
  error: { code: string; message: string } | null;
}

export interface BatchProcess {
  id: string;
  kind: BatchKind;
  counts: Record<BatchItemStatus, number>;
  items: BatchItem[];
  total: number;
}

/** The model server behind indexing and search. "unmanaged": run by hand, so its state is not known here. */
export interface ModelServer {
  state: "unmanaged" | "down" | "starting" | "ready" | "stopping" | "failed";
  phase: "starting_container" | "checking" | null;
  eta_s: number; // estimated seconds until ready
  error: string | null;
}

export interface DocumentInfo {
  id: string;
  filename: string;
  content_type: string;
  size_bytes: number;
  page_count: number | null;
  created_at: string;
  job: Job | null; // the latest parse job
  retrieval: RetrievalConfig;
  parsing: ParseConfig;
}

/** A document as GET /v1/documents lists it. */
export interface ListedDocument extends DocumentInfo {
  last_process: "parse" | "extract"; // what the document was last run through
}

/** A block a search hit cites, and where to highlight it. Ids and boxes only. */
export interface Cite {
  id: string;
  type: BlockType;
  page: number;
  bbox: BBox;
  rows?: [number, number]; // a split table's part: its first and last row
  cells?: { row: number; col: number; bbox: BBox | null }[]; // a table row hit: that row's cells
}

export interface SearchHit {
  chunk_id: string;
  kind: "chunk" | "table_row" | "figure";
  score: number; // reranker relevance, 0-1
  content: string;
  pages: number[];
  blocks: Cite[];
}

export interface SearchOut {
  parse_result_id: string;
  chunk_set_id: string;
  hits: SearchHit[];
}

/** A quote the answer rests on. `match` null: not found in its passage, so it has no blocks to highlight. */
export interface AskCitation {
  passage: number; // 1 is the first of AskOut.passages
  quote: string;
  match: "exact" | "fuzzy" | null;
  blocks: Cite[];
}

/** An answer from the document's own text. "unverified": some quote was not found in its passage. */
export interface AskOut {
  parse_result_id: string;
  chunk_set_id: string;
  status: "verified" | "unverified" | "not_found";
  answer: string | null; // null when not_found
  confidence: "high" | "low";
  citations: AskCitation[];
  passages: SearchHit[]; // what the model read, in prompt order
  context: "document" | "search";
  model: string;
}

// --- Field extraction (M3). Mirrors the extract models in backend/lexer_studio/schema.py and the field records written
// by backend/lexer_studio/extract/verify.py.

/** A problem (error) or note (warning) about one place in a submitted schema. */
export interface SchemaIssue {
  path: string; // JSON Pointer into the submitted schema; "" is the root
  keyword: string;
  code: string; // errors: invalid_schema | unsupported_schema; warnings: default_not_applied
  message: string;
}

export interface SchemaSize {
  leaf_fields: number;
  properties: number;
  object_depth: number;
  string_characters: number;
  raw_schema_bytes: number;
}

export interface SchemaField {
  path: string; // dotted, in schema order; a list is its own entry (type "array"), then its items as `a[].b` or `a[]`
  type: "string" | "number" | "integer" | "boolean" | "array";
  format: "date" | null;
  enum: (string | number | boolean | null)[] | null; // holds null when the field is nullable
  required: boolean;
  nullable: boolean;
}

/** POST /v1/extract/validate-schema: the schema's normalized form and what it expands to. */
export interface ValidateSchemaOut {
  normalized_schema: Record<string, unknown>;
  schema_hash: string;
  compiler_version: number;
  size: SchemaSize;
  fields: SchemaField[];
  warnings: SchemaIssue[];
}

export type ExtractionStatus = "queued" | "running" | "succeeded" | "partial" | "failed";
export type FieldStatus = "verified" | "unverified" | "not_found" | "error";

/** One extraction without its values, schema or instructions. */
export interface ExtractionSummary {
  extraction_id: string;
  job_id: string;
  document_id: string;
  parse_result_id: string | null; // null until the job resolves the document's first final result
  status: ExtractionStatus | string;
  error: { code: string; message: string } | null;
  stale: boolean; // the document has a final parse result newer than this extraction's
  schema_hash: string;
  instructions_hash: string | null;
  model: string;
  extractor_version: number;
  counts: Record<string, unknown> | null;
  created_at: string;
  finished_at: string | null;
}

/** POST /v1/extract: 202. `reused`: an existing extraction answered the request. */
export interface ExtractOut {
  extraction: ExtractionSummary;
  job: Job;
  warnings: SchemaIssue[];
  reused: boolean;
}

export interface ExtractionList {
  extractions: ExtractionSummary[];
  next_cursor: string | null;
}

/** A quote a field's value was read from. `match` null: the quote was not found, so the item has no verified place. */
export interface ExtractEvidence {
  block_id: string;
  row: number | null; // a table row, numbered as in the block's cells
  type: BlockType | null;
  quote: string;
  match: "exact" | "fuzzy" | null;
  value_check: "match" | "mismatch" | "n/a"; // whether the value is in the quote; n/a: a plain string, not checkable
  bbox: BBox | null;
  cell: { row: number; col: number; bbox: BBox | null } | null;
}

/** One leaf of the schema, by dotted path, in ExtractionOut.fields. */
export interface ExtractField {
  value: string | number | boolean | null;
  status: FieldStatus;
  confidence: "high" | "low";
  granular_confidence: {
    parse_confidence: number | null;
    extract_confidence: number | null;
    weakest: "parse" | "extract" | null;
  };
  evidence: ExtractEvidence[];
  context_blocks: string[]; // what the model saw; empty unless the request had ?expand=context
  repaired: boolean;
  error: { code: string; message: string } | null; // status "error": truncated | invalid_reply
  signals: Record<string, number | null> | null;
  derived?: { sum_of: string }; // filled by code: the list's sum, as printed in the document (x-lexer-studio-sum)
  inferred?: boolean; // not printed: inferred from the cited lines, as the schema allows (x-lexer-studio-infer)
}

/** A sum a number field declared over a list's item values (`x-lexer-studio-sum`). */
export interface ListCheck {
  field: string;
  sum_of: string; // the list leaf summed, e.g. "line_items[].amount"
  value: number | null;
  sum: number | null;
  status: "passed" | "failed" | "incomplete";
}

/** One list (array) of the schema, by its path, in ExtractionOut.lists. Column keys are relative to the item. */
export interface ListRecord {
  route: "table" | "text";
  tables: string[];
  columns: Record<string, Record<string, number | null>>; // table id -> item key -> column index
  items: number;
  truncated: boolean;
  error: { code: string; message: string } | null;
  checks: ListCheck[];
  // items left out because their amount is the total of the others and printed as a total (runs before version 6: none)
  removed?: { index: number; reason: "total_row"; item: Record<string, string | number | boolean | null> }[];
}

export interface ExtractionOut {
  extraction_id: string;
  job_id: string;
  document_id: string;
  parse_result_id: string | null;
  status: ExtractionStatus | string;
  error: { code: string; message: string } | null;
  stale: boolean;
  schema_hash: string;
  model: string;
  extractor_version: number;
  schema_valid: boolean | null; // null until the job has stored its result
  schema_issues: SchemaIssue[] | null;
  result: Record<string, unknown> | null; // verified values only
  fields: Record<string, ExtractField> | null;
  lists: Record<string, ListRecord> | null; // null while running
  usage: Record<string, unknown> | null;
  processing: Record<string, unknown> | null;
  job: Job;
  /** Only with ?expand=schema: the schema as submitted, and the instructions. */
  schema?: Record<string, unknown> | null;
  instructions?: string | null;
}

// --- Notebooks (rev 4.2). Mirrors the notebook routes at the end of backend/lexer_studio/api.py, notebooks.py and chat.py.

export interface NotebookConfig {
  parsing: ParseConfig;
  enhance: EnhanceConfig;
  retrieval: { chunking: { mode: "variable"; size: number }; table_summaries: boolean };
}

export type FileStatus = "queued" | "parsing" | "indexing" | "ready" | "updating" | "failed";
export type FileCounts = Record<FileStatus, number>;

export interface Notebook {
  id: string;
  name: string;
  config: NotebookConfig;
  config_version: number;
  created_at: string;
  updated_at: string;
  file_counts: FileCounts;
}

export type TagValue = string | number | boolean;
export type Tags = Record<string, TagValue>;

export interface NotebookFile {
  document_id: string;
  path: string;
  filename: string;
  title: string;
  file: { type: string; pages: number | null; uploaded_at: string; mode: ParseMode };
  tags: Tags;
  status: FileStatus;
  job_id: string | null;
  error_code: string | null;
  stage: NonNullable<Job["stage"]> | null;
  eta_s: number | null;
  /** The file still serves, but its newer version or configuration failed. */
  update_error: { document_id: string; job_id: string; error_code: string | null } | null;
  /** A pending replacement of this file's bytes. `status` is the replacement's own file status. */
  replacement: { document_id: string; status: string; job_id: string; error_code: string | null } | null;
}

export interface TagCount {
  key: string;
  values: { value: TagValue; files: number }[];
}

export interface NotebookFilter {
  field: string; // "tags.<key>" or "file.path" | "file.type" | "file.pages" | "file.uploaded_at" | "file.mode" | "file.title"
  op: "eq" | "ne" | "gt" | "gte" | "lt" | "lte" | "in" | "nin" | "prefix";
  value: TagValue | TagValue[];
}

export interface SyncPlan {
  upload: string[];
  unchanged: string[];
  missing: string[];
}

export interface NotebookScope {
  files: number;
  ready: number;
}

export interface NotebookHit extends SearchHit {
  document_id: string;
  filename: string;
  path: string;
  title: string;
}

export interface NotebookSearchOut {
  scope: NotebookScope;
  hits: NotebookHit[];
}

export interface Conversation {
  id: string;
  notebook_id: string;
  title: string | null;
  message_count: number;
  created_at: string;
  updated_at: string;
}

/** A quote an answer rests on. `removed`: its document was replaced or removed since. */
export interface ChatCitation {
  passage: number;
  quote: string;
  match: "exact" | "fuzzy" | null;
  document_id: string | null;
  parse_result_id: string | null;
  chunk_set_id: string | null;
  blocks: Cite[];
  removed: boolean;
}

export interface ChatMessage {
  id: string;
  position: number;
  role: "user" | "assistant";
  content: string | null; // an assistant message that is not_found has none
  document_ids: string[] | null;
  filters: NotebookFilter[] | null;
  citations: ChatCitation[] | null;
  status: "verified" | "unverified" | "not_found" | null;
  confidence: "high" | "low" | null;
  created_at: string;
}

export interface ConversationDetail extends Conversation {
  messages: ChatMessage[];
}

/** The stored answer, plus what was asked and searched. */
export interface PostedMessage extends ChatMessage {
  question: string;
  passages: NotebookHit[];
  scope: NotebookScope;
}
