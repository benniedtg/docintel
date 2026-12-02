// Mirrors backend/docintel/schema.py.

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
  /** Errors for a whole conversion pass, not tied to one page. */
  errors: { code: string; message: string; stage: "primary" | "tables" | "ocr_fallback" | "vlm"; pages: [number, number] }[];
}

export type JobStatus = "queued" | "running" | "succeeded" | "partial" | "failed" | "canceled";

export interface Job {
  id: string;
  document_id: string;
  kind: string;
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
  enhance?: EnhanceConfig;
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
