// Browser-side calls go through the /api proxy, which adds the API key on the server.

import type {
  AskOut,
  BatchProcess,
  DocumentInfo,
  ExtractionList,
  ExtractionOut,
  ExtractOut,
  Feature,
  Job,
  JobResult,
  PageCounts,
  ParseMode,
  ParseResponse,
  Conversation,
  ConversationDetail,
  ModelServer,
  MoveTo,
  Notebook,
  NotebookConfig,
  NotebookFile,
  NotebookFilter,
  NotebookSearchOut,
  PostedMessage,
  RetrievalConfig,
  Run,
  SchemaIssue,
  SearchOut,
  Sheet,
  SplitOut,
  SplitSettings,
  SplitSummary,
  SyncPlan,
  TagCount,
  Tags,
  TagValue,
  ValidateSchemaOut,
} from "./types";
import { saveFile } from "./saveFile";

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
    /** The job to wait for, on errors that name one (409 not_indexed). */
    public jobId: string | null = null,
    /** Seconds until the search server is ready, on 503 model_server_starting. */
    public etaS: number | null = null,
    /** Per-path problems, on 400 invalid_schema and unsupported_schema, and (path and message only) invalid_categories. */
    public issues: SchemaIssue[] | null = null,
  ) {
    super(message);
  }
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api/v1${path}`, { cache: "no-store", ...init });
  const body = await res.json().catch(() => null);
  if (!res.ok) throw refusal(res, body);
  return body as T;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any -- the body of an error, whatever it is
const refusal = (res: Response, body: any) =>
  new ApiError(
    res.status,
    body?.error?.code ?? "http_error",
    body?.error?.message ?? res.statusText,
    body?.error?.job_id ?? null,
    body?.error?.eta_s ?? null,
    Array.isArray(body?.error?.issues) ? body.error.issues : null,
  );

/** Files of one published parse result: they never change, whatever later parses do. */
export const resultPageImageUrl = (resultId: string, page: number) => `/api/v1/parse_results/${resultId}/pages/${page}/image`;

export const getParseResult = (id: string) => api<ParseResponse>(`/parse_results/${id}`);

/** A result's tables as sheets; empty when it has none. */
export const getSheets = async (resultId: string) => (await api<{ sheets: Sheet[] }>(`/parse_results/${resultId}/spreadsheet`)).sheets;

/** Saves the Excel file of a parse result, an extraction or an Extract batch, under the name the API gives it. */
export async function saveExcel(of: "parse_results" | "extractions" | "processes", id: string): Promise<void> {
  const res = await fetch(`/api/v1/${of}/${id}/spreadsheet.xlsx`, { cache: "no-store" });
  if (!res.ok) throw refusal(res, await res.json().catch(() => null));
  const [, name] = /filename\*=UTF-8''([^;]+)/.exec(res.headers.get("content-disposition") ?? "") ?? [];
  saveFile(name ? decodeURIComponent(name) : `${id}.xlsx`, await res.blob(), res.headers.get("content-type") ?? "");
}

/** A parse job and what it read, page by page: the JSON tab and its download. */
export const getJobResult = (jobId: string) => api<JobResult>(`/jobs/${jobId}/result`);

export const isActive = (status?: string) => status === "queued" || status === "running";

const STAGES: Record<NonNullable<Job["stage"]>, string> = {
  queued: "Waiting for a worker",
  preparing: "Preparing pages",
  reading: "Reading pages",
  tables: "Reading tables",
  ocr: "Running OCR on hard-to-read pages",
  vlm: "Enhancing results with the VLM",
  finishing: "Finishing",
  starting: "Starting the model server",
  deciding: "Finding where each document starts",
  naming: "Matching documents to categories",
};

/** What an active parse is doing and its estimated time left, e.g. "Reading tables · about 3 min left". */
export function jobProgress(job: Job | null | undefined): string | null {
  if (!job || job.kind !== "parse" || !isActive(job.status)) return null;
  return stageLabel(job.stage ?? (job.status === "queued" ? "queued" : "preparing"), job.eta_s);
}

/** A stage and its estimated time left, as `jobProgress` words them. */
export function stageLabel(stageName: keyof typeof STAGES, etaS?: number | null): string {
  const stage = STAGES[stageName];
  if (etaS == null) return stage;
  const left = etaS < 60 ? "less than a minute left" : `${etaLabel(etaS)} left`;
  return `${stage} · ${left}`;
}

export interface UploadOut {
  document: DocumentInfo;
  job: Job | null;
}

/** Upload without parsing (the user starts the process afterwards). XHR, because fetch has no upload progress. */
export function uploadFile(file: File, onProgress: (percent: number) => void, idempotencyKey?: string): Promise<UploadOut> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/v1/documents?parse=false");
    if (idempotencyKey) xhr.setRequestHeader("Idempotency-Key", idempotencyKey);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(Math.round((e.loaded / e.total) * 100));
    xhr.onload = () => {
      const body = (() => {
        try {
          return JSON.parse(xhr.responseText);
        } catch {
          return null;
        }
      })();
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as UploadOut);
      else reject(new ApiError(xhr.status, body?.error?.code ?? "http_error", body?.error?.message ?? xhr.statusText));
    };
    xhr.onerror = () => reject(new ApiError(0, "network_error", "The upload was interrupted."));
    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}

const postJson = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify(body),
});

export const startBatch = (body: string, idempotencyKey: string) =>
  api<BatchProcess>("/processes", {
    method: "POST",
    headers: { "content-type": "application/json", "idempotency-key": idempotencyKey },
    body,
  });

export const getBatch = (id: string, offset: number, limit: number, signal?: AbortSignal) =>
  api<BatchProcess>(`/processes/${encodeURIComponent(id)}?offset=${offset}&limit=${limit}`, { signal });

export const retryBatchItem = (id: string, itemId: string, failedJobId: string) =>
  api(`/processes/${encodeURIComponent(id)}/items/${encodeURIComponent(itemId)}/retry`, postJson({
    failed_job_id: failedJobId,
  }));

export const batchExportUrl = (id: string) => `/api/v1/processes/${encodeURIComponent(id)}/export`;

/** Start (or re-run) a parse. With `retrieval`, the document's settings are replaced; without, they are kept. */
export const startParse = (docId: string, retrieval?: RetrievalConfig) =>
  api<Job>(`/documents/${docId}/parse`, retrieval ? postJson({ retrieval }) : { method: "POST" });

/** Parse with the given mode; the document's other settings are kept. */
export const parseWithMode = (docId: string, mode: ParseMode) =>
  api<Job>(`/documents/${docId}/parse`, postJson({ parsing: { mode } }));

export const searchDocument = (docId: string, query: string, limit = 10) =>
  api<SearchOut>(`/documents/${docId}/search`, postJson({ query, limit }));

export const askDocument = (docId: string, question: string) =>
  api<AskOut>(`/documents/${docId}/ask`, postJson({ question }));

/**
 * Check a schema with the server's compiler (no inference). A string is JSON text sent as written, so the server
 * sees duplicate keys that parsing would hide; an object is sent as is. 400 invalid_schema and unsupported_schema
 * throw an ApiError whose `issues` list every offending path.
 */
export const validateSchema = (schema: object | string) =>
  api<ValidateSchemaOut>("/extract/validate-schema", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: typeof schema === "string" ? `{"schema":${schema}}` : JSON.stringify({ schema }),
  });

/**
 * Start an extraction (202, or 200 with `reused`). `schemaText` is JSON text sent as written, so key order and
 * duplicate keys reach the server unchanged. 400 carries `issues`; 409 not_final, 422 invalid_request and
 * 503 model_server_unavailable (no VLM configured) are plain ApiErrors.
 */
export const startExtract = (documentId: string, schemaText: string, instructions?: string | null) =>
  api<ExtractOut>("/extract", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body:
      `{"document_id":${JSON.stringify(documentId)},"schema":${schemaText}` +
      (instructions ? `,"instructions":${JSON.stringify(instructions)}` : "") +
      "}",
  });

export const getJob = (jobId: string) => api<Job>(`/jobs/${jobId}`);
/** `expand`: "context" adds each field's context_blocks, "schema" the submitted schema and instructions. */
export const getExtraction = (id: string, expand?: string) =>
  api<ExtractionOut>(`/extractions/${id}${expand ? `?expand=${expand}` : ""}`);
export const listExtractions = (docId: string) => api<ExtractionList>(`/documents/${docId}/extractions`);

/**
 * Split a document into the documents inside it. An identical split that is queued, running or done is returned
 * instead of a new one. A document still parsing is accepted: the split waits for it.
 */
export const startSplit = (documentId: string, settings: SplitSettings) =>
  api<{ split: SplitSummary; job: Job; reused: boolean }>("/split", postJson({ document_id: documentId, ...settings }));
export const getSplit = (id: string) => api<SplitOut>(`/splits/${id}`);
export const movePage = (splitId: string, page: number, to: MoveTo) =>
  api<SplitOut>(`/splits/${splitId}/moves`, postJson({ page, ...to }));
/** Every page back where the split had it. */
export const undoMoves = (splitId: string) => api<SplitOut>(`/splits/${splitId}/moves`, { method: "DELETE" });
/** The document's newest split, or null when it has none. */
export const newestSplit = (docId: string) =>
  api<{ splits: SplitSummary[] }>(`/documents/${docId}/splits?limit=1`).then((l) => l.splits[0] ?? null);

/** The model server behind indexing and search. A warm-up starts it (when it is managed) before anything waits. */
export const getModelServer = () => api<ModelServer>("/model-server");
export const warmModelServer = () => api<ModelServer>("/model-server/warm", { method: "POST" });
/** 420 -> "about 7 min" */
export const etaLabel = (seconds: number) => `about ${Math.max(1, Math.round(seconds / 60))} min`;

export const DEFAULT_RETRIEVAL: RetrievalConfig = { enabled: false, chunking: { mode: "variable", size: 1000 }, table_summaries: false };
export const CHUNK_SIZE = { min: 200, max: 8000, step: 50 };

/** The newest `size` runs of a feature, and whether there are more. The API gives at most 200 at a time. */
export async function listRuns(feature: Feature, size: number): Promise<{ runs: Run[]; more: boolean }> {
  const runs: Run[] = [];
  let cursor: string | null = null;
  do {
    const query = new URLSearchParams({ limit: String(Math.min(200, size - runs.length)), ...(cursor ? { cursor } : {}) });
    const page: { runs: Run[]; next_cursor: string | null } = await api(`/history/${feature}?${query}`);
    runs.push(...page.runs);
    cursor = page.next_cursor;
  } while (cursor && runs.length < size);
  return { runs, more: cursor !== null };
}

/** The pages parsed and extracted this month, where `timeZone` decides when a day begins. */
export const getPageCounts = (timeZone: string) => api<PageCounts>(`/page-counts?${new URLSearchParams({ tz: timeZone })}`);

export const SCOPE_DELETE = "documents:delete";
export const getMe = () => api<{ org_id: string; scopes: string[]; split: boolean }>("/me");

/** Permanently delete a document. Access is revoked when this returns; cleanup continues server-side. */
export async function deleteDocument(docId: string): Promise<void> {
  const res = await fetch(`/api/v1/documents/${docId}`, { method: "DELETE", cache: "no-store" });
  if (res.ok) return;
  const body = await res.json().catch(() => null);
  throw new ApiError(res.status, body?.error?.code ?? "http_error", body?.error?.message ?? res.statusText);
}

// --- Notebooks (rev 4.2). Errors are ApiErrors carrying the backend's `code`.

const patchJson = (body: unknown): RequestInit => ({
  method: "PATCH",
  headers: { "content-type": "application/json" },
  body: JSON.stringify(body),
});

const nb = (id: string) => `/notebooks/${encodeURIComponent(id)}`;

export const createNotebook = (name: string, config: NotebookConfig) =>
  api<Notebook>("/notebooks", postJson({ name, config }));
/** Newest first, 200 a page; pass the previous page's `next_cursor` for the next. */
export const listNotebooks = (cursor?: string | null) =>
  api<{ notebooks: Notebook[]; next_cursor: string | null }>(
    `/notebooks?limit=200${cursor ? `&cursor=${encodeURIComponent(cursor)}` : ""}`,
  );
export const getNotebook = (id: string) => api<Notebook>(nb(id));
/** A name, a config (sections left out keep their values; a changed one re-processes every file), or both. */
export const patchNotebook = (id: string, body: { name?: string; config?: Partial<NotebookConfig> }) =>
  api<Notebook>(nb(id), patchJson(body));
export const deleteNotebook = (id: string) =>
  api<{ id: string; status: string; files_remaining: number }>(nb(id), { method: "DELETE" });

export const listNotebookFiles = (id: string) => api<{ files: NotebookFile[] }>(`${nb(id)}/files`);
export const patchFileTags = (id: string, documentId: string, tags: Tags) =>
  api<{ file: NotebookFile }>(`${nb(id)}/files/${encodeURIComponent(documentId)}`, patchJson({ tags }));
/** Removes the file and its pending replacement (needs `documents:delete`). */
export const deleteNotebookFile = (id: string, documentId: string) =>
  api<unknown>(`${nb(id)}/files/${encodeURIComponent(documentId)}`, { method: "DELETE" });
export const bulkFileTags = (id: string, body: { document_ids: string[]; set?: Tags; unset?: string[] }) =>
  api<{ files: NotebookFile[] }>(`${nb(id)}/files/tags`, postJson(body));
export const getNotebookTags = (id: string) => api<{ tags: TagCount[] }>(`${nb(id)}/tags`);
export const syncPlan = (id: string, files: { path: string; size: number; sha256: string }[]) =>
  api<SyncPlan>(`${nb(id)}/sync-plan`, postJson({ files }));

export interface NotebookUploadOut {
  file: NotebookFile;
  /** 200: the same bytes were already at this path, nothing was queued. */
  unchanged: boolean;
}

/** Add a file at `path`, or replace the one there. XHR, because fetch has no upload progress. */
export function uploadNotebookFile(
  notebookId: string,
  file: File,
  path: string,
  tags: Tags | null,
  onProgress: (percent: number) => void,
): Promise<NotebookUploadOut> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/v1${nb(notebookId)}/files`);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(Math.round((e.loaded / e.total) * 100));
    xhr.onload = () => {
      const body = (() => {
        try {
          return JSON.parse(xhr.responseText);
        } catch {
          return null;
        }
      })();
      if (xhr.status >= 200 && xhr.status < 300) resolve({ file: body.file, unchanged: xhr.status === 200 });
      else reject(new ApiError(xhr.status, body?.error?.code ?? "http_error", body?.error?.message ?? xhr.statusText));
    };
    xhr.onerror = () => reject(new ApiError(0, "network_error", "The upload was interrupted."));
    const form = new FormData();
    form.append("file", file);
    form.append("path", path);
    if (tags) form.append("tags", JSON.stringify(tags));
    xhr.send(form);
  });
}

export const searchNotebook = (
  id: string,
  body: { query: string; document_ids?: string[]; filters?: NotebookFilter[]; limit?: number },
) => api<NotebookSearchOut>(`${nb(id)}/search`, postJson(body));

export const createConversation = (id: string) => api<Conversation>(`${nb(id)}/conversations`, postJson({}));
export const listConversations = (id: string, cursor?: string | null) =>
  api<{ conversations: Conversation[]; next_cursor: string | null }>(
    `${nb(id)}/conversations?limit=200${cursor ? `&cursor=${encodeURIComponent(cursor)}` : ""}`,
  );
export const getConversation = (id: string, conversationId: string) =>
  api<ConversationDetail>(`${nb(id)}/conversations/${encodeURIComponent(conversationId)}`);
export const deleteConversation = (id: string, conversationId: string) =>
  api<null>(`${nb(id)}/conversations/${encodeURIComponent(conversationId)}`, { method: "DELETE" });
/** Ask in a conversation. Synchronous; a failure stores nothing. */
export const postMessage = (
  id: string,
  conversationId: string,
  body: { content: string; document_ids?: string[]; filters?: NotebookFilter[] },
) => api<PostedMessage>(`${nb(id)}/conversations/${encodeURIComponent(conversationId)}/messages`, postJson(body));

/** Tag text as typed: `true` and `false` are booleans, a number written as JavaScript prints it is a number (so
 *  `007`, `1.0` and `1e3` stay text), anything else a string. */
export function parseTagValue(text: string): TagValue {
  const t = text.trim();
  if (t === "true") return true;
  if (t === "false") return false;
  const n = Number(t);
  return t !== "" && String(n) === t && Number.isFinite(n) && (!Number.isInteger(n) || Number.isSafeInteger(n)) ? n : t;
}
