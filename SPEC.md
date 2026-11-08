# docintel v1 — Product & Technical Spec

Status: rev 3.2 · 2026-11-06 · M2a approved 2026-11-03 and built; M2b still a draft · `docintel` is the working name.

Rev 3: M2 becomes chunking and search (M2a) plus handwriting and VLM reading (M2b), with open-weight
models on a GPU model server. The former M2–M5 become M3–M6. Research behind it:
`docs/research-m2-rag.md`.

Rev 3.1: M2a as built. Retrieval settings are per document and off by default; each model has its own
server URL; index entries store the boxes they cite; chunk sets record their mode and embedding model;
`409 not_indexed` names the job to wait for. §3, §4, §5 (M2a), §7 and §8 are updated.

Rev 3.2: the model server can run on demand (managed mode): a supervisor creates its GPU pod when indexing or
search needs it and deletes it when idle. §3, §5 (M2a search), §7 and §8 are updated.

**Delivery:** milestone by milestone. Each milestone ends with a demo and a
checklist report against its Definition of Done; the next milestone starts only
after approval.

## 1. Product

A multi-tenant SaaS (API + web Studio) that turns PDFs and scanned images into
structured, cited data. Every value it returns traces back to a page and a
bounding box in the source document, so a person can check it in one click.

**v1 scope (built in this order):**

| # | Milestone | Outcome |
|---|---|---|
| M1 | Upload → Parse → Inspect | Layout blocks, text, tables (Markdown or HTML by complexity) with bboxes; Studio viewer with source highlights |
| M2a | Chunk and search one document | Section-aware chunks; hybrid search (vectors + keywords + reranker) inside a document; every hit cites blocks and boxes |
| M2b | Handwriting and VLM reading | Handwritten lines read whole by an open VLM, scored and flagged for review; figures described and searchable |
| M3 | Extract scalar fields with evidence | JSON Schema in → values + evidence (block, quote, bbox) out |
| M4 | Extract tables and repeated records | Arrays of objects (line items, transactions), multi-page tables |
| M5 | Split packets, export page groups | Page ranges per document type; per-group PDF / ZIP export |
| M6 | Targeted review from measured failures | Eval harness drives VLM re-checks and a human review queue |

**Not in v1:** Edit (form filling, PDF/DOCX modification), workflow builder,
webhooks, Office formats with layout geometry (DOCX/PPTX/XLSX), search across an
organization's documents (after M2a, not yet scheduled), billing/metering, SSO,
on-prem deployment.

## 2. Users and flows

- **Developer (API):** upload → receive `job_id` → poll → fetch JSON result.
- **Analyst (Studio):** upload → watch status → inspect blocks against the page
  → (M2a) search the document and jump to the cited blocks → (M2b) check
  flagged handwriting against its crop → (M3+) define a schema, review values
  with highlighted evidence → (M5) export split groups → (M6) work the review
  queue.

## 3. Architecture

```
flowchart TB
    Studio["Studio — Next.js"]
    API["API — FastAPI"]
    DB[("PostgreSQL — metadata and job queue")]
    Storage[("Object storage — local dev / S3-compatible prod")]
    Worker["Python workers — models loaded in memory"]
    Models["Model server — vLLM on a 24 GB GPU, M2a onward"]

    Studio -->|"/api/* rewrite proxy: upload, poll, fetch"| API
    API -->|"Status, results, page images"| Studio

    API -->|"Insert document + job in one transaction"| DB
    API -->|"Read metadata, jobs and status"| DB
    API -->|"Store original; read results and page images"| Storage

    Worker -->|"Claim jobs: SKIP LOCKED"| DB
    DB -->|"Claimed job and document metadata"| Worker
    Worker -->|"Renew lease; update status, timings and errors"| DB

    Worker -->|"Read source; write page PNGs and result.json"| Storage
    Worker <-->|"Embed chunks; read handwriting and figures; extract, split, re-check (M3+)"| Models
    API <-->|"Embed and rerank search queries"| Models
```

- **API and workers are separate processes.** Workers hold ML models in memory
  and scale independently; the API never runs inference.
- **Embedding, reranking and VLM models run on a separate model server**
  (vLLM, OpenAI-compatible HTTP). vLLM serves one model per process, so each
  model has its own URL: `DOCINTEL_EMBEDDING_URL` and `DOCINTEL_RERANKER_URL`
  (M2b adds `DOCINTEL_VLM_URL`), with one key, `DOCINTEL_MODEL_API_KEY` (vLLM
  `--api-key`). The worker stays CPU-only; the API calls the server for search
  queries but loads no model. The server keeps request logging off, so no prompt
  text or image reaches its logs, and it stores no document text on disk. In
  development it is reached through an SSH tunnel (`docs/model-server.md`).
- **The model server runs on demand when a RunPod API key is set** (managed
  mode, `docs/model-server.md`). One supervisor per database
  (`docintel models-supervisor`) creates a Secure Cloud pod on the model volume
  when something needs the models:
  - an index job queued or running;
  - a parse queued or running for a document with retrieval on;
  - a search, or retrieval turned on in Studio (each wants the server for 5
    minutes).

  It deletes the pod after 5 minutes without demand, and when it exits; a pod
  is deleted rather than stopped, since a stopped pod can lose its GPU. While
  the server starts (several minutes), index jobs wait queued without spending
  attempts, and search answers `503 model_server_starting` with an estimate. A
  watchdog on the pod removes it when the supervisor's heartbeat stops for 7
  minutes. Every pod must present the SSH host key pinned on the supervisor's
  machine. Without a RunPod key the server is run by hand, as before.
- **Job queue = Postgres table.** `FOR UPDATE SKIP LOCKED` claim, a lease
  (`locked_until`, 60 s) renewed by a worker heartbeat every 20 s, so crashed
  jobs are re-claimed within a minute whatever the document size; max 3 attempts.
  Renewal and completion are fenced on the attempt number and an unexpired lease. One less
  service than Redis, and enqueue is transactional with the document insert.
  Move to a dedicated broker only if throughput measurements require it.
- **Results live in object storage** (`result.json`); Postgres holds status,
  counts, timings, errors, and anything we query on.
- **Parse results are immutable.** Each attempt writes `result.json`,
  `normalized.pdf` and `pages/` under its own prefix
  (`documents/{doc}/parses/{job}/attempt-{n}/`, files created exclusively). Only
  the attempt that still owns the job publishes: one transaction records a
  `parse_results` row (its `parse_result_id`) and moves
  `documents.latest_parse_result_id`. A stale attempt leaves an unreferenced
  prefix for cleanup and never overwrites anything. Citations name
  `(parse_result_id, block id)`, so they keep resolving after re-parses.
- **Text first, then tables.** Table structure recognition (TableFormer) is most
  of a long report's parse time (97% of it on a 248-page annual report's
  financial statements), and its cost grows with each table's cell count. For
  documents of 10 pages or more, pages with native text are first converted
  without it, and the attempt publishes a *preliminary* result
  (`preliminary.json`, a `parse_results` row with `phase = preliminary`): every
  page's text, layout and block ids, with tables as plain text and no cells. A
  tables pass then redoes the pages with tables, and the final result replaces
  it. Both share the attempt's page images and PDF; blocks keep their ids and
  boxes. The preliminary result becomes the document's latest only if it has no
  result yet, so a re-parse keeps showing the previous complete one. Image-only
  pages are OCR-bound and get their tables in the first pass. The extra pass costs
  about the time of that first pass (text and layout, no tables).
- **Faster table structure is measured before it ships.** `backend/tools/compare_tables.py`
  compares TableFormer FAST and grid rebuilding from the PDF's word positions
  (`docintel/parse/grid.py`, a prototype the pipeline does not use) against ACCURATE on a
  stored result, with a side-by-side HTML report.
- **One processing deadline per job.** It is set when processing first starts
  (`jobs.started_at`; queue time never counts) and persisted with the budget
  (`jobs.budget_s`, `deadline_at`) once the page count is known. Recovery
  attempts inherit what is left. An explicit re-parse is a new job with a new
  budget.

### Document deletion

Permanent and irreversible. `DELETE /v1/documents/{id}` revokes access in one transaction:
the document becomes `deleting` (every normal route returns 404 and the lists skip it), its
queued and running jobs are canceled, and a `deletions` record plus a ledger line are written.
A janitor (`docintel janitor`) then advances the record:

1. **stopping_writers**: the conversion runs in the worker's converter process, the only writer
   of attempt artifacts. The worker's heartbeat sees the cancellation, kills that process, reaps
   it and records `writer_stopped_at`. The janitor waits for that, or for proof on this host that
   the process is gone (pid plus start time). An expired lease is not proof.
2. **purging_objects**: the document's folder is renamed into `trash/{deletion}` and a tombstone
   file takes its place, so no late writer can create anything there again. Every file found
   under the trash is deleted (any layout, including pre-immutability files), then a final
   sweep checks.
3. **purging_database**: results, jobs and the document row (and future per-document content
   rows) are deleted in one transaction.
4. **waiting_for_retention**: completes only once retained copies are gone. Backups follow
   `DOCINTEL_BACKUP_RETENTION` (`unknown` by default, so nothing is reported complete until a
   finite window is declared; `none`; or days). Hosted model providers follow their documented
   retention. Status stays `awaiting_retention` with `retained_until` (or null when unknown) and
   is revisited at `next_check_at`.

Failures leave the document inaccessible and the record `failed`; a repeat DELETE retries from
the stored stage. The ledger (`DOCINTEL_DELETION_LEDGER`) lives outside the database and storage.
At startup of the API, worker and janitor (or `docintel apply-deletion-ledger` after a restore),
anything a restore brought back is deleted again before it is served. Responses send
`Cache-Control: no-store`. Logs carry ids only.

Studio asks once ("This cannot be undone. The document becomes unavailable immediately."), then
returns to the document list. Receipts and the activity list are operator-facing JSON
(`GET /v1/deletions`, `/v1/deletions/{id}`); Studio doesn't show them.

## 4. M1 parse pipeline

| Stage | What happens | Component |
|---|---|---|
| 1. Ingest | Validate by magic bytes; PDF passes through; PNG/JPEG/TIFF (multi-page) → image-only PDF; reject encrypted/corrupt files with a clear error | Pillow, pypdfium2 |
| 1b. Orientation | Before layout, each page's `/Rotate` is set so it displays upright: from the direction of its native text (including text drawn sideways on a page without `/Rotate`, as landscape tables often are), or for image-only pages scanned at 90/180/270°, from Tesseract OSD | pypdfium2, Tesseract OSD (Apache-2.0) |
| 2. Render | Page images (WebP) at 2× (144 DPI) for Studio and later VLM crops, written in a background thread while Docling runs | pypdfium2 |
| 3. Layout | CV detector over page images: title, headers, text, lists, tables, figures, captions, headers/footers, formulas, key-value, checkboxes | Docling layout model `docling-layout-heron` (RT-DETRv2) |
| 4. Text | Native PDF text preserved; OCR only on bitmap regions and scanned pages | docling-parse + RapidOCR (PP-OCR via ONNX Runtime) |
| 4b. Text quality gate | Docling scores each page's native text (`parse_score`: garbage glyphs, `�`, fragmented words). Pages graded POOR (< 0.5) are re-parsed with full-page OCR; every other page keeps native text. Dot leaders on table-of-contents lines (entry, leaders, page number) are removed before grading: some fonts draw them as glyphs with no Unicode mapping, read as `�`, which would send a contents page to OCR | Docling `ConfidenceReport` + forced-OCR pass on those page ranges |
| 5. Tables | Localized vision model trained on table structure: rows, columns, row/column spans, multi-level and row headers, borderless grids → cells. Each table's `content` is Markdown when simple (30 cells or fewer and 4 merged cells or fewer; merged cells flattened) and HTML otherwise (spans kept); `table_format` says which, and `cells` always carries the full structure. In its own pass after a preliminary result for long documents (above). Before recognition, a table's box is grown to the whole text lines it cuts through (the layout model's box sometimes ends inside the last row) | TableFormer (ACCURATE mode); Docling's Markdown and HTML table export |
| 5b. Sideways and scrambled tables | A table printed sideways on an upright page (its text runs another way than the page's, as wide tables often do) is recognized again on a copy of the page turned to face it, so the table image, text boxes and reading direction agree, and its cells are mapped back onto the page. Some PDFs store each line as short glyph runs, last run first ("ngiongO" for "Ongoing"); Docling joins them in stored order. A table where most cells read differently from their characters in position order, and every turned table, gets each cell's text rebuilt from the PDF's characters by position (only characters running the way the table was recognized, overprints once; never by reversing strings; not for right-to-left scripts or OCR'd text). Counted in `processing.tables_turned` / `table_text_rebuilt`. Each table checked scores the share of its text read in reading order and direction (cells agreeing with a positional reading; text cells running the way it was recognized), which caps its block's `parse_confidence`: layout and page-text scores alone rated scrambled tables 0.98 | `docintel.parse.sideways`, pdfium characters |
| 6. Structure | Reading order, heading hierarchy (PDF bookmarks, numbering, font style), caption linking | Docling reading order + heading hierarchy |
| 7. Output | Normalize into our own `ParseResult` model (below) — the contract Extract/Split build on; Docling types never leak past the adapter | `docintel.parse` |

Per-page scores (native text, layout, OCR) and each block's `parse_confidence` are
kept in the result; M6 uses them to decide what to re-check.

### ParseResult (stable public contract)

`GET /v1/documents/{id}/parse` and `GET /v1/parse_results/{id}` return this
(`docintel.schema.ParseResponse`). All blocks sit in one chunk, which keeps this contract stable; M2a's
chunks come from `GET /v1/parse_results/{id}/chunks`.
Extract cites `(parse_result_id, block id)`.

```jsonc
{
  "parse_result_id": "pr_…",                            // this immutable result
  "job_id": "job_…",
  "document_id": "doc_…",
  "status": "succeeded" | "partial",                    // partial: some pages failed, see pages[].error
  "phase": "final" | "preliminary",                     // preliminary: tables as plain text, no cells yet
  "duration": 41.2,                                     // seconds
  "usage": { "num_pages": 12, "credits": null },        // no billing in v1
  "pdf_url": "…/v1/parse_results/pr_…/pdf",             // processed (upright) PDF; set at read time
  "studio_link": "…/documents/doc_…",
  "result": {
    "type": "full",
    "chunks": [ {
      "content": "# Title\n\n…",                         // whole document as Markdown, tables as their content
      "embed": "…",                                     // same as content in v1
      "enriched": null, "enrichment_success": false,
      "blocks": [                                       // reading order, page by page
        { "id": "p1-b3",                                // page and position; stable within this result
          "type": "Title|Section Header|Header|Footer|Text|Table|Figure|Key Value|List Item|Checkbox",
          "content": "…",                               // text; Table: Markdown or HTML; Figure: its caption; Checkbox: "[x] …"
          "bbox": { "left": 0.08, "top": 0.12, "width": 0.84, "height": 0.05,   // 0–1, top-left, display frame
                    "page": 1, "original_page": 1 },
          "confidence": "high" | "low",                 // high: parse_confidence ≥ 0.8
          "granular_confidence": { "parse_confidence": 0.97, "extract_confidence": null },
          "level": 2,                                   // Section Header only, 1 = top
          "font_size": 10.5,                            // points; text blocks only
          "table_format": "markdown" | "html",          // Table only; null until structure is recognized
          "cells": [ { "row": 0, "col": 0, "row_span": 1, "col_span": 2,   // Table only; null until recognized
                       "text": "Revenue", "is_column_header": true, "is_row_header": false,
                       "bbox": { … } } ],
          "image_url": null }                           // reserved, always null in v1
      ] } ] },
  "pages": [
    { "page": 1, "width": 612, "height": 792,           // points, display frame (after rotation)
      "rotation": 0,                                    // final /Rotate, including auto-orientation
      "text_source": "native" | "ocr" | "mixed" | "none",
      "error": null,                                    // {code, message} if this page failed
      "scores": { "native_text": 0.98, "layout": 0.91, "ocr": null } }
  ],
  "errors": [                                           // errors of a whole pass, not of one page
    { "code": "timeout", "message": "…", "stage": "primary|tables|ocr_fallback", "pages": [1, 206] } ],
  "processing": {                                       // how the time budget was spent
    "budget_s": 1360, "page_count": 248, "elapsed_s": 435, "preparation_s": 6.1, "preliminary_s": 120.4,
    "tables_turned": 1, "table_text_rebuilt": 3,
    "passes": [ { "stage": "primary", "pages": [1, 248], "full_page_ocr": false, "tables": false,
                  "timeout_s": 1300, "elapsed_s": 110, "completed_pages": 248, "timed_out": false } ],
    "timeout_stage": null }
}
```

- Caption, footnote, formula and code regions are `Text` blocks.
- `parse_confidence` is the weakest of the layout region's confidence, its OCR
  confidence (or the page's native-text score), and for a table its table check
  (stage 5b). It is null when the block has no layout region.
- A table continued over several pages is one block per page; M4 stitches them.
- Devices, peak memory and seconds per page are in the job's `stats`, not here.

### Failure reporting

Job status: `queued · running · succeeded · partial · failed`. Every failure
carries `{code, message}`, shown as-is in Studio and the API.

| Code | When |
|---|---|
| `unsupported_type` · `file_too_large` · `too_many_pages` | rejected at upload (HTTP 4xx, no job created) |
| `encrypted` · `corrupt` | file can't be opened by the worker |
| `timeout` | time budget exceeded: `min(max_timeout_s, startup_budget_s + per_page_budget_s × pages)`, defaults 120 s + 5 s/page, max 3600 s, for the whole job and for each conversion pass (capped by what is left). Per page inside a `partial` result when the engine names the page; pages that finished are kept |
| `incomplete` | per page, inside a `partial` result: the page did not finish and the engine gave no page-specific cause; the run-level error is in the response's `errors` |
| `page_failed` | per page, inside a `partial` result |
| `worker_lost` | lease expired on every attempt (worker crashed repeatedly) |
| `internal` | anything unexpected; the message is logged with `job_id` |

### M1 Definition of Done

| Criterion | How it is verified |
|---|---|
| Supported files upload and survive a worker restart | Automated: upload PDF, PNG, JPEG, multi-page TIFF; `kill -9` the worker mid-parse; restart; the job is re-claimed after its lease and succeeds. Source file and DB row exist before the job is enqueued |
| Digital, scanned, mixed, rotated, and table-heavy fixtures produce inspectable results | Fixture set (below) runs end to end; each opens in Studio with blocks, tables and page images |
| Source highlights align with page images | Automated: generated fixtures have known text positions; block bboxes must match them (IoU ≥ 0.8), including rotated pages. Plus a visual check of Studio screenshots for each fixture |
| Organization isolation is tested | Automated: two orgs; org B's key gets `404` on org A's documents, jobs, parse results, page images and files, and `GET /documents` lists only its own |
| Memory and speed measured on the intended worker | `bench` script reports peak RSS and seconds/page per fixture type; run on the target worker host (see §11.4). Local Mac numbers are reported too, but only as a proxy |
| Failed or incomplete processing is clearly reported | Automated: encrypted, corrupt, oversize, wrong-type and timeout cases each yield the right code; a document with one bad page returns `partial` with that page flagged; Studio shows the status and message |

**Fixture set** (generated in-repo, so ground truth is known):

- **digital:** multi-column text, headings, lists, footer page numbers
- **scanned:** the digital fixture rasterized at 200 DPI with noise; image-only PDF, PNG, JPEG, TIFF
- **mixed:** digital pages + scanned pages + a digital page with an embedded scanned region
- **rotated:** `/Rotate` 90 and 270 pages; scans rotated 90, 180 and 270; a scan with ~3° skew
- **table-heavy:** merged multi-level headers, borderless table, row headers, a table continuing across pages
- **broken text layer:** native text with garbage glyphs, which must trigger the OCR quality gate

## 5. M2–M6 design (each detailed before its milestone)

### M2a — Chunk and search one document

**Retrieval settings** are per document: `documents.retrieval` = `{enabled, chunking: {mode, size}}`,
by default `{enabled: false, chunking: {mode: "variable", size: 1000}}`. They are set with the upload
(`retrieval` form field, JSON) or the parse request (`{retrieval}` body); a re-parse without a body keeps
them. `size` is 200–8,000 characters. `variable` is the only mode so far (Studio lists `page`, `section`
and `block` as coming soon). With retrieval off a document is parsed only: no index job, `docintel
reindex` skips it, and search returns `409 retrieval_disabled`.

**Chunking** (`variable` mode) is a deterministic function of a final ParseResult and `chunk_size`, the
document's `chunking.size`, counted in characters of a chunk's `content`. At the default 1,000, chunks
fall between 750 and 1,250 characters (±25%), except where a rule below can't reach that range (a
document, or a unit kept together, smaller or larger than it).

1. **Group by structure.** A new group starts at each `Title` and `Section Header`.
2. **Keep together.** A header stays with the block after it, a figure with its caption, and
   consecutive list items with each other.
3. **Split oversized groups** (over 1.25 × `chunk_size`) at the largest vertical gap between
   consecutive blocks; a page break or a column change counts as the largest gap. Repeat until each
   part fits. A single text block that is still too long is split at sentence ends.
4. **Split oversized tables** between rows, never inside a row. Header rows repeat in every part,
   and each part keeps its cells and their boxes.
5. **Merge undersized groups** (under 0.75 × `chunk_size`) with the next group in reading order
   while the result stays within the maximum; the last group merges backward.
6. Page breaks are not boundaries. A table continued across pages stays one block per page
   (stitching is M4).

Each chunk keeps the ordered ids of all its blocks, its pages and, for a table part, its row range.

- `content`: Markdown, each table as its block content (Markdown or HTML).
- `embed`: the heading path ("Annual report › Appendix › Table 3") plus the text; a table as its
  caption, column headers and row records rather than markup.
- `Header`, `Footer` and page-number blocks stay in the chunk's block list but are left out of
  `content` and `embed`.

**Index entries.** One per chunk (`kind = chunk`), plus one per table row (`kind = table_row`:
"Table title — Column: value; Column: value", citing the table block and the row's cells) for exact
lookups. M2b adds `kind = figure`.

**Indexing** is a job of kind `index`, enqueued in the transaction that publishes a final parse
result when retrieval is on and `DOCINTEL_EMBEDDING_URL` is set (and by `docintel reindex` for
documents parsed before either). A worker builds the chunk set for the document's settings, embeds
each entry's `embed` text through the model server (Qwen3-Embedding-0.6B, 1,024 dimensions), and
writes the rows in one transaction. A chunk set is immutable, like the parse result it comes from,
and records its mode, size and embedding model with its revision: a set made with another model
counts as missing. Each entry also stores the ids and boxes it cites (`cites`: block id, type, page,
bbox; a table part's rows; a table row's cells), never text, so search reads no `result.json` and the
API caches no content that could outlive a deletion. Preliminary results are not indexed. When the
model server is unreachable the job retries after 30 s and 120 s, then fails with
`model_server_unavailable`.

**Search** (`POST /v1/documents/{id}/search`) runs over the chunk set for the document's settings of
its latest final parse result:

1. Embed the query through the model server, with the embedding model's query instruction.
2. Take the top 50 by exact cosine distance and the top 50 by Postgres full-text rank
   (`websearch_to_tsquery`, `english` configuration), both filtered by `org_id` and the chunk set.
   One document has at most a few thousand rows, so exact distance is fast and needs no approximate
   index; HNSW waits for cross-document search.
3. Fuse the two lists with Reciprocal Rank Fusion (score = Σ 1/(60 + rank)).
4. Rerank the top 30 with Qwen3-Reranker-0.6B on the model server.
5. Return the top `limit` (default 10, at most 50). Each hit carries its chunk content, score,
   `parse_result_id` and cited blocks (id, type, page, bbox); a `table_row` hit cites the row's cells.

Without that chunk set, search returns `409 not_indexed` with `job_id`: the queued or running job to
wait for (parse or index), or `null` when none is pending (indexing failed or never ran; a re-parse
indexes the document). With retrieval off it returns `409 retrieval_disabled`. If the model server is
unreachable or not configured, search returns `503 model_server_unavailable`. In managed mode (§3), a
search of a document that is indexed, or has indexing pending, asks for the server; while it is not
ready, search returns `503 model_server_starting` with `eta_s`, the estimated seconds until it is. A
server that failed to start gives `503 model_server_unavailable` with the reason. In M2a, parsing never depends on the model server.

**Studio:** after files are uploaded, a Configuration panel on the right of the documents page holds
the retrieval switch (off by default) and Chunking (mode; size in characters, with its ±25% range);
they apply to those files when their parse starts. The document viewer has a Search tab: a search box
and the hits (kind, pages, score, snippet). Selecting a hit scrolls to its page and highlights the
cited blocks, and for a table row its cells.

**Deletion:** chunk sets and chunks register in `deletion.PURGERS`.

**M2a Definition of Done**

| Criterion | How it is verified |
|---|---|
| Chunks follow the rules | Automated, over the generated fixtures: sizes in range except where a rule can't reach it; no chunk ends with a header; figures with their captions; list runs whole; table parts repeat their headers and never split a row; every non-furniture block in exactly one chunk (a split table in each of its parts); the same input gives the same chunks |
| Search finds the right blocks | Golden queries over the generated handbook fixture (`tests/fixtures/search_golden.json`), each with the text its answer contains: recall@10 and MRR for keyword only, vector only, fused, and fused + rerank (`tools/eval_search.py`). The full pipeline must beat both single methods. Real documents are measured locally; their queries and content are never committed |
| Citations resolve | Automated: every hit's blocks exist in its parse result. Visual check: Studio highlights them for each fixture |
| Organization isolation | Automated: org B gets `404` searching org A's document, and org A's rows never appear in its results |
| Deletion removes the index | Automated: the deletion test also checks that chunk sets and chunks are gone |
| Failures are reported | Automated: model server down → search `503 model_server_unavailable`; the index job fails with that code after its retries; parsing is unaffected |
| Speed measured | `bench --index` adds chunking and embedding seconds per page; search p95 for a 200-page document against the target model server, under 1 s |

### M2b — Handwriting and VLM reading

**One model for every document type:** Qwen3.5-4B (Apache-2.0) on the model server, with thinking
turned off for reading requests (`chat_template_kwargs: {"enable_thinking": false}`). It reads
handwriting, describes figures and writes table summaries. Per-document-type profiles, other models
and adapters come only when the golden set shows a type that this model reads badly.

1. **Golden set first.** English handwritten pages (medical-style forms, surveys, cursive letters),
   written by paid, consenting writers on our own form templates with fictional data, so they hold no
   real PHI and we own the rights; the script each writer copied is the ground truth per line or field.
   GNHK (CC BY 4.0) joins if its download is still available. IAM is never used to train or tune. Real pages stay out of the repo;
   tests use generated fixtures with handwriting-style fonts.
2. **Find handwriting.** Every text line OCR found (on scanned pages and bitmap regions) is
   classified printed or handwritten by the model, with a `choice` constraint, batched per page. OCR
   line detection is measured on the golden set (Tesseract, used today, against RapidOCR PP-OCRv6
   detection) and the better one is kept.
3. **Read whole lines.** Each handwritten line or field is cropped with padding, upscaled, and read
   with its nearest label in the prompt. When the label implies a date or a number, decoding is
   limited by a `regex`. The OCR reading is kept as the second reader.
4. **Score and flag.** Confidence combines the reading's mean token log-probability with its
   agreement with the OCR reading (normalized edit distance); thresholds are calibrated on the golden
   set. A disagreement or a low score marks the block `confidence: low` for review. The raw reading is
   never replaced silently.
5. **Figures.** Docling's picture classification labels each figure, and logos are skipped. Charts,
   diagrams and photos get a stored crop (`image_url` filled), a short description, the text inside
   them, and chart data as a table; they are indexed as `kind = figure` entries.
6. **Table summaries.** Each table gets a one-to-three-sentence summary, added to the `embed` text
   of its chunk.

Steps 2–5 run as a `vlm` pass inside the parse job, after the tables pass and within the job's time
budget; step 6 runs in the index job. If the model server is unreachable or the pass runs out of
time, blocks keep their OCR text and captions, the run gets a `vlm` error, and the result is
`partial`.

**ParseResult additions** (additive, per block):

- `handwritten` (bool) and `reading` (`source: ocr | vlm`, `raw`, `ocr_text`, `logprob`,
  `agreement`, `model`, `revision`) on handwritten blocks;
- `description` on figures;
- `processing.passes` and `errors` gain the `vlm` stage.

**Studio:** handwritten blocks are marked, show their crop next to the transcription, and can be
filtered to low confidence; figures show their description.

**M2b Definition of Done**

| Criterion | How it is verified |
|---|---|
| Golden set exists | Pages per category with ground truth and recorded consent; a GNHK split if its license is confirmed |
| Handwriting is found | Recall and precision of handwritten-line detection on the golden set (targets fixed after the first measurement) |
| Reading beats OCR | Character and word error rates per category, VLM against the OCR-only baseline; the VLM must be better. The rate of readings that are real words but wrong (errors from the model's language prior) is reported |
| Flags can be trusted | Error rate among readings marked `high` stays under the agreed target; every disagreement with OCR is `low` |
| Nothing replaced silently | Automated: raw and OCR readings, model and revision present on every read block |
| Figures are searchable | Automated, generated fixtures: crops stored under the attempt prefix; a search for a chart's content returns its figure block |
| Model outages degrade cleanly | Automated: model server down → OCR text kept, `vlm` error, `partial` |
| Cost measured | Seconds per page with and without handwriting on the 24 GB GPU |
| Nothing outlives deletion | Crops purged with the attempt prefix (deletion test); model-server request logging off (configuration checked) |

**M3 — Scalar extraction with evidence.** Input: JSON Schema (string, number,
integer, boolean, date, enum) with per-field descriptions. The LLM receives the
document as ID-tagged blocks (`[p1-b3] …`) and returns, per field: `value`,
`evidence: [{block_id, quote}]`. The server verifies each quote against the
cited block's text (normalized fuzzy match) and attaches its bbox. Field status
is `verified | unverified | not_found`; unverified values are never silently
passed off as verified. Model: Qwen3.5-4B on the model server (the M2b model),
thinking off unless evals show a route needs it. The output is constrained to
the schema's JSON by vLLM structured outputs, and the server still validates it.
Long documents send only the relevant blocks (retrieval per field group, using
M2a search), which keeps prompts within a limit measured on the 24 GB GPU. A
truncated (`finish_reason: length`) or invalid response marks the affected
fields with an error code rather than failing silently. A larger open model
(Qwen3.5-9B in FP8 fits the same GPU) is used only where evals show the 4B falls
short.

**M4 — Tables and repeated records.** Array-of-object schemas. Header→field
mapping by the LLM, then deterministic row/cell reading from parsed table cells
(evidence per cell). Continuation tables across pages are stitched (matching
column structure / repeated headers). Records in prose or lists fall back to
LLM extraction with block evidence.

**M5 — Split.** Input: categories (name + description). Per-page signals
(first-page cues, "page X of Y", title blocks, layout shifts) plus an LLM pass
over compact page summaries in a sliding window → boundaries with reasons and
confidence. Export: one PDF per group (pypdfium2 page import) and a ZIP.

**M6 — Targeted review.** Eval harness first: golden sets per doc type with
metrics (block-type F1, table TEDS, field normalized-match accuracy, split
boundary F1), run on every pipeline change. Failure triggers come from what the
evals show: low page confidence, structurally odd tables (ragged rows, empty
headers), unverified evidence, schema-invalid values, cross-field rule failures
(e.g. line items ≠ total). Routes: (a) VLM re-check of the cropped region with
the current parse as context, (b) Studio human review queue. A route ships only
when evals show it improves the metric; cost and latency are recorded per route.

## 6. Tech stack

| Layer | Choice | License | Why |
|---|---|---|---|
| Language (backend) | Python 3.12, uv | — | Document/ML ecosystem lives here |
| API | FastAPI, Uvicorn, Pydantic v2 | MIT/BSD | Typed contracts, OpenAPI for free |
| DB | PostgreSQL (16+; dev 18), SQLAlchemy 2, psycopg 3 | PostgreSQL/MIT/LGPL | Metadata + job queue in one service |
| Migrations | Alembic (before first deploy) | MIT | — |
| Queue | Postgres `SKIP LOCKED` jobs table | — | No extra infra; transactional enqueue |
| Storage | Local filesystem (dev and a single VPS volume), S3-compatible later, behind one small interface | — | — |
| PDF render/text | pypdfium2 | Apache-2.0 / BSD-3 | Fast, permissive (**not** PyMuPDF: AGPL) |
| Parse orchestration | Docling 2.142 | MIT | Layout + OCR + tables + reading order, swappable stages |
| Layout model | docling-layout-heron (RT-DETRv2) | Apache-2.0 | Doc-specific detector, runs on CPU/MPS/CUDA |
| OCR | RapidOCR (PP-OCR, ONNX Runtime) | Apache-2.0 | Same engine on macOS dev and Linux prod |
| Page orientation | Tesseract OSD | Apache-2.0 | Detects 90/180/270° scans; RapidOCR only fixes per-line 180° |
| Table structure | TableFormer v1, ACCURATE | MIT code / CDLA-Permissive-2.0 weights | Spans, multi-level headers, borderless → HTML |
| Model server (M2a+) | vLLM, OpenAI-compatible API, one 24 GB GPU | Apache-2.0 | Serves every model below; structured outputs (`choice`, `regex`, `json`) for constrained reading; pooling runner for embeddings and reranking. SGLang is the fallback with the same client code |
| Search (M2a) | pgvector (`halfvec(1024)`), Postgres full-text, RRF fusion | PostgreSQL | One database for tenancy, deletion and backups; exact distance inside one document |
| Embeddings (M2a) | Qwen3-Embedding-0.6B | Apache-2.0 | 1,024 dimensions, 32K context, small enough to share the GPU |
| Reranker (M2a) | Qwen3-Reranker-0.6B | Apache-2.0 | Released with the embedding model |
| VLM (M2b) | Qwen3.5-4B, thinking off for reading | Apache-2.0 | One model for every document type: handwriting, figures, table summaries. OCRBench 85.0, OmniDocBench 1.5 86.2 per its card |
| Extraction LLM (M3+) | Qwen3.5-4B on the model server (the M2b model), JSON-schema-constrained output | Apache-2.0 | One model across milestones; a larger open model (Qwen3.5-9B in FP8) only where evals show the 4B falls short |
| VLM fallback (M6) | Qwen3.5-4B on region crops first; other open-weight candidates TableFormerV2, Granite Vision 4.1 4B (license to confirm) | Apache-2.0 | Chosen by eval results |
| Deployment | Single VPS with Docker Compose (Caddy for TLS, web, api, worker(s), Postgres) — Hostinger likely, TBD; plus the model server (M2a+) on a RunPod Secure Cloud RTX A5000 (24 GB, $0.27/h, billed per second) | — | CPU-only x86_64 workers: CPU-only torch wheels, ONNX layout model to be benchmarked |
| Studio | Next.js (App Router), React, TypeScript, Tailwind CSS | MIT | Page PNG + absolutely-positioned overlays (no PDF.js in v1) |
| Package mgmt | uv (Python), pnpm (web) | — | — |
| Tests | pytest + generated PDF fixtures (reportlab, dev only) | — | — |

**License guardrail:** no AGPL/GPL or "non-commercial" dependencies in the
product path (excludes PyMuPDF, Surya, Marker, Ultralytics YOLO models).
Self-hosted model weights must carry an OSI-approved license (Apache-2.0, MIT,
BSD); custom terms are excluded (Gemma, Health AI Developer Foundations /
MedGemma, OpenRAIL variants such as Chandra, Llama community). Training and
evaluation data are checked separately: IAM, for instance, is non-commercial,
so TrOCR's handwriting checkpoints are out.

## 7. API (v1)

All routes are under `/v1`, authenticated with `Authorization: Bearer <api_key>`
and scoped to the key's organization.

| Method | Path | Milestone | Notes |
|---|---|---|---|
| POST | `/documents` | M1 | multipart upload → `202 {document, job}`; parse is enqueued automatically; optional `retrieval` form field (JSON, M2a) |
| GET | `/documents` | M1 | list, newest first, cursor pagination |
| GET | `/documents/{id}` | M1 | metadata (with `retrieval`, M2a) + latest parse job status |
| GET | `/documents/{id}/parse` | M1 | latest published `ParseResult` (still the previous one while a re-parse runs or after it fails); during a first parse it can be the preliminary one (`phase: "preliminary"`: tables without cells yet); `409` before the first |
| POST | `/documents/{id}/parse` | M1 | re-parse: a new job; optional body `{retrieval}` (M2a), kept when omitted; `409 already_running` |
| GET | `/documents/{id}/pages/{n}/image` · `/documents/{id}/pdf` | M1 | page image (WebP) and processed PDF of the latest result |
| GET | `/parse_results/{id}` · `/parse_results/{id}/pages/{n}/image` · `/parse_results/{id}/pdf` | M1 | one result and its files, unchanged by later parses |
| DELETE | `/documents/{id}` | M1+ | permanent deletion (scope `documents:delete`); `202` receipt while in progress (repeats return the same one and retry a failed cleanup), `204` once completely deleted, `404` for unknown or other-org ids |
| GET | `/deletions` · `/deletions/{id}` | M1+ | deletion activity and receipts: ids, status, stage, timestamps, counts; never content |
| GET | `/me` | M1+ | the calling key's org and scopes |
| GET | `/documents/{id}/file` | M1 | original upload |
| GET | `/jobs/{id}` | M1 | `queued · running · succeeded · failed`, error, timings |
| POST | `/documents/{id}/search` | M2a | `{query, limit?}` → `{parse_result_id, chunk_set_id, hits}`: each hit's kind, content, score, pages and cited blocks (id, type, page, bbox; a table row's cells); `409 retrieval_disabled`; `409 not_indexed` with the pending `job_id` or null; `503 model_server_unavailable`; managed mode: `503 model_server_starting` with `eta_s` |
| GET | `/model-server` | M2a | `{state, phase, eta_s, error}`: `unmanaged` (run by hand), `down`, `starting` (with its `phase`), `ready`, `stopping` or `failed`; no document content |
| POST | `/model-server/warm` | M2a | managed mode: wants the server for the next 5 minutes, starting it if down (Studio calls it when retrieval is turned on); returns the same as `GET` |
| GET | `/parse_results/{id}/chunks` | M2a | `?size=` (200–8,000; default: the document's): that result's `variable` chunks with block ids, pages and cites, computed on request; only the document's own setting is indexed |
| POST | `/extract` | M3/M4 | `{document_id, schema, instructions?}` → job |
| GET | `/extractions/{id}` | M3/M4 | values + evidence + status per field |
| POST | `/split` | M5 | `{document_id, categories[]}` → job |
| GET | `/splits/{id}` · `/splits/{id}/groups/{gid}.pdf` · `/splits/{id}/export.zip` | M5 | — |
| GET/POST | `/review/items` · `/review/items/{id}/resolve` | M6 | review queue |

Limits (configurable): 50 MB per file, 500 pages per document, types PDF / PNG /
JPEG / TIFF.

## 8. Data model (Postgres)

- `organizations(id, name, created_at)`
- `api_keys(id, org_id, prefix, hash, created_at, revoked_at)`; only a SHA-256
  hash is stored, never the key itself
- `documents(id, org_id, filename, content_type, size_bytes, sha256, page_count, created_at)`
- `documents.latest_parse_result_id` → `parse_results`
- `jobs(id, org_id, document_id, kind, status, attempts, locked_until, error, created_at, started_at, budget_s, deadline_at, finished_at, stats jsonb)`
- `parse_results(id, org_id, document_id, job_id, attempt, status, phase, storage_prefix, created_at)`: immutable; `phase` is `preliminary` or `final`, unique per job
- `documents.lifecycle` (`active` | `deleting`), `deletion_requested_at`, `providers_used`
- `jobs.writer_host/pid/started/stopped_at`: the converter process writing the attempt, and when it was confirmed stopped
- `api_keys.scopes` (e.g. `documents:delete`)
- `deletions(id, org_id, document_id unique, actor_key_id, status, stage, requested/purged/completed_at, next_check_at, retained_until, locked_until, attempts, error_code, providers, objects_deleted, content_rows_deleted)`: no foreign keys, so the document's purge never removes it
- M2a: `documents.retrieval jsonb` (`{enabled, chunking: {mode, size}}`, retrieval off by default)
- M2a: `chunk_sets(id, org_id, document_id, parse_result_id, mode, chunk_size, embedding_model, created_at)`, immutable, unique per (parse result, mode, size, embedding model)
- M2a: `chunks(id, org_id, chunk_set_id, ordinal, kind, content, embed, block_ids text[], pages int[], cites jsonb, tsv tsvector, embedding halfvec(1024))`; `cites` holds ids and boxes, never text; `tsv` is generated from `embed`; `kind` is `chunk`, `table_row` or (M2b) `figure`; btree on `chunk_set_id`, GIN on `tsv`, no approximate vector index until cross-document search
- M2a: `jobs.kind` adds `index`
- M2a: `model_servers(id, state, phase, pod_id, ssh_host, ssh_port, started_at, ready_at, last_start_s, demand_at, error)`: one row, the managed model server's state, written by the supervisor; no document content
- M3+: `extractions`, `splits`, `review_items` (each references a job)

Every query is filtered by `org_id`. Tenancy is built in from M1 because adding
it later means migrating every table and query.

## 9. Non-functional requirements

- **Latency targets (to be measured in M1 on the intended worker, then fixed):**
  digital PDF p50 ≤ 2 s/page, scanned p50 ≤ 5 s/page on a CPU-only worker; API
  reads p95 < 200 ms. Peak worker memory must fit the VPS plan with Postgres and
  the API on the same host. M2a: search p95 under 1 s for a 200-page document,
  measured against the target model server.
- **Reliability:** jobs survive worker crashes (lease + retry), with a time budget
  that scales with page count; failures carry a readable error.
- **Security:** TLS everywhere; encryption at rest (S3 SSE-KMS, encrypted RDS);
  hashed API keys; org isolation in every query; retention policy with
  auto-delete (default to be decided); customer data never used for training;
  PDFs parsed only in workers, with no embedded-JS execution; uploads checked by
  magic bytes, size, and page count. From M2a, models are self-hosted, so
  document content goes only to our own model server, which logs no requests
  and stores nothing.
- **Observability:** structured JSON logs with `job_id` and `org_id`; per-stage
  timings; metrics for pages/min, p50/p95 per page, failure rate, and model
  tokens and GPU seconds per job.
- **Quality:** every milestone adds golden fixtures and metrics to the eval
  harness. M6 depends on this history of measured failures.

## 10. Repository layout

```
docintel/
  SPEC.md
  backend/            Python package `docintel` (api, worker, parse, retrieval, models, db, storage), tests/,
                      fixtures, tools/ (bench, eval_search)
  web/                Next.js Studio
  scripts/dev_db.sh   local Postgres cluster for development (no Docker needed)
  scripts/model_server.sh   the vLLM model server on a GPU pod (docs/model-server.md)
```

## 11. Open decisions

Resolved in rev 2: work in a `docintel` folder; LLM starts on Claude Haiku 5.5;
milestone-by-milestone approval; M1 Definition of Done (§4).

Resolved in rev 3 (2026-11-03): M2 is chunking and search (M2a), then
handwriting and VLM reading (M2b); open-weight models only for M2; search within
one document first; `variable` chunking at 750–1,250 characters; one 24 GB GPU
for the model server; Qwen3.5-4B as the one VLM for every document type. The
open-weight rule also covers M3 extraction and the M6 VLM fallback, replacing
rev 2's Claude Haiku 5.5. The model server runs on a RunPod Secure Cloud RTX
A5000. M2a approved.

Resolved in rev 3.1 (2026-11-03): retrieval is a per-document setting, off by
default, with a chunk size of 200–8,000 characters (default 1,000); one URL per
model; search p95 target under 1 s.

1. **Product name**: `docintel` is the working name for the folder and package.
2. **Tenancy and auth in M1**: org + API keys now (recommended). Studio user
   login (Clerk / WorkOS / Auth0) before the first external user.
3. **Table model**: your spec sentence ends at "…trained on table structure
   decomposition by". TableFormer (IBM) is assumed. Microsoft's Table
   Transformer (TATR, MIT) is the other main option; it can be compared in M6.
4. **Deployment target and intended worker**: Hostinger likely, TBD. M1 cannot
   close until a worker host exists to measure on (plan with vCPU/RAM, plus
   SSH access). Until then, benchmarks run locally on CPU only with thread
   limits as a proxy. Hostinger VPS plans have no GPU; assume self-hosted
   Postgres and storage unless confirmed otherwise. Sizing candidate: a 16 GB
   VPS for one worker. The 207-page annual report peaked at 4.7 GB worker RSS on
   the dev Mac (layout model on MPS, TableFormer on CPU). Confirm against total
   application memory (API, Postgres, web) and a CPU-only deployment benchmark.
5. **Office formats**: DOCX/PPTX/XLSX need a LibreOffice → PDF step to get page
   geometry. Post-v1 unless needed sooner.
6. **Default data retention** for uploaded documents and results.
7. **Model server host after development**: M2a uses a RunPod Secure Cloud RTX
   A5000 (development ran on an A40, 48 GB). For an always-on deployment and for medical documents, the shortlist
   in `docs/research-m2-rag.md` §10 applies: Hetzner GEX45 (€214/month, EU), or a
   host that signs a BAA (AWS g6, Google Cloud L4, or RunPod once a BAA is
   signed). Marketplace hosts (Vast.ai, RunPod Community) stay excluded.
8. **Handwriting golden set** (M2b): recommended to collect our own (paid,
   consenting writers fill our form templates with fictional data, so no real
   PHI and clear commercial rights), plus GNHK if its CC BY 4.0 download is still
   available, and NIST SD19 only if NIST's licensing allows (it is copyrighted
   Standard Reference Data). MNIST is not used (isolated digits only).
