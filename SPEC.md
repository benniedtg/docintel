# docintel v1 — Product & Technical Spec

Status: rev 3.9 · 2026-12-02 · VLM enhance approved and in implementation. M2a approved 2026-11-03 and built. M2c
approved 2026-11-17 and built 2026-11-19, with table summaries added 2026-12-01 (off by default). M2b approved
2026-11-10 and on hold. Rev 3.8 (the model server on Modal) approved 2026-11-25. `docintel` is the working name.

Rev 3: M2 becomes chunking and search (M2a) plus handwriting and VLM reading (M2b), with open-weight
models on a GPU model server. The former M2–M5 become M3–M6. Research behind it:
`docs/research-m2-rag.md`.

Rev 3.1: M2a as built. Retrieval settings are per document and off by default; each model has its own
server URL; index entries store the boxes they cite; chunk sets record their mode and embedding model;
`409 not_indexed` names the job to wait for. §3, §4, §5 (M2a), §7 and §8 are updated.

Rev 3.2: the model server can run on demand (managed mode): a supervisor creates its GPU pod when indexing or
search needs it and deletes it when idle. §3, §5 (M2a search), §7 and §8 are updated.

Rev 3.3: OCR is RapidOCR (PP-OCRv6, English), as §4 and §6 already said; the code had drifted to Tesseract.
Figure regions whose text forms a table are recognized as tables. Both measured with `tools/table_bench.py`
(`docs/table-benchmark.md`). §4 (stages 4 and 5), §5 (M2b step 2), §6 and §10 are updated.

Rev 3.4: the `Title`, `Key Value` and `Checkbox` block types are decided as §4 (ParseResult) describes. Docling
renames titles section headers and keeps form regions as groups, so these types never came out before.

Rev 3.5: two-page spreads (two pages printed side by side on one sheet) are cut into their pages before
parsing, so the layout model sees normal-size text and the time budget counts pages; a 207-sheet annual report of
spreads had timed out. Page numbers in a result count the cut pages; `pages[].original_page` and
`bbox.original_page` give the source page. §4 (stage 1a and ParseResult) is updated.

Rev 3.6 (approved 2026-11-10): M2b in detail.
- **The switch:** VLM reading is a per-document setting, off by default. With it off, parsing is unchanged.
- **Waiting:** a parse with it on waits for a managed model server the way index jobs do.
- **Readings:** handwritten blocks carry one reading per handwritten line.
- **OCR:** keeps low-scoring lines so they can be classified.
- **Outputs:** figures and table summaries get defined outputs.
- **Failures:** the `vlm` pass has its own budget term and its own errors.
- **GPU:** the VLM shares the 24 GB GPU (0.2/0.2/0.5).
- **Golden set:** starts from public data (GNHK) plus a small private holdout.

Sections updated: §3, §4, §5 (M2b), §6, §7, §8, §10 and §11. Plan: `docs/m2b-plan.md`.

Rev 3.7 (approved 2026-11-17): M2c, grounded answers in one document, comes between M2a and M2b. M2b has been on
hold since 2026-11-13 and resumes after M2c, which builds its VLM process and takes over its table summaries.
- **Answers:** `POST /v1/documents/{id}/ask` answers a question from the document's own text. Each quote is checked
  against its passage, the blocks it comes from are highlighted, and the status is `not_found` when the document
  doesn't say.
- **Keyword search:** a plain query's keyword candidates are the entries holding any of its words, those holding all
  of them first. Before, an entry had to hold every word, and most questions got no keyword candidates.
- **Eval v2:** labels that don't depend on the parse, each miss traced to a stage, and a 200-page test document.
- **Continued tables:** a table continued on the next page takes the first part's column names and caption in the
  index.
- **Chunk sets:** they record the chunker version and the table summary model; both join the set's identity.
- **Table summaries:** a retrieval setting, `retrieval.table_summaries`, off by default; they no longer follow VLM
  reading.
- **Speed:** a provisional target for answers, fixed once measured.

Sections updated: §1, §2, §3, §4 (ParseResult), §5 (M2a, new M2c, M2b), §6, §7, §8, §9, §10 and §11. Plan:
`docs/m2c-plan.md`.

Rev 3.8 (approved 2026-11-25): the model server moves from RunPod to Modal, which already runs the GPU parse
service (`docs/parse-plan.md`), so one GPU vendor serves both.
- **Service:** a Modal app of its own, `docintel-models`: one container on one GPU (an A10, else an L40S) runs the
  same three vLLM processes, behind one HTTPS URL that sends each path to its model.
- **Access:** Modal proxy auth. `DOCINTEL_MODEL_API_KEY` holds a proxy token, so there's no SSH tunnel, pinned host
  key or vLLM `--api-key`.
- **On demand:** the supervisor, its states and its `503 model_server_starting` stay. It keeps a container up through
  Modal instead of creating pods: requests start the container and keep it, and a container nothing keeps stops on
  its own. The region is Sydney ingress with Asia-Pacific compute, the nearest to the VPS (measured,
  `docs/model-server.md` §4).
- **RunPod** is removed (2026-11-25): its code, settings and `scripts/model_server.sh`. By then RunPod refused to
  create the VPS's pod (its network volume was not found), so there was nothing to fall back to.

Sections updated: §3, §6, §9, §10 and §11. Plan: `docs/modal-models-plan.md`.

Rev 3.9 (approved 2026-12-02) brings figure summaries from M2b and low-confidence re-reads from M6 into parsing.
- The existing Qwen3.5-4B in `docintel-models` handles both. Figure summaries are on by default. The intended
  default re-reads text, tables and figures, with each scope enabled only after its benchmark shows a gain.
- A parse with enhancement enabled can expose its preliminary result while waiting for the VLM. Its final result
  waits for the pass to complete. An outage is handled by job retries.
- The `enhance` setting, block provenance and result reuse rules are defined in §3–§8. Handwriting remains on hold.
  See the [VLM enhance plan](docs/vlm-enhance-plan.md) for implementation phases.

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
| M2c | Grounded answers in one document | Questions answered from the document's own text, each quote checked against it and its blocks highlighted; "not found" when the document doesn't say |
| — | VLM enhance (rev 3.9) | Figures described and searchable, with chart data and measured low-confidence re-reads |
| M2b | Handwriting and VLM reading | Handwritten lines read whole by an open VLM, scored and flagged for review |
| M3 | Extract scalar fields with evidence | JSON Schema in → values + evidence (block, quote, bbox) out |
| M4 | Extract tables and repeated records | Arrays of objects (line items, transactions), multi-page tables |
| M5 | Split packets, export page groups | Page ranges per document type; per-group PDF / ZIP export |
| M6 | Targeted review from measured failures | Eval harness drives VLM re-checks and a human review queue |

**Not in v1:** Edit (form filling, PDF/DOCX modification), workflow builder,
webhooks, Office formats with layout geometry (DOCX/PPTX/XLSX), search or answers across an
organization's documents (after M2a, not yet scheduled), billing/metering, SSO,
on-prem deployment.

## 2. Users and flows

- **Developer (API):** upload → receive `job_id` → poll → fetch JSON result.
- **Analyst (Studio):** upload → watch status → inspect blocks against the page
  → (M2a) search the document and jump to the cited blocks → (M2c) ask a
  question and check the answer's quotes on the page → (rev 3.9) inspect figure summaries and re-reads → (M2b) check flagged
  handwriting against its crop → (M3+) define a schema, review values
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
    Models["Model server — vLLM on a 24 GB GPU on Modal, M2a onward"]

    Studio -->|"/api/* rewrite proxy: upload, poll, fetch"| API
    API -->|"Status, results, page images"| Studio

    API -->|"Insert document + job in one transaction"| DB
    API -->|"Read metadata, jobs and status"| DB
    API -->|"Store original; read results and page images"| Storage

    Worker -->|"Claim jobs: SKIP LOCKED"| DB
    DB -->|"Claimed job and document metadata"| Worker
    Worker -->|"Renew lease; update status, timings and errors"| DB

    Worker -->|"Read source; write page PNGs and result.json"| Storage
    Worker <-->|"Embed chunks; summarize tables (M2c); enhance parses; read handwriting (M2b); extract and split (M3+)"| Models
    API <-->|"Embed and rerank search queries; answer questions (M2c)"| Models
```

- **API and workers are separate processes.** Workers hold ML models in memory
  and scale independently; the API never runs inference.
- **Embedding, reranking and VLM models run on a separate model server**
  (vLLM, OpenAI-compatible HTTP). vLLM serves one model per process, and each
  model has its own URL setting: `DOCINTEL_EMBEDDING_URL` and `DOCINTEL_RERANKER_URL`
  (M2c adds `DOCINTEL_VLM_URL`), with one key, `DOCINTEL_MODEL_API_KEY`. On Modal
  (rev 3.8) the three processes share one container and one HTTPS URL, which sends
  each path to its model; the key is a Modal proxy auth token, checked before a
  request reaches the container. The worker stays CPU-only; the API calls the server for search
  queries and (M2c) answers but loads no model. The server keeps request logging off, so no prompt
  text or image reaches its logs, and it stores no document text on disk. Before
  rev 3.8 it ran on a RunPod pod, reached through an SSH tunnel with vLLM's
  `--api-key` as the key (`docs/model-server.md`, history).
- **The model server runs on demand** (managed mode, `docs/model-server.md`).
  One supervisor per database (`docintel models-supervisor`) starts it when
  something needs the models:
  - an index job queued or running;
  - a parse queued or running for a document with retrieval, VLM enhancement (rev 3.9) or VLM handwriting (M2b) on;
  - a search or a question (M2c), or retrieval turned on in Studio (each wants
    the server for 5 minutes).

  On Modal (rev 3.8) it keeps the container up while there is demand and stops
  keeping it after 5 minutes without; Modal then stops the container after its
  idle window. The supervisor keeps it with a request every 30 s: a request
  starts a container when none runs (answered `503` until it's ready), and a
  container stopped by itself 67–73 s after the last request (measured
  2026-11-25). So a supervisor that dies leaves nothing running, with no
  watchdog. While the server starts, index jobs and M2b handwriting jobs wait queued without spending attempts.
  Search and ask answer `503 model_server_starting` with an estimate. Rev 3.9 enhancement jobs start the base
  parse while the server warms and wait at the `vlm` pass (§5).
  Without managed mode the server is run by hand.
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
- **Chunks and guards.** Every page is converted with its table structure, in
  chunks of at most 16 pages (`DOCINTEL_CHUNK_PAGES`). A chunk has a guard, not a
  share of a time budget: 30 s per page, at least 180 s
  (`DOCINTEL_GUARD_S_PER_PAGE`, `DOCINTEL_GUARD_MIN_S`). A chunk that runs past its
  guard is stopped, and its unfinished pages are converted again in halves, down
  to single pages: a slow chunk costs time, not pages, and only a page that can't
  finish on its own fails (`timeout`). A job's cap (`DOCINTEL_MAX_TIMEOUT_S`, 4 h,
  all attempts included) only stops a runaway. Until 2026-11-21, documents of 10
  pages or more were read text first and published a *preliminary* result
  (`phase = preliminary`: tables as plain text, no cells). Rev 3.9 uses that phase
  for the base result before VLM enhancement, with table structure already present where recognized.
- **Heading levels over the whole document.** A Section Header's `level` comes
  from the PDF's bookmarks, then the headings' numbering (`PART I` > `1.` > `1.1`),
  compressed to the levels present. Docling ranks them per conversion, so once the
  chunks are merged they are ranked again over all the document's headings: a
  chunked parse gives the levels one conversion would.
- **Faster table structure is measured before it ships.** `backend/tools/compare_tables.py`
  compares TableFormer FAST and grid rebuilding from the PDF's word positions
  (`docintel/parse/grid.py`, a prototype the pipeline does not use) against ACCURATE on a
  stored result, with a side-by-side HTML report.
- **One processing deadline per job.** It is set when processing first starts
  (`jobs.started_at`; queue time never counts) and persisted with the budget
  (`jobs.budget_s`, `deadline_at`) once the page count is known. Recovery
  attempts inherit what is left. An explicit re-parse is a new job with a new
  budget.
- **An identical file is not parsed twice.** A document's first parse copies a published
  result of another document in the same organization with the same SHA256, when that
  result succeeded on every page and was made by the current parse version (a hash of the
  parse code, its libraries and the settings that change output, `parse_results.parse_version`).
  The copy (result, page images, normalized PDF) is written under the new document's own
  prefix with its own ids, so deleting either document leaves the other whole. From rev 3.9 the effective
  `enhance` settings and the VLM model and revision used for enhancement join the reuse identity (§5).
  The job's `stats.reused_from` names the source result. An explicit re-parse always parses.
- **Estimated time left.** A queued or running parse job shows its stage and the
  estimated seconds until its final result. The work left is a list of page
  counts per kind of pass (preparation, a page read whole, a page read without
  table structure, a scanned page, a table page redone, an OCR fallback page,
  finishing), each with its seconds per page from this deployment's 50 most
  recently finished parse jobs (their `stats.processing`), or defaults until
  there is history. The converter reports the work left as each stage starts,
  and the worker stores the stage and `jobs.eta_at`, never past the job's
  deadline. A queued job's estimate, computed when it is read, adds the work of
  the jobs ahead of it (shared among the busy workers) to its own, from the page
  count counted at upload.

### Document deletion

Permanent and irreversible. `DELETE /v1/documents/{id}` revokes access in one transaction:
the document becomes `deleting` (every normal route returns 404 and the lists skip it), its
queued and running jobs are canceled, and a `deletions` record plus a ledger line are written.
A janitor (`docintel janitor`) then advances the record:

1. **stopping_writers**: the conversion runs in the worker's converter process, the only writer
   of attempt artifacts. The worker's heartbeat sees the cancellation, kills that process, reaps
   it and records `writer_stopped_at`. The janitor waits for that, or for proof that the process
   is gone: its writer lock is free, or on the janitor's own host no process has its pid and start
   time. Each converter locks its own file in `DOCINTEL_WRITER_LOCKS` (`flock`) before it is
   recorded as a writer and holds it until it exits. The kernel releases the lock only once the
   process has ended, however it ended (killed, out of memory, its container removed, a reboot),
   never while it is stopped or paused; so a janitor in another container can prove a killed
   worker's converter gone. The directory must be on local disk shared by the worker and janitor:
   on a network filesystem a lock is a lease. A writer whose lock file is not there (another host,
   or recorded before writer locks) is never assumed stopped. An expired lease is not proof.
2. **purging_objects**: the document's folder is renamed into `trash/{deletion}` and a tombstone
   file takes its place, so no late writer can create anything there again. Every file found
   under the trash is deleted (any layout, including pre-immutability files), then a final
   sweep checks.
3. **purging_database**: results, jobs and the document row (and future per-document content
   rows) are deleted in one transaction.
4. **waiting_for_retention**: completes only once retained copies are gone. Backups follow
   `DOCINTEL_BACKUP_RETENTION` (`unknown` by default, so nothing is reported complete until a finite window is declared; `none`; or days). Hosted model providers follow their documented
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
| 1a. Spreads | A two-page spread is cut into its two pages: a landscape page whose halves are portrait-shaped (height ÷ half-width 1.25–1.7), with native text on both halves, upright at `/Rotate` 0, and none within 18 pt of the centre line (a spread's inner margins leave a wide gutter; a two-column page's column gap does not). Each half becomes a page of its own (its MediaBox and CropBox), before the time budget is set from the page count. With spreads the PDF is rebuilt in one import, sharing fonts and images, and loses its bookmarks. Not yet for scanned spreads. A landscape two-column page with a gap wider than 36 pt and nothing across it is cut too | pypdfium2 |
| 1b. Orientation | Before layout, each page's `/Rotate` is set so it displays upright: from the direction its native text runs (including text drawn sideways on a page without `/Rotate`, as landscape tables often are), counting only characters in lines of 20 or more (all of them on a page with no such line), so that short labels drawn on end (a chart's axis labels, the words of an attention plot) do not turn an upright page; or for image-only pages scanned at 90/180/270°, from Tesseract OSD. Image-only pages are checked, and straightened when scanned a few degrees off, several at a time (one per worker thread; pages are rendered one at a time, as pdfium requires) | pypdfium2, Tesseract OSD (Apache-2.0) |
| 2. Render | Page images (WebP) at 2× (144 DPI) for Studio, written in a background thread while Docling runs. VLM crops are rendered from the processed PDF | pypdfium2 |
| 3. Layout | CV detector over page images: title, headers, text, lists, tables, figures, captions, headers/footers, formulas, key-value, checkboxes | Docling layout model `docling-layout-heron` (RT-DETRv2) |
| 4. Text | Native PDF text preserved; OCR only on bitmap regions and scanned pages, in English (the PP-OCRv6 recognizer also reads other Latin-script languages, Chinese and Japanese; not Cyrillic or Korean). The models ship in the `rapidocr` wheel, pinned by hash, so nothing is downloaded at run time. Pages reach OCR upright (1b), so RapidOCR's per-line direction check is off. With VLM reading on (M2b), OCR keeps lines down to a score of 0.1 instead of 0.5, for the handwriting classifier | docling-parse + RapidOCR (PP-OCRv6 small via ONNX Runtime on the CPU; on the GPU parse service, the same models on PyTorch, weights checked by SHA256 at image build) |
| 4b. Text quality gate | Docling scores each page's native text (`parse_score`: garbage glyphs, `�`, fragmented words). Pages graded POOR (< 0.5) are re-parsed with full-page OCR; every other page keeps native text. Dot leaders on table-of-contents lines (entry, leaders, page number) are removed before grading: some fonts draw them as glyphs with no Unicode mapping, read as `�`, which would send a contents page to OCR | Docling `ConfidenceReport` + forced-OCR pass on those page ranges |
| 5. Tables | Localized vision model trained on table structure: rows, columns, row/column spans, multi-level and row headers, borderless grids → cells. Each table's `content` is Markdown when simple (30 cells or fewer and 4 merged cells or fewer; merged cells flattened) and HTML otherwise (spans kept); `table_format` says which, and `cells` always carries the full structure. Before recognition, a table's box is grown to the whole text lines it cuts through (the layout model's box sometimes ends inside the last row). The layout model labels some tables (ruled and merged-cell ones mostly) as figures: a figure region whose words form a grid (3 or more rows of 2 or more boxes, with 2 columns aligned across them) is recognized as a table when its text covers at least a fifth of the region (a chart's legend and axis labels don't), unless its text is prose: phrases of 5 words or more hold 80% of it (a boxed note, a bulleted list, a picture of a page), or its nearest caption is numbered as a figure's ("Figure 3:"; `docs/label-benchmark.md`) | TableFormer (ACCURATE mode); Docling's Markdown and HTML table export |
| 5b. Sideways and scrambled tables | A table printed sideways on an upright page (its text runs another way than the page's, as wide tables often do) is recognized again on a copy of the page turned to face it, so the table image, text boxes and reading direction agree, and its cells are mapped back onto the page. Some PDFs store each line as short glyph runs, last run first ("ngiongO" for "Ongoing"); Docling joins them in stored order. A table where most cells read differently from their characters in position order, and every turned table, gets each cell's text rebuilt from the PDF's characters by position (only characters running the way the table was recognized, overprints once; never by reversing strings; not for right-to-left scripts or OCR'd text). Counted in `processing.tables_turned` / `table_text_rebuilt`. Each table checked scores the share of its text read in reading order and direction (cells agreeing with a positional reading; text cells running the way it was recognized), which caps its block's `parse_confidence`: layout and page-text scores alone rated scrambled tables 0.98 | `docintel.parse.sideways`, pdfium characters |
| 6. Structure | Reading order, heading hierarchy (PDF bookmarks, numbering, font style), caption linking | Docling reading order + heading hierarchy |
| 7. Output | Normalize into our own `ParseResult` model (below) — the contract Extract/Split build on; Docling types never leak past the adapter | `docintel.parse` |
| 8. VLM enhance (rev 3.9) | After the base parse and before final publication, describe eligible figures and re-read weak text and tables as configured (§5). The base result is readable while the pass waits | Qwen3.5-4B on `docintel-models` |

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
  "phase": "final" | "preliminary",                     // preliminary: base result awaiting enhancement, or legacy text-first result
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
          "content": "…",                               // text; Table: Markdown or HTML; Figure: description when present, otherwise caption
          "bbox": { "left": 0.08, "top": 0.12, "width": 0.84, "height": 0.05,   // 0–1, top-left, display frame
                    "page": 1, "original_page": 1 },     // original_page: in the source document
          "confidence": "high" | "low",                 // high: parse_confidence ≥ 0.8
          "granular_confidence": { "parse_confidence": 0.97, "extract_confidence": null,
                                   "weakest_source": "layout" | "text" | "table" | null,
                                   "text_source": "native" | "ocr" | null },
          "level": 2,                                   // Section Header only, 1 = top
          "font_size": 10.5,                            // points; text blocks only
          "table_format": "markdown" | "html",          // Table only; null until structure is recognized
          "cells": [ { "row": 0, "col": 0, "row_span": 1, "col_span": 2,   // Table only; null until recognized
                       "text": "Revenue", "is_column_header": true, "is_row_header": false,
                       "bbox": { … } } ],
          "handwritten": false,                         // M2b: any line in the block is handwritten
          "readings": [ { "bbox": { … }, "source": "vlm" | "ocr", "raw": "…", "ocr_text": "…",   // M2b: one per
                          "logprob": -0.12, "agreement": 0.93, "confidence": 0.89,               // handwritten line
                          "model": "Qwen/Qwen3.5-4B", "revision": "…", "label": "Date of birth" } ],
          "vlm": { "scope": "figure" | "text" | "table", "model": "Qwen/Qwen3.5-4B",
                   "revision": "…", "before": "…", "agreement": 0.93 | null, "mean_logprob": -0.12 | null }, // null on untouched blocks
          "description": null, "figure_text": null,     // Figure only: description, text inside it
          "chart": null, "figure_class": null,          // Figure only: {columns, rows}; classifier label
          "image_url": null }                           // Figure only: its crop, set at read time; else null
      ] } ] },
  "pages": [
    { "page": 1, "original_page": 1,                    // page in this result; page in the source document
      "width": 612, "height": 792,                      // points, display frame (after rotation)
      "rotation": 0,                                    // final /Rotate, including auto-orientation
      "text_source": "native" | "ocr" | "mixed" | "none",
      "error": null,                                    // {code, message} if this page failed
      "scores": { "native_text": 0.98, "layout": 0.91, "ocr": null } }
  ],
  "errors": [                                           // errors of a whole pass, not of one page
    { "code": "timeout", "message": "…", "stage": "primary|tables|ocr_fallback|vlm", "pages": [1, 206] } ],
  "processing": {                                       // how the time was spent: the job's cap, each chunk
    "budget_s": 14400, "page_count": 248, "elapsed_s": 435, "preparation_s": 6.1,
    "server_wait_s": 0,                                 // waiting for the model server before the vlm pass
    "tables_turned": 1, "table_text_rebuilt": 3, "spreads_split": 0,
    "passes": [ { "stage": "primary" | "tables" | "ocr_fallback" | "vlm", "pages": [1, 16], "full_page_ocr": false, "tables": true,
                  "timeout_s": 480, "elapsed_s": 27, "completed_pages": 16, "timed_out": false }, … ],
    "timeout_stage": null }
}
```

- Caption, footnote, formula and code regions are `Text` blocks. Picture and chart regions are `Figure` blocks.
  A display formula block holds its LaTeX as display math (`$$…$$`), read from the formula's image by Docling's
  formula model (CodeFormulaV2), without the space the model writes between tokens (`MultiHead(Q,K,V)=…`, not
  `M u l t i H e a d ( Q , K , V ) = …`; text groups keep theirs), made well formed by rules (bare rows into
  `aligned`, open groups closed). Studio typesets it with KaTeX, and shows the few it cannot read (3.6% of 362) as
  their source. Where the model
  gives nothing, or a formula is split over regions, it holds the characters Docling read instead, in reading order
  and without structure (`docs/symbol-benchmark.md`).
- Inline math in a text block or a table cell is written as `\(LaTeX\)` in place of the characters Docling read
  (`\(\theta_{t}^{2}\)`, not `θ2t`), rebuilt from the PDF's own characters (`parse/inline_math.py`): a run of math
  is anchored on characters in a math font (TeX's CMMI/CMSY/CMEX and their successors, OpenType math fonts) or on
  scripts raised from a number or a letter, and grows over digits, operators, brackets and operator names; a word in
  a text font ends it. Scripts come from each character's size and baseline (nested ones too), fractions and
  square roots from the rule drawn with them, calligraphic, blackboard and bold letters from the font, TeX symbol
  font codes from the font's encoding. A run that cannot be read, or whose characters are not found in Docling's
  text, stays as it was; math with no letter and no script (`0.91 ± 0.02`) too. Native text only: pages read with
  full-page OCR keep their text. About 23 ms a page of CPU. Studio typesets each run with KaTeX.
- `Title`: at most one per document. Docling renames every title a section header, so the title is the first
  page's section header that the layout model scored highest as a title, among the regions it called one.
- `Key Value`: a key-value region is one block. In a form region, a line pairing a label with a value is one
  ("File Number: 000-12345", "For the fiscal year ended March 31, 2026"): English labels of at most 10
  words, not a sentence, then a colon and a value of at most 12 words, or a date. Other form lines stay `Text`; a
  label whose value is a blank drawn as a rule has no value to pair with.
- `Checkbox`: a region the layout model calls a checkbox, or a text line, list item or heading holding a box
  character (☒ ☑ ☐). Its content keeps those characters, which say what is ticked even when a line holds several
  ("Yes ☒ No ☐"); without them it starts `[x] ` or `[ ] ` from the layout model's label.
- `parse_confidence` is the weakest of the layout region's confidence, its OCR
  confidence (or the page's native-text score), and for a table its table check
  (stage 5b). It is null when the block has no layout region. `weakest_source` records the original score's
  source for enhancement, including when an accepted re-read updates `parse_confidence` (§5).
- A table continued over several pages is one block per page; M4 stitches them. M2c links the parts in the
  search index only (§5 M2a, chunking rule 6).
- Pages are the processed PDF's (`pdf_url`): a spread cut in two (stage 1a) is two pages, both with the
  spread's `original_page`. Block ids, `page_count` and `usage.num_pages` count those pages.
- Devices, peak memory and seconds per page are in the job's `stats`, not here.

### Failure reporting

Job status: `queued · running · succeeded · partial · failed`. Every failure
carries `{code, message}`, shown as-is in Studio and the API.

| Code | When |
|---|---|
| `unsupported_type` · `file_too_large` · `too_many_pages` | rejected at upload (HTTP 4xx, no job created) |
| `encrypted` · `corrupt` | file can't be opened by the worker |
| `timeout` | a page did not finish within its chunk's guard on its own (a chunk past its guard is converted again in halves, down to single pages; guards: 30 s per page, at least 180 s), or the job's cap (`max_timeout_s`, 4 h, all attempts included) ran out. Per page inside a `partial` result when the engine names the page; pages that finished are kept |
| `incomplete` | per page, inside a `partial` result: the page did not finish and the engine gave no page-specific cause; the run-level error is in the response's `errors` |
| `page_failed` | per page, inside a `partial` result |
| `model_server_unavailable` | rev 3.9 enhancement job could not reach a ready model server within `vlm_wait_s`; the job retries and eventually fails if the outage persists (§5) |
| `vlm_incomplete` | reserved for M2b handwriting: per page inside a `partial` result when its handwriting pass did not finish that page |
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
   (stitching is M4). From M2c its parts are linked in the index: a continuation takes the first
   part's column names and caption in its `embed` text and its row entries, and its `content` and
   `cites` don't change. A Table block continues the one on the previous page when:
   - that one is the last body block on its page (only furniture after it), and this one is the
     first on its page, with no heading or caption before it;
   - both have cells, the same number of grid columns, and column left edges within 0.02 of the
     page width;
   - its header rows are absent or repeat the first part's column names.

   A chain of continuations links to the first part.

Each chunk keeps the ordered ids of all its blocks, its pages and, for a table part, its row range.

- `content`: Markdown, each table as its block content (Markdown or HTML).
- `embed`: the heading path ("Annual report › Appendix › Table 3") plus the text; a table as its
  caption, column headers and row records rather than markup.
- `Header`, `Footer` and page-number blocks stay in the chunk's block list but are left out of
  `content` and `embed`.

**Index entries.** One per chunk (`kind = chunk`), plus one per table row (`kind = table_row`:
"Table title — Column: value; Column: value", citing the table block and the row's cells) for exact
lookups. VLM enhance adds `kind = figure`.

**Indexing** is a job of kind `index`, enqueued in the transaction that publishes a final parse
result when retrieval is on and `DOCINTEL_EMBEDDING_URL` is set (and by `docintel reindex` for
documents parsed before either). A worker builds the chunk set for the document's settings, embeds
each entry's `embed` text through the model server (Qwen3-Embedding-0.6B, 1,024 dimensions), and
writes the rows in one transaction. A chunk set is immutable, like the parse result it comes from,
and records its mode, size and embedding model with its revision, and from M2c its chunker version
(`chunking.VERSION`) and table summary model: a set made with another model or an older chunker
counts as missing, so `docintel reindex` rebuilds it and search answers `409 not_indexed` meanwhile. Each entry also stores the ids and boxes it cites (`cites`: block id, type, page,
bbox; a table part's rows; a table row's cells), never text, so search reads no `result.json` and the
API caches no content that could outlive a deletion. Preliminary results are not indexed. When the
model server is unreachable the job retries after 30 s and 120 s, then fails with
`model_server_unavailable`.

**Search** (`POST /v1/documents/{id}/search`) runs over the chunk set for the document's settings of
its latest final parse result:

1. Embed the query through the model server, with the embedding model's query instruction.
2. Take the top 50 by exact cosine distance and the top 50 keyword candidates (Postgres full text,
   `english` configuration), both filtered by `org_id` and the chunk set.
   - **Keyword candidates (M2c):** for a plain query, the entries that hold any of its words, those
     holding all of them first, then by `ts_rank_cd`. Before M2c only entries holding every word
     (`websearch_to_tsquery`) were candidates, and most natural questions got none.
   - A query written with web-search syntax (quotes, `-word`, `or`) keeps `websearch_to_tsquery`'s
     meaning.
   - One document has at most a few thousand rows, so exact distance is fast and needs no
     approximate index; HNSW waits for cross-document search.
3. Fuse the two lists with Reciprocal Rank Fusion (score = Σ 1/(10 + rank)). M2c lowered k from 60:
   at 60 an entry first in one list and absent from the other fell behind dozens in both, below the
   top 30 (measured in `docs/m2c-eval.md`).
4. Rerank the top 30 with Qwen3-Reranker-0.6B on the model server.
5. Return the top `limit` (default 10, at most 50). Each hit carries its chunk content, score,
   `parse_result_id` and cited blocks (id, type, page, bbox); a `table_row` hit cites the row's cells.

Without that chunk set, search returns `409 not_indexed` with `job_id`: the queued or running job to
wait for (parse or index), or `null` when none is pending (indexing failed or never ran; a re-parse
indexes the document). With retrieval off it returns `409 retrieval_disabled`. If the model server is
unreachable or not configured, search returns `503 model_server_unavailable`. In managed mode (§3), a
search of a document that is indexed, or has indexing pending, asks for the server; while it is not
ready, search returns `503 model_server_starting` with `eta_s`, the estimated seconds until it is. A
server that failed to start gives `503 model_server_unavailable` with the reason. From rev 3.9, parsing uses the
model server by default. A document can turn off both enhancement controls to run the base parse, which also
runs on its own in deployments without `DOCINTEL_VLM_URL`.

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
| Failures are reported | Automated: search returns `503 model_server_unavailable` and indexing fails with that code after its retries. VLM enhancement has its own retry behavior (§5) |
| Speed measured | `bench --index` adds chunking and embedding seconds per page; search p95 for a 200-page document against the target model server, under 1 s |

### M2c — Grounded answers in one document

M2c answers a question from one document's own text and checks every quote against the source. It's built before
M2b resumes:
- It builds M2b's VLM process (§5 M2b, "Model server") and takes over M2b's table summaries.
- M2b's other steps wait, unchanged.
- It first changes search in two places: keyword candidates (M2a search, step 2) and continued tables (M2a chunking,
  rule 6).

The numbers below were fixed by measurement on the model server in Phase 9 (`docs/m2c-eval.md`, 2026-11-19).

**Ask** (`POST /v1/documents/{id}/ask`, `{question}` of 1–1,000 characters) runs over the chunk set search uses, with
the same checks and errors:
- `409 retrieval_disabled`;
- `409 not_indexed`, with the job to wait for;
- `503 model_server_unavailable`, also when `DOCINTEL_VLM_URL` isn't set;
- in managed mode, `503 model_server_starting` with `eta_s`. An ask wants the server as a search does.

It's synchronous, doesn't stream, and stores nothing.

1. **Context.**
   - **Search:** the reranked hits for the question, in score order, up to 8,000 characters, always including the
     top hit. A table-row hit whose row is in a chunk already taken is skipped.
   - **Whole document:** off. Every `chunk` entry in order was the context for documents of up to 16,000 characters,
     until Phase 9 found that search hits answered more questions right on both small fixtures. The eval still
     offers it (`eval_ask.py --context document`).
   - Passages are chunk `content`, never `embed` text. The response's `context` says which (`document` or `search`).
2. **Abstain early.** When the best reranker score is below a threshold, the status is `not_found` and the model isn't
   called. The threshold is 0.02.
3. **Prompt.** In order:
   - a fixed instruction: answer only from the passages; quote exactly only the words that answer (one sentence or
     one table row, never a whole table); use no outside knowledge; and say so when the passages don't answer;
   - the passages, each as `[n] (page p)` followed by its content;
   - the question.
4. **Reply.** Qwen3.5-4B (the M2b model; thinking off, temperature 0), constrained to JSON with three fields in this
   order:
   - `found`;
   - `citations`: a passage number and an exact quote each;
   - `answer`.

   So the model quotes before it answers. The schema allows at most 3 citations and quotes of at most 400
   characters (vLLM enforces both), and the reply has at most 1,024 tokens.
   It gives `502 answer_failed` when it's cut off (`finish_reason: length`), when the server refuses the prompt
   (HTTP 400), or when it's invalid.
5. **Check.** Quote and passage are normalized first: tags, table pipes and emphasis removed; quote marks and dashes
   unified; casefolded; whitespace collapsed.
   - **`exact`:** the quote is inside its passage, or its pieces around an ellipsis ("..." or "…"), each of two
     words or more, are, in order.
   - **`fuzzy`:** it scores `partial_ratio` (rapidfuzz) of at least 90 against it.
   - **Another passage:** a quote that matches neither way (or cites a passage out of range) is checked against the
     other passages, exact first, then fuzzy; the citation takes the number of the passage it matches.
   - **Unverified:** no passage matches, or the quote is over 400 characters.
6. **Locate.** A verified quote cites blocks:
   - a table-row passage cites the row's cells;
   - a chunk passage cites its blocks whose text holds the quote or one of its pieces (for a fuzzy match, the
     best-scoring block), or all its blocks when none does.

   To find them, the route reads the latest final `result.json` once per question, as `GET /parse` does, for each
   block's text and `confidence`. It keeps and caches nothing, and search still reads no `result.json`.
7. **Status and confidence.** These are the status names M3 uses for fields.
   - **`not_found`:** the model says the passages don't answer. The answer is then null.
   - **`verified`:** there is at least one citation, and every one is verified.
   - **`unverified`:** otherwise. The answer is still returned, marked as such.
   - **`confidence`:** `high` only for a verified answer whose cited blocks are all `high`; otherwise `low`. A figure
     the VLM described counts as `low` (rev 3.9): its text is not the document's own.

**Response:** `{parse_result_id, chunk_set_id, status, answer, confidence, citations, passages, context, model}`.
- Each citation has its passage number, quote, `match` (`exact`, `fuzzy` or null) and cited blocks (as in a search
  hit).
- `passages` are the hits the model read, as search returns them.

**Logging:** the route logs one line: ids, status, context, passage count, token counts and seconds. It never logs the
question, the answer or a quote.

**Table summaries** are a retrieval setting, `retrieval.table_summaries` (default false), set like the rest of
`retrieval`. They moved here from M2b step 6, where VLM reading turned them on.
- **Requests:** with the setting on and `DOCINTEL_VLM_URL` set, the index job makes one text-only request per table
  with cells.
  - **Input:** the caption, the column names (a continuation's come from its first part) and the first 20 row
    records.
  - **Output:** a summary of one to three sentences.
- **Where it goes:** into the `embed` text of every chunk and table part holding the table, after its caption. Never
  into `content` or row entries.
- **Chunk set:** it records `summary_model` (`model@revision`, or null), which joins its identity. A set made without
  summaries counts as missing once the setting is on.
- **Outage:** an unreachable VLM retries like embeddings, then fails with `model_server_unavailable`.
- **Default:** turns on only if measurement shows summaries improve search.

**Eval v2** (`tools/eval_search.py`, plus `tools/eval_ask.py` for answers). Checks are deterministic: there's no LLM
judge.
- **Labels** don't depend on the parse. Each golden question gives:
  - the page that holds its evidence;
  - short texts the evidence holds;
  - its acceptable answers, or `answerable: false`.

  A multi-part question needs all its parts.
- **Question types:** M2a's, plus:
  - `vocabulary`: the evidence shares no content word with the question;
  - `multi`: several parts;
  - `scoped`: the question names a table, a figure or a page.
- **Documents:**
  - the handbook;
  - a ledger whose table continues over two more pages without its header row;
  - a 200-page manual: the handbook followed by generated pages on other subjects, so retrieval misses can show.
- **Stored results:** runs can start from a stored parse result.
- **Attribution:** each miss is put down to the first stage that fails: parse, chunking, candidates or rerank; for
  answers, also context, generation or grounding.
- Real documents are measured locally; their questions and content are never committed, and tools print numbers only.

**Studio:**
- **Explore tab** (search and ask in one tab, changed 2026-11-18): a toggle picks "Find passages" or "Ask a
  question", sharing one box. Asking shows:
  - a question box, and the answer with numbered citations;
  - a status line ("Verified", "Not verified: check the quotes", "Not found in this document") and a "Low confidence"
    badge;
  - selecting a citation highlights its blocks and scrolls to them, and an unverified quote has no highlight;
  - a `not_found` answer shows the passages that were read.
- **Search snippets** show the lines of a hit that hold the most query words.
- **Configuration panel:** a "Table summaries" switch under the retrieval switch.

**Deletion:** an ask stores nothing. Summaries live in chunk rows, which are already purged.

**M2c Definition of Done**

| Criterion | How it is verified |
|---|---|
| Keyword search finds candidates | `eval_search.py --modes keyword` on the handbook's 43 M2a questions: recall@10 at least 0.90, and MRR 1.00 on exact-match queries |
| Search doesn't get worse | Full mode on the handbook, the ledger and the 200-page manual: recall@10 and MRR not lower than the baseline measured before M2c's changes |
| Misses are attributed | The eval names a stage for every miss, on the handbook, the ledger and the manual, recorded in `docs/m2c-eval.md` |
| Continued tables are searchable | Ledger: every continued row record has its column names, and the questions about pages 2–3 are found |
| Answers are right | `eval_ask.py`: answer accuracy of at least 0.85 on the handbook, the ledger and the manual |
| Answers are grounded | Automated: no citation is `verified` unless its quote passes the check, and every verified citation's blocks exist in the parse result. Visual check: Studio highlights them |
| Abstains | At least 0.85 of unanswerable questions get `not_found`, and at most 0.10 of answerable ones do, on each document |
| Organization isolation | Automated: org B gets `404` asking about org A's document |
| Failures are reported | Automated: VLM down or not configured → `503`; a cut-off reply → `502 answer_failed`; the index job retries table summaries, then fails with `model_server_unavailable`; search is unaffected |
| Nothing kept | Automated: an ask adds no rows or files, and the logs hold no question text. The model server logs no requests (M2b's configuration check) |
| Speed measured | Ask p50 and p95 for a 200-page document on the model server's GPU; the §9 target is fixed |
| Table summaries keep search quality | With summaries on, recall@10 and MRR are not lower than without (moved from M2b) |

### VLM enhance (rev 3.9)

The worker uses the existing pinned Qwen3.5-4B VLM in `docintel-models` for figure summaries and low-confidence
re-reads. The parse models remain on `docintel-parse` or the local worker. Handwriting is deferred to M2b.

**Settings.** A document's `enhance` configuration has two controls. `summarize_figures` defaults to `true`.
`correct` selects scopes from `text`, `table` and `figure`. The intended default includes all three, and a scope
ships only when its benchmark shows a gain. The settings are accepted in the upload and re-parse requests (§7).
When `summarize_figures` is `false` and `correct` is empty, or `DOCINTEL_VLM_URL` is unset, the base parse runs
without enhancement requests or an enhancement preliminary result.

**Execution and publication.** On a fresh parse, start warming the server with a cheap request containing no
document content. Once text, layout and table structure are ready, publish the base result as
`phase: "preliminary"` and run the `vlm` pass. Each eligible region is cropped from `normalized.pdf` with
pypdfium2 at 2× scale and 15% padding. Run at most 16 requests concurrently. Include the pass in
`processing.passes` and the chunk guards. Fix `vlm_per_page_budget_s` from the benchmark.

- If the VLM answers `503` while starting, wait and retry within the same attempt. The wait has its own limit
  apart from the VLM chunk guard. A document with no eligible region doesn't wait. Unreachable or 5xx responses that prevent completion for `vlm_wait_s`
  (initially 900 s) trigger `model_server_unavailable` and the job's retry policy. The overall job deadline
  still applies. The job fails when it exhausts its attempts.
- The preliminary result is immutable and readable while the pass waits and across retries. A first parse can
  serve it as the document's latest result. A re-parse keeps the previous final result as latest and exposes
  its preliminary result by id on the job. The preliminary result is excluded from indexing and reuse.
- A read may take its reply limit at 20 tokens/s, within the chunk guard. A block whose reply is slower than that
  while the server answers, or whose request the server rejects (4xx), keeps its base reading. So do the blocks left
  when a chunk's guard runs out: its pass is marked `timed_out`.
- A GPU parse made by another parse version than the worker's is published without enhancement, and its reuse
  identity says so.
- The final result is published only after the VLM pass completes. A VLM outage follows the
  job's failure path. Existing base-parse page failures can still produce a `partial` result (§4).

**Text re-reads.** Select `Text` blocks marked `low` whose weakest source is `text`, from OCR cells or a low
page native-text score. A layout-only weakness leaves the PDF text intact. Ask for an exact transcription from
the crop, with the original text as context. Keep the original string if the reading agrees exactly. Preserve
existing inline LaTeX runs when replacing content. If the runs cannot be preserved, or the reading's agreement with
the original is under `agree_min` (initially 0.8), keep the original block.

**Table re-reads.** Select `Table` blocks marked `low` whose weakest source is `table` (order or direction) or
`text` from OCR. Request HTML with row and column spans and provide the region's text as context. Accept the
reply only if it parses to a grid and its text meets `agree_min` against the region's text (initially 0.8).
Write the accepted grid to `cells` and serialize it with the existing Markdown or HTML size rule (§4). Keep
TableFormer's table when the reply fails either check or the request and reply cannot fit in the 8,192-token
context, including the image.

**Confidence and provenance.** For accepted text and table re-reads, agreement is one minus normalized edit
distance after case and whitespace normalization. Set `parse_confidence` to the lower of
`exp(mean_logprob)` and agreement. Set `confidence` to `high` only at `HIGH_CONFIDENCE` (0.8) or above. A re-read
with missing log probabilities stays `low`. Every block changed, rescored or described by the VLM carries a `vlm` record
with `scope`, `model`, `revision`, its original `content` in `before`, plus `agreement` and `mean_logprob`
when available. For a figure, `before` is its caption. A figure without comparable baseline text has null
agreement and keeps its original confidence.

**Figures.** When either figure control is enabled for enhancement, Docling runs the pinned, local
DocumentFigureClassifier-v2.5 and records `figure_class`. Logos, icons, bar codes, QR codes, signatures and
stamps get only the class. A linked numbered figure caption can identify a region labeled as a table in which no
grid was recognized, and join nearby panels under the same caption. One JSON-schema request per eligible figure returns `description`
(one to three sentences), readable labels in `figure_text`, and optional `chart` data (`{columns, rows}`).
A reply cut off at the token limit can still contribute completed description and text fields.
Ask for `chart` only for a chart label with the `figure` scope on. A described figure's `content` is its
description. Its caption remains in its own block. With `summarize_figures` off, `content` stays the caption.
With summaries off and `figure` enabled, a `low` figure is eligible for figure text and chart data.
Store enhanced figure crops as `{attempt prefix}/figures/{block_id}.webp`. Fill `image_url` at read time using the
org-scoped route in §7. Deleting the document purges the crops with its attempt artifacts.

**Reuse, search and Studio.** `worker.reusable` matches the effective `enhance` settings and the VLM model and
revision used for the candidate result, alongside the base parse version. Compare against that result's
configuration as published, even if its document settings have since changed. Copy figure crops with reused
results. When retrieval is enabled, index enriched figures as `kind = figure` citing the figure block, with the
heading path, caption, description, figure text and chart rows (`Column: value`) in the embedded text. Studio
shows a described figure's summary as its block's content, identifies re-reads and shows their prior content. It has
no enhancement controls: enhancement always runs with its defaults there, and only the API takes `enhance`. The low-confidence filter includes blocks that remain `low`.

**Benchmark and privacy.** Use public data in `tools/vlm_bench.py`. Compare TEDS and acceptance on weak tables
from RD-TableBench dev. Rasterize the 12 papers in `docs/symbol-benchmark.md` and compare CER and WER on weak
OCR blocks against native reference text. On the same papers, count figure descriptions, class skips and
charts with data. Check figure text and chart data against the source to judge the `figure` scope. Record
per-scope latency, the text regression rate and cold and warm server cost in `docs/vlm-benchmark.md`. Keep a
scope off if it fails to show a gain. Crops and region text go only to our own Modal model server. The server
keeps request logging off, job logs carry ids only, and benchmark output contains only numbers. Real document
content stays outside the repository.

### M2b — Handwriting and VLM reading

**One model for every document type:** Qwen3.5-4B (Apache-2.0) on the model server, with thinking
turned off for reading requests (`chat_template_kwargs: {"enable_thinking": false}`). M2b uses it for
handwriting. M2c uses it for table summaries and answers, and rev 3.9 uses it for figures and low-confidence
re-reads. Per-document-type profiles, other models and adapters come only when the golden set shows a type
that this model reads badly.

**VLM reading setting:** per document, like retrieval.
- `documents.reading = {vlm}`, by default `{vlm: false}`.
- It is set with the upload (`reading` form field, JSON) or the parse request (`{reading}` body). A re-parse
  without a body keeps it.
- When `reading.vlm` is on, the parse job also runs the handwriting steps below. The `enhance` setting controls
  figure summaries. The retrieval setting controls table summaries (§5 M2c).

**Waiting for the server:** in managed mode (§3), a parse job for a document with VLM reading on waits queued until
the model server is ready, without spending attempts, exactly as index jobs do.
- The supervisor counts these jobs as demand, so they start the server.
- Queue time never counts against the job's budget, so a short document doesn't time out while the server takes
  minutes to start.
- Without managed mode, jobs are claimed as before.

**Model server:** the VLM is a third vLLM process on the same 24 GB GPU. M2c builds it, for answers and table
summaries.
- **Settings:** `DOCINTEL_VLM_URL`, `DOCINTEL_VLM_MODEL`, and `DOCINTEL_VLM_REVISION`, a pinned commit recorded in
  every reading.
- **Server flags:** thinking is off server-wide as well as per request; one image per prompt;
  `--max-model-len 8192`; `--max-num-seqs 16`, as the default 256 runs out of memory in half the GPU; vLLM's own
  sampler (`VLLM_USE_FLASHINFER_SAMPLER=0`), as FlashInfer's would need a compiler on the pod.
- **GPU memory:** 0.2 for the embedding model, 0.2 for the reranker and 0.5 for the VLM, measured on the 24 GB pod
  (M2c Phase 5: 21 of 24 GB in use, a 30,161-token VLM cache; `docs/model-server.md`).
  - The 20 GB RTX A4500 leaves the managed GPU list.
  - If 24 GB proves too tight, development falls back to a 48 GB A40, and the cost is checked again.
- **Requests:** temperature 0 with token log-probabilities. Constraints use vLLM's `structured_outputs` (`choice`,
  `regex`, `json`).
- **Logging:** request logging and the access log stay off.

1. **Golden set first.** English handwritten pages from three sources, all kept outside the repo:
   - **GNHK** (CC BY 4.0, confirmed by its official repository's licence file): phone photos of notes, lists and
     diaries. Every word has a box, a transcription and a handwritten-or-printed label.
     - The official download folders are empty now, so a 2023 mirror is used, but only if its counts match the
       paper exactly: 687 images (Europe 330, North America 146, Africa 117, Asia 94), 39,026 texts and 9,363
       lines.
     - Its train split calibrates thresholds, and its test split is measured.
     - Its pages may hold real personal details, so none of its content goes into tests, fixtures or output.
   - **Form6000** (IIIT Hyderabad, 2025): 50 form templates and 650 writers copying fictional content, in flatbed
     scans and phone photos. Its authors state no licence, so it is used only after they grant written permission
     for commercial testing.
   - **A private holdout:** 5 of our own templates (medical-style intake, prescription-style, survey, a lined page
     for a cursive letter, a general form) × 5–10 paid, consenting writers. They copy fictional data, so the pages
     hold no real PHI and we own the rights; the script each writer copied is the ground truth per field.
     - It covers cursive letters, which neither public set has.
     - It is the one set no model can have trained on.

   IAM and IMGUR5K are never used (non-commercial). Tests use generated fixtures with handwriting-style fonts, never
   golden-set pages.
2. **Find handwriting.**
   - **Low-scoring lines kept:** with VLM reading on, OCR keeps lines down to a score of 0.1 (RapidOCR otherwise
     drops lines under 0.5, and handwriting often scores low).
   - **Classification:** every text line OCR found (on scanned pages and bitmap regions) is classified printed or
     handwritten by the model. It's one request per line crop with a `choice` constraint, run concurrently per page.
   - **Printed output unchanged:** lines under 0.5 that come back printed are dropped again, so printed output is
     the same as with the switch off.
   - **Line detection** is measured on the golden set, GNHK first: RapidOCR PP-OCRv6, used today, against the
     Tesseract CLI. The better one is kept.
3. **Read whole lines.** Each handwritten line is cropped from the processed PDF with 15% padding and upscaled to at
   least 64 px tall.
   - It is read with its nearest printed label in the prompt: the label in the same layout region, to its left or
     directly above; otherwise the nearest printed line within two line heights.
   - When the label implies a date or a number (English patterns), decoding is limited by a `regex`.
   - The prompt asks for the exact text, with no corrections. The OCR reading is kept as the second reader.
4. **Score and flag.**
   - **Agreement:** 1 − the normalized edit distance between the reading and the OCR text, after case and
     whitespace normalization.
   - **Confidence:** starts as the lower of `exp(mean token log-probability)` and the agreement.
   - **Flags:** a block is `confidence: low` when any of its readings disagrees (agreement under `agree_min`,
     starting at 0.8) or scores under `read_min` (starting at 0.6).
   - **Calibration:** the formula and both thresholds are calibrated on GNHK's train split and checked on the other
     sets.
   - **Raw kept:** the raw reading is never replaced silently.
5. **Figures** moved to [VLM enhance](#vlm-enhance-rev-39).
6. **Table summaries** moved to M2c (§5 M2c), under the retrieval setting `retrieval.table_summaries`.

**The handwriting pass.** Steps 2–4 run after the tables pass (stages 5 and 5b) with handwriting reading on.
The failure rules below apply to M2b handwriting. VLM enhancement follows the publication and retry rules above.
- **Time:** its chunks get guards like the others (budget.py), with `vlm_per_page_budget_s` added per page; it
  starts at 5 and is fixed after the cost measurement.
- **Server unreachable or out of time:**
  - finished readings are kept;
  - other blocks keep their OCR text and captions;
  - the run gets an `errors` entry with stage `vlm` (`model_server_unavailable` or `timeout`);
  - pages the pass did not finish get `vlm_incomplete`;
  - the result is `partial`.
- A `vlm` error always makes the result partial. A reading that was not made has `source: ocr`, and its block is
  `low`.

**ParseResult additions** (additive, per block; §4 shows them in place):
- `handwritten` (bool): any line in the block is handwritten.
- `readings`: one per handwritten line, empty otherwise. Each reading holds:
  - `bbox`;
  - `source` (`vlm` or `ocr`);
  - `raw`, `ocr_text`;
  - `logprob`, `agreement`, `confidence`;
  - `model`, `revision`;
  - `label`: the printed label used in the prompt, or null.
- **Content rebuild:** a handwritten block's `content` is rebuilt in reading order. Each handwritten line takes its
  reading's text (`raw` from the VLM, `ocr_text` from OCR); printed lines keep their OCR text.
- `parse_confidence` takes the minimum with the readings' confidence.
- **Errors.** Handwriting uses stage `vlm` and adds the `vlm_incomplete` page error code.

**Studio:**
- **Configuration panel:** a "Read handwriting with the VLM" switch. Turning it on
  warms the model server.
- **Handwritten blocks:**
  - marked with a badge;
  - each reading shows its crop next to its transcription, and the OCR text as the second reader with the
    agreement;
  - they can be filtered to low confidence.

**M2b Definition of Done**

| Criterion | How it is verified |
|---|---|
| Golden set exists | A GNHK copy verified against the paper's counts; private holdout pages per category with ground truth and recorded consent; Form6000 if its authors grant permission |
| Handwriting is found | Recall and precision of handwritten-line detection, and of the printed-or-handwritten choice, on GNHK and the form sets (targets fixed after the first measurement) |
| Reading beats OCR | Character and word error rates per source and category, VLM against the OCR-only baseline. The VLM must be better on the private holdout; public-set numbers are reported beside it, since a public set may be in the model's training data. The rate of readings that are real words but wrong is reported: wrong, every word in an English word list, and at least 2 characters from the truth |
| Flags can be trusted | Error rate among readings marked `high` stays under the agreed target; every disagreement with OCR is `low` |
| Nothing replaced silently | Automated: raw and OCR readings, model and revision present on every reading |
| Handwriting off changes nothing | Automated: with handwriting reading off, each fixture matches its output before M2b with the same enhancement settings |
| Parses wait for the server | Automated: in managed mode, a parse with VLM reading on stays queued without spending attempts until the server is ready |
| Model outages degrade cleanly | Automated: model server down → OCR text kept, `vlm` error, `vlm_incomplete` pages, `partial` |
| Cost measured | Seconds per page with and without handwriting on the 24 GB GPU; fixes `vlm_per_page_budget_s` |
| Nothing outlives deletion | Any stored handwriting crops are purged with the attempt prefix. Model-server request logging stays off |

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
the current parse as context ([VLM enhance](#vlm-enhance-rev-39)), (b) Studio human review queue. A route ships
only when evals show it improves the metric. Cost and latency are recorded per route.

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
| OCR | RapidOCR (PP-OCRv6 small, English; ONNX Runtime on the CPU, PyTorch on the GPU) | Apache-2.0 | Same models everywhere; the ONNX files ship in the wheel, the GPU image downloads the PyTorch weights at build time |
| Page orientation | Tesseract OSD | Apache-2.0 | Detects 90/180/270° scans; RapidOCR's per-line 180° check is off (it turned upright lines upside down) |
| Formulas | CodeFormulaV2 (Idefics3, 316M) through Docling on Transformers, pinned revision, SHA256 checked; bfloat16 on the GPU, float32 on the CPU | CDLA-Permissive-2.0 | Display formulas to LaTeX from their image, at Docling's image size and batch of 5. About 1 s of GPU time a formula (math-heavy papers parse 2–11× slower), about 4 s on a Mac's CPU (`docs/symbol-benchmark.md`) |
| Table structure | TableFormer v1, ACCURATE | MIT code / CDLA-Permissive-2.0 weights | Spans, multi-level headers, borderless → HTML |
| Model server (M2a+) | vLLM, OpenAI-compatible API, one 24 GB GPU | Apache-2.0 | Serves every model below; structured outputs (`choice`, `regex`, `json`) for constrained reading; pooling runner for embeddings and reranking. SGLang is the fallback with the same client code |
| Search (M2a) | pgvector (`halfvec(1024)`), Postgres full-text, RRF fusion | PostgreSQL | One database for tenancy, deletion and backups; exact distance inside one document |
| Embeddings (M2a) | Qwen3-Embedding-0.6B | Apache-2.0 | 1,024 dimensions, 32K context, small enough to share the GPU |
| Reranker (M2a) | Qwen3-Reranker-0.6B | Apache-2.0 | Released with the embedding model |
| VLM (M2c, rev 3.9, M2b) | Qwen3.5-4B, thinking off for answers and reading, pinned revision, 0.5 of the GPU next to the embedding model and reranker (0.2 each) | Apache-2.0 | Answers, table summaries, figure summaries, low-confidence re-reads and handwriting. OCRBench 85.0, OmniDocBench 1.5 86.2 per its card |
| Figure classifier (rev 3.9) | DocumentFigureClassifier-v2.5 through Docling, pinned revision, loaded from local artifacts or baked into the GPU parse image | MIT | Labels figures so enhancement skips logos, signatures and similar classes |
| Quote check (M2c), reading agreement (rev 3.9, M2b) | rapidfuzz (`partial_ratio`, normalized edit distance) | MIT | Checks quotes against passages and compares VLM readings with base readings |
| Extraction LLM (M3+) | Qwen3.5-4B on the model server (the M2b model), JSON-schema-constrained output | Apache-2.0 | One model across milestones; a larger open model (Qwen3.5-9B in FP8) only where evals show the 4B falls short |
| VLM fallback (M6) | Qwen3.5-4B on region crops first; other open-weight candidates TableFormerV2, Granite Vision 4.1 4B (license to confirm) | Apache-2.0 | Chosen by eval results |
| Deployment | Single VPS with Docker Compose (web, api, worker, janitor, Postgres; Caddy for TLS once there is a domain and Studio login) — Contabo Cloud VPS 6 (§11.4); plus the model server (M2a+) on Modal from rev 3.8: one container on demand with an A10 (24 GB) or an L40S, about $1.55/h with an A10 and its CPU and memory, billed per second (before: a RunPod Secure Cloud RTX A5000, $0.27/h) | — | CPU-only x86_64 workers: CPU-only torch wheels, ONNX layout model to be benchmarked |
| Studio | Next.js (App Router), React, TypeScript, Tailwind CSS | MIT | Page PNG + absolutely-positioned overlays (no PDF.js in v1) |
| Formula display (Studio) | KaTeX 0.19 | MIT | Typesets `$$LaTeX$$` blocks and inline `\(LaTeX\)`; `trust` off, errors shown as written |
| Package mgmt | uv (Python), pnpm (web) | — | — |
| Tests | pytest + generated PDF fixtures (reportlab, dev only) | — | — |

**License guardrail:** no AGPL/GPL or "non-commercial" dependencies in the
product path (excludes PyMuPDF, Surya, Marker, Ultralytics YOLO models).
Self-hosted model weights must carry an OSI-approved license (Apache-2.0, MIT,
BSD); custom terms are excluded (Gemma, Health AI Developer Foundations /
MedGemma, OpenRAIL variants such as Chandra, Llama community). Training and
evaluation data are checked separately: IAM and IMGUR5K, for instance, are
non-commercial, so neither is used for evaluation and TrOCR's handwriting
checkpoints are out. GNHK (CC BY 4.0) is used with attribution; Form6000 only
with its authors' written permission.

## 7. API (v1)

All routes are under `/v1`, authenticated with `Authorization: Bearer <api_key>`
and scoped to the key's organization.

| Method | Path | Milestone | Notes |
|---|---|---|---|
| POST | `/documents` | M1 | multipart upload → `202 {document, job}` and enqueues a parse. Optional JSON form fields `retrieval` (M2a and M2c), `enhance` (rev 3.9) and `reading` (M2b) |
| GET | `/documents` | M1 | list, newest first, cursor pagination |
| GET | `/documents/{id}` | M1 | metadata with `retrieval` (M2a and M2c), `enhance` (rev 3.9) and `reading` (M2b), plus latest parse job status |
| GET | `/documents/{id}/parse` | M1 | current published `ParseResult`, which may be a preliminary result on the first parse. An existing final stays current during a re-parse or after it fails. `409` before any publication |
| POST | `/documents/{id}/parse` | M1 | queues a re-parse. Optional body fields `retrieval` (M2a and M2c), `enhance` (rev 3.9) and `reading` (M2b), each kept when omitted. `409 already_running` |
| GET | `/documents/{id}/pages/{n}/image` · `/documents/{id}/pdf` | M1 | page image (WebP) and processed PDF of the latest result |
| GET | `/parse_results/{id}` · `/parse_results/{id}/pages/{n}/image` · `/parse_results/{id}/pdf` | M1 | one result and its files, unchanged by later parses |
| GET | `/parse_results/{id}/blocks/{block_id}/image` | rev 3.9 | org-scoped figure crop (WebP) with `Cache-Control: no-store`. `404` when the block has none |
| DELETE | `/documents/{id}` | M1+ | permanent deletion (scope `documents:delete`); `202` receipt while in progress (repeats return the same one and retry a failed cleanup), `204` once completely deleted, `404` for unknown or other-org ids |
| GET | `/deletions` · `/deletions/{id}` | M1+ | deletion activity and receipts: ids, status, stage, timestamps, counts; never content |
| GET | `/me` | M1+ | the calling key's org and scopes |
| GET | `/documents/{id}/file` | M1 | original upload |
| GET | `/jobs/{id}` | M1 | `queued · running · succeeded · partial · failed`, error and timings. While a parse is queued or running, `stage` (`queued`, `preparing`, `reading`, `tables`, `ocr`, `vlm`, `finishing`) and `eta_s` until final. Rev 3.9 adds `preliminary_parse_result_id` when the job has published a preliminary result. The same fields appear in a document's `job` |
| POST | `/documents/{id}/search` | M2a | `{query, limit?}` → `{parse_result_id, chunk_set_id, hits}`: each hit's kind, content, score, pages and cited blocks (id, type, page, bbox; a table row's cells); `409 retrieval_disabled`; `409 not_indexed` with the pending `job_id` or null; `503 model_server_unavailable`; managed mode: `503 model_server_starting` with `eta_s` |
| POST | `/documents/{id}/ask` | M2c | `{question}` (1–1,000 characters) → `{parse_result_id, chunk_set_id, status, answer, confidence, citations, passages, context, model}`: `status` is `verified`, `unverified` or `not_found`; each citation's passage, quote, `match` and cited blocks; synchronous, stores nothing; the same `409` and `503` errors as search (`503 model_server_unavailable` also without a VLM); `502 answer_failed` when the reply is cut off or invalid |
| GET | `/model-server` | M2a | `{state, phase, eta_s, error}`: `unmanaged` (run by hand), `down`, `starting` (with its `phase`), `ready`, `stopping` or `failed`; no document content |
| POST | `/model-server/warm` | M2a | managed mode: wants the server for the next 5 minutes, starting it if down (Studio calls it when retrieval or VLM reading is turned on); returns the same as `GET` |
| GET | `/parse_results/{id}/chunks` | M2a | `?size=` (200–8,000; default: the document's): that result's `variable` chunks with block ids, pages and cites, computed on request; only the document's own setting is indexed |
| POST | `/extract` | M3/M4 | `{document_id, schema, instructions?}` → job |
| GET | `/extractions/{id}` | M3/M4 | values + evidence + status per field |
| POST | `/split` | M5 | `{document_id, categories[]}` → job |
| GET | `/splits/{id}` · `/splits/{id}/groups/{gid}.pdf` · `/splits/{id}/export.zip` | M5 | — |
| GET/POST | `/review/items` · `/review/items/{id}/resolve` | M6 | review queue |

Limits (configurable): 50 MB per file, 500 pages per document, types PDF / PNG /
JPEG / TIFF.

The `enhance` object accepts `summarize_figures` (boolean) and `correct` (array of scope names). The default
while calibration is pending is `{"summarize_figures": true, "correct": []}`. The §5 benchmark determines
which correction scopes turn on by default. `{"summarize_figures": false, "correct": []}` disables enhancement.

## 8. Data model (Postgres)

- `organizations(id, name, created_at)`
- `api_keys(id, org_id, prefix, hash, created_at, revoked_at)`; only a SHA-256
  hash is stored, never the key itself
- `documents(id, org_id, filename, content_type, size_bytes, sha256, page_count, created_at)`
- `documents.latest_parse_result_id` → `parse_results`
- `jobs(id, org_id, document_id, kind, status, attempts, locked_until, error, created_at, started_at, budget_s, deadline_at, finished_at, stats jsonb)`
- `parse_results(id, org_id, document_id, job_id, attempt, status, phase, storage_prefix, parse_version, created_at)`: immutable, with at most one result per phase (`preliminary` and `final`) per job. `parse_version` identifies the base parser (a copy keeps its source's). Rev 3.9 also records the settings and VLM identity used for result reuse (§5)
- `documents.lifecycle` (`active` | `deleting`), `deletion_requested_at`, `providers_used`
- `jobs.writer_host/pid/started/lock/stopped_at`: the converter process writing the attempt, its writer lock, and when it was confirmed stopped
- `jobs.stage`, `eta_at`: what a running parse is doing and when its final result is expected (§3, estimated time left)
- `api_keys.scopes` (e.g. `documents:delete`)
- `deletions(id, org_id, document_id unique, actor_key_id, status, stage, requested/purged/completed_at, next_check_at, retained_until, locked_until, attempts, error_code, providers, objects_deleted, content_rows_deleted)`: no foreign keys, so the document's purge never removes it
- M2a: `documents.retrieval jsonb` (`{enabled, chunking: {mode, size}}`, retrieval off by default; M2c adds `table_summaries`, false by default)
- M2a: `chunk_sets(id, org_id, document_id, parse_result_id, mode, chunk_size, embedding_model, created_at)`, immutable, unique per (parse result, mode, size, embedding model, and from M2c chunker and summary model)
- M2a: `chunks(id, org_id, chunk_set_id, ordinal, kind, content, embed, block_ids text[], pages int[], cites jsonb, tsv tsvector, embedding halfvec(1024))`. `cites` holds ids and boxes, and `tsv` is generated from `embed`. `kind` is `chunk`, `table_row` or (rev 3.9) `figure`. Btree on `chunk_set_id`, GIN on `tsv`, no approximate vector index until cross-document search
- M2a: `jobs.kind` adds `index`
- M2a: `model_servers(id, state, phase, pod_id, ssh_host, ssh_port, started_at, ready_at, last_start_s, demand_at, error)`: one row, the managed model server's state, written by the supervisor; no document content
- M2c: `chunk_sets.chunker` (`chunking.VERSION`; 1 for sets made before M2c) and `chunk_sets.summary_model` (`model@revision` of the table summaries, or null when none were written). Both join the unique index `uq_chunk_sets_identity` on (parse result, mode, size, embedding model, chunker, summary model), NULLS NOT DISTINCT, which replaces `uq_chunk_sets_setting`
- Rev 3.9: `documents.enhance jsonb` (`{summarize_figures, correct}`, default in §7)
- M2b: `documents.reading jsonb` (`{vlm}`, VLM reading off by default)
- M3+: `extractions`, `splits`, `review_items` (each references a job)

Every query is filtered by `org_id`. Tenancy is built in from M1 because adding
it later means migrating every table and query.

## 9. Non-functional requirements

- **Latency targets (to be measured in M1 on the intended worker, then fixed):**
  digital PDF p50 ≤ 2 s/page, scanned p50 ≤ 5 s/page on a CPU-only worker; API
  reads p95 < 200 ms. Peak worker memory must fit the VPS plan with Postgres and
  the API on the same host. M2a: search p95 under 1 s for a 200-page document,
  measured against the target model server. On the VPS it measured 2.16 s
  against RunPod in Romania, since the VPS is in Australia
  (`docs/vps-rag-plan.md`). On Modal with Sydney ingress and Asia-Pacific
  compute (rev 3.8), the VPS's embed + rerank calls took 0.56–0.64 s at p95, and the VPS's haystack search
  p95 1.02 s, ask p95 2.82 s (2026-11-25, `docs/m2c-eval.md`). M2c: ask p95 under 10 s for a
  200-page document (7.4 s measured in Phase 9, on an RTX PRO 4000 Blackwell
  through the SSH tunnel; `docs/m2c-eval.md`).
- **Reliability:** jobs survive worker crashes (lease + retry), with a time budget
  that scales with page count; failures carry a readable error.
- **Security:** TLS everywhere; encryption at rest (S3 SSE-KMS, encrypted RDS);
  hashed API keys; org isolation in every query; retention policy with
  auto-delete (default to be decided); customer data never used for training;
  PDFs parsed only in workers, with no embedded-JS execution; uploads checked by
  magic bytes, size, and page count. From M2a, models are self-hosted, so
  document content goes only to our own model server, which logs no requests
  and stores nothing. From rev 3.8 that server runs on Modal, where TLS ends at
  Modal's proxy; Modal also runs the GPU parse service.
- **Observability:** structured JSON logs with `job_id` and `org_id`; per-stage
  timings; metrics for pages/min, p50/p95 per page, failure rate, and model
  tokens and GPU seconds per job.
- **Quality:** every milestone adds golden fixtures and metrics to the eval
  harness. M6 depends on this history of measured failures.

## 10. Repository layout

```
docintel/
  SPEC.md
  backend/            Python package `docintel` (api, worker, parse, retrieval, gpu, db, storage), tests/,
                      fixtures, tools/ (bench, eval_search, table_bench, label_bench; M2c: eval_ask; M2b: hw_bench, handwriting/)
  backend/docintel/gpu/   the GPU provider and the connections to it: the Modal apps for parsing and for the
                      models, the worker's parse client, the model client, the supervisor and its state
  web/                Next.js Studio
  scripts/dev_db.sh   local Postgres cluster for development (no Docker needed)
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

Resolved in rev 3.6 (2026-11-10): M2b approved in detail (§5).
- **Setting:** VLM reading is a per-document setting, off by default, and parses with it on wait for a managed
  server.
- **Readings:** one per handwritten line.
- **OCR:** keeps lines down to a score of 0.1 for classification.
- **Figures:** they get a description, their text, chart data and a crop route.
- **The `vlm` pass:** it adds `vlm_per_page_budget_s` (starting at 5) to its chunks' guards, and its failures make a result
  `partial`.
- **Table summaries:** they join a chunk set's identity.
- **Prior-driven errors:** a wrong reading made of dictionary words at least 2 characters from the truth.
- **GPU:** split 0.2/0.2/0.5, with the RTX A4500 dropped.
- **Line detection:** RapidOCR is measured against Tesseract on the golden set.
- **Golden set:** public data first (item 8).

Resolved in rev 3.7 (2026-11-17): M2c approved in detail (§5), built before M2b resumes.
- **Order:** M2c takes M2b's VLM process and table summaries; M2b's other steps wait, unchanged.
- **Keyword search:** a plain query matches any of its words, those matching all of them first; web-search syntax
  keeps its meaning.
- **Eval v2:** labels that don't depend on the parse, each miss traced to a stage, no LLM judge, and a 200-page
  manual plus vocabulary, multi-part and scoped questions.
- **Continued tables:** linked in the index only; stitching stays in M4.
- **Chunk sets:** the chunker version and the summary model join the identity, so a chunker change makes sets stale.
- **Fusion:** RRF k is 10, not 60, so an entry first in one list reaches the reranker (measured after continued
  tables).
- **Ask:** synchronous, stores nothing; search context; quotes checked `exact` or `fuzzy`; blocks
  found from `result.json`, read once per question.
- **Confidence and abstention:** `high` only when every citation is verified and every cited block is `high`; an
  abstain threshold of 0.02 on the best reranker score.
- **Table summaries:** a retrieval setting, off by default until measured to help.
- **Speed:** ask p95 under 10 s for 200 pages (7.4 s measured).

Resolved in rev 3.8 (2026-11-25): the model server moves to Modal (§3), so one GPU vendor runs parsing and models.
- **Shape:** a Modal app of its own, one container on an A10 (else an L40S) with the three vLLM processes, one URL.
- **Access:** Modal proxy auth tokens, one per machine.
- **On demand:** the supervisor keeps the container while there is demand; Modal stops it when nothing does.
- **Cost:** about $1.55/h, ×1.15 for the Asia-Pacific region, against RunPod's $0.27/h. Accepted for one vendor and
  for latency from the VPS; billed only in use.
- **Keeping the container:** requests every 30 s; it stops about a minute after they stop.
- **Region:** Sydney ingress (`ap-southeast-2`) and Asia-Pacific compute (`ap`); Australian compute had no GPU.
- **Cold starts** took 271–527 s, no faster than RunPod's 252–497 s. With GPU memory snapshots, a restored start is
  ready in 19–29 s. The first start after a deploy, or on a host without a snapshot, takes 5–12 minutes. Results match
  a start without snapshots (`docs/model-server.md` §4).
- **RunPod:** removed on 2026-11-25, when RunPod could no longer create the VPS's pod (network volume not found).

1. **Product name**: `docintel` is the working name for the folder and package.
2. **Tenancy and auth in M1**: org + API keys now (recommended). Studio user
   login (Clerk / WorkOS / Auth0) before the first external user.
3. **Table model**: your spec sentence ends at "…trained on table structure
   decomposition by". TableFormer (IBM) is assumed. Microsoft's Table
   Transformer (TATR, MIT) is the other main option; it can be compared in M6.
4. **Deployment target and intended worker** (decided 2026-11-11): Contabo
   **Cloud VPS 6**: 6 shared vCPU (AMD EPYC), 12 GB RAM, 100 GB NVMe, about
   €7.50/month. It was chosen on price over OVHcloud VPS-3 (6 vCores, 12 GB,
   about $12–14/month, steadier CPU) and Hostinger KVM 4 (16 GB, $12.99/month
   only on a 24-month prepay). The stack runs with Docker Compose (`compose.yaml`,
   `docs/deploy.md`), with Postgres and storage self-hosted in its volumes; there
   is no GPU. M1 closes once `scripts/measure_host.py` has run there.
   - **Memory:** 12 GB holds one worker. The 207-page annual report peaked at
     4.7 GB worker RSS on the dev Mac (layout model on MPS, TableFormer on CPU);
     the measurement confirms the total with the API, Postgres, Studio and the
     janitor on the same host.
   - **CPU:** Contabo's shared vCPUs vary with the neighbours (third-party
     stability grades C to F), so the measurement is repeated at different hours
     and records CPU steal. Its EPYC 7282 is the same generation as the pod where
     scanned pages measured 7.9 s/page.
5. **Office formats**: DOCX/PPTX/XLSX need a LibreOffice → PDF step to get page
   geometry. Post-v1 unless needed sooner.
6. **Default data retention** for uploaded documents and results.
7. **Model server host after development**: M2a and M2c ran on a RunPod Secure Cloud RTX
   A5000 (development ran on an A40, 48 GB); from rev 3.8 the server runs on Modal, on demand. Always on, Modal
   would cost about $1,130 a month with an A10. For an always-on deployment and for medical documents, the shortlist
   in `docs/research-m2-rag.md` §10 applies: Hetzner GEX45 (€214/month, EU), or a
   host that signs a BAA (AWS g6, Google Cloud L4, or RunPod once a BAA is
   signed). Marketplace hosts (Vast.ai, RunPod Community) stay excluded.
8. **Handwriting golden set** (M2b), decided in rev 3.6 after a dataset check (2026-11-10):
   - **Public data first:** GNHK. Its CC BY 4.0 licence is confirmed by the official repository. The official
     download folders are empty, so we use a 2023 Hugging Face mirror, verified against the paper's counts before
     use.
   - **Form6000:** used only if its authors grant written permission; the user sends the request.
   - **A small private holdout:** 5 templates × 5–10 paid, consenting writers copying fictional data. It needs the
     user to recruit the writers and get a release reviewed (commercial testing, model training, no real personal
     data). M2b's Definition of Done closes only once it is measured.
   - **Excluded:**
     - IAM and IMGUR5K (non-commercial);
     - HumynLabs notes (the card contradicts its CC BY licence);
     - NIST SD19 (no licence stated, a fee in the catalog, boxed 1990s handprint);
     - synthetic sets such as OpenHand-Synth (not ground truth);
     - MNIST (isolated digits only).
