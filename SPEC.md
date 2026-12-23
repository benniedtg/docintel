# docintel v1 — Product & Technical Spec

Status: rev 4.2 · 2026-12-16 · Notebooks approved, not yet built (`docs/notebook-plan.md`).
Rev 4.1 · 2026-12-04 · M3 approved; data schema refined at the user's request. The golden set and scorer
are built (plan Phase 2); schema compilation is next.
VLM enhance approved 2026-12-02 and in implementation. M2a approved 2026-11-03 and built. M2c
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

Rev 4.0 (approved 2026-12-03): M3, fields extracted with evidence, in detail.
- **Contract:** `POST /v1/extract` takes a JSON Schema of single values and returns a job. Each field comes back with
  a value, the block or table cell and quote it was read from, a status and a confidence. `result` holds verified
  values only.
- **Checked by code:** a quote must be in its cited block or row, and the value must read back from the quote.
  `verified` means copied faithfully from where it is cited, not that the right field was picked.
- **Follows the parse:** extraction reads one final parse result; a request made during the first parse waits for
  it, an identical request returns the stored extraction, and a newer parse marks it `stale`.
- **Long documents:** the whole document when it fits the 8K context, otherwise one search per field; the job builds
  a missing index itself.
- **Workers:** a worker can claim only model-bound jobs (index, extract), so they don't queue behind long parses.
- **Golden set:** generated business documents as the gate, real accounting, legal and arXiv documents as the full
  tier, built before the extractor.

Sections updated: §1, §3, §5 (M3), §7, §8, §9, §10 and §11. Plan: `docs/m3-plan.md`.

Rev 4.1 (2026-12-04, user-requested data-schema refinement): field descriptions guide extraction; required key
presence and nullable values are separate; JSON/Pydantic inputs share one compiler and preflight validator.
Expanded size counts and limits are explicit. Defaults never fill missing evidence. Results expose their schema
validity separately from field verification. This replaces rev 4.0's ignored-`required` rule; completed golden
work is retained. Details: the plan's Data schema section and Phase 3. Sections updated: §5, §7 and §8. After review
the same day: groups pack whole top-level objects; one `COMPILER_VERSION` replaces "compiler/profile version"; the
raw-schema limit counts compact JSON; `default: null` no longer warns; titles that only repeat their key are dropped.

Rev 4.2 (approved 2026-12-16): notebooks, a folder of documents you chat with.
- **Notebook:** a folder of files in docintel with one configuration (parse mode, enhancement, chunking, table
  summaries), chosen before its first file is parsed. Each file runs the existing parse and index jobs.
- **In step:** a file is known by its path. An unchanged re-upload does nothing; new bytes replace the file once
  their index is ready; a removed file is deleted. A configuration change re-processes every file while the old
  index keeps answering.
- **Kept:** notebook files don't expire. They go when removed, or with the notebook.
- **Metadata:** file info (path, type, pages, upload time, mode, title) and user tags. The title and path join each
  index entry's `embed` text. Search and chat filter on both.
- **Search and chat:** today's search over the notebook's chunk sets. A chat rewrites a follow-up into a standalone
  question, then answers as M2c does, citing file, page and blocks. Conversations are stored and purged with the
  notebook.

Sections updated: §1, §5 (Notebooks), §7, §8 and §11. Plan: `docs/notebook-plan.md`.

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
| M3 | Extract scalar fields with evidence | JSON Schema in → values + evidence (block or table cell, quote, bbox) out, each checked against the document |
| M4 | Extract tables and repeated records | Arrays of objects (line items, transactions), multi-page tables |
| N | Notebooks (rev 4.2) | A folder of files kept parsed and indexed, searched and chatted with as one; answers cite file, page and blocks |
| M5 | Split packets, export page groups | Page ranges per document type; per-group PDF / ZIP export |
| M6 | Targeted review from measured failures | Eval harness drives VLM re-checks and a human review queue |

**Not in v1:** Edit (form filling, PDF/DOCX modification), workflow builder,
webhooks, Office formats with layout geometry (DOCX/PPTX/XLSX), search or answers across an
organization's documents outside a notebook, billing/metering, SSO,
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
  - an extract job (M3) queued or running whose document has a final parse result;
  - a parse queued or running for a document with retrieval, VLM enhancement (rev 3.9) or VLM handwriting (M2b) on;
  - a search or a question (M2c), or retrieval turned on in Studio (each wants
    the server for 5 minutes).

  On Modal (rev 3.8) it keeps the container up while there is demand and stops
  keeping it after 5 minutes without; Modal then stops the container after its
  idle window. The supervisor keeps it with a request every 30 s: a request
  starts a container when none runs (answered `503` until it's ready), and a
  container stopped by itself 67–73 s after the last request (measured
  2026-11-25). So a supervisor that dies leaves nothing running, with no
  watchdog. While the server starts, index jobs, extract jobs (M3) and M2b handwriting jobs wait queued without
  spending attempts.
  Search and ask answer `503 model_server_starting` with an estimate. Rev 3.9 enhancement jobs start the base
  parse while the server warms and wait at the `vlm` pass (§5).
  Without managed mode the server is run by hand.
- **Job queue = Postgres table.** `FOR UPDATE SKIP LOCKED` claim, a lease
  (`locked_until`, 60 s) renewed by a worker heartbeat every 20 s, so crashed
  jobs are re-claimed within a minute whatever the document size; max 3 attempts.
  Renewal and completion are fenced on the attempt number and an unexpired lease. One less
  service than Redis, and enqueue is transactional with the document insert.
  Move to a dedicated broker only if throughput measurements require it.
- **Model-bound jobs get their own worker** (M3). A worker claims the oldest runnable job of any kind and runs one at a
  time, so an index or extract job would wait behind a long parse. `docintel worker --kinds index,extract` claims
  only those kinds and loads no parse models; compose runs one beside the main worker, which still takes every kind.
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

### M3 — Extract fields with evidence (rev 4.1)

M3 fills a JSON Schema of single values from one document's final parse result. Every value comes back with the
block or table cell and the quote it was read from, and code, not the model, checks each one. Arrays wait for M4.
Plan: `docs/m3-plan.md`. Constants marked *(measured)* start at the value given and are fixed by the plan's Phase 6
(`docs/m3-eval.md`), as M2c's were.

**Request** (`POST /v1/extract`, `{document_id | parse_result_id, schema, instructions?, force?}` →
`202 {extraction, job}`):
- **Parse:** the document's latest final parse result, or the pinned one (`409 not_final` when it names a
  preliminary result). A request made before the document's first final result is accepted, and its job waits for
  it (**Job**, below). If the parse fails, the extraction fails with `parse_failed`.
- **Reuse:** an extraction's identity is (parse result, schema hash, instructions hash, model@revision, extractor
  version, schema compiler version). Schema identity retains effective required/nullability and descriptions.
  A request matching a succeeded, queued or running extraction returns it; `force: true` makes a new one.
- **Instructions:** at most 2,000 characters (`422 invalid_request` beyond), sent to the model before the fields.

**Schema.** The root is an object. Leaves are string, number, integer, boolean, date or enum, inside objects at most
3 deep, and are named by dotted paths (`buyer.name`); M4 adds indexes (`line_items[0].amount`).
- **Field names/descriptions:** names are stable result keys; descriptions, titles and examples actively guide the
  model to the intended fact, period, units and format. They are not deterministic constraints. A title that only
  repeats its key or definition name (Pydantic writes one on every field, such as "Invoice Number") is dropped.
- **Enforced:** `type` (including a nullable pair), `properties`, `required`, `enum`, closed objects and
  `format: "date"` (values returned as `YYYY-MM-DD`). Other formats/constraints are rejected with their path.
- **Required/nullable:** each object's explicit `required` list controls key presence; `required: []` makes all
  its properties optional. Omitted `required` makes all properties required for extraction convenience, a documented
  difference from standard JSON Schema. Nullability is separate: add a null branch only when null is permitted.
  A required nullable key may hold null; an optional non-nullable key may be omitted but may not hold null.
  Effective nullability satisfies type and enum constraints together; normalization preserves enum scope in `anyOf`.
- **Normalized:** nullable `anyOf` of exactly one concrete branch and null; local `$ref` to `#/$defs/…`, expanded
  at every use without recursion. Nullable nested objects retain their properties; root stays non-null. Omitted
  `additionalProperties` becomes false; explicit true or a schema there is rejected. Empty objects, malformed
  enums/required names, duplicate raw keys, unsupported unions and colliding dotted output paths are errors.
- **Metadata only:** `default`, `$schema`, `$comment`. Warn `default_not_applied` for a non-null default
  (`default: null`, which Pydantic writes on every optional field, is silent); never insert default values
  into extracted data or evidence. Missing bool/int values never become false/0. Defaults belong to explicit client
  post-processing, outside the cited result.
- **Python:** the schema compiler accepts a dict or Pydantic v2 `BaseModel` class, using
  `model_json_schema(mode="validation")`; HTTP accepts JSON only. `T | None` makes a field nullable, while a default
  such as None makes it optional too. The model adapter inserts explicit required lists, including [] for
  all-optional objects/definitions, before the extraction convenience default applies. Direct Pydantic/Zod JSON
  exports must supply explicit lists too; they then use the same compiler, not a second interpretation.
  `schema_from_model` serves in-process callers; HTTP clients copy the same short adapter from the docs.
- Anything else is `400 invalid_schema`, listing every offending path and keyword. An array is
  `400 unsupported_schema` (M4). Issues use JSON Pointer paths. M4 will count an array's item schema once, not each
  returned row; arrays never form the root.
- **Limits** *(initial, measured in Phase 6)*: 100 expanded scalar leaves, 300 expanded property occurrences,
  3 object levels (root = 1), 24,000 Unicode characters across expanded keys/string values, 1,000 characters per
  description, 32,768 UTF-8 bytes of the submitted schema as compact JSON (indentation doesn't count). References
  count at each use and stop expanding at a limit
  or cycle. Objects do not count as leaves; nullable wrappers do not increase depth. These are DocIntel limits,
  not the larger limits of the guide that informed them. Grouping does not reset the schema's limits.
- **Preflight:** `POST /v1/extract/validate-schema` runs the shared compiler without inference and returns the
  normalized schema, hash, expanded counts and warnings. Run uses the same validation before enqueue. Both routes
  parse the raw request body themselves, so a duplicate key anywhere is rejected rather than silently kept. Persist
  the submitted/normalized schemas, compiler version and size summary; schema changes invalidate reuse. The compiler
  version (`COMPILER_VERSION`) is bumped whenever normalization, the schema's prompt rendering or the reply schemas
  change.

**Pipeline** (the worker, job kind `extract`):
1. **Document view.** Each block is one line, `[p1-b3] Key Value: Invoice No: INV-001`. A table is one line per row,
   header row first, each with a row id (`[p3-b2.r4]`: row 4 of block `p3-b2`, numbered as in `cells`). A page header
   or footer with the same text on at least half the pages is sent once. Figure text the VLM wrote is marked as not
   the document's own. The view sits in a fenced block introduced as data to read, never as instructions.
2. **Groups.** In schema order, each root-level scalar is a unit of one leaf and each top-level object (with all
   it holds) a unit of its leaves. Units are packed into groups of at most 8 leaves *(measured)*; a unit that doesn't
   fit starts the next group, and one larger than 8 is cut into runs of at most 8. Small objects share a call.
3. **Context**, `auto`:
   - `document`: the whole view, when it fits the budget *(measured)*: M2c measured 0.254 prompt tokens per
     character plus 362, and up to 0.47 per character for table text. The document comes first and the fields
     last.
   - `search`: otherwise, one hybrid search per field, with its name and description as the query. A group reads the
     union of its fields' hits, best first, up to the budget, put back in reading order. Without a chunk set, the job
     builds one at the default chunk size itself, even when the document's retrieval is off; it never queues an index
     job to wait for.
   - Whether `document` is used at all (ask always searches, M2c) and whether a pass over page windows helps fields
     still `not_found` are decided by measurement.
4. **Reply.** Qwen3.5-4B (thinking off, temperature 0), one call per group, constrained to JSON. Each field has its
   `evidence` before its `value`: at most 3 items, each a block or row id (from an enum of the prompt's ids) and a
   quote of at most 200 characters; then the value in the field's type, or null. Groups run in parallel, at most 4
   per extraction *(measured)*, so extraction doesn't crowd out ask and enhancement on the shared VLM. A reply cut off
   (`finish_reason: length`), refused or invalid marks its group's fields `error`; the other groups are kept, and the
   extraction is `partial`.
5. **Check** (code, not the model). An evidence item is verified when both hold:
   - its quote is in the cited block or row (M2c's `match`: exact, or `partial_ratio` ≥ 90). A quote found in another
     block of the prompt moves its citation there, as M2c's other-passage check does;
   - the value reads back from the quote: a number from "1,234.50" or "(1,234)" (separators, brackets as negatives,
     currency signs, percent); a date in any valid reading of it; a string by M2c's `normalize`, fuzzily, and
     against the cited block's text when it is longer than the quote; a checkbox state from ☒ or ☐. A value that
     can't be read back (an enum written in other words, a yes or no answered from prose) records
     `value_check: "n/a"`.

   For a cited row, the evidence is the cell that holds the value: its row, column and box.
6. **Repair.** A field that fails the check is asked once more, alone, with its cited block's real text and the
   reason. It is behind a setting, on only when measurement shows a gain and repaired fields' own precision holds,
   since the reason invites the model to fit the value to the quote. A repaired field is marked and never `high`.
7. **Status** per field:
   - `verified`: at least one evidence item passes the check. It means the value was copied faithfully from where it
     is cited, not that the right field was picked: a subtotal quoted as the total verifies.
   - `unverified`: a value whose evidence fails.
   - `not_found`: a null value.
   - `error`: its group's reply failed.
8. **Confidence.** `high` only when the field is verified with `value_check: "match"` (not `n/a`, and not a date
   that reads two ways, such as 03/04/2026), every cited block is `high` (a figure the VLM described counts as `low`,
   as in M2c), the repair pass didn't answer it, and `extract_confidence` reaches its type's threshold *(measured)*.
   - `extract_confidence` comes from the model's per-token probabilities for its choice of block or row and for the
     value. A signal is kept only if it predicts errors on the golden set.
   - `granular_confidence.weakest` says whether the parse side or the extract side made a field low.
   - A ParseResult's `extract_confidence` stays null: results are immutable, and extract confidence belongs to an
     extraction's field.
   - Studio can display an available `extract_confidence` as a 0–100% extraction confidence score, with the parse
     score separate. A token probability is not a measured probability of a correct field: report observed
     correctness by score band and field type before making that claim. A rejected/unavailable numeric signal is
     null (Not scored in Studio); the high/low badge still follows the rules above. A user-selected display
     threshold changes neither scores nor status and is separate from the measured per-type thresholds.

**Response** (`GET /v1/extractions/{id}`):

```jsonc
{
  "extraction_id": "ex_…", "job_id": "job_…", "document_id": "doc_…", "parse_result_id": "pr_…",
  "status": "queued" | "running" | "succeeded" | "partial" | "failed",
  "error": null,                                    // {code, message} when failed: parse_failed, model_server_unavailable, …
  "stale": false,                                   // the document has a newer final parse result; computed at read time
  "schema_hash": "sha256:…", "model": "Qwen/Qwen3.5-4B@…", "extractor_version": 1,
  "schema_valid": true, "schema_issues": [],        // result validation, separate from grounding/job status
  "result": { "invoice_number": "INV-001", "buyer": { "name": "Acme Pty Ltd" }, "due_date": null },
                                                    // verified values only; missing keys/nulls follow Schema above
  "fields": {                                       // every leaf, by dotted path
    "invoice_number": {
      "value": "INV-001",
      "status": "verified" | "unverified" | "not_found" | "error",
      "confidence": "high" | "low",
      "granular_confidence": { "parse_confidence": 0.98, "extract_confidence": 0.95,
                               "weakest": "parse" | "extract" | null },
      "evidence": [ { "block_id": "p1-b3", "row": null, "type": "Key Value", "quote": "Invoice No: INV-001",
                      "match": "exact" | "fuzzy" | null, "value_check": "match" | "mismatch" | "n/a",
                      "bbox": { … }, "cell": null } ],   // a table value: row is set and cell is {row, col, bbox}
      "context_blocks": ["p1-b1", "p1-b3", …],      // what the model saw; only with ?expand=context
      "repaired": false,
      "error": null                                 // {code: "truncated" | "invalid_reply", message}
    }
  },
  "usage": { "calls": 3, "prompt_tokens": 14200, "completion_tokens": 900, "seconds": 11.4 },
  "processing": { "strategy": "document" | "search", "groups": 3, "repairs": 1 }
}
```

`result` holds verified values only, so a program that reads nothing else never takes an unverified value for a
checked one. With no verified value, a nullable leaf is null; an optional non-nullable key is omitted; a required
non-nullable leaf keeps a null diagnostic placeholder and reports `missing_required_value`. In that last case the
result is deliberately invalid (`schema_valid: false`), rather than fabricated. Real 0 and false survive unchanged.
For objects with verified descendants, assemble recursively. With none, return null if nullable, omit if optional
and non-nullable, otherwise assemble the required object. Child requirements apply only when their parent is
present/non-null. Validate the assembled result against the normalized schema and return pointer-specific
`schema_issues`; execution success, grounding and schema validity remain separate. `fields` always holds every
leaf's status/evidence; Studio shows a `not_found` field's `context_blocks`.

**Job.**
- It is claimed only when its document has a final parse result, or its parse has failed (the job then fails with
  `parse_failed`), and, in managed mode, when the model server is ready. Both are claim conditions, never waits inside
  a running job: a single worker held by a waiting extraction could never run the parse it waits for.
- It runs on any worker that takes its kind, the model-bound worker included (§3).
- Its budget comes from measured times; each model call keeps `vlm_timeout_s`. A model server that stays down fails
  the job with `model_server_unavailable` after its retries.

**Storage, deletion and logs.** The `extractions` row (§8) holds ids, status, hashes, the schema and instructions,
model and counts. Values and evidence go to `result.json` under `documents/{doc}/extractions/{id}/`, which the
document's deletion fences and purges with everything else under its prefix; the rows are purged with the document.
Logs carry ids, counts, tokens and seconds, never a value, quote, schema text or instruction.

**Golden set.** Built before the extractor; versioned (runs are compared on one pinned version), tagged, and grown
from failures. An item is retired with a reason, never rewritten.
- **Tier A, generated (the gate):** invoices, a purchase order, a registration form with checkboxes, a letter, a
  contract and an annual report's cover page. Their decoys are labelled (invoice, due and order dates; seller and
  buyer; subtotal and total), with absent fields, dates that read two ways, long strings, needles in the 200-page
  manual and scanned twins: about 500 present and 200 absent fields.
- **Tier B, real (the full tier):** accounting, legal and arXiv documents from `docs/field-eval-plan.md`, whose F2
  (a download list the user approves first), F3 (labels) and F7 (rules) apply. Single values only, labelled from
  each document's structured version and placed on pages through the PDF's text layer, never from our parser: about
  200 values and 50 absent fields, split dev and holdout by document. It stays in `~/datasets/field-eval`, outside
  the repo.
- **Measures** (`tools/eval_extract.py`): field accuracy, copy errors (a verified value its cited text doesn't hold),
  wrong-field picks (a decoy cited), coverage, absent fields given a value, evidence accuracy, and each miss put down
  to its first failing stage: parse, context, extraction or verification. Seconds, calls and tokens per document.
- Constants are tuned on Tier A and Tier B's dev half; holdout only checks them.

**Backend trial, then Studio.** Before any Studio work, extraction is tried end to end through a try tool (a field
table and page images with the evidence boxes drawn on) and the API, on both tiers and on the user's own documents,
which stay outside the repo. The user approves its report. Studio then gets an Extract panel per document: a schema
editor checked as you type by the shared preflight route, with required/nullable flags, expanded size counts,
path-specific errors and default warnings; Run, a field table (value, status, confidence), the evidence highlighted
on the page (the cell for a table value), what the model saw for a `not_found` field, a `stale` banner with Re-run,
and two result views of one stored extraction:

- **Results:** a readable schema-driven field table/form with typed values, status, a confidence badge/gauge and
  clickable source evidence. Available extraction scores display as percentages labelled Extraction confidence;
  the parse score is separate in field details. Unavailable scores display Not scored; missing/error fields keep
  their status rather than a zero score.
- **JSON:** formatted typed `result`, with a Full response option including `fields`, confidence and evidence.
  Copy/download export the selected view. Unverified values are visible for review in Results / Full response,
  while `result` keeps its verified-only contract.

A confidence threshold slider (for example 80%) shows total fields, scored fields below threshold and unscored
counts. All fields / Below threshold filters help inspect scores; Needs review retains unverified, not-found,
error and rule-based low-confidence fields regardless of score. The slider changes only the Results display,
never extraction, values, scores, status or JSON preview/export. Confidence percentages are scores; correctness
probabilities require calibration against independently labelled values.
Earlier runs' schemas can be reused; there is no saved schema library in M3.
Run waits for valid schema input; result schema issues remain visible in both result views.

**M3 Definition of Done**

| Criterion | How it is verified |
|---|---|
| Data schema is explicit | Required/optional and nullable are tested separately, including nested objects; Pydantic/JSON share one compiler; defaults never fill missing evidence; result-schema issues are visible |
| Schema limits are enforced | At/beyond-limit tests and repeated-reference counts; preflight and Run agree on pointer-specific errors without model calls |
| Golden set exists | Tier A and Tier B built, versioned and tagged; labels from generators and structured versions only; Tier B's licences recorded; the user's spot check done |
| Values come with evidence | Automated: every verified field cites a block whose text holds its quote, with the block's box; a table value cites its row and the cell holding the value |
| Unverified is never passed off as verified | Automated: invented quotes, invented ids and a wrong value with a real quote come back `unverified`; `result` holds verified values only |
| Copies are faithful | Tier A: copy errors under 1% of verified fields (provisional, fixed after the first measurement) |
| `not_found` is honest | Tier A: at most 2% of absent fields given a value (provisional, fixed after the first measurement) |
| Accuracy is measured | `docs/m3-eval.md`: per tier and field, field accuracy, copy errors, wrong-field picks and misses by stage; Tier B's holdout beside its dev half |
| Long documents | The manual's needle fields are found; no prompt exceeds the context; a cut-off group fails only its own fields |
| Extractions follow the parse | Automated: a request made during the first parse waits and runs on the final result; a repeated request returns the stored or running extraction without a model call; a re-parse makes it `stale` |
| No waiting behind parses | Automated: with a long parse running, an extraction runs on the model-bound worker |
| Outages degrade cleanly | Automated: model server down → the job waits (managed) or retries, then fails with `model_server_unavailable` |
| Organization isolation | Automated: org B gets `404` for org A's documents and extractions |
| Nothing outlives deletion | Automated: rows and results purged with the document; logs hold no value, quote or schema text |
| Backend trial | Its report on both tiers and the user's own documents, approved by the user before Studio work starts |
| Studio | Define a schema, run it, inspect Results or JSON and click a field to see its evidence; confidence filtering preserves values/exports and keeps review-needed/unscored fields accessible |
| Cost measured | Seconds, calls and tokens per document by page count; the §9 target is fixed |

### Notebooks (rev 4.2)

A notebook is a folder of files in docintel that is searched and chatted with as one. Its decisions (D1–D11) and
phases (N0–N6) are in `docs/notebook-plan.md`; this section is the contract.

**Configuration.** `notebooks.config` = `{parsing, enhance, retrieval: {chunking, table_summaries}}`, validated by the
documents' own models (`ParseConfig`, `EnhanceConfig`, `RetrievalConfig`), with `vision` refused when it isn't
available, as batches do. It is chosen when the notebook is made, before any file. A file added to the notebook gets
a copy in its document's `parsing`, `enhance` and `retrieval` columns, with `retrieval.enabled` and
`retrieval.file_context` true, so the parse and index jobs run unchanged.

**Files.** A file is a document with `notebook_id` and `notebook_path` (its relative path, at most 500 characters,
`/`-separated, no `..`). A document belongs to at most one notebook. At most `DOCINTEL_NOTEBOOK_MAX_FILES` (200)
current files per notebook; the existing per-file limits apply. Notebook files are uploaded with `retention_hours`
null: they never expire.
- **Add:** a path the notebook doesn't have makes a document and enqueues its parse.
- **Unchanged:** the same path with the same SHA256 makes nothing and returns the current file.
- **Replace:** the same path with a new SHA256 makes a new document with `replaces_id` set to the current one. When
  its chunk set is ready, one transaction clears `replaces_id` and requests deletion of the old document. Until then
  the old one answers. A newer replacement of the same path deletes a pending one first. A failed replacement
  leaves the old file current and shows the failure.
- **Remove:** requests the document's deletion (§3 "Document deletion") and its pending replacement's.
  `DELETE /v1/documents/{id}` on a current notebook file does the same.
- **Back to the current bytes:** uploading the current file's own bytes while a pending replacement with other bytes
  exists deletes that pending replacement (the folder is the truth) and returns the file unchanged.
- **Status**, derived from jobs: `queued`, `parsing` (with the job's `stage` and `eta_s`), `indexing`, `ready`,
  `updating` (ready, with a newer version or configuration in progress) or `failed` (with the job's error code). The
  notebook reports a count per status.

**Configuration change.** `PATCH` takes a `config` whose top-level sections (`parsing`, `enhance`, `retrieval`)
each replace the stored section; sections left out keep their values. `enhance.correct` is compared sorted. A
config equal to the stored one changes nothing. A new `config` raises `config_version` and, for each current file, enqueues a re-parse
when `parsing` or `enhance` changed, otherwise an index job when only `retrieval` changed. A file whose
`notebook_config_version` is behind is `updating`. A change while one is in progress is `409 config_change_running`.

**Serving.** Notebook search uses, for each current file, the chunk set for its configuration on its latest final
result when it exists, otherwise its newest chunk set. Per-document search keeps its `409 not_indexed`.

**File info and title.** `file.path`, `file.type` (`content_type`), `file.pages`, `file.uploaded_at`
(`created_at`), `file.mode` (`parsing.mode`) and `file.title`: the first `Title` block on the first two pages of the
final result, else the filename without its extension. The filename form is written to `documents.title` when the
file is added, and the index job replaces it.

**File context.** With `retrieval.file_context` (false by default; set by notebooks only, so a client's `true` on a
loose document is a `400`) each entry's `embed` text starts with the file's guide (below), else its title, and its path
before the heading path. The path is written so Postgres full text splits it into words: spaces around each `/`, the
extension in parentheses, then the name as it is, for a question that gives it ("Annual report 2024 of Northwind —
reports / 2024 / annual (pdf), annual.pdf › Appendix › Table 3"). Written plainly, a path is one `file` token and its
words never reach keyword search. `content` doesn't change. `chunk_sets.file_context` holds the
prefix (or null) and joins the chunk set identity: a set matches when it has a prefix exactly when
`file_context` is on (the prefix is fixed for one parse result and document).

**Guide.** With a VLM configured, the index job has it write one line on what a notebook's file is, from the file's first
8,000 characters (running headers included): its title, the kind of document, who it is from or about, and the period,
date or version, as far as the text says. The prompt names no kinds of document. `chunk_sets.guide` holds it, cut to 200
characters ("" when the model wrote none). It names the file in the file context and in the answer prompt's list of files;
responses and Studio keep showing `file.title`.

**Page summaries.** With a VLM configured, the index job has it summarize each page of a notebook's file in two or
three sentences, from the page's text (running headers and footers left out) and the heading the page starts under; a
page under 200 characters is its own summary, and one too long for the model gets none. Each is an entry of the file's
chunk set with `kind` `page` and the file context before it. Only a detailed answer searches them, to find pages: they
are never a hit of a search, shown or quoted. `chunk_sets.page_model` (`model@revision+guide`, or null; without
`+guide` in sets made before guides) joins the identity; a file indexed without them or without a guide keeps
answering from its set until `docintel reindex` builds the new one, without a new parse.

**Tags.** `documents.tags`, an object of at most 20 keys matching `[a-z0-9_]{1,40}`. A value is a string of at most
200 characters, a number or a boolean; a date is written `YYYY-MM-DD`. Tags are set at upload or edited later.
They are never embedded, so an edit enqueues no job.

**Filters.** Notebook search and chat messages take `filters`: up to 10 `{field, op, value}`, all of which must hold.
- `field` is `tags.<key>` or a `file.*` field.
- `op` is `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `in` or `nin` (a list of 1–100 values), plus `prefix` for
  `file.path`. Numbers compare as numbers, strings as text; booleans take `eq`, `ne`, `in` and `nin` only.
  `file.uploaded_at` takes an ISO 8601 date or datetime (a date is its start, UTC).
- A file without the tag matches no condition on it.
- An unknown field, an operator that doesn't fit, or a wrong value type is `400 invalid_filter`, naming the filter's
  position.

The ticked `document_ids` and the filters select the notebook's current files in one query before search, so no
hit is filtered out after ranking. Responses carry `scope: {files, ready}`. No file in scope gives no hits; files in
scope with none ready give `409 notebook_not_ready`.

**Search.** `POST /v1/notebooks/{id}/search` runs M2a search over the selected files' chunk sets: 50 vector and 50
keyword candidates filtered by `chunk_set_id = ANY(...)` and `org_id`, RRF, rerank of 30. Each hit adds
`document_id`, `filename`, `path` and `title`. Exact distance until N3's measurement says otherwise (target: p95
under 1 s at 200 files).

**Chat.** A conversation belongs to a notebook. Posting a message `{content, document_ids?, filters?}`:
1. with earlier turns, rewrites it into a standalone question from the last 6 turns (Qwen3.5-4B, constrained JSON,
   temperature 0);
2. searches the notebook with it;
3. answers through the M2c pipeline (context budget, abstain threshold, quotes before the answer, quote check,
   block location), with passages labelled `[n] (path, page p)` (path cut to its last 120 characters), a list before them
   of what each of their files is (its guide, else its title, cut to 80; 2,400 characters together), a notebook's own
   instruction, which says that a
   passage's facts are about whom its file is about, and a reply whose `found` comes last, after the answer;
   a question that asks for more than a fact gets a detailed answer instead (below);
4. stores the user's message (with its `document_ids` and `filters`) and the answer (content, citations, status).

A **detailed answer** (a summary, explanation, comparison, steps, reasons, results or main points) takes about 20 s:
- the model says, beside the search, which kind of question it is, and for this kind names five topics of a full answer.
  Each topic is searched too (vector and keyword, no reranker) and all hits are fused, the question's own counting
  twice; entries under a References or Bibliography heading are left out;
- beside those searches, the question is searched in the page summaries, and the model picks the pages a full answer
  needs from the best of them (20,000 characters). The chunks on those pages are taken in turn with the hits, up to
  32,000 characters;
- two calls side by side say whether their half of the text answers the question or some of it: a sure no (0.9) of both
  is `not_found`. Then four calls side by side write points from a quarter each, every point with a heading and a quote
  before it, in lines a regex constrains (not JSON, where a formula's backslashes are escapes). Repeated points are
  dropped, and the first 24 stay: the first calls read the best passages. Last, calls side by side write the overview
  from these points (40 words at most), write them again as short notes, eight a call, and, when they stand under more
  than seven headings, name three to seven and put each point under one. These calls leave no point out, and one whose
  note has a number it doesn't have stays as it was.

Its `content` is Markdown: the overview, then `**heading**` lines, each followed by `- point [n]` lines, where `n` is the
number of the point's citation from 1; formulas stand between `\(` and `\)`. Any unverified quote makes it `unverified`.

It is synchronous. One message at a time per conversation (`409 conversation_busy`), at most 500 messages
(`409 conversation_full`); deleting a conversation while a message is in progress is `409 conversation_busy` too. The
lock is taken after the model server is asked for, and held from the rewrite until the messages are stored. Errors are M2c's (a failed rewrite is `502 answer_failed` too), plus
`409 notebook_not_ready` when files are in scope and none is ready; with no file in scope the answer is
`not_found`. A failed message stores nothing. The response is the stored answer plus the standalone `question`, the
`passages` read and the `scope`; the question and passages are not stored. A conversation's `title` is its first
message, at most 80 characters. A citation whose document was later replaced or removed comes back with
`removed: true`. Logs carry ids, counts and seconds only.

**Deletion.** `DELETE /v1/notebooks/{id}` makes the notebook `deleting` (404 at once), requests deletion of every
file, purges its messages and conversations, and deletes the notebook row once its files are gone. Deleting a
conversation removes its rows at once. Both write a ledger line (`kind`: `notebook` or `conversation`; older lines
are documents), so a backup restore can't bring them back (§3 "Document deletion"). Tags, titles and
messages are content: purged with their rows, never logged (ids and counts only).

**Studio.** A Notebooks page: name, then configuration, then files or a folder (with optional tags); a notebook
view with Sources (files by folder, status, tags, ticks, Replace, Remove), a filter bar, chat with citations that
open the document viewer, and Settings.

### M4–M6 (outlines, each detailed before its milestone)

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
| GET | `/documents` | M1 | list, newest first, cursor pagination. Rev 4.2: loose documents only; a notebook's files are listed by `GET /notebooks/{id}/files` |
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
| POST | `/extract/validate-schema` | M3 | `{schema}` → normalized schema, hash, size counts and warnings; shared compiler, no inference; `400 invalid_schema` or `unsupported_schema` with pointer-specific issues |
| POST | `/extract` | M3 | `{document_id \| parse_result_id, schema, instructions?, force?}` → `202 {extraction, job}`; shared schema validation before enqueue; an identical request returns the existing extraction unless `force` (§5 M3). `400 invalid_schema` lists each offending path; `400 unsupported_schema` for arrays (M4); `409 not_final` for a pinned preliminary result; `422 invalid_request` for instructions over 2,000 characters. A document still parsing is accepted, and its job waits for the final result |
| GET | `/extractions/{id}` | M3 | status, `error`, `stale`, `result` (verified values only), `schema_valid`, `schema_issues` and `fields` (each leaf's value, status, confidence and evidence); `?expand=context` adds each field's `context_blocks` |
| GET | `/documents/{id}/extractions` | M3 | the document's extractions, newest first, cursor pagination: ids, status, hashes and counts, never values |
| POST | `/split` | M5 | `{document_id, categories[]}` → job |
| GET | `/splits/{id}` · `/splits/{id}/groups/{gid}.pdf` · `/splits/{id}/export.zip` | M5 | — |
| GET/POST | `/review/items` · `/review/items/{id}/resolve` | M6 | review queue |
| POST | `/notebooks` | rev 4.2 | `{name, config}` → notebook. `config` is `{parsing, enhance, retrieval: {chunking, table_summaries}}`; `400` for an invalid one, `vision` refused when unavailable |
| GET | `/notebooks` · `/notebooks/{id}` | rev 4.2 | list (cursor pagination) and one: name, config, `config_version`, file counts per status |
| PATCH | `/notebooks/{id}` | rev 4.2 | `{name?, config?}`; a config change re-processes every file; `409 config_change_running` |
| DELETE | `/notebooks/{id}` | rev 4.2 | deletes the notebook, its files and conversations; `202` while in progress |
| POST | `/notebooks/{id}/files` | rev 4.2 | multipart `file`, `path`, optional `tags` (JSON) → `202 {file, job}`; an unchanged file → `200 {file}`; new bytes at a path → a replacement; `409 notebook_full` past the file limit |
| GET | `/notebooks/{id}/files` | rev 4.2 | current files: path, title, file info, tags, status, pending replacement |
| PATCH · DELETE | `/notebooks/{id}/files/{document_id}` | rev 4.2 | `{tags}` replaces a file's tags, no job; `DELETE` removes the file through document deletion |
| POST | `/notebooks/{id}/files/tags` | rev 4.2 | `{document_ids, set?, unset?}` edits many files' tags |
| GET | `/notebooks/{id}/tags` | rev 4.2 | keys in use, each value with its file count |
| POST | `/notebooks/{id}/sync-plan` | rev 4.2 | `{files: [{path, size, sha256}]}` → `{upload, unchanged, missing}` paths. `unchanged`: the current file has that SHA256 and no pending replacement has other bytes, or a pending replacement that hasn't failed has it; read-only |
| POST | `/notebooks/{id}/search` | rev 4.2 | `{query, document_ids?, filters?, limit?}` → `{scope, hits}`, each hit with `document_id`, `filename`, `path`, `title`; `400 invalid_filter`; `409 notebook_not_ready`; M2a's `503`s |
| POST · GET · DELETE | `/notebooks/{id}/conversations` · `/notebooks/{id}/conversations/{cid}` | rev 4.2 | create, list, read with messages, delete |
| POST | `/notebooks/{id}/conversations/{cid}/messages` | rev 4.2 | `{content, document_ids?, filters?}` → the stored assistant message (`content` is the answer; status, confidence, citations with document and blocks) plus `question`, `passages` and `scope`; M2c's errors plus `409 notebook_not_ready` |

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
- M2c: `chunk_sets.chunker` (`chunking.VERSION`; 1 for sets made before M2c) and `chunk_sets.summary_model` (`model@revision` of the table summaries, or null when none were written). Both join the unique index `uq_chunk_sets_identity` (rev 4.2: `uq_chunk_sets_identity_fc`) on (parse result, mode, size, embedding model, chunker, summary model), NULLS NOT DISTINCT, which replaces `uq_chunk_sets_setting`
- Rev 3.9: `documents.enhance jsonb` (`{summarize_figures, correct}`, default in §7)
- M2b: `documents.reading jsonb` (`{vlm}`, VLM reading off by default)
- M3: `extractions(id, org_id, document_id, parse_result_id, job_id, status, identity, schema jsonb, schema_hash,
  normalized_schema jsonb, schema_compiler_version, schema_size jsonb, instructions, instructions_hash, model,
  extractor_version, counts jsonb, error, storage_prefix, created_at,
  finished_at)`. Values and evidence live in `result.json` under `storage_prefix`, never in a column. `identity`
  hashes (parse result, normalized schema, schema compiler version, instructions, model@revision,
  extractor version) and is indexed for reuse
- M3: `jobs.kind` adds `extract`
- M5+: `splits`; M6: `review_items` (each references a job)
- Rev 4.2: `notebooks(id, org_id, name, config jsonb, config_version, lifecycle, deletion_requested_at, created_at, updated_at)`
- Rev 4.2: `documents.notebook_id` → `notebooks`, `notebook_path`, `notebook_config_version`, `replaces_id` → `documents` (a pending replacement), `title`, `tags jsonb` (default `{}`). Partial unique indexes on `(notebook_id, notebook_path)`: one current file (`replaces_id` null) and one pending replacement per path, among active documents
- Rev 4.2: `documents.retrieval` adds `file_context` (false by default); `chunk_sets.file_context` (the prefix, or null) joins the identity: `uq_chunk_sets_identity_fc` adds `md5(file_context)` and replaces `uq_chunk_sets_identity`
- Rev 4.2: `chunk_sets.page_model` (the model of a notebook file's page summaries, or null) joins the identity: `uq_chunk_sets_identity_pages` adds it and replaces `uq_chunk_sets_identity_fc`. `chunks.kind` adds `page`
- Rev 4.2: `chunk_sets.guide` (one line on what a notebook's file is, or null)
- Rev 4.2: `conversations(id, org_id, notebook_id, title, created_at, updated_at)`, `messages(id, org_id, conversation_id, role, content, document_ids, filters jsonb, citations jsonb, status, created_at)`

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
  through the SSH tunnel; `docs/m2c-eval.md`). M3 (provisional, fixed after
  measurement): once the model server is ready, p50 under 30 s for up to 20
  fields on a document that fits one prompt, and under 3 minutes for a 200-page
  document, its index build included.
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
  backend/            Python package `docintel` (api, worker, parse, retrieval, extract, gpu, db, storage), tests/,
                      fixtures, tools/ (bench, eval_search, table_bench, label_bench; M2c: eval_ask; M2b: hw_bench,
                      handwriting/; M3: eval_extract, extract_labels)
  backend/docintel/extract/   M3: the schema compiler, the document view and context, the model calls, and the
                      value checks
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

Resolved in rev 4.2 (2026-12-16): notebooks approved (§5), as D1–D11 of `docs/notebook-plan.md`.
- **Folder:** in docintel (uploads of files or a folder); cloud connectors later.
- **Retention:** notebook files don't expire.
- **Configuration:** one per notebook; a change re-processes every file, the old index answering meanwhile.
- **Conversations:** stored, purged with the notebook.
- **Files:** one notebook per document; identity by path; limit 200 files.
- **Search:** today's search over many chunk sets, exact distance until measured.
- **Chat:** follow-ups rewritten, then answered as M2c does; synchronous.
- **Metadata:** file info and user tags, with filters; model-written metadata later.

Resolved in rev 4.0 (2026-12-03): M3 approved in detail (§5), as D1–D12 of `docs/m3-plan.md` recommend.
- **Scope:** single values in objects up to 3 deep; arrays wait for M4, and dotted paths leave room for their indexes.
- **Routes:** an asynchronous job; a request made during the first parse waits for its final result; an identical
  request returns the existing extraction.
- **Schema:** enforced, accepted (the shapes Pydantic and Zod write), descriptive and ignored keywords; anything else
  is a `400` with its path.
- **Long documents:** the whole document when it fits, otherwise one search per field; the job builds a missing
  index itself, even with retrieval off.
- **Checking:** a quote must be in its cited block or row and the value must read back from it. `verified` doesn't
  mean the right field was picked, so wrong-field picks are measured on their own. `result` holds verified values
  only.
- **Confidence:** `high` needs a value that reads back, `high` blocks, no repair, and a threshold per field type.
- **Storage:** values and evidence in `result.json` under the document's prefix; none in logs.
- **Model:** Qwen3.5-4B; a longer context only if ask doesn't regress; Qwen3.5-9B only where the eval shows the 4B
  falls short.
- **Workers:** a worker that claims only model-bound jobs.
- **Studio:** after a backend trial the user approves; no saved schema library in M3.
- **Golden set:** two tiers. Tier A (generated) is the gate and carries the targets; Tier B (real accounting, legal
  and arXiv documents) reuses F2, F3 and F7 of `docs/field-eval-plan.md`, whose other decisions stay on hold.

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
