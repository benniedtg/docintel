# How parsing got faster

A summary of the parse work of 2026-11-21 to 23. The plan, every decision and every measurement are in
`docs/parse-plan.md` (Phases 1 to 6); this page explains what made the difference. The output stayed the same at
each step: same tables and cells, word F1 1.0 and the same heading levels, measured before and after each change.

## Before and after

Parse time inside a running container (A10). A whole call adds the upload and download, and a cold start adds
about 15–35 s more.

| Document | VPS CPU | First GPU version | Now |
|---|---|---|---|
| public 10-K, 245 pages of text | 2,000–3,000 s | 35–37 s | about 28 s |
| the same twice, 490 pages of text | – | 62.7 s | 30 s with helpers |
| the 10-K as page images (a scan), 245 pages | – | 336 s | 60 s alone, 27 s with helpers |
| a file uploaded again | a full parse | a full parse | 0.04 s (a copy) |

## What made the difference, in order

1. **A GPU instead of the VPS's CPU** (Phase 2). The GPU parse service on Modal (`backend/modal_app.py`) runs
   layout, table structure and OCR on a GPU. The 10-K went from 2,000–3,000 s to 35–37 s. OCR on the GPU took the
   scanned 10-K from 336 s to 138 s.
2. **A GPU in seconds, a fast start** (Phase 3).
   - An A10, or an L40S when no A10 is free: a GPU comes in 3–5 s, where an L4 took 39–196 s (and twice none
     came in 10 minutes).
   - The parser processes load their models while the server loads its own libraries.
   - A GPU memory snapshot saves a container with its models on the GPU; later starts restore it. On a cold
     start, parsing begins 5–12 s after the call instead of 25–28 s.
3. **Several GPUs for one large document** (Phase 4). Up to three helper containers take some of its chunks.
   490 pages of text: 62.7 → 44.7 s. The scanned 10-K: 106.6 → 67–77 s.
4. **Preparation and finishing** (Phase 4b).
   - Scanned pages' orientation: a small model (about 30 ms a page) checks first, and Tesseract (about 450 ms)
     runs only on pages it sees turned. Each page is rendered once instead of twice.
   - Sideways tables are checked in each chunk's own process.
   - Scan preparation 42–52 s → 3.6 s; finishing 13.4 s → 1.3 s. The scanned 10-K: 60 s alone, 27 s with helpers.
5. **Less to download, text pages read in parallel** (Phase 4c).
   - The service no longer sends the cleaned-up PDF back, only how to make it; the worker rebuilds it from the
     upload it already has. For a scan the archive is 137 → 43 MB, its download 18.5 → 2.4 s.
   - Text pages' orientation is read in the parser processes: 4.5 → 2.9 s for 245 pages.
6. **No second parse of the same file** (Phase 6). An identical file in the same organization gets a copy of the
   earlier result, when it was made by the current parse code: 0.04 s, no GPU.

Phase 5 worked on accuracy, not speed: tables whose rows came back merged, and ruled tables lost as figures.

## Where it runs in parallel

Most of the later work was finding what still ran one step at a time and spreading it out.

1. **Processes sharing one GPU** (`lexer_studio/parse/pool.py`). Each container runs four parser processes. A
   document is cut into chunks of at most 16 pages (`engine.convert`), and each free process takes the next one.
   - Processes, not threads: Python runs one thread of Python code at a time, pdfium is not thread-safe, and each
     parser holds its own models.
   - While one process is on the CPU (reading the PDF, building its result), another keeps the GPU busy. Four
     processes parse the 10-K in 35 s, one in 68 s.
2. **Containers sharing one document** (`lexer_studio/parse/fanout.py`). With three helpers, up to 16 processes on
   four GPUs work on one document.
   - A helper asks for a chunk when it has a process free. A slow or late helper takes fewer; nobody waits for it.
   - When no chunk is left waiting, a free process on the main container also converts the chunk a helper has had
     longest, and the first result counts, so the last chunks don't wait on a slow helper.
3. **Threads inside a process.**
   - Page checks (orientation, skew) run on threads; pdfium itself is called from one thread only
     (`ingest.read_pages`).
   - A chunk's tables are recognized on several threads at once (`engine._TablesInParallel`).
   - Page images are rendered and encoded on several threads (`render.py`): 2.8 → 0.6 s for 48 pages.
4. **Work overlapped rather than waited for.**
   - Page images are made while the chunks are converted, not after.
   - Helpers are started at once, so their start overlaps the main container's preparation.
   - At start-up the parser processes and the server load at the same time.

Each time conversion got faster, a step that ran in one place became the bottleneck:

| Step that ran on the main container alone | Fix | Time |
|---|---|---|
| Orientation check of each scanned page | in the four processes, with the orientation model first (Phase 4b) | 42–52 s → 3.6 s |
| Check for sideways tables, after every chunk | in each chunk's own process (Phase 4b) | 13.4 s → 1.3 s |
| Text pages' character direction | in the four processes (Phase 4c) | 4.5 s → 2.9 s for 245 pages |

The rest of the gain is not parallelism: faster hardware (GPUs, OCR on the GPU), a faster start (A10s, snapshots)
and less work (a smaller download, reusing an identical file's result).

## What bounds it now

Conversion on the GPUs: the layout, table and OCR models themselves. The faster table model (TableFormer FAST)
saves about 0.2 s a page with tables but scores lower (TEDS 0.691 against 0.736 on RD-TableBench dev), so the
accurate one stays (Phase 5). The CPU remains the
fallback: the worker parses on its host when no GPU comes within `LEXER_STUDIO_REMOTE_WAIT_S` or the call fails
(`docs/worker.md`).
