# Parsing: complete, faster, more accurate — implementation plan

Draft, 2026-11-20; order agreed 2026-11-21. It builds on the measurements in docs/research-parse-speed.md
(sections 5.3–5.6) and on the CPU work in docs/fast-parsing-plan.md, which is done and deployed. Section
"Decisions" lists what has to be agreed before each phase starts.

## Agreed on 2026-11-21

- **Where:** the parse service runs on Modal, and every document goes to it, whatever its size. Parsing on the
  VPS's CPU stays as the fallback, for when no GPU comes in time or the service fails. The model server stays on
  RunPod.
- **Warm capacity:** scale to zero, at most 4 containers at once. A container stays up one minute after its last
  job (`scaledown_window`), then stops: 10 minutes until 2026-11-23, when GPU snapshots turned out to start up to
  4 containers on every cold call (Phase 3).
- **GPU types** (2026-11-22): an A10, or an L40S when no A10 is free, in Modal's order of preference. No L4: a call
  got no L4 within 10 minutes, and a later test waited longer still. Both have 24 GB or more for four processes.
- **OCR:** on the GPU in the GPU container: the same PP-OCRv6 small models on RapidOCR's PyTorch engine, the best
  character picked on the GPU (5.6, `lexer_studio/parse/ocr_gpu.py`). ONNX Runtime on the CPU stays for the VPS and
  any machine without a GPU. Changed 2026-11-21, after scans took 336 s with OCR on the CPU.
- **Cleanup first:** both paths convert in one pass with tables. Text first, layout reuse and table ranges go, and
  with them the preliminary result: on the GPU the final result comes in about a minute. Chunk guards replace the
  per-page budget.
- **Order:** the cleanup with chunks and guards (Phase 1, without resume); then the Modal service, timed on the
  benchmark set. Nothing reaches the Studio or the VPS before those timings are seen. Then the remote converter and
  the VPS change (Phase 2, steps 4–6), then start-up and GPU waits (Phase 3). Resume, one document over several
  GPUs, accuracy and reuse come after.

## Goals

| Goal | What it means | How it is checked |
|---|---|---|
| **Complete** | No page is left unread because time ran out. `partial` stays only for pages that fail on their own (a bad page, or one page that stalls), each named with its cause. | The benchmark documents below end `succeeded` on the VPS, slow days included; a test slows the converter down and checks that nothing is cut. |
| **Fast** | Large documents go to a GPU. Once a GPU is running: the 245-page digital 10-K within 60 s from claim to final result (23 s of parsing measured on one L4), the image-only copy within 2 min. Small documents (up to 30 pages) within 30 s on whichever path is faster at the time, as agreed in docs/fast-parsing-plan.md. | End-to-end runs through the worker; each job's stats record the path, waiting, start-up and parsing seconds. |
| **Accurate** | The GPU path reads documents as the CPU path does, within agreed tolerances. Accuracy work after that is measured before it is built. | The golden fixture tests, `tools/table_bench.py`, and OCR word F1 against a text layer (5.2 below). |

## Why documents come back partial today

- **One budget per job:** `120 s + per_page_budget_s × pages`, at most `max_timeout_s` (3600 s). The VPS sets
  12 s/page, so the 10-K gets 3,060 s. Each conversion pass is one Docling call whose timeout comes from that
  budget. When it runs out, Docling stops, and every page of the pass that isn't done comes back `incomplete`.
- **The VPS's speed swings 1.8× from day to day.** The 10-K needs 2,000–3,000 s there, so on slow days its tables
  pass was cut and the job ended `partial` (research doc, section 1). The spare-time fix (budget.py) narrowed the
  cut, but did not remove it.
- **A re-claimed attempt starts from page 1** and inherits the time already spent.

The budget does two jobs. It catches a conversion that is stuck, and it cuts one that is slow but working. Only
the first needs a timeout.

## Design in brief

1. **Chunks.** Every pass converts page ranges of at most 16 pages (8 when one document is spread over several
   GPUs, as in 5.5). Each chunk's result is saved as soon as it is done. The result assembly (adapter.py,
   sideways.py) only uses parts of Docling's result that are plain data: the document, the layout regions it
   assembled (with their text cells), which pages finished, page scores and errors. So a chunk can be written
   to storage, read back, or sent between processes and containers.
2. **Guards instead of budgets.** A chunk may take its predicted time × 4, at least 120 s, using this host's
   rates (eta.py). A chunk that goes over is split in half and retried, down to single pages. A single page that
   still can't finish gets its own `timeout` error. Nothing else is ever cut.
3. **Resume.** A re-claimed attempt reuses the chunks the earlier attempt finished.
4. **A GPU parse service behind the same interface.** The worker calls `converter.run(...)` today. A remote
   converter implements the same call. The worker routes each job by predicted time, and falls back to the CPU
   path when the GPU is slow to come or fails. The CPU path is slow, but now always completes.

Steps 1–3 come first. They fix partial results on the VPS whatever happens with GPUs, and they are also what
the GPU service needs to run four converter processes per GPU and to spread one document over several GPUs.

## Phase 0: before building

- **Commit what is in flight:** the spare-time budget fix (budget.py, engine.py, their tests, Viewer.tsx,
  SPEC.md, docs/worker.md), docs/research-parse-speed.md and docs/table-benchmark.md.
- **Agree the decisions below:** D3 and D4 before Phase 1; D1 and D2 before Phase 2.
- **Benchmark set**, generated or public only, outside the repo where it's public:
  - the 10-K and its image-only copy;
  - gen-text-300, dof-248, apple10k-80 (docs/fast-parsing-plan.md);
  - the generated fixtures.
  Record today's results on the VPS as the baseline: status, wall time, failed pages.

## Phase 1: no time-cut partials (CPU path; also the fallback)

**Size:** the largest phase. It touches the engine, the pipeline, the converter and SPEC.

Steps 1–3 and 5–7 are built (2026-11-21); 4 (resume) and 8 (the VPS) are not.

1. **Chunk results across processes** (built). A chunk's Docling result is pickled as it is, with its PDF handles
   cleared (lexer_studio/parse/pool.py): the adapter and sideways.py use it unchanged, and nothing reads the handles after
   conversion (a 3-page result is 173 KB). A JSON form, for checkpoints, comes with resume (step 4).
   - Test: tables.pdf converted in a pool of two processes gives the same response as in one (test_chunks.py).
2. **Chunked conversion in `engine.convert`** (built). One pass with tables, in chunks of at most
   `LEXER_STUDIO_CHUNK_PAGES` (16) of near-equal size (245 pages: 5 of 16 and 11 of 15); image-only pages get full-page
   OCR in chunks of their own, and pages with unusable text are read again with full-page OCR, chunked the same way.
   Text first, layout reuse, table ranges and the preliminary result are gone.
   - Risk: heading levels and reading order may differ at chunk edges. On the 10-K, 8-page chunks found the same
     78 tables with 2,694–2,696 cells, against 2,697–2,698 unchunked. The timing run compares one chunk with many.
3. **Guards** (built). `budget.chunk_timeout`: 30 s per page (`LEXER_STUDIO_GUARD_S_PER_PAGE`), at least 180 s
   (`LEXER_STUDIO_GUARD_MIN_S`), capped by what is left of the job's cap. Docling stops a chunk past it; its unfinished
   pages are converted again in halves, down to single pages, and a single page past its guard gets `timeout`.
   - Tests: a fake converter stalled on one page of 16 (test_chunks.py), and real Docling with OCR stalled on page
     5 of 12 (test_failures.py): only that page fails, every other page is complete.
4. **Checkpoints and resume.** Each finished chunk is written under the attempt's prefix
   (`…/attempt-{n}/chunks/{pass}-{first}-{last}.json`). A new attempt copies the previous attempt's chunks into
   its own prefix (an attempt never writes into another's files), then converts only what is missing.
   - Deletion already removes the whole job prefix, chunks included.
   - Layouts kept for the tables pass live in memory, so after a resume the tables pass reads those pages'
     layout again. Same output (`test_text_first`), a little slower.
   - Test: kill the converter after two chunks. The re-claimed attempt converts only the rest, and its result
     equals an uninterrupted parse.
5. **The job cap is a safety net** (built). `max_timeout_s` is 4 h, flat, and spans attempts; it only stops a
   runaway. If it fires, the result is `partial` with `incomplete` pages. The per-page budget settings are gone.
   - Not built: SIGTERM stopping after the current chunk (it needs resume).
6. **Estimated time left** (built): eta.py has one kind for pages read with their tables ("page"), besides "scan"
   and "ocr"; the converter reports the work left before each chunk. Rates skip the passes of jobs read text first.
7. **Docs** (done): SPEC, docs/worker.md, docs/deploy.md, .env.example and compose.yaml.
8. **Measure** on the VPS (after asking, as for every VPS change): the benchmark set ends `succeeded`. The
   slowdown from chunking must stay within 5%.

**Done when:** no benchmark document ends partial on the VPS, the golden tests pass, and a killed worker's job
resumes instead of restarting.

## Phase 2: the GPU parse service, one container

**Size:** large. A new service, and a remote converter in the worker.

1. **Image:** the backend's lockfile with the CUDA build of torch (2.14.1, cu130), and RapidOCR's PyTorch
   weights of the same models (PP-OCRv6 det and rec small), checked against RapidOCR's SHA256 list at build
   time. Models are baked in; nothing is downloaded at run time.
2. **GPU settings,** as measured:
   - one pass with tables, no text first: 18 s faster on an L4 (5.3);
   - OCR on RapidOCR's PyTorch engine, with the best character picked on the GPU (`lexer_studio/parse/ocr_gpu.py`,
     a small wrapper): OCR 0.4 s/page against 2.4 s on the CPU, same word F1 (5.6);
   - four converter processes per L4, taking chunks from a queue (Phase 1's ChunkResult): the 10-K parsed in
     23 s with 16-page chunks, against 59 s in one process (5.3).
3. **Service entry** (`lexer_studio/parse/service.py`):
   - takes the original file, its content type, the job's ids and the deadline;
   - runs `parse_document`, and returns one archive with the final result JSON, `normalized.pdf` and the page
     images;
   - streams progress events, so the time left stays live;
   - logs ids only, keeps nothing after the call (work directory deleted, no volume), and runs one job per
     container.
4. **The remote path** (built 2026-11-22, `lexer_studio/parse/remote.py`): inside the converter process rather than
   a converter of its own, so that process stays the attempt's only writer and stopping it still stops the
   attempt. Planned as a `RemoteConverter`:
   - writes the archive's files under the attempt prefix, so publishing, leases, writer records and deletion
     stay as they are;
   - cancels the remote call when the lease is lost or the document is being deleted;
   - when the remote call fails, or no GPU comes within `LEXER_STUDIO_REMOTE_WAIT_S`, it parses on the local
     converter in the same attempt;
   - records in the job's stats the path taken, the wait for a GPU, start-up, transfer and parsing seconds.
5. **Parity before routing real documents:**
   - golden fixture tests on CUDA, with the tolerances of D4;
   - `tools/table_bench.py` on the generated tables and figures sets, on GPU and CPU (TEDS, false tables);
   - a new `tools/ocr_bench.py`: render public PDFs to images, OCR them, and score word F1 against their own
     text layer (the method of 5.6; 0.9985–0.9987 on the 10-K's first 16 pages).
6. **Measure end to end through the worker:** the 10-K, digital and image-only, cold and warm.

**Done when:** the 10-K reaches its final result within 60 s once a GPU is running, parity is within D4, and
cancel, deletion and fallback are tested.

**Built (2026-11-21):** steps 1–3: `backend/modal_app.py` (the image and the Modal class) and
`lexer_studio/parse/service.py` (the server it starts). OCR moved to the GPU after the first timings (below):
`lexer_studio/parse/ocr_gpu.py`, with the recognizer's characters taken from the ONNX model, so the dictionary
needs no download of its own. On the generated scans (`scanned`, `rotated_scans`, `skewed`, `mixed`) it read
the same text as ONNX Runtime. Preparation (page orientation, deskew) runs on all 8 CPUs there
(`LEXER_STUDIO_PREP_THREADS`), not 2. The
image stays deployed: Modal reuses its layers, so a redeploy rebuilds only what changed (the first build took
17 min, a redeploy with a new model step 42 s), and the code is added when a container starts, so changing it
rebuilds nothing. Step 4 is built (2026-11-22) and measured end to end below; 5 (parity) is not, and nothing
reaches the VPS before it is.

### Measured on Modal (2026-11-21)

One L4, 8 CPUs, four converter processes, called from Australia with `tools/modal_bench.py`. Seconds; "waiting"
is the queue, a GPU and the container until its process starts; parsing is in the container, with preparation
(ingest: page orientation and deskew) in brackets.

| Document | Pages | Container | Call | Waiting | Start-up | Parsing (preparation) | Upload | Download | Archive MB |
|---|---|---|---|---|---|---|---|---|---|
| `long.pdf` (generated) | 12 | cold | 186.0 | 139.5 | 43.4 | 0.6 | 0.1 | 2.4 | 0.8 |
| public 10-K, digital | 245 | warm | 49.0 | – | – | 34.9 (4.0) | 4.0 | 9.5 | 49 |
| the same, again | 245 | warm | 51.3 | – | – | 37.2 (3.8) | 4.7 | 8.9 | 49 |
| the same, as one chunk | 245 | warm | 81.2 | – | – | 67.8 (3.7) | 3.9 | 9.1 | 49 |
| the same 10-K as page images, 94 MB | 245 | warm | 380.7 | – | – | 336.4 (107.7) | 19.2 | 21.8 | 137 |
| generated `digital`, `tables`, `ledger`, `handbook`, `scanned` | 1–6 | warm | 2.0–6.3 | – | – | 0.1–2.9 | 0.2–1.0 | 0.7–3.0 | 0.2–0.9 |

- Every document `succeeded`: no failed pages, no chunk past its guard. The digital 10-K kept its 78 tables
  (2,698 cells; 2,697 as one chunk); the image-only one found 79 (2,605 cells).
- Warm, the digital 10-K parses in 35–37 s, against 2,000–3,000 s on the VPS's CPU. Four processes halve it
  (68 s in one). The call adds 13–14 s: the upload, and the 49 MB archive (mostly page images) coming back.
- Cold, the first call waited 140 s for an L4 and its container, then 43 s to start (server, four processes,
  models on the GPU, warm-up): Phase 3. A second cold call, after the redeploy, waited 40 s and started in 46 s
  (87 s in all, for the 2-page `digital.pdf`).
- Scans are slow: 336 s for the image-only 10-K. Preparation is 108 s of it (Tesseract orientation per page);
  the rest is OCR on 8 CPUs. GPU OCR (5.6) is the lever, agreed for later.
**After OCR moved to the GPU** (the same day, another container; preparation on 8 threads):

| Document | Container | Call | Waiting | Start-up | Parsing (preparation) | Tables / cells |
|---|---|---|---|---|---|---|
| `scanned.pdf` (generated, 1 page) | cold | 254.1 | 196.3 | 51.6 | 2.7 (2.1) | – |
| public 10-K, digital, three runs | warm | 58.0–61.3 | – | – | 43.4–45.2 (5.7–5.9) | 78 / 2,697 |
| the same 10-K as page images, 94 MB | warm | **187.0** | – | – | **138.5** (68.2) | 79 / 2,605 |

- Scans: 381 s → 187 s per call. OCR and the rest of parsing 229 s → 70 s; preparation 108 s → 68 s. The
  same tables and cells as with OCR on the CPU. Preparation is now the larger part: Tesseract's orientation
  check, with every page rendered on one thread first (pdfium is not thread-safe), so 4× the threads gave 1.6×.
- The start-up's self-check now also fails unless OCR runs on the GPU; this container passed it.
- The digital 10-K took 43–45 s here against 35–37 s before. Its preparation, which OCR doesn't touch, was
  also 1.4× slower, which points at a slower host rather than the change. Not checked on one container.

**End to end through the worker (2026-11-22):** a scratch database, the real worker and converter process on a
Mac, `LEXER_STUDIO_PARSE_SERVICE=lexer-studio-parse`; seconds from claim to the job's end.

| Document | Path | Worker | Parsing | Upload / download | Tables / cells |
|---|---|---|---|---|---|
| `tables.pdf`, first call | here: no GPU within 600 s | 609 | – | – | 5 / 211 |
| public 10-K, digital | service, warm | 58 | 35.9 | 1.1 / 3.3 | 78 / 2,697 |
| the same as page images, 94 MB | service, warm | 151 | 106.2 | 27.5 / 6.8 | 79 / 2,605 |
| image-only 10-K, deleted 40 s in | canceled | 42 | – | – | – |
| `tables.pdf` after that | service, cold (new container) | 62 | 2.2 | 1.7 / 2.0 | 5 / 211 |

- The fallback works, and the first call needed it: no L4 within 600 s (`LEXER_STUDIO_REMOTE_WAIT_S`). Earlier cold
  waits were 39–196 s; the research saw up to 742 s. More GPU types to fall back to (Modal's `gpu=[...]`), or
  capacity kept warm, is Phase 3.
- Through the Volume, the 49 MB archive came back in 3.3 s (9–10 s as the call's result before). The digital
  10-K parsed in 36 s again, so the 43–45 s seen after the OCR change was the host, not the change.
- Deleting a document mid-parse cancels the job within 2 s; the call is canceled with its container, and the next
  document got a new container and parsed.
- Two bugs found here, both fixed and covered by tests: Modal's client signals "no result yet" with Python's own
  `TimeoutError`, which the first version took for a failed call, so everything fell back; and a call canceled
  mid-message to the parser left its container's connection unusable, so the next document hung until Modal's
  30-minute timeout. Canceling now ends the container too, and a container whose call is interrupted exits.

**GPU types (2026-11-22).** `gpu=["L4", "A10", "L40S"]`, then six cold starts in a row, each after stopping the
container, from 19:44 to 19:49 Sydney time:

| | GPU | Waiting | Start-up | Call |
|---|---|---|---|---|
| 6 cold starts | A10 every time | 2.6–4.2 s | 29.7–31.6 s | 38–44 s |
| before, L4 only | L4 | 39–196 s, once over 600 s | 38.6–52.4 s | 52–254 s |

- Modal gave an A10 at once every time, so L4s were short then; the wait for a GPU went from minutes to seconds.
  Start-up is shorter on the A10 too.
- Warm on the A10: the digital 10-K parsed in 32.6 s (35.9 s on an L4), 40.6 s per call; the image-only one in
  105.5 s (preparation 48.3 s), 123 s per call.
- **The GPU type changes results slightly:** the image-only 10-K gave 80 tables and 2,637 cells on the A10
  against 79 and 2,605 on the L4; the digital one 2,696 cells against 2,697. Parity (step 5) has to cover each
  type in the list. Each job's stats record which GPU it got (`parse_service.gpu`).
- Cost: an A10 container (GPU, 8 cores, 32 GiB) is about $1.74/h against $1.44/h for an L4; a 10-K is under a
  minute of that, plus the 10 idle minutes after a job.

**A10 against L40S, each pinned** (`modal_bench.py --gpu`, 2026-11-22). An L4 was asked for too; none came in the
time the other two took, and the run was stopped.

| Document | A10 call (parsing) | L40S call (parsing) | Word F1, A10 vs L40S | Identical tables |
|---|---|---|---|---|
| cold start, `tables.pdf` | 43.3 (wait 3.8, start-up 31.6) | 38.7 (wait 3.4, start-up 28.1) | 1.0 | 5/5 |
| public 10-K, digital | 44.7 (32.1) | 34.2 (24.4) | 0.9999 | 75/78 |
| the same as page images | 124.9 (103.3) | 89.3 (70.9) | 0.9995 | 77/80 |
| `manual.pdf`, 200 pages | 43.1 (30.0) | 34.4 (22.9) | 1.0 | 93/93 |
| `handbook`, `scanned`, `rotated_tables`, `mixed` | 7.7–10.4 | 7.6–9.4 | 1.0 | all |

- The L40S parses about 30% faster, for about 1.5x the container's price per hour ($2.60 against $1.74). Default
  stays the A10 (decided 2026-11-22); the L40S is the fallback.
- The generated documents come out identical on both. The 10-K differs in a few tables (3 of 78 digital; 80
  tables against 79 on page images, one table more on the A10) and, on page images, in some heading levels.

- **Chunking changes heading levels.** Docling ranks headings per conversion, by their numbering and font styles,
  and a 16-page chunk sees only its own: the 10-K's headings come out {1: 461, 2: 5} in chunks against
  {1: 431, 2: 2, 3: 33} in one conversion. **Fixed (2026-11-22):** the adapter ranks the levels again over the
  whole document once the chunks merge, with Docling's own ranking (bookmarks, then numbering), so chunks give
  what one conversion gives; `tests/test_chunks.py` checks it on numbered and on bookmarked headings. On Modal
  the 10-K in chunks now comes out {1: 431, 2: 2, 3: 33}, as in one conversion. Docling's
  third signal, font style, never runs in either: the pipeline drops the parsed pages it reads before ranking.

## Phase 3: start-up and GPU waits

**No routing** (2026-11-22). Every document goes to the GPU, whatever its size (agreed 2026-11-21); the CPU's
predicted time is not weighed against it. The CPU parses only when no GPU comes within `LEXER_STUDIO_REMOTE_WAIT_S`
or the service fails.

1. **Waiting for a GPU: fixed** (2026-11-22). With the GPU list (an A10, then an L40S) a GPU came in 2.6–5.2 s on
   all but one of the cold starts since (32.7 s once), against 39–196 s for an L4, and twice none within 600 s.
2. **Start-up, two changes** (cold calls on `tables.pdf`, each after stopping the container):
   - **Processes first.** The four converter processes start before the server imports the parser, so the two
     imports (about 10 s each) overlap. Start-up 30–50 s → 22–25 s (twice 33–39 s, on slower hosts); the call
     38–62 s → 31–35 s. Inside a process: imports 10 s, models onto the GPU 9 s, warm-up 2.5 s.
   - **GPU memory snapshot** (Modal's, in alpha; `modal_app.py`). A container's first start runs the start-up,
     then saves a snapshot of the container: the server, its four processes, their models on the GPU. Later
     starts restore one. Several processes each holding CUDA restore fine, with OCR, layout and tables still on
     `cuda:0` (the earlier note here that GPU snapshots don't support several processes was wrong for this case).

   | Cold start | Call | Parsing can start, after the call |
   |---|---|---|
   | no snapshot | 30.5–34.9 | 24.7–28.0 |
   | saving a snapshot | 38.5–80.9 | 33.8–74.4 (the slowest waited 32.7 s for its GPU) |
   | restored | **11.9–17.4** | **5.5–12.2** |

   - Nine cold starts after the first per GPU type (a copy of the service on A10s, then the service itself on
     A10 and L40S): six restored, three saved another snapshot. Modal keeps several per GPU type; a start on a
     host without one saves its own. One A10 start came on an "A10G" (another model of A10), which got its own
     snapshot too. A restore puts parsing about 18 s sooner; saving one adds 7–9 s to a start. At six restores
     in nine, parsing starts on average about 17 s after the call against 26 s with no snapshot (23 s taking the
     three saving starts as measured, two of them on slow hosts). More restore as snapshots build up; every
     deploy starts over.
   - A restored container's output equals a fresh one's: the digital and the image-only 10-K and `tables.pdf`
     on a restored A10 against a fresh one gave word F1 1.0, every table identical (78/78, 80/80, 5/5) and the
     same heading levels.
   - The job's stats say when a container was restored (`parse_service.restored`); its restore counts as wait.
   - In alpha: if restores fail or misbehave, take out `enable_memory_snapshot`, `enable_gpu_snapshot` and
     `snap=True` in `modal_app.py` and redeploy; starts take 22–25 s again.
   - The A10G's results against the A10's are not checked; the parity step (Phase 2, step 5) covers each GPU
     model the service gets.
   - **Snapshots start more containers** (found 2026-11-23). A cold call to the service with snapshots started
     4 containers, the cap, both right after a deploy and with snapshots already saved (a restored call, 16.5 s);
     the same code without snapshots started 1. Modal's page on snapshots doesn't say why. Each extra container
     then waited out the 10-minute idle window: an isolated document cost about $1.20 instead of $0.31.
     **Decided (2026-11-23):** keep snapshots, idle window 1 minute. The extras stop a minute later (about $0.15
     a cold call), and a large document that comes while they are up gets them as helpers at once (Phase 4).
     A document more than a minute after the last one starts cold: 12–17 s when restored.
3. **Warm capacity:** scale to zero (D2), now with a one-minute idle window. An A10 container kept up all the
   time would cost about $1,270 a month.

## Phase 4: one document over several GPUs

**Built (2026-11-23).** The container that takes a document (its coordinator) shares its chunks with up to three
more (helpers), within the cap of four containers (decided 2026-11-23: a second document may wait up to a minute
while a large one has them all).

- **Who gets a chunk:** the coordinator's own processes first, then a helper's process when that helper asks for
  one. Nobody waits for a helper; one that starts late, or never, just takes fewer. Once no chunk is waiting, a
  free process on the coordinator also converts the chunk a helper has had longest, and the first result counts,
  so the last chunks don't wait on a slow helper. A chunk a helper fails, or doesn't return within its guard and
  60 s, goes back to the front of the line (`lexer_studio/parse/fanout.py`).
- **When:** helpers are asked for only when the coordinator alone would take over 45 s: pages with native text
  take about 0.11 s each to prepare and convert there, image-only ones 0.42 s (A10, four processes). Then one
  helper per round of chunks beyond the first (64 pages a round), up to three. So the 245-page 10-K gets none (a
  helper would come after its last chunk), 410 or more pages of text get three, and an image-only document of 108
  pages or more gets one or more. Helpers are started at once, so a restore overlaps the coordinator's
  preparation.
- **Content:** the PDF and each chunk's result go through the caller's ephemeral Volume and Queue (partitions per
  helper), and are deleted with them; the calls carry ids and numbers. The parser's own processes never talk to
  Modal: after a snapshot restore, their environment would be the snapshot's.
- **Helpers stop** once the document is done, when they were started for it (decided 2026-11-23); a container
  that was up already keeps its idle minute. A helper still waiting for a container is told to stop rather than
  canceled: a canceled one could leave a container Modal had started for it idle.
- **Page images on threads:** with conversion faster, the result then waited for its page images, rendered and
  encoded on one thread (about 70 ms a page, 59 of it WebP encoding). They are now encoded on 8 threads
  (`render.py`; 2.8 s → 0.6 s for 48 pages on a Mac).

**Measured on Modal (2026-11-22 to 23)**, the coordinator warm, seconds:

| Document | Alone | With helpers | Chunks helped | Stages with helpers (prepare / convert / finish) |
|---|---|---|---|---|
| public 10-K twice, 490 pages of text | 62.7 (call 75.0) | **44.7** (call 57.0) | 9 of 31 | 7.6 / 23.7 / 13.4 (alone 7.6 / 41.7 / 13.4) |
| the 10-K as page images, 245 pages | 106.6 (call 126.1) | **67.0–77.3** (call 87.8–98.5) | 6–12 of 16 | 42.2 / 24.0 / 0.7 (an L40S coordinator) |
| public 10-K, 245 pages of text | 32.1–32.4 | – (no helpers asked) | – | – |

- Conversion takes about half as long with three helpers. Before page images went on threads, the 490-page
  document's finishing grew from 12.6 to 23.9 s with helpers, eating most of the gain.
- A helper chunk's round trip is 1.1–1.5 s longer than its conversion (median 9.3 s against 8.2 s for text,
  15.9 against 14.0 for page images); a result is about 0.6 MB.
- Helpers started 0.6–12 s after the document's call when containers were up or restored, 25–45 s when new.
- Same output: the 490-page document with and without helpers gave word F1 1.0, all 156 tables identical and the
  same heading levels; the image-only 10-K with helpers matched the A10 alone (80/80 tables). Once, a helper on an
  A10G gave 79 of 80 tables identical and some other heading levels: the GPU-model difference of Phase 3, now
  within one document.
- **What bounded it then:** for scans, preparation (42–52 s for 245 pages: Tesseract's orientation check per
  page, on the coordinator alone); for text, finishing (about 27 ms a page, on the coordinator). Both fixed in
  the next section.

## Phase 4b: preparation and finishing

**Built (2026-11-23).** Three fixes for what bounded Phase 4.

- **Scanned pages prepared in the converter processes.** Preparation ran in the coordinator's main process.
  Pages were rendered one at a time (pdfium is not thread-safe), twice each (150 dpi for orientation, 300 dpi for
  skew), with Tesseract on 8 threads. Now `ingest.prepare` saves the document to a temporary file, and the
  pool's processes judge 16 pages each; they are idle until conversion starts. Each page is rendered once, at
  150 dpi, for both checks: it is turned upright in memory before its skew is measured. Measured at 150 dpi, the
  skew is within 0.05° of 300 dpi's, since `_skew_angle` works on a 1000-pixel thumbnail. Only a page skewed
  0.5° or more is rendered again, at 300 dpi, to straighten it. Without a pool (the CPU worker), the same runs
  on its prep threads.
- **An orientation model before Tesseract.** PP-LCNet_x1_0_doc_ori (PaddlePaddle, Apache-2.0, 7 MB ONNX) takes
  about 30 ms a page on one CPU thread; Tesseract's check takes 450 ms. It is pinned to one commit, checked
  against its SHA256, and baked into both images (`lexer_studio/parse/orientation.py`).
  - **Validation:** 113 pages (the public 10-K, its image-only copy, the generated fixtures), each turned four
    ways.
    - Three 224-pixel squares along the page, averaged: right on all 452.
    - The published preprocessing (one square from the middle): right on 428. It called pages blank in the
      middle upright.
    - Tesseract: unsure on 18, never wrong.
  - **The rule:** on pages without text (a bar chart, say), the model sometimes calls an upright page turned,
    with confidence as low as on turned text pages, so no threshold separates them. So a page the model sees
    upright stays as it is, and one it sees turned is turned only as Tesseract says (unsure: left as it is).
- **Tables checked in each chunk's process.** The check for sideways tables (`sideways.upright_tables`) ran on
  the coordinator after every chunk was back; it was most of finishing. Now each chunk's tables are checked in
  the process that converted it, a helper's included, within what is left of the job's cap.

**Measured on Modal (2026-11-23)**, A10 coordinator, the same three documents, seconds:

| Document | Alone, Phase 4 → now | With helpers, Phase 4 → now | Stages now, alone (prepare / convert / finish) | Stages now, with helpers |
|---|---|---|---|---|
| public 10-K, 245 pages of text | 32.1–32.4 → **27.8** | – (no helpers asked) | 4.3 / 22.8 / 0.5 | – |
| public 10-K twice, 490 pages of text | 62.7 → **51.1** | 44.7 → **30.3** | 6.9 / 42.5 / 1.3 | 6.8 / 21.8 / 1.3 |
| the 10-K as page images, 245 pages | 106.6 → **60.0** | 67.0–77.3 → **27.1** | 3.6 / 55.8 / 0.5 | 3.6 / 23.0 / 0.5 |

- Preparation of the image-only 10-K: 42–52 s → 3.6 s. Finishing of 490 pages: 13.4 s → 1.3 s.
- Helpers started 5.5–8.5 s after the call (three each time), so they now join while the coordinator still
  converts its first chunks.
- **Same output:**
  - The image-only 10-K: same as before, alone and with helpers (80/80 tables, word F1 1.0, same heading
    levels). The 10-K: 78/78.
  - 490 pages: word F1 1.0 and the same heading levels; 155 of 156 tables identical alone (one on page 174 has
    a row fewer), 154 with helpers (another, page 233, from a helper).
  - The 16 pages around page 174, parsed on the CPU with the code before and after these fixes, gave identical
    output. So that table is the GPU variance seen between containers in Phase 4, not these changes.
- **What bounds it now:**
  - Conversion: the GPUs.
  - For scans, the archive: 137 MB took 12–18 s to download to the dev Mac, as long as half the parse.
  - Text pages' preparation: about 15 ms a page on the coordinator, which reads each page's character angles.
  - The last two: Phase 4c.


## Phase 4c: the result archive and text pages' preparation

**Built (2026-11-23).** Two of the three bounds Phase 4b left; conversion on the GPUs stays as it is.

- **No normalized PDF in the archive.** For a scan, `normalized.pdf` is mostly the upload over again (about 90 of
  the 137 MB). The service now sends how to make it instead (`ingest.recipe`, `normalized.json`): each page's
  source page, the boxes of cut spreads' halves and each page's /Rotate, with each straightened page as its own
  one-page PDF. The converter process makes `normalized.pdf` from the original it already holds
  (`ingest.rebuild`). It renders the same as the service's (test_ingest, test_remote).
  - The worker asks for it (`recipe=True`); a caller from before gets the file as it did.
  - A recipe that doesn't fit the upload fails the unpacking, so the document is parsed here.
- **Text pages read in the converter processes too.** Each page's character angles (about 15 ms a page) were read
  on the coordinator, one page at a time. Now `ingest.prepare` gives every page, text or scan, to the pool's
  processes, 16 pages each (`ingest.read_pages`). Without a pool, the same runs in this process.

**Measured on Modal (2026-11-23)**, A10 coordinator, the same three documents and calls as Phase 4b, seconds:

| Document | Archive MB | Download, alone / with helpers | Preparation | Call, alone |
|---|---|---|---|---|
| public 10-K, 245 pages of text | 49.0 → 43.3 | 6.9 → 7.5 / – | 4.5 → **2.9** | 73.9 → 72.8 (cold) |
| public 10-K twice, 490 pages of text | 89.5 → 86.6 | 7.4 → 8.1 / 11.9 → 8.0 | 7.3 → **3.3** | 65.9 → 62.2 |
| the 10-K as page images, 245 pages | 137.3 → **43.1** | 18.5 → **2.4** / 12.0 → **3.7** | 3.6 → 3.7 | 89.7 → **69.4** |

- The scan's call is 20 s shorter alone. With helpers it was 51.2 → 48.2 s: only one helper came this time
  (three before), so its conversion took longer; downloading took 8 s less.
- Text pages' preparation halves. What is left is the coordinator's own work, about 0.8 s for 245 pages on the
  dev Mac (saving the document twice, loading its pages), and the processes' reading.
- **Same output:** alone, all three as in Phase 4b (blocks, tables, words, heading levels, page turns); the 490
  pages with helpers too. The scan with helpers differs from both earlier runs on 2 pages (in chunks 14 and 15 of
  16); its one helper ran on an A10G, a GPU type not seen before. These changes leave conversion as it was, so
  this is most likely the GPU variance seen in Phase 4b; not checked further.
- **Through the worker's unpacking:** the generated fixtures (cut spreads, turned text and scans, a skewed scan)
  through the deployed service: the rebuilt PDF has the response's pages and turns, and renders within 2.3/255 a
  pixel of the service's page images.

## Phase 5: accuracy (measure, then build)

1. **Tables the parser loses. Built (2026-11-23).** Measured where the parser runs: the parse service's image on
   an A10 (`tools/table_bench.py` on Modal). The RD-TableBench dev split's misses were sorted by cause
   (`--why`); RD-TableBench is for measuring only, never to train or tune a model on.
   - **Where TEDS was lost** (sum of 1 − TEDS: 146 over 492 tables): 25 tables not found, 45 in tables found
     with TEDS under 0.5, 58 in those between 0.5 and 0.8.
   - **Merged rows, the largest cause.** About 20 tables ruled between columns but not between rows came back
     with 1 or 2 rows (TEDS under 0.2) where the reference has 9 to 51: TableFormer read each column as one tall
     cell. `rows.py` splits such a row along its text lines: each entry in its first column starts a row.
     - Only tables found with 2 rows or fewer. In tables found with more, a row of tall cells is mostly a real
       row of wrapped text, ruled off from the next: splitting those cost more than the merged ones gained.
     - Header rows and rows of wrapped paragraphs are left alone.
   - **Lost as figures (17).** 12 were ruled tables with too little text for the text-grid rule (empty or
     coloured cells, short codes). Figure rescue now also takes a region ruled into a grid of 3 lines or more
     each way, with most of its text between them (`figures.ruled_grid`). Thick bars and light gridlines don't
     count as lines, and a chart's labels lie outside its grid.
   - **The same table twice.** On 20 dev pages the layout model gave a table both a table region and a figure
     region, and rescue made it two tables. A figure region mostly covered by a table region now stays a figure.
     TEDS is about the same (the benchmark scored the better copy), but the table no longer comes out twice.
   - **Left:** 8 tables the layout model calls text or a form (borderless lists), 10 still lost as figures, and
     found tables with poor structure or OCR text.

   Results, A10, before = the code at `6d78883`:

   | Set | Before | After |
   |---|---|---|
   | RD-TableBench dev, 492 (tuned on) | Latin TEDS 0.712, all 0.702, 467 found | 0.736, 0.726, 474 found |
   | RD-TableBench holdout, 508 (not tuned on) | Latin TEDS 0.713 (struct 0.780), all 0.694, 471 found, 21 lost as figures | **0.731** (0.801), 0.712, 482 found, 10 lost as figures |
   | Generated tables, 90 | TEDS 0.995, 90 found | 0.995, 90 found |
   | Generated figures, 98 | 8 false tables | the same 8: native screenshots and a boxed note the layout model calls tables; none from rescue |

   - Holdout: 36 tables changed. One got worse, a two-row table whose body really was several lines
     (0.89 → 0.30).
   - Speed: unchanged, a median of 0.85 s a page.
   - The public 10-K and its image-only copy: unchanged (78/78 and 80/80 tables identical).
2. **TableFormer V2 and fast mode on the GPU. Measured (2026-11-23): ACCURATE stays.** Dev split, A10, with the
   fixes above:

   | Table model | Latin TEDS | TEDS-struct | Table s/page (pages with tables) | s/page (median) | Generated tables |
   |---|---|---|---|---|---|
   | ACCURATE | 0.736 | 0.810 | 0.51 | 0.86 | 0.995 |
   | FAST | 0.691 | 0.791 | 0.28 | 0.67 | 0.993 |
   | V2 | 0.591 | 0.733 | 0.53 | 0.83 | 0.596 |

   - FAST saves about 0.2 s a page for 0.045 TEDS. On the GPU the table step is a small part of a parse, so
     accuracy wins.
   - V2 is less accurate and no faster, as Docling runs it here.
3. **A VLM for table regions (hybrid), measured before building.** Qwen3-VL-4B read whole pages better than the
   parser on scanned tables: TEDS 0.776 against 0.695, and Cyrillic 0.844 against 0.539. But it invented tables
   on 29 of 70 figure pages (charts, flowcharts, pictures), and fails on upside-down pages. So measure it on the
   layout model's table crops, after the parser's orientation step:
   - TEDS on the holdout;
   - false tables on the figures set;
   - seconds per table.
   Build it only if it beats the parser on Latin tables without false tables. It belongs with M2b, which is on
   hold for the RAG work.
4. **Hard pages:** POOR pages already get full-page OCR. A VLM pass for those is M2b's.

## Phase 6: reuse identical files

**Built (2026-11-23).** The same 10-K was uploaded twice and parsed twice; now the second gets a copy.

- **What is reused:** a published result of a file with the same SHA256, when it succeeded on every page and was
  made by the current parse version (`parse/version.py`).
  - The version is a hash of the code in `lexer_studio/parse`, the response schema, the versions of Docling and
    RapidOCR and pypdfium2, and the page image scale. Device builds of torch and ONNX Runtime are left out:
    the GPU service and a CPU worker run the same code with different ones.
  - Each result records the version that made it (`parse_results.parse_version`). The GPU service reports its
    own, so a service deployed from other code than the worker's makes results that are not reused.
- **Within the organization only**, so an upload never shows that another organization has the same file.
- **Only a document's first parse.** A re-parse is a caller asking for a new parse, so it parses.
- **Partial results are not reused:** a page that failed may parse on another try.
- **A copy, not a shared file.** The converter process, the attempt's only writer, copies the result, page
  images and normalized PDF under the new document's own prefix, with its ids. Deleting either document leaves
  the other whole, and a copy keeps its source's version, so it can be the source of a third upload. If the source
  is deleted while it is being copied, the document is parsed.
- **Not counted in estimates:** a copy's job stats hold `reused_from` and no `processing`.

## Decisions

| | Decision | Options | Recommendation |
|---|---|---|---|
| D1 | Where the GPU service runs | Modal (measured; snapshots; scale to zero; L4 waits of minutes on the current plan) · RunPod Serverless (same provider as the model server; not measured) · an always-on GPU host | **Decided: Modal** (2026-11-21). Checked: Modal keeps call inputs and outputs up to 7 days, with no early deletion, so document content never travels in them. The remote converter puts the original in an ephemeral Volume, deleted when the call's context closes (Modal's security page: Volumes v2 deletion meets HIPAA), and reads the archive back from it; the call carries ids and numbers only. |
| D2 | Warm capacity | Scale to zero · one warm L4 in working hours (~$1.43/h on Modal) · always on (~$1,045/month on Modal, ~$500 for a RunPod L4 pod) | **Decided: scale to zero** with a 10-minute idle window and at most 4 containers (2026-11-21); idle window 1 minute since 2026-11-23, with GPU snapshots starting up to 4 containers per cold call (Phase 3). Revisit with real traffic. |
| D3 | What `partial` means | Only pages that fail on their own · keep cutting at a budget | Only pages that fail on their own (Phase 1). |
| D4 | GPU against CPU tolerances | Exact golden output · agreed differences (blocks, tables, cells, OCR F1) | Agreed differences: devices already differ (Linux CPU finds 8 false tables in the figures set, the Mac 4). |
| D5 | Order | Phase 1 first · GPU service first | **Decided:** cleanup with chunks and guards, then the GPU service, timed before anything reaches the Studio (2026-11-21). |

## Constraints (carried over)

- Generated or public documents only, in the repo and in benchmarks. Real documents, and questions and answers
  about them, never go in the repo. Tools print numbers only; logs carry ids only.
- No hosted model API sees document text. Models Lexer Studio runs itself on rented GPUs do, as the model server
  already does, with no content in logs.
- Document content must not outlive deletion. That covers the GPU service's work directory, and any copy the
  provider keeps of call inputs and outputs.
- No changes on the VPS without asking.
- The reference vendor is never named in the repo.
- RD-TableBench (CC BY-NC-ND 4.0) is for measuring only; it stays in `~/datasets`.
