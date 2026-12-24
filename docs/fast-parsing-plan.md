# Faster parsing on the 6-vCPU worker: targets and plan

Draft, 2026-11-11. Phase 0 (VPS baseline) is measured. Phase 1 (estimated time left) and the first parts of phases
2–3 are built, measured on the VPS (see "A/B on the VPS") and deployed there on 2026-11-11, with the per-page
budget raised to 12 s (`LEXER_STUDIO_PER_PAGE_BUDGET_S` in the VPS's `.env`).

## Targets (agreed 2026-11-11)

| Class | Pages | Types | Target |
|---|---|---|---|
| Small | 1–30 | digital, mixed, scanned | final result (with table structure) within 30 s |
| Large | 31–300 | digital and mixed | final result (with table structure) within 3 min |

- Measured from upload to the final result, on the Contabo Cloud VPS 6 (6 shared vCPU, 12 GB, no GPU) with
  the Compose stack, one document at a time on an idle worker.
- While a document parses, users see an estimated time left.
- Compute stays as it is: one VPS.

## What we know

**Dev Mac (M1, layout model on MPS), from the dev database's job stats:**

| Pages | Total | Notes |
|---|---|---|
| 248 | 415–909 s | text pass about 70–145 s for 234 pages; table-structure pass about 240+ s for about 130 pages |
| 80 | 150–303 s | text pass 38–102 s; tables pass about 100–195 s for 40–44 pages |
| 12 | 59 s | |
| 2–6 | 10–16 s | fixed costs dominate |

**CPU pod** (EPYC Zen 2 pinned to 4 cores, scanned table pages, 2026-11-10):
- 7.9 s/page in all: TableFormer 3.9, OCR 2.1, orientation check (Tesseract) 1.1, layout 1.0, deskew 0.2.
- About 2.4 of the 4 cores are busy.
- Measured wins: ONNX layout −0.3 s, one render for orientation and deskew −0.2 s, OCR scale 2 −0.1 to −0.3 s.
  Together about 7.2 s.
- No gain: int8 TableFormer (accuracy also fell), fewer threads, bigger OCR batches.

**The VPS itself (phase 0, 2026-11-11):** see "Baseline on the VPS" below.

**Where the time goes:**
- Table structure is the slow part. In documents of 10 pages or more, the text pass skips it and a tables pass
  redoes every page with a table.
- That tables pass also redoes layout, OCR and text parsing on those pages: duplicate work, about half of
  each table page's cost besides TableFormer itself.

## Baseline on the VPS (phase 0, measured 2026-11-11)

One document at a time on an idle worker, `LEXER_STUDIO_WORKER_THREADS=6`, CPU steal 0% throughout. Raw data:
`reports/speed0-run-20261111T045237Z/` and `reports/host-20261111T060058Z/`. Every benchmark document was
deleted afterwards (all 404).

| Document | Pages | Wall | Target | Text pass | Tables pass | Prep | Busy vCPUs | Result |
|---|---|---|---|---|---|---|---|---|
| gen-mixed-10 | 10 | 91 s | 30 s | 36 s | 47 s (3 pages) | 6 s | 2.6 | succeeded |
| apple10k-30 | 30 | 190 s | 30 s | 81 s | 104 s (12 pages) | 2 s | 3.1 | succeeded |
| gen-scanned-30 | 30 | 240 s | 30 s | 143 s (with tables) | — | 96 s | 3.5 | succeeded |
| apple10k-80 | 80 | 527 s | 180 s | 176 s | 341 s | 4 s | 2.9 | **partial: time budget** |
| gen-text-300 | 300 | 1637 s | 180 s | 716 s | 901 s | 4 s | 2.9 | **partial: time budget** |
| dof-248 | 248 | 1382 s | 180 s | 647 s | 695 s | 20 s | 3.3 | **partial: time budget** |

- **Every target is missed, by 3× (large) to 8× (small scans).**
- **Large documents don't finish.** Their budget (120 s + 5 s/page) runs out in the tables pass, so users get
  a partial result after 9–27 minutes. This host needs a bigger per-page budget whatever else changes.
- **Even the text pass alone misses.** 2.4 s/page without table structure: 300 pages take 12 minutes before
  any table is read. 3 minutes for 300 pages means 0.6 s/page in all.
- **Table pages:** about 9 s each in the tables pass (TableFormer plus the repeated layout and OCR).
- **Scans:** preparation (orientation and deskew) is 3.2 s/page, 40% of a scan's time. The reading pass
  is 4.8 s/page.
- **Half the CPU sits idle.** The worker uses 2.6–3.5 of 6 vCPUs, and only 2.2–2.7 in the tables pass.
  Scans are the exception at 5.2.
- **Memory limits phase 3.** The worker holds 5.8 GB idle and peaked at 6.7 GB. The worst instant left
  3.7 GB of 12 GB free. That isn't room for a second converter of today's size.
- **Bench, per page with models warm:** digital 3.1 s, scanned 14.5 s, tables 18.7 s. That's about 4× the M1.
- API reads: p95 34 ms.

## Feasibility on 6 vCPU (after the baseline)

The measured cost is about 8 core-seconds per digital page in the text pass, plus about 23 per table page.
Six fully busy vCPUs with no duplicate work is the best case:

| Document | Best case after phases 2–3 | Target |
|---|---|---|
| 10 mixed pages, 3 with tables | about 35–45 s | 30 s: missed |
| 30 digital pages, 12 with tables | about 80–100 s | 30 s: **missed** |
| 30 scanned pages | about 100–120 s | 30 s: **missed** |
| 300 digital pages, 10–25% with tables | about 8–10 min | 3 min: **missed** |

Phases 2–3 can roughly halve today's times, and they make large documents finish within their budget. They
cannot reach the targets on this host. The targets need about 5–10× more compute per document: a GPU worker
(layout and TableFormer are the GPU-friendly stages; not measured here), or cheaper models for digital pages
(phase 4).

## Earlier estimates (from the pod, before the baseline)

Cost in core-seconds per page, from the pod numbers (seconds × busy cores):
- scanned page: about 17;
- digital page: about 2.4 for layout;
- table page: about 9 more for table structure.

Six vCPU kept fully busy is the best case.

| Document | Best case after phases 2–3 | Target |
|---|---|---|
| 8 scanned pages | about 25–30 s | 30 s: met |
| 30 scanned pages | about 90 s | 30 s: **missed** |
| 30 digital pages, half with tables | about 35–50 s | 30 s: likely missed |
| 300 digital pages, 10% with tables | about 2.5–3.5 min | 3 min: borderline |
| 300 digital pages, 40–50% with tables | about 5–8 min | 3 min: **missed** |

These were too optimistic. The VPS is slower than the pod per page, and it uses about half its vCPUs.

## Built so far (local, 2026-11-11)

Output is unchanged: the golden fixture tests pass, and a text-first parse with layout reuse equals one without it
on five fixtures (`test_text_first`).

1. **Tables pass reuses the text pass's layout** (phase 2.1). Each table page's regions after postprocessing,
   its text lines after OCR, its title regions and scores are kept from the text pass, and the tables pass
   restores them instead of running layout, OCR and postprocessing. On the dev Mac (CPU, a loaded machine),
   apple10k-30's tables pass went from 44.9 s to 35.4 s; OCR is gone from it, and layout runs only on the
   table-free pages a pass bridges.
2. **Scanned pages are prepared in parallel** (phase 2.3, differently). Tesseract's orientation check and the
   deskew angle run on `LEXER_STUDIO_WORKER_THREADS` threads (one Tesseract thread each), with pages rendered one at
   a time on the calling thread. Same renders, same results. On the VPS this step was 3.2 s/page, one page at a
   time. On the dev Mac, gen-scanned-30's orientation check went from 26.8 s (1 thread) to 11.1 s (6); deskew
   barely changed (5.3 s to 4.4 s), as rendering at 300 DPI, one page at a time, is most of it.
3. **Table structure on several pages at once** (phase 3, in-process). Docling's table stage gets a batch of
   pages; they now run on `LEXER_STUDIO_TABLE_THREADS` (2) threads sharing one TableFormer. No second converter
   process, so no extra model memory, and the writer record stays one per job.

Not done: ONNX layout (needs its weights in the image and a fixture check) and OCR scale 2 (changes OCR output:
needs agreement). Two converter processes are not needed while threads use the idle cores; the VPS run decides.

## A/B on the VPS (phases 2–3, measured 2026-11-11)

The worker container was stopped for the run and started again after it. Each document was parsed in a fresh
`lexer-studio-backend` container with no network, no database and no time budget, one at a time, with models warm
(one small parse first) and `LEXER_STUDIO_WORKER_THREADS=6`. A is the code in the image (phase 0). B is the new code
mounted over it. Both produced the same number of blocks on every document. Raw data:
`reports/speed1-ab-run-20261111T092829Z/`.

| Document | Pages | A | B | Change | Prep A → B | Text pass A → B | Tables pass A → B | Peak RSS B |
|---|---|---|---|---|---|---|---|---|
| gen-mixed-10 | 10 | 87 s | 63 s | −27% | 6.1 → 3.1 s | 33 → 29 s | 48 → 31 s | 2.5 GB |
| apple10k-30 | 30 | 203 s | 141 s | −30% | 1.5 → 1.4 s | 85 → 75 s | 115 → 62 s | 3.0 GB |
| gen-scanned-30 | 30 | 225 s | 144 s | −36% | 93 → 23 s | 132 → 121 s (with tables) | — | 3.4 GB |

A's times are within 7% of phase 0's, so the two runs are comparable. The large documents ran with B only, now to
the end (phase 0 stopped them at their budget):

| Document | Pages | B, whole parse | Text pass | Tables pass | Prep | Budget today | Peak RSS |
|---|---|---|---|---|---|---|---|
| apple10k-80 | 80 | 544 s (9 min) | 189 s | 341 s | 3 s | 520 s | 4.1 GB |
| gen-text-300 | 300 | 1871 s (31 min) | 889 s | 961 s | 4 s | 1620 s | 3.9 GB |
| dof-248 | 248 | 2570 s (43 min) | 485 s | 1995 s | 12 s | 1360 s | 5.4 GB |

- **Small documents are 27–36% faster,** and still 2–5× over the 30 s target.
- **Where B saves:** the tables pass is 36–46% shorter (no repeated layout or OCR, two tables at a time), and
  scan preparation is 75% shorter (93 s → 23 s for 30 pages). The text pass barely moves (−8% to −12%).
- **Large documents miss by 3–14×.** Deployed as it is, all three would still stop at today's budget and give a
  partial result. To finish them, the budget needs about 10 s/page on this host (dof-248: 2570 s for 248 pages).
- **The text pass is now the floor for large digital documents:** about 2–3 s/page, so 300 pages take 10–15 minutes
  before any table is read. Nothing in phases 2–3 changes that.
- **The large-document runs have no A beside them.** Against phase 0's partial runs, gen-text-300's text pass was
  24% slower (716 → 889 s) and dof-248's 25% faster (647 → 485 s). Phase 2–3 code doesn't touch the text pass's
  work beyond keeping table pages' layouts, so this is likely host noise across hours, not measured.
- **Memory:** B's peak was 5.4 GB for 248 pages in one process. Kept layouts and parallel scan prep add about
  0.1–0.3 GB on 30 pages.

This matches "Feasibility on 6 vCPU": phases 2–3 make things faster, and this host can't reach the targets.

**Deployed (2026-11-11).** The new code and the estimated time left run on the VPS. The per-page budget there is
12 s, so dof-248 (2570 s against a 3096 s budget) now ends with a final result, not a partial one. A smoke test
with the generated `long.pdf` (12 pages, no tables) succeeded in 39 s. Its job went through "queued", "preparing"
and "reading" in `GET /v1/jobs/{id}`, with the time left counting down. The first estimate was 71 s, because the rates still come from jobs that ran before the speed-up.
Each new job's stats replace an old one in the median of the last 50. The test document was deleted afterwards.

## Plan

Each phase ends with a measurement against the targets. Fixture outputs must stay as they are (the golden
tests), unless a change is agreed.

### Phase 0: baseline on the VPS (done 2026-11-11, results above)

- `measure_host.py`, plus a per-stage profile of four generated documents, built from the repo's fixtures (no
  real content):
  - 300 digital pages with many tables;
  - 300 digital pages with few tables;
  - 30 scanned pages;
  - 10 mixed pages.
- Record per stage: seconds, busy vCPUs, CPU steal, peak RSS.
- Output: a baseline table against the targets, which replaces the estimates above.

### Phase 1: estimated time left (independent of speed)

- **Estimate:** pages × rates per stage:
  - preparation per scanned page;
  - text pass per page;
  - table structure per table page;
  - OCR fallback.
- **Rates:** the median of this host's recent finished jobs. `jobs.stats` already records each pass's pages and
  seconds. Defaults apply until there is history.
- **Refined** as the job learns more:
  - once preparation knows which pages are scanned;
  - once the text pass knows which pages have tables;
  - at each pass boundary.
  The converter reports pass starts to the worker, the way it reports the preliminary result now.
- **Queued jobs:** their estimate includes the jobs ahead of them.
- **API:** `JobOut` gains an estimated finish time and the current stage.
- **Studio:** shows "About N min left" next to the parsing message and in the document list.
- **Tests:**
  - the estimator from recorded stats;
  - the estimate shrinks across passes;
  - the API field;
  - the Studio display.

### Phase 2: remove duplicate work (no accuracy change intended)

1. **Tables pass reuses the text pass's per-page results.** It keeps each page's text cells, OCR and layout
   clusters, and runs only table structure (plus assembly) on table pages. Docling's stages are already wrapped
   per conversion (`engine._Pipeline`), so a cached-layout stage fits there.
   - Estimate: about −1 s per table page on CPU; about −2 min on a 300-page table-heavy document at today's
     CPU use, less once phase 3 runs pages in parallel.
2. **Apply the measured preparation wins:**
   - one render for orientation and deskew;
   - OCR scale 2;
   - ONNX layout, after checking that its output matches on the fixtures.
3. **Orientation check for scanned pages** (1.1 s/page, never tuned): one Tesseract thread, or a smaller image.
   Measure before keeping it.

### Phase 3: use all 6 vCPUs (page batches in parallel inside one worker)

- **Why:** one converter process uses about 2.4 of 4 cores. On this host, the way to use the rest is to run two
  converter processes (3 threads each). Each pass is cut into page batches of about 10 pages, which the two take
  in turn, and the results merge in page order. Passes already merge this way.
- **Memory:** each converter holds the models, and batches cap each one's peak (the 207-page document peaked at
  4.7 GB as one conversion). Measure that two fit in 12 GB beside Postgres, the API and Studio. Otherwise stay at
  one.
- **Deletion:** a job then has two writers. Its writer record becomes one row per converter, each with its own
  writer lock, so deletion still waits for both to stop.
- **Also try:** Docling's `layout_batch_size`, `table_batch_size` and `queue_max_size`.
- **Expected:** up to about 1.5× on scanned and table pages. The measured busy-core figure decides.

### Phase 4: only with the user's OK, if still short

- **TableFormer FAST mode** for large documents. Measure the TEDS loss with `tools/table_bench.py` first.
- **Read simple ruled digital tables** from the PDF's lines and text positions, without TableFormer. This is
  sizable work.
- **More CPU** (a bigger VPS or a second worker host): the only route to table-heavy large documents in
  3 minutes without an accuracy cost.

## Constraints

- Generated or public documents only in the repo and in benchmarks.
- Document content must not outlive deletion. Phase 3's writer records keep that.
- No changes on the VPS without asking.
- SPEC §9's latency targets are updated to these once phase 0 confirms what this host can do.
