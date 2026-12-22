# Parse speed research: routing, GPU models and scaling

Status: research, 2026-11-19. Measured on one L4 on 2026-11-20 (5.3), and on four with OCR on the GPU
(5.5). Section 8 lists the open decisions. Prompted by a 245-page 10-K
that took 34–50 minutes on the VPS and came back partial twice (docs/worker.md, "Time budget").

## Summary

1. **The 30+ minutes are layout and table-structure models on a slow shared CPU, not OCR.** The 10-K has a
   clean text layer on every page; no page was OCR'd. Per stage, the VPS is about 10× slower than the
   8-thread server CPU in Docling's own benchmark, and its speed swings up to 1.8× from day to day.
2. **A GPU fixes the speed, using the models we already run.** Docling's benchmark puts one L4 at 0.48 s
   per page against 3.1 s on that server CPU: layout 14× faster, tables 4.3×, OCR 8× (source 2). At those
   rates the 10-K takes about 1–2 minutes on one 24 GB GPU, inside the 3-minute target in
   docs/fast-parsing-plan.md. A faster CPU alone gets to about 5 minutes. The reference vendor parsed the
   same 10-K in 12 s (one run). Matching that means spreading the pages over about 8 warm GPU workers
   (section 5.1). **Measured on one L4 (5.3):** the 10-K in 77.5 s on the worker's path, 59 s in one pass,
   and 23 s over four processes sharing the GPU, with the same tables and cells as the CPU. **On four
   L4s (5.5):** 11.4 s, or 27–31 s as an image-only copy; but a cold start took 30 s to 11 minutes before
   parsing could begin.
3. **Routing decides where each page and document goes, cheapest adequate path first.** Four kinds, all
   with published practice (section 2):
   - page triage from cheap PDF signals;
   - region specialists (already planned in docs/research-m2-rag.md §4 and §6);
   - cost-aware escalation to heavier models;
   - hardware routing between CPU and GPU by predicted cost.
4. **"More OCR engines" adds accuracy, not speed.** A second reader belongs only on low-confidence or
   disagreeing regions. For speed, OCR moves to the GPU, and born-digital pages skip OCR entirely, as
   today. Measured, RapidOCR on the GPU is only 1.7× faster than on the CPU, about 2.4× with the best
   character picked on the GPU (5.5), and about 6× on RapidOCR's PyTorch engine with the same models (5.6).
5. **Recommendation:**
   - **A hybrid.** Small documents stay on the CPU worker. Documents predicted to need more than about a
     minute of CPU go to a GPU parse service: the same Docling pipeline on CUDA, scaled to zero when idle.
     The VPS worker keeps the job, the database and storage; the GPU service only converts.
   - **A VLM tier later**, for quality on scans and hard regions, not for speed.
   - **Reuse finished parses of identical files.** The same 10-K was uploaded twice.
   - **Measure first** on a script-managed pod (section 7).

## 1. Where the time goes today (measured 2026-11-16 to 11-19)

**The document:** a 245-page 10-K, 78 tables on 66 pages (median 28 cells, 90th percentile 65, maximum 94).
Every page's native-text score was 1.0, so there was no OCR.

| Run | Text pass (245 pages) | Tables pass, pages 164–196 | Whole job | Result |
|---|---|---|---|---|
| 2026-11-16 | 995 s | 389 s | 2033 s | succeeded |
| 2026-11-19, in Studio | 1182 s | cut at 517 s (24/33 pages) | 2527 s | partial, 9 pages |
| 2026-11-19, rerun with the pass-budget fix | 1618 s | cut at 517 s (29/33 pages) | 2971 s | partial, 4 pages; job budget 3060 s |
| 2026-11-19, pages 164–196 alone, idle host | 224 s (33 pages) | 713 s | — | — |

Per stage, against Docling's own benchmark (source 2: 89 PDFs, 4,008 pages, 1,842 tables):

| Stage | VPS (6 shared vCPU), 2026-11-19 | AMD EPYC 7R13, 8 threads | Nvidia L4 |
|---|---|---|---|
| Layout model, per page | ~6.2 s (inference only, dense pages) | 0.63 s | 0.044 s |
| Table structure, per table | ~18 s of wall time (36 s per call, two at a time) | 1.74 s | 0.40 s |
| OCR, per scanned page | not on this document (Nov 11 bench: 14.5 s per scanned page in all) | 13 s | 1.6 s |
| Whole page, average | 8–12 s on this document | 3.1 s | 0.48 s |

- **The host is the outlier.** On the same fixtures, the Nov 11 bench and today's agree within 0–17%,
  except one 2-page file. But long table-heavy runs varied 1.8× across days, and "CPU steal" always reads 0
  on this host, so steal can't be measured from inside.
- **TableFormer dominates table-heavy documents** wherever it runs. Docling doesn't batch it on the GPU
  (source 1), so on a GPU it becomes the main remaining cost.

## 2. Routing techniques

### 2.1 Page triage from cheap signals

Cheap per-page signals choose the path before any model runs:

- **LiteParse** (source 10) flags a page as needing OCR when it is:
  - a scan: a single image covering ≥90% of the page with little or no text;
  - empty of text, or very sparse;
  - garbled text;
  - text drawn as vector outlines;
  - text kept in annotations;
  - or substantial embedded images.
  Layout signals (multi-column, table-likely, dense graphics) are reported separately.
- **Unstructured's Auto strategy** (source 11) routes per page: plain text to its fast path; tables, images
  or complex layouts to the layout-model path; scans or hard pages to a VLM. No numbers are published.
- **AdaParse** (source 9, MLSys 2025) routes per document:
  - cheap text extraction first, then a validity check;
  - then a small classifier, aligned to people's preferences with DPO, picks the parser;
  - the heavy parser is capped at 5% of each batch;
  - 17× the throughput of the heavy parser alone, with comparable accuracy, on 1,000 scientific PDFs.
- **The caution:** the reference vendor tested two such routers on public PDFs. Pages sent to plain text
  extraction lost a whole table, menu items and disclaimer paragraphs, and no flag was raised. Cheap
  extraction without a layout model misses content (reference vendor engineering blog; links kept outside
  the repo).

**For us:** the layout model runs on every page, so triage should never skip layout. It chooses:

- which models a page needs (OCR or not, tables or not; the quality gate already does part of this);
- where the document runs (2.4).

### 2.2 Region specialists

Already planned in docs/research-m2-rag.md §4 and §6. Each region type gets its own reader: native text,
then OCR, then a VLM on low confidence; handwriting to the VLM with field constraints; charts and figures
to VLM prompts. The pipeline already routes tables to TableFormer and poor-text pages to full-page OCR.

### 2.3 Cost-aware escalation

The reference vendor's framework for choosing between a fast and a slow model:

- **The rule:** escalate a request when its predicted quality gain minus λ × its predicted extra cost is
  above zero.
- **The predictors:** two gradient-boosted regressions on cheap features: page geometry, OCR confidence
  statistics, text statistics, table-cell statistics.
- **The knob:** λ is set at serving time, so one trained pair serves any budget.
- **Why it pays:** on 8,276 requests, 43% gained little or nothing from the bigger model and 57% gained
  meaningfully. Routing value comes from telling these apart, which averages hide.
- **For us:** this needs a labeled set (the M2b golden set) and both readers' outputs on it. Until then,
  use rules on our existing scores (native-text score, OCR confidence, table check score).

### 2.4 Hardware routing

Route a document to CPU or GPU by its predicted cost.

- **Predict.** `eta.py` already predicts per-stage seconds from this host's recent jobs: text pass per
  page, tables per table page, OCR per scanned page.
- **Route.** A document predicted to finish on CPU within about a minute stays there: no cold start, no
  GPU cost. A larger one goes to the GPU service, which pays off once the predicted CPU time exceeds the
  cold start plus the GPU time.
- **Fall back.** A GPU error or timeout falls back to the CPU path with the job's remaining budget.
- **Use lanes.** Interactive uploads and bulk imports go in separate lanes. Bulk work runs on idle warm
  capacity and never triggers a scale-up (section 4.4).

### 2.5 Several OCR engines

- **Accuracy, not speed.** Running two or more OCR engines and voting raises accuracy and multiplies cost.
- **Second readers only where needed.** Run a second reader (the VLM) only on low-confidence or
  disagreeing regions; agreement is then a confidence signal (docs/research-m2-rag.md §4 and §5).
- **For speed, move OCR to the GPU.** Docling's RapidOCR runs on CUDA through ONNX Runtime or its Torch
  backend, with OCR batches of 64 recommended (source 1). OCR was 8× faster on an L4 (source 2).

## 3. GPU engines and their throughput

Self-hostable engines only: a third-party hosted model may not see document content. Numbers are each
source's own, on its own documents and hardware, so they are not comparable to each other.

| Engine | Kind | Throughput reported | Boxes for citations | License |
|---|---|---|---|---|
| **Docling standard pipeline** (what we run) | layout + TableFormer + OCR models | No OCR, 192 pages: 7.9 pages/s on an RTX 5090 (1.5 CPU-only, 16 threads), 4.2 on an RTX 5070, 3.1 on an L40S. With OCR: 1.1–1.6 pages/s (source 1). 0.48 s/page on an L4 (source 2) | yes, ours today | MIT (code), model weights per Docling's model cards |
| Docling VLM pipeline (GraniteDocling 258M via vLLM) | end-to-end VLM | 2.0–4.5 pages/s on RTX 5070/5090 and L40S (source 1) | yes (DocTags) | Apache-2.0 |
| MinerU2.5 (1.2B) | layout on a downsampled page, then each region read at full resolution | 2.12 pages/s A100, 1.70 RTX 4090, 4.47 H200 (source 3) | yes | code moved off AGPL to an Apache-2.0-based license with extra terms; weights listed as Apache-2.0. Sources conflict; check the repo's LICENSE (source 18) |
| PaddleOCR-VL (0.9B; 1.6 released 2026-05) | layout model, then VLM per element | 1.62 pages/s A100 (FastDeploy), 1.35 (vLLM) (source 4) | yes | Apache-2.0 |
| PP-StructureV3 | classic pipeline (PaddleOCR) | 1.38 s/page A100, 1.77 s/page V100 (source 5) | yes | Apache-2.0 |
| HPD-Parsing (1B, 2026-07) | end-to-end VLM with parallel decoding | ~2.7 pages/s at batch 512, A800; up to 5.8× lower single-request latency on long pages (source 6) | not stated | Apache-2.0; needs a custom vLLM build |
| DeepSeek-OCR | end-to-end VLM, compressed vision tokens | 200k+ pages/day on one A100-40G (≈2.3 pages/s), vendor claim (source 7) | partial | MIT |
| olmOCR-2 (7B) | whole-page VLM | under $190 per million pages (v1, L40S, source 8) | no | Apache-2.0 |
| Nemotron Parse 2.0 (<1B) | end-to-end, with classes, boxes and reading order | no published pages/s | yes | NVIDIA's pages disagree (Open Model License vs OpenMDW-1.1); check before use (source 19) |

Excluded, as before (docs/research-m2-rag.md §5): Chandra (license bars competing use), Surya (GPL).

**What this means:**

- **For born-digital pages, the Docling pipeline on a GPU is the fastest *and* the most exact option.**
  Its text comes from the PDF itself. End-to-end VLMs generate text, at 1.3–4.5 pages/s per data-center
  GPU, which is slower for this use.
- **VLMs earn their cost on scans, handwriting and complex layouts:** the escalation tier, not the default.

## 4. Serving and scaling

### 4.1 Keep the GPU busy

- **Batch.** Docling recommends layout and OCR batches of 64 (default 4). TableFormer is not GPU-batched
  (source 1), so run several table workers per GPU; `DOCINTEL_TABLE_THREADS` already does this.
- **Feed it.** The reference vendor found its GPUs 2–5% busy: CPU-side image decoding and preprocessing
  took longer than the model. Fixes, for one small detection model on an H100:
  - parallel preprocessing workers took it from 17 to 86 images/s;
  - then Triton with TensorRT took it to 148 images/s, and production utilization to 40–90%.
  Our page rendering and preprocessing run on the CPU too, so give the GPU host enough cores.

### 4.2 Cold start

| Case | Cold start |
|---|---|
| Our model-server pod (vLLM, Qwen3.5-4B, embedding, reranker), managed start on the VPS | 482 s |
| RunPod Serverless FlashBoot, warm endpoint (vendor claim) | under 200 ms (source 13) |
| RunPod Serverless, third-party guide | 30–120 s to pull the container; with FlashBoot ~30 s the first time, then 2–5 s; model weights not cached (source 13) |
| 32B FP8 vLLM on RunPod Serverless, after caching its compile artifacts (RunPod's post) | 324 s → ~91 s (source 14) |
| Modal GPU memory snapshot, GPU-bound initialization | ~20 s → ~2 s; no help when loading weights dominates (source 15) |

- **Docling's models are small** (layout, TableFormer and OCR are each a few hundred MB at most). A parse
  service built on its own image, without the VLM, should start in tens of seconds rather than minutes.
  Measure it (section 7).
- **Keep the parse service apart from the model server.** It loads, scales and goes idle on its own.

### 4.3 Fan out large documents

- **Split by pages.** Cut a large document into page ranges, convert them on several GPU workers at once,
  and merge in page order. The engine already merges passes by page.
- **What needs care:** headings hierarchy, tables continuing across a cut, and reading order, at the cuts.
- **Scale-out exists.** docling-serve scales the same way, with Redis-queued workers (source 16).
- **One 24 GB GPU already meets the target for a 245-page document**, so fan-out is for 300+ pages or
  bursts.

### 4.4 Scheduling

The reference vendor's scheduler, built on a small Redis task queue:

- a per-tenant concurrency throttle with fair, priority-ordered waiting;
- per-customer floors, and ceilings that adapt to load;
- a batch lane that uses only idle warm capacity;
- predictive scaling.

It cut platform p50 parse latency 3.9× and p99 11×. Our Postgres job queue can grow the same policies
(per-org fairness, lanes) when there are several workers.

### 4.5 Skip repeated work

The 10-K was uploaded twice, as two documents with the same sha256. Reuse a finished parse when the file
hash, pipeline version and parse config all match: the result is instant.

### 4.6 Where the GPU runs

- **No Australian region.** RunPod has no confirmed data center in Australia; its nearest is AP-JP-1 in
  Japan (source 17).
- **Parsing doesn't care.** It sends one file and gets one result back, so a 270 ms round trip costs
  seconds at most.
- **Search does care** (docs/m2c-eval.md, "On the host").

## 5. Options, with the 10-K estimated

Estimates use source 2's per-stage rates, with 245 pages and 78 tables, and should be measured (section 7).

| Option | 10-K (245 pages) | Cost | Effort | Main risk |
|---|---|---|---|---|
| A. Today: VPS shared CPU | 34–50 min measured; partial on slow days | the VPS | — | 10–15× over the 3-minute target |
| B. Worker on dedicated CPU cores (8 vCPU) | ~5 min (layout 155 s, tables 136 s, PDF parsing 20 s) | e.g. Hetzner CCX33, ~€138/month after the June 2026 price change (third-party figure; source 20) | low | still ~2× over target; scans much slower |
| **C. Hybrid: CPU for small documents, GPU parse service (scale to zero) for large ones** | **~1–2 min** (layout 11 s, tables 31 s, PDF parsing 20 s, plus overhead) + 10–60 s cold start | serverless L4/A5000 at ~$0.75/h while running (docs/research-m2-rag.md §10): a few cents per 10-K | medium | cold start; GPU vs CPU output differences; one more service to run |
| D. Always-on GPU host for parsing and the model server | ~1–2 min, no cold start | ~€214/month (Hetzner GEX45, docs/research-m2-rag.md §10) | medium | fixed cost; EU only, so search stays far from the VPS |
| E. End-to-end VLM parser for every page | ~1.5–4 min per A100-class GPU; olmOCR measured 3.3 min warm, 5.6 min cold (5.4) | GPU-hours | high | generated text instead of the PDF's own; new output format; bounding-box quality varies |

### 5.1 Reference point: the same 10-K in 12 s

**The test.** On 2026-11-20 the user parsed the same public 10-K through the reference vendor's API with its
`legacy` model:

| Step | Time |
|---|---|
| Upload | 2.95 s |
| Parse, wall clock | 9.22 s |
| Parse, as reported by the API | 7.99 s (0.03 s/page) |
| Total | 12.2 s |

- **What `legacy` is.** The vendor's docs call it standard parse: OCR, layout detection and
  post-processing as separate stages, with VLM passes only in its optional agentic mode. Its OCR is a
  cloud OCR service or a GPU OCR deployment. The docs give no latency numbers and nothing on how pages are
  spread across workers.
- **One run.** It was a single run on a widely parsed public filing, which a cache by file hash could
  help. Before treating it as a target, repeat it a few times with a 245-page document the vendor cannot
  have seen, such as one generated from our fixtures.

**What 0.03 s/page implies.** With these kinds of models, no single GPU runs layout and 78 tables over 245
pages in 8 s, so the pages are spread over many warm workers. The vendor's posts describe:

- a warm, autoscaled worker fleet;
- small detection models served with TensorRT (148 images/s for one model on an H100).

**What about 10 s would take for us**, at source 2's L4 rates (estimates; page images and our own
assembly still to be measured):

| Stage | One process | Spread over 8 workers |
|---|---|---|
| PDF text and geometry (81 ms/page) | 20 s | 2.5 s |
| Layout (44 ms/page) | 11 s | 1.4 s |
| Table structure (0.40 s/table, 78 tables, not GPU-batched) | 31 s | 3.9 s |
| Page images for Studio (CPU) | ~10–25 s, guess | rendered on demand instead |
| Assembly, reading order, our adapter | a few s | a few s, plus the merge |
| **Total** | **~1–1.5 min** | **~10 s**, plus upload |

**Three levels:**

1. **One warm 24 GB GPU, one process, ~1–1.5 min.** One pass with tables: text-first's second pass
   re-reads the table pages and only paid off on the slow CPU. Measured: 59 s on an L4 (5.3).
2. **One warm GPU, four processes, ~20–30 s.** Four converter processes, each on a range of pages,
   merged in page order. Measured: 23 s on one L4 (5.3), so a 40–80 GB GPU isn't needed.
3. **Vendor-like, ~10 s.** About 8 warm workers, plus:
   - a faster table path: TableFormer's fast mode, TableFormer V2 (in Docling 2.142, still one generation
     per table, so measure it), or table structure from the PDF's own lines and text positions for
     born-digital tables;
   - page images rendered on demand.
   Always-warm capacity on that scale costs about $1,600–5,200 a month at RunPod's $0.27–0.89/h per GPU,
   so it pays only at volume.

Docling's `native` pipeline runs no models at all. It is fast, but it gives no headings, tables or reading
order, so it is no option for our output.

### 5.2 Which GPU: an A100 and the alternatives

RunPod Secure Cloud pods, from the account's catalog API on 2026-11-20 (`GET /v2/catalog/gpus`). The vCPU
column is the smallest machine offered with that GPU.

| GPU | VRAM | $/h | Serverless $/h | vCPUs (min) | In EU-RO-1 |
|---|---|---|---|---|---|
| RTX A5000 | 24 GB | 0.27 | 0.75 | 9 | no |
| L4 | 24 GB | 0.69 | 0.75 | 6 | low stock |
| RTX 4090 | 24 GB | 0.89 | 1.34 | 8 | high stock |
| L40S | 48 GB | 1.09 | 1.89 | 16 | no |
| RTX 5090 | 32 GB | 1.39 | 1.89 | 15 | low stock |
| A100 PCIe | 80 GB | 2.09 | 2.99 | 24 | no |
| A100 SXM | 80 GB | 2.19 | 2.99 | 16 | no |
| RTX PRO 6000 | 96 GB | 2.69 | 3.69 | 16 | low stock |
| H100 SXM | 80 GB | 4.39 | 5.89 | 8 | no |

**An A100 is not much faster per pipeline.** Our models are small, and the slow parts are:

- CPU-side work: PDF parsing, page rendering and preprocessing;
- the table model's one-token-at-a-time decoding, one table at a time.

Neither gets much from a bigger GPU:

- **Docling's guide:** an AWS g6e.2xlarge (one L40S, 8 vCPUs) ran 3.1 pages/s, behind desktop machines
  with an RTX 5070 (4.2) or an RTX 5090 (7.9) (source 1). The L40S far outclasses the 5070, so the host's
  CPU most likely set the pace.
- **MinerU2.5**, a larger model that uses the GPU harder: an A100 was only 25% faster than an RTX 4090
  (2.12 vs 1.70 pages/s, source 3).

**What an A100 does give:**

- **Room for many pipelines at once.** 80 GB holds 8 or more converter processes, each taking a range of
  pages; Docling's models use a few GB each (to measure).
- **24 vCPUs (PCIe) to feed them.**
- **Room for the model server too** (Qwen3.5-4B, embedding and reranker: about 12.5 GB of weights plus a
  KV cache, per docs/research-m2-rag.md §10), so one GPU could serve everything.

**Estimates for the 10-K on one A100 PCIe pod:**

| Setup | Time |
|---|---|
| 1 process | ~1–1.5 min, like the other GPUs |
| 4–6 processes | ~20–30 s |
| 8 processes | ~15–20 s, where 3 vCPUs per process start to bind |

Getting to ~10 s takes more CPU than one pod has. Measured on a Modal A100 (5.3): 69 s with 1 process, 23 s
with 4, 19.7 s with 8.

**Cost:**

- About 2 cents of GPU time per 10-K (30 s at $2.09/h), before start-up and idle time.
- About $1,530 a month always on, against $650 for an RTX 4090 and $800 for an L40S.
- Not listed in EU-RO-1 that day, where the model server's network volume lives: the A100 PCIe only in
  Canada (CA-MTL-3), the SXM in Iceland and the US. A parse service whose image holds its own models
  doesn't need that volume. Parsing makes few round trips, so its region matters less than search's.

**Per dollar, an L40S may match the A100 for this work:** 48 GB and 16 vCPUs at half the price. Measure
both, with one and with several processes (section 7).

**Chosen 2026-11-20: the L4.** Measured in 5.3.

### 5.3 Measured: one L4 on Modal (2026-11-20)

**Setup:**

- A Modal function with one NVIDIA L4 (24 GB, driver 620), 8 Modal CPU cores (the container saw 8 CPUs)
  and 32 GiB.
- Our pipeline from this checkout, with the locked packages, except torch 2.14.1 from PyPI (CUDA 13.0) in
  place of the CPU build.
- Layout and TableFormer ran on `cuda:0`. RapidOCR stayed on the CPU (the onnxruntime package is CPU-only).
- The bench script ran from a scratch folder; it is not in the repo.

**The 10-K (245 pages, born-digital):**

| Run | Time | GPU busy (mean) | Peak VRAM |
|---|---|---|---|
| Worker path (`parse_document`: text first, then 9 tables passes), 1 process | 77.5 s | 18% | 2.2 GB |
| One pass with tables, 1 process, 16-page chunks | 59.2 s | 27% | 1.9 GB |
| The same, 2 processes | 34.0 s | 59% | 3.5 GB |
| The same, 4 processes (2 CPU threads each) | 23.0 s | 87% | 6.6 GB |

The VPS took 34–50 minutes for the same file and came back partial twice.

- **Same output as the CPU:** 78 tables and 2,697 cells on the worker path, as in the VPS's parse (2,698 in
  the single pass). A full parity check of text and cells is still to do (measurement 2).
- **Worker path breakdown:**
  - the text pass took 21.1 s, and the tables passes 45.8 s together;
  - model loading took 7.5 s and isn't counted; page preparation took 3.8 s;
  - stage totals: TableFormer 70.3 s over its 2 threads (99 calls), layout 17.7 s, OCR on the CPU 15.6 s,
    PDF parsing 8.0 s.
- **Text first costs time on a GPU.** Ten conversions in a row leave the GPU idle most of the time, and one
  pass with tables is 18 s faster. A GPU worker should read each page once, as level 1 in 5.1 assumed.
- **Four processes on one L4 reach level 2 (20–30 s).** No 40–80 GB GPU is needed. The GPU is nearly busy
  at four (87%), so more processes would need a second GPU, not more CPU (estimate).
- **Cold start:** with the image built, a call started in 7.7 s (including the PDF's 5.7 MB upload), and
  loading the models took 7.5 s. The image's first build took about 5 minutes.

**Fixtures** (`tools/bench.py --device auto`; seconds per page, against the VPS on 2026-11-11):

| File | L4 | VPS (6 vCPU) | Faster |
|---|---|---|---|
| digital.pdf | 0.08 | 3.13 | 39× |
| long.pdf (12 pages) | 0.07 | 3.83 | 55× |
| tables.pdf | 0.95 | 18.69 | 20× |
| rotated_tables.pdf | 0.75 | 16.09 | 21× |
| mixed.pdf | 1.56 | 5.91 | 3.8× |
| scanned.pdf | 5.22 | 14.47 | 2.8× |
| skewed.pdf | 4.36 | 12.08 | 2.8× |
| broken_text.pdf | 4.90 | 23.16 | 4.7× |

- **Born-digital pages:** 20–55× faster.
- **Scans are only about 3× faster.** OCR (RapidOCR on onnxruntime's CPU build) and Tesseract's orientation
  check now set their pace. An onnxruntime GPU build, or RapidOCR's torch backend, would move OCR to the GPU.
  Measured with the GPU build in 5.5: 1.7× faster.

**Cost on Modal.** List prices: L4 $0.000222/s, $0.0000131 per core-second, $0.00000222 per GiB-second. This
container comes to about $1.43/h.

- The 10-K costs about 1 cent with 4 processes, or 3 cents on the worker path.
- The whole bench run (9.5 minutes) cost about $0.23.
- Always on, the same container would cost ~$1,045/month, against $0.69/h (~$500/month) for a RunPod L4
  pod. Scale to zero pays only while parsing.

**The same on an A100** (A100-SXM4-40GB, 16 Modal cores, 64 GiB; one pass with tables, 16-page chunks):

| Processes | A100 | L4 (8 cores) | A100 GPU busy | A100 peak VRAM |
|---|---|---|---|---|
| 1 | 69.3 s | 59.2 s | 23% | 2.3 GB |
| 4 | 23.0 s | 23.0 s | 80% | 7.9 GB |
| 8 (2 CPU threads each) | 19.7 s | — | 78% | 15.2 GB |

- **One pipeline is no faster on an A100.** It is 17% slower than on the L4, so a single stream is bound by
  CPU work and latency, not GPU compute.
- **With 4 processes the two GPUs tie**, although the A100 had twice the CPU.
- **8 processes gain only 3 s, and the split is the limit.** Each process took 10.9–19.7 s: the 16 chunks of
  16 pages are uneven, since the financial statements (pages 164–196) carry most tables. Smaller chunks, or
  chunks sized by tables, should bring the 8-process wall time near its ~15 s average (to measure).
- **Cost:** this container comes to about $3.37/h (A100 40 GB $0.000583/s, plus CPU and memory). The 10-K
  costs about 2 cents with 8 processes, against 1 cent on the L4 with 4. The run cost about $0.20.
- **Reading:** an A100 buys about 3 s on this document for 2.3× the price per hour. More speed comes from
  splitting pages better and from more GPUs, not from a bigger one.

### 5.4 Measured: olmOCR on a Modal A100 (2026-11-20)

olmOCR (Apache-2.0) is a 7B VLM: page images in, Markdown out (source 8).

**Setup:**

- olmocr 0.4.27 with olmOCR-2-7B-1025-FP8 on vLLM 0.11.2, the model built into the image.
- One A100-SXM4-40GB, 8 Modal cores and 32 GiB.
- olmOCR's own pipeline: it starts vLLM, renders each page at 1,288 px on the long side and sends every page
  at once.

**The 10-K (245 pages):**

| | |
|---|---|
| Total | 334 s |
| vLLM start (compiling included) | 136 s |
| Pages, after the start | 199 s: 1.23 pages/s |
| Tokens | 404k in, 171k out (~860 out per second) |
| Pages that fell back | 0 |
| Tables | 71 HTML tables (Docling found 78; not compared table by table) |
| Peak VRAM | 36.6 GB (vLLM reserves most of the card) |
| GPU busy, mean over the run | 52% |

- **On an L4,** vLLM took 191 s to start. The run was stopped about halfway through the pages, already
  slower than the A100.
- **Cold start:**
  - The image is ~20 GB with the model. Its first container start took 22 minutes; later starts took 9 s.
  - Every container still compiles for 2–3 minutes before serving, unless a compile cache is kept on a
    volume (untested).
- **Cost:** about $2.73/h for this container (A100 40 GB at $0.000583/s, plus CPU and memory). The 10-K costs
  about 15 cents warm, or 25 cents with vLLM's start.

**Against Docling on one L4 (5.3):**

| | olmOCR on an A100 | Docling on an L4 |
|---|---|---|
| Time, warm | 199 s | 59 s (1 process), 23 s (4 processes) |
| Cost per 10-K | ~15 cents | ~1–3 cents |

That puts olmOCR 3.4–8.6× slower on a GPU that costs about twice as much per hour.

**Output:** Markdown with HTML tables and no bounding boxes. On its own it can't serve citations or Studio's
highlights.

**Where it fits:** a quality tier for scans, handwriting and pages Docling grades poor (2.3; M2b), not the
main path for born-digital documents.

### 5.5 Measured: four L4s, OCR on the GPU, start-up against parsing (2026-11-20)

**Setup:**

- One to four Modal containers, each with one L4, 8 cores and 32 GiB, and four converter processes (2 CPU
  threads each), as in 5.3.
- onnxruntime-gpu 1.31.1 in place of the CPU build, so RapidOCR ran on CUDA. Both of its sessions
  (detection and recognition) were checked to run on `CUDAExecutionProvider`. Docling already asks
  RapidOCR for CUDA when the device is a GPU.
- The 10-K, and an image-only copy of it: every page rendered at 200 dpi in grayscale and stored as a JPEG,
  so every page takes full-page OCR.
- 8-page chunks, dealt in turn to the containers; a container's processes take its chunks from a queue.
- Every container was new, so every run includes a cold start. The containers load their models, then all
  start parsing on one signal, so start-up and parsing are timed apart.
- The bench script ran from a scratch folder; it is not in the repo.

**The 10-K:**

| Run | Container start | Loading | Parsing | Call to result |
|---|---|---|---|---|
| Born-digital, 4 L4s | 5–62 s | 26–34 s | 11.4 s | 127 s |
| Born-digital, 1 L4 | 140 s | 27 s | 26.9 s | 209 s |
| Image-only, 4 L4s | 62–147 s | 22–33 s | 31.3 s | 228 s |
| Image-only, first 16 pages, 1 L4, 1 process | 7 s | 26 s | 24.3 s | 77 s |

"Call to result" also holds 10–15 s per container of the bench's own ONNX Runtime check, which a service
wouldn't run.

- **Start-up took longer than parsing in every run**, and parsing can start only when the slowest
  container is ready.
  - **Container start** (Modal placing the container on an L4 and starting the image): 5 to 147 s. In a
    later run the same evening, two of four containers waited 476 and 645 s for an L4. With four at once,
    the slowest decides. Only containers kept warm avoid it.
  - **Loading:** 22–34 s per container. Each process spends 11–16 s importing torch and Docling, then
    10.6–17.8 s loading its own copy of the models and converting a small fixture once. The four
    processes load in parallel.
- **Parsing:**
  - Born-digital: 11.4 s on four L4s, 2.4× faster than on one (26.9 s). 78 tables and 2,694–2,696 cells,
    against 2,697–2,698 in 5.3.
  - Image-only: 31.3 s on four L4s, with 79 tables and 2,605 cells from the OCR'd text.
- **GPUs:** 33–63% busy on average while parsing (78% for one L4 with all 245 pages); 7–10 GB of memory
  for born-digital pages and about 15 GB for image-only ones.
- **Cost:** about $0.40 of Modal credit for this round, estimated from container run times at ~$1.43/h.
  The OCR follow-up below cost about $0.80, most of it three L4s waiting for the fourth.

**OCR on the GPU is only 1.7× faster.** On the first 16 image-only pages, in one process, OCR took 22.5 s on
the GPU against 38.2 s on the CPU. Docling's benchmark has 8× on an L4 (source 2).

- **Not cuDNN's algorithm search.** RapidOCR asks for `EXHAUSTIVE`, which benchmarks every convolution again
  for each new input shape. With `HEURISTIC` (one entry in `RapidOcrOptions.rapidocr_params`), OCR took
  23.1 s, and loading took as long.
- **Text recognition is the cost.** A timing probe on 8 pages, with 8.3 s of OCR:
  - recognition 6.2 s, of which ONNX Runtime calls 5.6 s; detection 1.1 s; decoding 0.45 s; rendering the
    pages for OCR 0.4 s.
  - The model scores all 18,710 characters of its multilingual dictionary at every position of every text
    line, and ONNX Runtime copies all of it back to the CPU: about 4 GB for 8 pages. The GPU is 12% busy.
  - Batches of 24 lines instead of 6 were slower: more padding, 5.1 GB.
- **Picking the best character on the GPU (measured).** A copy of the recognition model with `ArgMax` and
  `ReduceMax` appended (built with the `onnx` package) returns two numbers per position instead of
  18,710, and the decoder takes them as they are.
  - Same text: on 16 pages, all 661 lines and their scores matched the model as it is.
  - Output fell from 10 GB to 1 MB per 16 pages, but recognition calls only from 13.1 to 8.9 s, and OCR
    from 21.1 to 15.5 s (1.35×). The copy was a third of recognition's time, not most of it, as estimated
    before measuring.
  - The image-only 10-K: 27.1 s on four L4s (31.3 s before; OCR summed over the processes 195 s, against
    304 s), and 59.9 s on one L4 with four processes (91% busy). 79 tables and 2,605 cells, as before.
- **What remains is the convolutions.** ONNX Runtime's profiler on 8 pages: Conv took 3.8 s of the
  recognition model's 4.0 s of operators, all on CUDA, about 64 ms per call.
  - Every batch has a new width: 94 input shapes in 118 calls on 16 pages. Rounding widths up to multiples
    of 320 px (19 shapes) saved 2.5 s of 9 s, but changed 34 of the 661 lines read.
  - cuDNN's `DEFAULT` algorithm was 2× slower than `HEURISTIC`.
- **Next options, not measured:** half precision or ONNX Runtime's TensorRT provider for the recognition
  model; a recognition model with a Latin dictionary (a smaller last layer, faster on the CPU too, but it
  reads differently, so it needs the table benchmark). RapidOCR's PyTorch engine is measured in 5.6.

**What it means for "seconds, any size":**

- **Parsing is fast enough; start-up isn't.** Seconds per document need containers kept warm. At ~$1.43/h,
  one warm L4 container costs about $1,045 a month, four about $4,200.
- **Cheaper start-up:** Modal's memory snapshots (measured in 5.6), and a small warm pool that takes
  documents at once while more containers start for large ones.

### 5.6 Measured: RapidOCR's PyTorch engine, and memory snapshots (2026-11-20)

**The same OCR models on PyTorch.** RapidOCR runs PP-OCRv6 on several engines. Its PyTorch weights of det
and rec small (`.pth`, checked against RapidOCR's SHA256 list) were swapped in for the ONNX files, on the
same L4, in one process, on the first 16 image-only pages of the 10-K. Accuracy is word F1 against the
born-digital 10-K's own text layer for those pages (9,112 words).

| Engine | Best character picked on the GPU | OCR | Recognition calls | Word F1 |
|---|---|---|---|---|
| ONNX Runtime | yes (5.5) | 10.0 s | 5.9 s | 0.9987 |
| PyTorch | no | 20.4 s | 15.3 s | 0.9985 |
| PyTorch | yes | **6.4 s** | 2.2 s | 0.9985 |

- **PyTorch with the best character picked on the GPU is 1.6× faster than ONNX Runtime**, recognition
  2.7×. It reads 2 of 661 lines differently, with the same F1.
- That is 0.4 s of OCR per page, against 2.4 s on the CPU (5.5), about 6×.
- The ONNX Runtime run was faster here (10.0 s) than in 5.5's probes (15.5 s) on another container: compare
  engines within one run.
- Docling takes the engine as `RapidOcrOptions(backend="torch")` with `.pth` model paths and the dictionary
  (`rec_keys_path`). The best character on the GPU needs a small wrapper around RapidOCR's PyTorch session.

**Memory snapshots.** One converter in the function's own process on one L4 (GPU OCR, argmax model), each
call on a new container, three ways side by side. Snapshots exist only for deployed apps, so the test app
was deployed, called, then stopped.

- **None:** imports, model loading and a warm-up conversion on every start.
- **CPU snapshot:** imports in the snapshot; models load onto the GPU after the restore.
- **GPU snapshot (alpha):** imports, the models on the GPU and the warm-up conversion all in the snapshot.

| | No snapshot | CPU snapshot | GPU snapshot |
|---|---|---|---|
| Starts measured | 3 | 6 (4 restored) | 6 (4 restored) |
| Our start-up after the container's code runs | 22.8–28.3 s (imports 13.8–17.1, models 9.0–11.5) | 12.2–15.9 s (models) | 0 s |
| Call to ready, best start | 31.0 s | 19.1 s | 12.4 s |

- **A GPU snapshot cuts our start-up to nothing.** The best restored start was ready 12.4 s after the call,
  GPU placement and restore included, against 31 s without a snapshot. Every restore read the test page the
  same way (same characters, OCR on CUDA).
- **Waiting for an L4 still dominates.** 7 of the 15 calls waited 147–742 s before any of our code ran. A
  snapshot can't help with that; only containers kept warm, or a GPU type with spare capacity, can.
- **Snapshots are made on the first starts.** The first one or two calls of each kind made a snapshot instead of
  restoring one, and every redeploy makes new ones.
- **One process per container.** Modal's GPU snapshots don't support several processes, so the four
  processes per L4 of 5.5 would need a snapshot each or one process with Docling's own batching (to
  measure).
- **A pitfall:** the function's own Python mixes Modal's bundled packages with the parser's. Modal's older
  `typing_extensions` broke `pydantic_core` until the parser's copy was loaded first; the failing containers
  were retried until the app was stopped.
- **Cost:** about $0.40 for these runs, estimated from container run times (assuming time spent waiting for
  a GPU isn't billed).

## 6. Recommendation

**Option C, built in steps:**

1. **Measure** (section 7). Nothing is built before the GPU numbers exist.
2. **Run the Docling pipeline on CUDA as its own parse service**, built on its own image, scaled to zero
   when idle. It takes a file and returns the result the converter returns today.
   - The VPS worker keeps the job, lease, deadline, storage and publishing.
   - The GPU service sees document content, as the model server already does. It runs only on Secure
     Cloud, with no logging of content.
3. **Route by predicted cost**: `eta.py` rates against a threshold of about one minute of CPU, with CPU
   fallback. Budgets for GPU jobs come from GPU rates.
4. **Reuse a parse of an identical file** (sha256, pipeline version, config).
5. **Later, for quality:** a VLM tier on low-confidence regions and handwriting (M2b), with the cost-aware
   rule of 2.3 once a labeled set exists.

**Meanwhile, on the CPU path:**

- **Raise the VPS per-page budget** (e.g. 15 s) so large documents finish on slow days.
- **Try TableFormer's fast mode on the table benchmark** (docs/table-benchmark.md). One secondary source
  puts it near 3× faster on CPU, at some accuracy cost.
- **Move the worker to dedicated cores** if the CPU path stays the main one.

## 7. Measurements before building

Each on a Secure Cloud pod created, measured and deleted by script, with generated fixtures and public
filings only (none of them go in the repo).

**Done on 2026-11-20, on a Modal L4 (5.3):**

- 1, without the batch-size and table-thread sweeps or the other GPUs;
- 3 on Modal, not on RunPod;
- 4, except the table modes;
- Docling on an A100 with 1, 4 and 8 processes (5.3);
- olmOCR on an A100, for comparison (5.4);
- four L4s with OCR on the GPU, cold start timed apart from parsing (5.5);
- RapidOCR's PyTorch engine, and Modal memory snapshots (5.6).

**Still open:** 2, the table modes in 4, 5, and 6 beyond Modal's prices.

1. **GPU throughput:**
   - `tools/bench.py --device auto` on a 24 GB GPU (A5000, L4 or 4090), plus the 10-K;
   - the same on an L40S and an A100 PCIe, with 1, 4 and 8 converter processes on page ranges (5.2);
   - pages per second and each stage's seconds;
   - layout and OCR batch sizes 4, 32 and 64;
   - table threads 1, 2 and 4;
   - peak VRAM.
2. **Output parity:**
   - the golden fixture tests on CUDA against CPU;
   - device differences are expected (Linux CPU already finds 8 false tables in the generated figures set
     where the Mac finds 4), so agree on tolerances first.
3. **Cold start:** a serverless endpoint whose image holds Docling's models, first start and later starts.
4. **Shards and tables:**
   - 1, 2 and 4 converter processes on one GPU, each taking a range of pages;
   - TableFormer accurate vs fast vs V2: seconds per table, plus accuracy on docs/table-benchmark.md.
5. **The reference point, repeated:** the vendor's time on a generated 245-page document, three runs.
6. **Cost:** dollars per 1,000 pages at the measured throughput, against the VPS and option B.
7. **Optional:** the same bench on an 8-vCPU dedicated-core host, to size option B.

## 8. Decisions

The implementation plan built on these measurements, with its own decisions, is docs/parse-plan.md.

1. **Target.** Which of the three levels in 5.1 is the target?
   - docs/fast-parsing-plan.md asks for 3 minutes for 31–300 digital pages: the first level meets it.
   - The reference vendor did this 10-K in 12 s: that needs the third level.
2. **Compute.** That plan says compute stays one VPS. Allow a GPU parse service (options C or D)?
3. **Shape.** Scale-to-zero serverless (C) or an always-on GPU host (D)?
4. **Go-ahead.** Run measurements 1–4 and 6 on a pod?

## Sources

1. Docling GPU guide (benchmarks, batch settings, OCR on GPU): https://docling-project.github.io/docling/usage/gpu
2. Docling technical report, arXiv 2501.17887 (per-stage CPU, M3 Max and L4 timings): https://arxiv.org/abs/2501.17887
3. MinerU2.5, arXiv 2509.22186: https://arxiv.org/abs/2509.22186
4. PaddleOCR-VL, arXiv 2510.14528: https://arxiv.org/abs/2510.14528
5. PP-StructureV3 docs: https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-StructureV3/PP-StructureV3.html
6. HPD-Parsing model card and paper (arXiv 2607.18839): https://huggingface.co/PaddlePaddle/HPD-Parsing
7. DeepSeek-OCR, arXiv 2510.18234: https://arxiv.org/abs/2510.18234
8. olmOCR, arXiv 2502.18443: https://arxiv.org/abs/2502.18443
9. AdaParse, arXiv 2505.01435 (MLSys 2025): https://arxiv.org/abs/2505.01435
10. LiteParse document complexity: https://developers.llamaindex.ai/liteparse/guides/complexity/
11. Unstructured, PDF parsing strategies part 2: https://unstructured.io/blog/mastering-pdf-transformation-strategies-with-unstructured-part-2
12. Reference vendor engineering blog: page routing, model routing, scheduler, vision-model serving (links kept outside the repo)
13. RunPod FlashBoot: https://www.runpod.io/blog/introducing-flashboot-serverless-cold-start; third-party guide: https://theneuralbase.com/runpod/learn/intermediate/flashboot-for-fast-cold-start/
14. RunPod, vLLM cold starts from 5 minutes to 90 seconds: https://www.plushcap.com/content/runpod/blog/runpod-cut-your-vllm-cold-starts-from-5-minutes-to-90-seconds-on-runpod-serverless
15. Modal GPU memory snapshots: https://modal.com/blog/gpu-mem-snapshots and https://modal.com/docs/guide/memory-snapshots
16. docling-serve deployment (RQ workers): https://docling-project.github.io/docling/usage/api_server/deployment/
17. RunPod AP-JP-1: https://www.runpod.io/blog/runpod-apac-launch-fukushima
18. MinerU repository (license): https://github.com/opendatalab/MinerU
19. Nemotron Parse 2.0 model card: https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-2.0
20. Hetzner price adjustment (June 2026): https://docs.hetzner.com/general/infrastructure-and-availability/price-adjustment/
21. Internal: reports/host-20261111T060058Z (Nov 11 bench); the VPS's /root/debug-10k-20261119 (2026-11-19 runs; not in the repo)
