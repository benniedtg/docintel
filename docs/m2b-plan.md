# M2b plan: handwriting and VLM reading

Status: approved 2026-11-10. Phase 1 is done: SPEC rev 3.6 holds D1–D12, with D11 revised after a public-dataset
check. Phases 2–10 are not started. Source: SPEC.md rev 3.5, §5 "M2b", plus §3, §4, §6, §7, §8 and §11 item 8;
`docs/research-m2-rag.md` §5 and §11. Nothing in this plan is built yet.

Each phase below is self-contained. A fresh session can run it from this file alone. Phase 1 is a gate: the SPEC
gets its M2b detail (rev 3.6) and the user approves it before any code is written.

## Where M2a and M1 stand (why M2b can start)

- **M2a** met six of its seven Definition of Done items on the generated fixtures (report of 2026-11-03).
  - Chunking, index, search and model tests pass on today's parser: 79 passed (2026-11-10).
  - The rev 3.3–3.5 parser changes produce `Title` blocks, and chunking already groups on them.
  - Still open:
    - search quality on the user's own documents (`tools/eval_search.py --doc --queries`), which needs the user's
      queries;
    - search p95 measured end to end next to the GPU. That needs a deployed API, and Docker deploy is paused.
      Measured in two parts, it came to about 0.19 s.
    - one eval run crashed once without saved output; three reruns were clean.
- **M1** still has its worker-host item open: no worker host exists yet (SPEC §11.4). Scanned pages measure a
  median of 7.9 s/page against a 5 s target on a pinned 4-core Linux pod. That milestone was stopped on 2026-11-10.
- None of these block M2b. M2b doesn't change the parse stages those numbers measure, except for documents with the
  new VLM switch on.

## Phase 0: documentation discovery (done)

Four discovery reports were gathered on 2026-11-10, from the installed packages, the repo and the published docs.
Their facts are consolidated here, with sources. Later phases cite this section instead of repeating it.

### 0.1 Installed versions

- docling 2.142.1, docling_core 2.104.0, docling_ibm_models 4.0.4, docling_parse 7.23.0.
- rapidocr 3.10.0, onnxruntime 1.31.1, torch 2.14.1, transformers 5.20.2.
- Main dependencies include httpx 0.28.1.
- Dev-only dependencies: rapidfuzz 3.14.6 (MIT) and reportlab 5.1.0.
- Not installed: jiwer, tesserocr, pytesseract, openai.
- Paths below use `SP = backend/.venv/lib/python3.12/site-packages`.

### 0.2 Allowed APIs: OCR lines and Docling internals

- **RapidOCR line output:** `RapidOcrModel` calls `self.reader(im, use_det=, use_cls=, use_rec=)` and keeps
  `zip(result.boxes, result.txts, result.scores)`.
  - Source: `SP/docling/models/stages/ocr/rapid_ocr_model.py:769-784`.
  - Each kept line becomes one `TextCell` with `text`, `orig`, `confidence` = the recognition score, and
    `from_ocr=True`. The box is top-left origin, in page points (`:790-812`).
- **The 0.5 filter.** `RapidOcrOptions.text_score` defaults to 0.5 (`SP/docling/datamodel/pipeline_options.py:404`).
  RapidOCR drops every line scoring below it (`SP/rapidocr/main.py:377-396`, `filter_by_text_score`).
  - Handwriting often scores low, so many handwritten lines never reach Docling. Phase 4 deals with this.
- **What survives a conversion:**
  - `run.result.pages[*].predictions.layout.clusters[*].cells`;
  - `run.result.assembled.elements[*].cluster`, which is `Cluster(id, label, bbox, confidence, cells)`
    (`SP/docling/datamodel/base_models.py:366-372`).
- **What doesn't survive:** `parsed_page`, `page.cells`, `word_cells` and page images are cleared at assembly
  (`SP/docling/pipeline/standard_pdf_pipeline.py:749-759, 1138-1146`).
- **Our readers:** the adapter reads clusters through `_elements_by_page` and `_region` (`lexer_studio/parse/adapter.py:198-210`).
  `sideways.py:216-224` reuses them.
- **Picture classification:**
  - Turned on with `PdfPipelineOptions.do_picture_classification=True`, preset `document_figure_classifier_v2`
    (`pipeline_options.py:1461-1478`).
  - The model is `docling-project/DocumentFigureClassifier-v2.5`: MIT license, 4.1M parameters, EfficientNet-B0. Its
    spec says `revision="main"` (`SP/docling/datamodel/stage_model_specs.py:1083-1093`), so we pin a commit.
  - Results go to `item.meta.classification.predictions` (`PictureClassificationPrediction(class_name,
    confidence)`); `.get_main_prediction()` gives the top one
    (`SP/docling/models/stages/picture_classifier/document_picture_classifier.py:203-218`).
  - Labels are in `SP/docling_core/types/doc/labels.py:108-169`. Charts: bar_chart, line_chart, pie_chart,
    scatter_plot, box_plot, flow_chart, other_chart. Skip candidates: logo, icon, bar_code, qr_code, signature,
    stamp. The v2.5 labels may differ from that v2.0 list, so Phase 6 reads `id2label` from the pinned model config.
- **Coordinates:**
  - Docling `prov` boxes are bottom-left origin; the adapter converts them with `to_top_left_origin` (`adapter.py:332`).
  - `adapter._bbox` normalizes to `BBox` (`:100-110`).
  - `sideways._rotate` and `_page_chars` handle display frames (`sideways.py:55-102`).
- **Rendering:** `render.PageImages` writes `pages/{n}.webp` at scale 2.0 (`render.py:14-49`). There's no crop
  helper yet.
  - The pattern to copy: pypdfium2 `page.render(scale=…)` under `pypdfium2_lock`, reopening `normalized.pdf`
    (`sideways.py:186-209`).

### 0.3 Allowed APIs: vLLM 0.32.0 and Qwen3.5-4B

Sources:
- the Qwen3.5-4B model card: https://huggingface.co/Qwen/Qwen3.5-4B;
- the vLLM 0.32.0 docs: https://docs.vllm.ai/en/v0.32.0/ (supported_models, multimodal_inputs, structured_outputs,
  engine_args, cli/serve, security);
- `scripts/model_server.sh`, which pins `VLLM_VERSION=0.32.0`.

**The model:**
- `Qwen/Qwen3.5-4B`, Apache-2.0. This is the post-trained model, which takes images natively. There is no
  `-Instruct` or `-VL` repo.
- Latest commit: `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (2026-03-02). Re-check it at setup.
- Size: 9.32 GB in bf16.
- Architecture: `Qwen3_5ForConditionalGeneration`. vLLM ≥ 0.17 supports it.

**Images:** a chat message part like
`{"type": "image_url", "image_url": {"url": "data:image/png;base64,…"}}`.

**Thinking off:**
- Per request, `chat_template_kwargs: {"enable_thinking": false}`.
- Server-wide, `--default-chat-template-kwargs '{"enable_thinking": false}'`.
- `/think` and `/nothink` are not supported.

**Structured outputs:**
- The request field is `structured_outputs`, with one of `choice`, `regex` or `json`.
- The regex dialect is Rust-style (xgrammar, the default "auto" backend).
- The old `guided_*` fields were removed in vLLM 0.12 and must not be used.

**Logprobs:**
- Request with `logprobs: true` (and `top_logprobs` if wanted).
- The response gives `choices[i].logprobs.content[] = {token, logprob, bytes, top_logprobs}`.
- Server: `--max-logprobs` defaults to 20, and `--logprobs-mode` defaults to `raw_logprobs`.

**Server flags:**
- `--limit-mm-per-prompt '{"image": 1, "video": 0}'`.
- `--mm-processor-kwargs`. The image size key for Qwen3.5,
  `{"images_kwargs": {"size": {"longest_edge": N, "shortest_edge": M}}}`, is inferred from source, not documented.
  Confirm it at startup.
- `--gpu-memory-utilization` is per instance.
- `--max-model-len 8k`.

**Logging:**
- `--enable-log-requests` and `--enable-log-outputs` are off by default.
- The access log is on by default. Our script already passes `--disable-uvicorn-access-log`.

**Must not be used:**
- `--language-model-only`: it drops the vision encoder.
- `Qwen/Qwen3.5-4B-FP8` and `-AWQ`: they don't exist officially.

**Untested together:** `enable_thinking: false` with `structured_outputs` and `logprobs`. Phase 3 tests this first.

### 0.4 Allowed APIs: our own code (the patterns to copy)

**Model client** (`lexer_studio/models.py`):
- `_post(base_url, path, body, timeout)` at `:109-134`. Outages raise `ModelServerUnavailable`; 400 raises
  `HTTPStatusError`.
- Tests swap `models.transport`.
- `check()` at `:83-102`. `tests/test_models.py:133` asserts it returns 2 lines.

**Test doubles** (`tests/conftest.py:85-121`):
- `FakeModelServer` routes by path and has a `down` flag.
- The `model_server` fixture.

**Managed server:**
- `model_supervisor.Ssh.tunnel` zips the two URLs with `POD_PORTS=(18001, 18002)` (`model_supervisor.py:30, 64-72`).
- `model_server.busy()` (`model_server.py:37-48`).
- `jobs.claim` filters `or_(Job.kind != "index", model_server.ready_clause())` (`jobs.py:62-63`), so index jobs wait
  queued without spending attempts.

**Parse job:**
- `pipeline.parse_document` (`parse/pipeline.py:13-104`). The new pass goes between `sideways.upright_tables` (`:99`)
  and `response(runs, "final")` (`:100`).
- Copy `upright_tables`' shape: it takes `(runs, pdf_path, deadline)`, returns counters and mutates runs or
  blocks.

**Budget:**
- `Deadline.pass_timeout(pages)` and `.remaining()` (`parse/budget.py`).
- `timeout_for = min(3600, 120 + 5·pages)`.

**Status:** `status="partial" if errors else "succeeded"`, where `errors` are page errors only
(`adapter.py:497`). A `RunError` alone does not make a result partial today.

**Schema** (`lexer_studio/schema.py`):
- `Block` at `:42-56`; `RunError.stage` and `PassInfo.stage` are `Literal["primary","tables","ocr_fallback"]` (`:192, 197`).
- Stored results are re-validated on read (`api.py:204`), so every new field needs a default. The precedent is
  `PageInfo.original_page=None`.

**Settings:**
- The pattern is `documents.retrieval` JSONB with `_DEFAULT_RETRIEVAL` (`db.py:31, 49`), `RetrievalConfig` and
  `ParseIn` (`schema.py:106-119`).
- The upload form field is parsed at `api.py:104-111`; the parse body at `:145-156`.

**Storage:**
- `attempt_key(org, doc, job, attempt, name)` (`storage.py:107-113`).
- The work directory is the attempt prefix, and deletion purges everything under the document prefix
  (`deletion.py:255-268`).
- The page-image route `_serve` (`api.py:248-258`) is the pattern for a crop route.

**Retrieval:**
- `chunking.entries` (`retrieval/chunking.py:54-76`). The per-table embed is at `_chunk` `:474-498`.
- `kind` literals are at `schema.py:87, 138`, plus Studio `types.ts:138` and `SearchPanel.tsx:166`.
- The chunk-set identity is `(parse_result_id, mode, chunk_size, embedding_model)` (`db.py:213`).

**Studio:**
- `ConfigPanel.tsx:51, 74-97` (retrieval switch).
- `ProcessView.tsx:31-64` (warm and start).
- `Viewer.tsx`: `lowOnly` at 58 and 111-114, `BlockCard` at 455-529, `PartialNotice` at 552.
- `PageView.tsx:97-127` (overlays).

**Fixtures:**
- `tests/fixtures/make_fixtures.py`: `Recorder` at 78-141, `render`, `scanify` and `stamp_image` at 147-213.
- OFL handwriting fonts from google/fonts: Caveat, Kalam, Patrick Hand, Indie Flower, Shadows Into Light,
  Gochi Hand. They're for unit tests only, never for accuracy claims.

**Metrics:**
- `rapidfuzz.distance.Levenshtein.normalized_distance` (MIT; dev-only today).
- `jiwer.cer` and `jiwer.wer`: jiwer 4.0.0, Apache-2.0, not installed.

### 0.5 Anti-patterns (apply in every phase)

**Docling and RapidOCR:**
- Don't use Docling's `PictureDescriptionApiOptions`. A failed request yields empty text instead of an error, it
  needs `enable_remote_services=True`, and it records `created_by="not-implemented"`. Call our own client.
- Don't call Docling's `RapidOcrModel` with `use_rec=False`; it crashes at `rapid_ocr_model.py:783`. For detection
  only, call `rapidocr.RapidOCR` directly.
- Don't read `page.cells`, `parsed_page` or `page.get_image()` after a conversion; they are cleared. Use cluster
  cells, or render from `normalized.pdf`.

**vLLM and Qwen:**
- Don't send `guided_choice`, `guided_regex` or `guided_json`.
- Don't use `--language-model-only`, `/think`, `/nothink`, or invented vLLM flags. Every flag must appear in the
  0.32.0 `engine_args` or `serve` pages.

**Data and licences:**
- Don't use any of these:
  - IAM or IMGUR5K;
  - TrOCR handwriting checkpoints;
  - Chandra or Surya;
  - a GNHK copy that fails the count check against the paper;
  - Form6000 before its authors grant permission in writing.
- No hosted model may see document content.
- No real handwriting, document text, or golden-set content goes in the repo, tool output, logs or JSON. Only
  numbers.

**Results:**
- Never replace text silently: every VLM reading keeps its raw text, the OCR text, the model and the revision.
- Never let a VLM failure fail the parse. Blocks keep their OCR text, and the result becomes `partial` with a `vlm`
  error.

## Phase 1: SPEC rev 3.6, the M2b detail (approval gate; done 2026-11-10)

**What to do:** write the decisions below into SPEC.md:
- §5 M2b, plus its Definition of Done where a decision changes it;
- §3 (model server, managed mode);
- §4 (ParseResult);
- §6 (VLM row; GPU list);
- §7 (routes);
- §8 (data model);
- §11 item 8.

Each decision has a recommendation. The user approves, amends or rejects each. No code is written in this phase.

| # | Gap in rev 3.5 | Recommendation |
|---|---|---|
| D1 | M2a says parsing never depends on the model server; M2b's `vlm` pass does. Nothing says which documents get it | A per-document switch, `documents.reading = {vlm: false}`. It's off by default and set like `retrieval`: an upload form field, a parse body field, kept on re-parse. With it off, a parse is exactly as today. Studio's Configuration panel gets a "Read handwriting and figures with the VLM" switch |
| D2 | A managed server takes minutes to start, but a 1-page form has a 125 s budget, so the pass would time out and the result would be `partial` | A parse job for a document with `reading.vlm` on waits queued until the server is ready, without spending attempts. This is exactly how index jobs wait (`jobs.claim`). Queue time never counts against the budget. `busy()` counts these jobs, so they start the server |
| D3 | `reading` is one object per block, but a block can hold several handwritten lines, or printed labels next to handwritten values | `handwritten: bool` (true if any line in the block is handwritten) plus `readings: [ … ]`, one per handwritten line. Each has its line `bbox`, `source: vlm or ocr`, `raw`, `ocr_text`, `logprob`, `agreement`, `confidence`, `model`, `revision` and `label` (the printed label used in the prompt, or null). The block's `content` is rebuilt in reading order: each handwritten line's text comes from its reading (`raw` when the source is vlm, `ocr_text` when it's ocr) and printed lines keep their OCR text |
| D4 | RapidOCR drops lines scoring under 0.5, and handwriting often scores low | With `reading.vlm` on, OCR keeps lines down to `text_score` 0.1 (to be measured in Phase 4), so low-scoring lines reach the classifier. With it off, nothing changes. Lines below 0.5 that the VLM calls printed are dropped again, so printed output matches today's |
| D5 | Figure output: "chart data as a table" has no shape | On a Figure block: `description` (one to three sentences), `figure_text` (the text inside it), `chart` (`{columns, rows}`, or null when it isn't a chart), `figure_class` (the classifier's top label) and `image_url`. The crop is stored as `{attempt prefix}/figures/{block_id}.webp`, served by `GET /v1/parse_results/{id}/blocks/{block_id}/image`, and `image_url` is filled at read time like `pdf_url`. Skipped classes (logo, icon, bar_code, qr_code, signature, stamp) get `figure_class` only |
| D6 | The `vlm` pass's time budget | With `reading.vlm` on, the budget is `120 + (5 + vlm_per_page_budget_s) × pages`, capped at 3,600 s. `vlm_per_page_budget_s` starts at 5 and is fixed after the cost measurement (Phase 10). Running out gives a `vlm` error and a `partial` result; finished readings are kept |
| D7 | A `RunError` alone doesn't make a result `partial`, but SPEC wants `vlm` failures to | `RunError.stage` and `PassInfo.stage` gain `"vlm"`. A `vlm` RunError makes the result `partial`, and the pages it didn't finish get `page.error = {code: "vlm_incomplete"}` |
| D8 | Table summaries (step 6) change chunk `embed` text, but a chunk set records only the embedding model | Summaries run in the index job only when the document has both `reading.vlm` and retrieval on. A chunk set also records `summary_model` (`model@revision`, or null), and it joins the set's identity |
| D9 | "Real words but wrong" (prior-driven errors) has no definition | A reading counts as prior-driven when it is wrong, every word in it is in an English word list (SCOWL size 60, permissive licence, kept outside the repo; or a list we build from public-domain sources), and its edit distance to the truth is at least 2 characters |
| D10 | GPU: the VLM shares the pod with the embedding model and the reranker, and the RTX A4500 in the list has only 20 GB | Embedding and reranker stay at 0.2 GPU utilization each, and the VLM gets 0.5 with `--max-model-len 8192`, which is measured in Phase 3. The A4500 leaves the GPU list. If 24 GB proves too tight, the fallback is a 48 GB A40 for development and a re-check of the cost |
| D11 | Golden set (§11.8): where the pages come from | Public data first, plus a small private holdout. Three sources: GNHK now; Form6000 if its authors grant permission; and 5 templates × 5–10 paid writers of our own (down from 20). Measurement and calibration start on GNHK without waiting for writers. The Definition of Done closes only once the private holdout is measured. Details below the table (revised 2026-11-10 after a dataset check) |
| D12 | Line detection: RapidOCR or Tesseract | Measure both with `tools/hw_bench.py` (Phase 9), detection only, on GNHK first and then the forms sets. Until then RapidOCR stays, because it's already in the pipeline. Tesseract is a CLI already installed for orientation, so there's no new licence |

**D11 in detail.** All pages stay outside the repo, under `~/docintel-data/handwriting/`.

- **GNHK (CC BY 4.0).**
  - **Licence:** confirmed by the licence file in the official repo (`GoodNotes/GNHK-dataset`) and by the archived
    2021 download page.
  - **Copy:** the official Google Drive folders are now empty. The copy we use is the Hugging Face mirror
    `staghado/GNHK-Dataset`, file `drive-download-20230501T194858Z-001.zip` (1.01 GB). That is a Google Drive folder
    download from May 2023, and it holds `train_data.zip` and `test_data.zip`. CC BY lets anyone redistribute the
    data, so the mirror is lawful.
  - **Check:** we use it only if its counts match the paper exactly:
    - 687 images: Europe 330, North America 146, Africa 117, Asia 94;
    - 39,026 texts;
    - 9,363 lines.
  - **What it covers:** phone photos of notes, shopping lists and diaries. Every word has a quadrilateral, a
    transcription, a line index and a handwritten-or-printed label (`H`/`P`). That serves detection, classification
    and reading. It has no forms.
  - **How we use it:** its train split (75%) calibrates thresholds, and its test split is measured.
  - **Caution:** pages may hold real personal details (the authors offer removal on request), so nothing from GNHK
    goes into fixtures, tests or output.
  - **Attribution:** benchmark docs that report GNHK numbers cite the paper and the licence.
  - **Download:** needs the user's yes.
- **Form6000** (IIIT Hyderabad, ICVGIP 2025, formlens.github.io).
  - **What it has:**
    - 50 English form templates, including hospital intake, bank KYC and school admission;
    - 650 writers who copied fictional reference content;
    - 650 flatbed scans plus 5,350 phone photos;
    - full transcriptions of the fields.
  - **Licence:** none stated on the paper, project page or repo, so we have no rights to use it by default.
  - **Path:** the user asks the authors for written permission for commercial internal testing, and asks whether
    the writers consented to that. Phase 2 drafts the request. The data and a loader come only after permission.
- **Private holdout.** 5 templates × 5–10 paid, consenting writers, using the Phase 2 kit.
  - It covers cursive letters, which neither public set has.
  - It's the one set no model can have trained on. Both public sets may be in Qwen3.5's training data, since
    GNHK's transcriptions have been on Hugging Face since 2023.
- **Excluded:**
  - IAM and IMGUR5K: non-commercial (IMGUR5K is CC BY-NC 4.0).
  - HumynLabs handwritten notes: the card says CC BY 4.0 but lists commercial reuse as out of scope.
  - NIST SD19: no licence stated, a fee in the catalog, and 1990s boxed handprint.
  - OpenHand-Synth: synthetic, so it can't be ground truth.

**SPEC changes from D11:**
- §5 M2b step 1 lists the three sources.
- The Definition of Done row "Golden set exists" becomes three checks:
  - a GNHK copy verified against the paper's counts;
  - private holdout pages with ground truth and recorded consent;
  - Form6000 if permission is granted.
- "Reading beats OCR" must hold on the private holdout. Public-set numbers are reported beside it.
- §6's licence note names IMGUR5K next to IAM.
- §11 item 8 records the dataset check.

**Verification:**
- `grep -n "rev 3.6" SPEC.md` finds the rev note.
- The §8 data model lists `documents.reading` and `chunk_sets.summary_model`.
- The §7 table lists the figure image route.
- The user's approval is recorded in the rev line.

**Anti-pattern guards:**
- Don't name the reference vendor.
- Don't promise numbers before they're measured: thresholds are "fixed after the first measurement".

## Phase 2: golden-set sources and kit (can run while Phases 3–8 are built)

**What to do:**

*Public data (D11):*

1. **GNHK copy**, after the user's yes to the download.
   - **Download:** download `drive-download-20230501T194858Z-001.zip` from the Hugging Face dataset
     `staghado/GNHK-Dataset` into a new, empty `~/docintel-data/handwriting/gnhk/`. Unpack the inner `train_data.zip`
     and `test_data.zip` there.
   - **Untrusted data:** the files are untrusted. Pass their paths as arguments, run any Python that reads them with
     `-I`, and keep our scripts outside that folder.
2. **GNHK loader** in `tools/handwriting/gnhk.py`.
   - **Format:** per the paper, each image has a JSON list of words with `text`, a four-point `polygon`, `line_idx`
     and `type` (`H` or `P`). Confirm the real field names on the files before writing the loader.
   - **Output:** it yields `(image path, lines)`.
     - A line joins its words in annotation order.
     - Its box is the union of its word polygons.
     - It's handwritten if any of its words is `H`.
   - **Special words:** `%math%`, `%SC%` (illegible) and `%NA%` are left out of error rates and counted separately.
   - **`--verify`:** prints only counts: images per split and per region (from the file name, if it carries the
     region; confirm on the files), texts, lines, characters, and `H`/`P` words.
     - It passes only if images (total and per region), texts and lines match the paper exactly.
     - Characters are reported only. A small gap is possible, depending on how the special tokens are counted.
3. **Form6000 request:** a short email draft in `docs/form6000-request.md` for the user to send to the authors. It
   asks two things:
   - written permission for commercial internal testing and benchmarking (no redistribution, and no training unless
     they agree);
   - whether the writers consented to that.

   No Form6000 data or loader comes before a yes. The loader is then written from the files' real format.

*Private holdout kit:*

4. **Templates** in `backend/tools/handwriting/templates.py`, built with reportlab like `make_fixtures.py`. Five
   one-page forms:
   - medical-style intake;
   - prescription-style;
   - survey with free-text answers;
   - a lined page for a cursive letter;
   - a general form with dates, numbers, checkboxes and an address.

   Every page has four solid corner markers and a printed template id, so a scan can be registered back to template
   coordinates. Field boxes are recorded in template coordinates.
5. **Fictional data** in `tools/handwriting/scripts.py`: a seeded generator of names, dates, addresses, phone
   numbers, medications and survey answers. Medications come from a public list kept outside the repo; tests use a
   small built-in fictional list. It prints one "script sheet" per writer per template: the exact text to copy into
   each field.
6. **Ground truth:**
   - one JSON per filled page: `{template, writer, capture: scan|photo, dpi, fields: [{id, label, kind:
     text|date|number|checkbox|free, truth}]}`;
   - the template-coordinate boxes come from the template.

   The second-person check is a flag per field (`checked: true`).
7. **Loader and registration** in `tools/handwriting/goldset.py`:
   - finds the four markers on a scan or photo;
   - computes a homography with numpy (the corners are known);
   - maps the field boxes onto the page;
   - yields `(page image, field boxes, truths)`.

   Real pages live in `~/docintel-data/handwriting/` (outside the repo, as the rules require).
8. **Handover sheet** at `docs/handwriting-goldset.md`:
   - how many pages: 5 templates × 5–10 writers. That's the private holdout (D11), down from the 20 writers in
     research §11, because the public sets carry the volume;
   - pens and pencils, print and cursive;
   - 200–300 DPI scans and phone photos;
   - file naming;
   - the second-person check;
   - a checklist of what the writers' release must cover: commercial testing, model training, no real personal
     data. It's flagged for legal review, not written as legal text.

**References:**
- `tests/fixtures/make_fixtures.py:78-213` (Recorder, render, scanify);
- `docs/research-m2-rag.md` §11.

**Verification:**
- The unit tests in `tests/test_goldset.py` make a filled page synthetically: a template plus Caveat- or Kalam-font
  text placed in the field boxes, scanified and rotated 2°.
- They then register it back. Every field box must land within IoU ≥ 0.8 of where it was drawn, and the loader
  must return the scripted truths.
- `tests/test_gnhk.py` builds GNHK-format JSON from invented words in a temporary folder. It checks that:
  - words group into lines;
  - line boxes are the union of the word polygons;
  - `H`/`P` is carried through;
  - special tokens stay out of the error-rate text.
- `gnhk.py --verify` on the real copy prints a pass. Its counts go in the Phase 2 report; no words are printed.

**Anti-pattern guards:**
- No real names or medical data in the generator.
- Fonts are only for tests. Measured accuracy never uses font-rendered pages.
- No GNHK or Form6000 content in tests, fixtures or output. Tests use invented words only.
- Don't write a Form6000 loader before permission, or guess its format.

## Phase 3: VLM on the model server and in the client

**Moved to M2c** (`docs/m2c-plan.md`, Phase 5), approved in SPEC rev 3.7 on 2026-11-17.

**What to do:**

1. **`scripts/model_server.sh`.**
   - **`setup`:** also download `Qwen/Qwen3.5-4B` at its pinned revision.
   - **`start`:** a third process on `VLM_PORT=18003`. It doesn't take `common` as is, because that holds
     `--runner pooling`. Its flags:
     - `--api-key`, `--host 127.0.0.1`, `--disable-uvicorn-access-log`;
     - `--gpu-memory-utilization 0.5`, `--max-model-len 8192`;
     - `--limit-mm-per-prompt '{"image": 1, "video": 0}'`;
     - `--default-chat-template-kwargs '{"enable_thinking": false}'`.
   - **Order:** start it last, after the two pooling servers have claimed their memory, as the comment at `:73`
     already requires.
   - **`status` and `stop`:** cover all three ports.
2. **`lexer_studio/config.py`:** add `vlm_url=""`, `vlm_model="Qwen/Qwen3.5-4B"`, `vlm_revision` (the pinned commit)
   and `vlm_timeout_s=30.0`. Drop "NVIDIA RTX A4500" from `runpod_gpu_types` (D10).
3. **`lexer_studio/model_supervisor.py`:** `POD_PORTS` becomes three ports, and `tunnel()` zips three URLs. When
   `vlm_url` is empty, it keeps today's two.
4. **`lexer_studio/models.py`:** add `chat(image_png: bytes | None, prompt: str, *, choice=None, regex=None,
   json_schema=None, max_tokens=64) -> Reply`.
   - **The request:** POST `/v1/chat/completions` with
     - `model`;
     - `messages`, with an `image_url` data-URL part when an image is given;
     - `temperature: 0`;
     - `logprobs: true`;
     - `chat_template_kwargs: {"enable_thinking": false}`;
     - and, when given, `structured_outputs: {"choice"|"regex"|"json": …}`.
   - **The reply:** `Reply(text, mean_logprob, finish_reason)`.
   - `check()` gains a third line that sends a tiny generated image with one word on it and asks for its text.
5. **Tests.**
   - `FakeModelServer` routes `/v1/chat/completions`.
   - `tests/test_models.py` covers the request shape (no `guided_*`), the outages, and the third `check()` line. It
     updates the 2-line assertion at `:133`.
6. **Pod smoke test.** A scratch script on a Secure Cloud pod that deletes itself:
   - **Startup:** start all three servers, then record `nvidia-smi` memory.
   - **Option combinations:** send each of these together with `enable_thinking: false` and `logprobs: true`,
     checking that the output obeys the constraint and that logprobs come back:
     - `choice`;
     - `regex` (a date);
     - `json`.
   - **The image-size kwarg:** confirm it changes the number of prompt tokens for a large image.

**References:** §0.3, §0.4 (model client, supervisor), `docs/model-server.md`.

**Verification:**
- `uv run pytest tests/test_models.py tests/test_model_supervisor.py tests/test_model_server.py` passes.
- `lexer-studio models-check` prints three lines against the pod.
- The smoke test's JSON (numbers only) is saved locally, the pod is deleted, and `runpod.find_pods()` comes back
  empty.

**Anti-pattern guards:**
- No `--enable-log-requests` and no `--language-model-only`.
- Don't block on a question while a pod runs.

## Phase 4: find handwriting (the `vlm` pass, part 1)

**What to do:**

1. **Settings plumbing (D1).**
   - Add `ReadingConfig(vlm: bool = False)` to `schema.py`, plus `ParseIn.reading`.
   - Add a `documents.reading` JSONB column through `_ADDED_COLUMNS`, with `_DEFAULT_READING`.
   - Handle the upload form field and the parse body as `retrieval` does.
   - Pass the document's `reading` through `conversion.request` and `parse_document` (a new keyword argument).
2. **Managed waiting (D2).**
   - `jobs.claim`: a parse job whose document has `reading.vlm` waits for `ready_clause()`, as index jobs do.
   - `model_server.busy()` counts these jobs.
3. **OCR lines (D4).** `engine.converter(full_page_ocr, keep_low_lines)` (still `@cache`) sets
   `RapidOcrOptions(text_score=0.1)` when `keep_low_lines` is set. `convert()` takes `keep_low_lines` from the
   document's `reading.vlm`.
4. **Line inventory.** In the new `lexer_studio/parse/reading.py`, `ocr_lines(runs) -> list[Line]` collects every
   `from_ocr` cell from each completed page's layout clusters. A `Line` holds:
   - page;
   - the display-frame box, converted the way `adapter._bbox` does it;
   - the OCR text;
   - the OCR score;
   - the cluster id.
5. **Crops.** `render.crop(pdf_path, page, box, pad=0.15, min_height_px=64) -> bytes (PNG)`.
   - It renders the page region from `normalized.pdf` with pypdfium2 under `pypdfium2_lock`, upscaled so the line is
     at least 64 px tall.
   - It holds no document text.
6. **Classification.**
   - `classify(lines, pdf_path, deadline) -> dict[line_id, "printed"|"handwritten"]` sends one `models.chat` request
     per line, with `choice: ["printed", "handwritten"]` and the crop.
   - Requests run concurrently per page, through a thread pool of 8.
   - Lines scoring 0.1–0.5 that come back `printed` are dropped again (D4).
7. **The pass.** `pipeline.parse_document` calls `reading.vlm_pass(runs, normalized, deadline)` between
   `upright_tables` and `response`, but only when `reading.vlm` is on.
   - It records a `PassInfo(stage="vlm", …)`.
   - On `ModelServerUnavailable` or a timeout it records `RunError(stage="vlm")` (D7) and stops; earlier work is
     kept.
8. **Fixtures.**
   - `make_fixtures.py` gains `handwritten_form.pdf`: printed labels plus field values rendered in OFL handwriting
     fonts (Caveat, Kalam), scanified.
   - It also gains `handwritten_letter.pdf`, cursive-style lines on a lined page.
   - The fonts are downloaded at fixture build into an ignored cache; they're never committed.
   - Ground truth records each line's kind (`printed` or `handwritten`) and its box.

**References:**
- §0.2 (OCR lines, coordinates, rendering);
- §0.4 (pipeline slot, budget, settings pattern, claim filter);
- `parse/sideways.py:186-251` (shape of a post-tables pass).

**Verification:**
- New tests use `FakeModelServer` answering by a box-to-kind map taken from the fixture ground truth.
- Every handwritten line in the fixtures is found. Measure recall on the fixtures as a smoke check; it's not an
  accuracy claim.
- With `reading.vlm` off, `test_parse_fixtures` output is unchanged; compare a hash of every fixture's blocks
  before and after.
- With the server down, the result is `partial` with a `vlm` RunError, and the OCR text is kept.
- `test_jobs` covers the claim-wait rule.

**Anti-pattern guards:**
- Don't read `page.cells` after conversion.
- Don't change `text_score` for documents with the switch off.
- No line text in logs.

## Phase 5: read whole lines, score and flag (the `vlm` pass, part 2)

**What to do:**

1. **The nearest label.** For each handwritten line, pick the printed OCR or native line in the same layout
   cluster, to its left on the same baseline or directly above. Fall back to the nearest printed line on the page
   within two line heights.
2. **Constraints.**
   - When the label matches a date pattern (date, DOB, "date of …"), decoding uses a `regex` for common date
     formats.
   - When it matches a number pattern (phone, amount, qty, age, number, no.), it uses a numeric `regex`.
   - Otherwise decoding is free, with `max_tokens` scaled to the line's width.
   - The patterns are English only.
3. **The reading.** One `models.chat` request per line: the crop, plus a prompt that gives the label and asks for
   the exact handwritten text, with no corrections. It returns `raw` and `mean_logprob`.
4. **Agreement and confidence.**
   - `agreement = 1 − rapidfuzz Levenshtein.normalized_distance(raw, ocr_text)`, after case and whitespace
     normalization. Move `rapidfuzz` from the dev to the main dependencies; it's MIT.
   - `confidence = min(exp(mean_logprob), agreement)`. This is provisional; Phase 9 calibrates it.
   - The block's `confidence` is `low` when any reading disagrees (agreement < `agree_min`, starting at 0.8) or scores
     below `read_min` (starting at 0.6). Both are settings.
5. **Results (D3).**
   - The adapter gains `handwritten` and `readings` on blocks, with defaults `False` and `[]`.
   - Each block's `content` is rebuilt from its lines in reading order, using each reading's `raw` text. Printed lines
     keep their text.
   - `parse_confidence` takes the minimum with the readings' confidence.
6. **Outage mid-pass.** A reading that wasn't made keeps `source: "ocr"`, `raw = ocr_text`, `logprob: null` and
   `agreement: null`. Its block is `low`.

**References:**
- §0.3 (structured outputs, logprobs);
- `adapter.py:213-230, 296-353` (confidence, block build);
- research §5 step 3 (constraints, never replace silently).

**Verification:**
- **Unit tests:** label picking on synthetic lines; the regex choice; the agreement maths; the content rebuild with
  mixed printed and handwritten lines.
- **The silent-replacement guard** (DoD "Nothing replaced silently"): every block with `handwritten: true` has, in
  every reading, `raw`, `ocr_text`, `model` and `revision`.
- **Fixture run against the pod:** prints CER for the VLM and for OCR on the font fixtures, as a smoke check only.

**Anti-pattern guards:**
- Don't force long lexicons during decoding (the research doc says to match them after reading).
- Never drop the OCR text.

## Phase 6: figures

**What to do:**

1. **Classifier.**
   - Download `DocumentFigureClassifier-v2.5` at a pinned commit into an artifacts directory set in config.
   - Set `do_picture_classification=True` only when `reading.vlm` is on. Pass `artifacts_path`, so nothing is
     fetched at `main` at run time.
   - The adapter reads `item.meta.classification.get_main_prediction()` into `figure_class`.
2. **Crops.**
   - For each Figure block not in the skip set (D5), `render.crop` at scale 2 writes `figures/{block_id}.webp` into
     the attempt's work directory.
   - The crop is written exclusively, like other attempt files.
3. **Description.** One `models.chat` request per figure, with `json_schema`:
   `{description: str (≤ 3 sentences), text: str, chart: {columns: [str], rows: [[str]]} | null}`.
   - `chart` is asked for only when `figure_class` is a chart label.
   - Store the result in `description`, `figure_text` and `chart`.
4. **API.**
   - `GET /v1/parse_results/{id}/blocks/{block_id}/image` serves the crop: org-checked, `no-store`, 404 when
     absent. Copy `_serve` at `api.py:248-258`.
   - `image_url` is filled at read time for blocks whose crop exists, as `pdf_url` is in `_read_result`.
5. **Index.**
   - `chunking.entries` adds `kind="figure"` entries. Their `embed` text is: the heading path, caption, description,
     the text inside the figure, then the chart rows as "Column: value" records.
   - They cite the figure block.
   - The `kind` literals add `"figure"` (`schema.py:87, 138`).

**References:** §0.2 (classification), §0.4 (storage, `_serve`, retrieval), SPEC M2a "Index entries".

**Verification:**
- A generated chart fixture (a reportlab bar chart with known values) gives `figure_class` among the chart labels.
- Its crop is stored under the attempt prefix, and the route serves it.
- A search for one of the chart's values returns the figure block (DoD "Figures are searchable"), with the fake
  server for unit tests and the pod for the real check.
- `test_deletion` also finds the crop files purged.

**Anti-pattern guards:**
- Don't use Docling's picture description.
- Don't use `generate_picture_images` crops: they are gone after assembly, and they would mean keeping page images
  in memory.

## Phase 7: table summaries (index job)

**Moved to M2c** (`docs/m2c-plan.md`, Phase 7), under the retrieval setting `retrieval.table_summaries`.

**What to do:**
- In `indexing._index`, when the document has `reading.vlm` and retrieval on, make one text-only `models.chat` call
  per table block. It sends the table's caption, column headers and its first 20 row records, and asks for a summary
  of one to three sentences.
- `_chunk` puts the summary into the embed text of every chunk and table part holding that table, right after its
  caption.
- `chunk_sets.summary_model` is added (`_ADDED_COLUMNS`) and joins the unique key (D8).
- If the VLM is unavailable, retry with the same `retry_later` path as embeddings.

**References:** §0.4 (retrieval, chunk-set identity), `indexing.py:62-110`.

**Verification:**
- **Tests:**
  - summaries appear in `embed`, and not in `content`;
  - a set made without summaries counts as missing once the switch is on;
  - an outage retries, then fails with `model_server_unavailable`.
- Re-run `tools/eval_search.py` on the handbook fixture: recall and MRR must not drop.

## Phase 8: Studio

**What to do:**
- **Types and API:** `types.ts` gains `ReadingConfig`, `Block.handwritten`, `readings`, `description`,
  `figure_text`, `chart`, `figure_class`, and the `vlm` stage. `api.ts` sends `reading` with `startParse`.
- **Configuration panel:** a VLM switch next to retrieval. Turning it on warms the server.
- **Viewer:**
  - Handwritten blocks get a "Handwritten" badge.
  - Each reading shows its crop next to its text. The crop is cut from the page image in the browser with CSS
    background positioning, so no extra file is needed.
  - Each reading shows its OCR text as "Second reader" and its agreement.
  - The low-confidence filter already exists and includes these blocks.
  - Figures show their crop (`image_url`), description, text and chart table (reusing `TableGrid`).
- **Notices:** `PartialNotice` labels the `vlm` stage "VLM reading" instead of "OCR fallback". The model-server
  notice shows when `reading.vlm` is on.
- **Search:** `SearchPanel` labels `figure` hits.

**References:** §0.4 (Studio).

**Verification:**
- Use the in-app browser on `handwritten_form.pdf`, the chart fixture and the handbook. Badges, crops and the
  filter work, and a figure hit highlights its block.
- Use generated fixtures only for screenshots.
- `pnpm lint` and `pnpm build` pass.
- Stop the Studio when done.

## Phase 9: golden-set measurement and calibration

**When:**
- The GNHK part runs as soon as Phases 4–5 work.
- The forms part runs once Form6000 permission or the private pages arrive.
- The Definition of Done closes only after the private holdout is measured (D11).

**What to do:**

1. **`tools/hw_bench.py`.** It reads each source from `~/docintel-data/handwriting/`:
   - GNHK through `gnhk.py`;
   - the private holdout through `goldset.py`;
   - Form6000 through its loader, if permitted.

   It prints only numbers, per source, per category and per capture type (scan or photo):
   - **Line detection** (D12): recall and precision of handwritten-line detection at IoU ≥ 0.5.
     - GNHK is matched to its `H` line boxes; forms are matched to field boxes.
     - It covers RapidOCR (PP-OCRv6 small) and the Tesseract CLI (TSV word boxes joined into lines).
   - **Classification:** precision and recall of the printed-or-handwritten choice. GNHK's `H`/`P` labels give the
     truth.
   - **Reading:** CER and WER for the VLM against OCR, using `jiwer` (Apache-2.0, a dev dependency).
   - **Prior-driven error rate** (D9).
   - **Flags:** the error rate among readings marked `high`, and whether every disagreement is `low`.
2. **Calibration.** `agree_min`, `read_min` and the confidence formula are chosen on GNHK's train split. GNHK has
   no writer ids, but the paper allows at most 5 images per writer.
   - Results are reported on GNHK's test split, Form6000 and the private holdout.
   - If the holdout's own numbers disagree with the calibration, the holdout is split by writer and recalibrated
     on one half.
3. **Contamination check.** The VLM's gain over OCR is reported per source.
   - "Reading beats OCR" must hold on the private holdout.
   - If GNHK's gain is far above the holdout's, the report notes that GNHK may be in the model's training data.
4. **Recording.** Fill in the "targets fixed after the first measurement" in SPEC and record the numbers in
   `docs/handwriting-benchmark.md`, with GNHK's attribution.

**Where it runs:** a pod (GPU) that the script deletes. The pages are copied over SSH and removed with the pod.

**Verification:** the DoD rows "Handwriting is found", "Reading beats OCR" and "Flags can be trusted" each have a
number and a pass or fail.

**Anti-pattern guards:**
- No page content in output or JSON.
- Never tune on the evaluation half.
- No IAM.

## Phase 10: verification and the Definition of Done report

1. **Tests:** run the full suite (`uv run pytest -q`) in the background. Then grep for the anti-patterns:
   - `guided_`;
   - `PictureDescriptionApi`;
   - `enable_remote_services`;
   - `language-model-only`;
   - `use_rec=False` through Docling;
   - any `print` of reading text in tools.
2. **Logging:** a config check (a test) that `model_server.sh` starts every server with
   `--disable-uvicorn-access-log` and without `--enable-log-requests`. This is the DoD "Nothing outlives deletion"
   item.
3. **Cost:** `bench.py --vlm` gives seconds per page with and without handwriting on the 24 GB pod, and fixes
   `vlm_per_page_budget_s` (D6).
4. **Report:** the M2b DoD checklist, with each row's evidence, and a demo on the generated fixtures.

## Order and parallel work

1. Phase 1 must be approved first.
2. Phase 2 (the kit) runs alongside Phases 3–8, since it touches only `tools/handwriting/`.
3. Phases 3 → 4 → 5 run in order. Phases 6 and 7 come after 4, and 8 after 5–7.
4. Phase 9 runs in two parts:
   - the GNHK part, after Phase 5;
   - the forms and holdout part, which waits for Form6000 permission and the user's collected pages.
5. Phase 10 comes last.

Pod time, at $0.27/h, roughly $2 in all:
- about 1 h for Phase 3's smoke test;
- about 2 h for checks in Phases 5–8;
- about 3 h for Phase 9, mostly GNHK's 9,363 lines, plus the cost run.

## Rules that apply throughout

- No git: no commits or git commands.
- Docker deploy is paused.
- The reference vendor is never named, anywhere.
- Open-weight models only. No hosted model sees document content.
- Pods are Secure Cloud only. They're created, fetched and deleted by script, never left waiting on a question.
- Real documents and handwriting stay outside the repo. Tools print numbers only.
- English and Latin script only.
- Approval goes milestone by milestone. This plan's Phase 1 is the M2b approval.
