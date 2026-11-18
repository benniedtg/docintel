# M2 research: chunking for RAG, searching tables and figures, OCR/VLM/LLM roles, handwriting

Status: research for the M2 direction change · updated 2026-11-03 

**Decided (2026-11-03), see section 9:** open-weight models only; handwriting in M2; search within
one document; `variable` chunking at 750–1,250 characters; a 24 GB GPU; Qwen3.5-4B as the one model
for every document type; M2 split into M2a and M2b. SPEC rev 3 carries these.

## Summary

1. **Chunking** becomes a deterministic stage after parsing, over the blocks we already produce. Six
   modes, with `variable` as the default: section-aware, about 1,000 characters ±25%. Our ParseResult
   already has `chunks[].content / embed / enriched`; today it returns one chunk.
2. **Search storage** stays in Postgres, using pgvector and full-text search. Tables and figures get
   their own search text, built from table summaries, row records and figure descriptions. Every search
   hit still resolves to block ids and boxes, so the Studio can highlight it. Page-image retrieval
   (the ColPali family) waits until evals show that text-only search misses things.
3. **OCR, VLMs and LLMs** run as a cascade driven by confidence: native text first, then OCR, then a
   VLM. LLMs summarize, add context, normalize and validate. Text read by a VLM is never trusted
   without a cross-check, and is otherwise flagged.
4. **Handwriting** is a separate path in M2: find handwritten lines or fields, then read each one
   whole with an open VLM, constrained by what the field allows, and flag it for review. General VLMs
   read handwriting better than the small OCR models, but most of their errors are plausible words
   that are not on the page, so constraints and review are required. Public TrOCR handwriting
   checkpoints are trained on IAM, which is licensed for non-commercial research only.
5. **Models per document type** work as *profiles*: prompt, output schema, field constraints,
   thresholds and, later, an adapter, chosen per document class and per region. M2 needs only two
   models: one general open VLM that also does the LLM work, and one small OCR specialist.
6. **Inference server:** vLLM on a GPU host, as its own service that the CPU worker calls over an
   OpenAI-compatible API. Full-page VLM reading on a CPU is far too slow.
7. The remaining decisions are listed at the end.

## 1. Starting point (the pipeline today)

| Area | Today |
|---|---|
| Blocks | id, type, `content`, normalized bbox with page, confidence; tables have cells with their own boxes |
| Chunks | one chunk: `content` = `embed` = the whole document as Markdown; `enriched` null |
| Figures | `content` is the caption only; `image_url` is always null; no crops are stored |
| Page images | WebP at 144 DPI per parse attempt (can be cropped by block bbox) |
| OCR | **Tesseract CLI** (`eng`) on bitmap regions and on pages the quality gate rejects. SPEC §4/§6 still say RapidOCR: drift to fix |
| Tables over several pages | one block per page, not joined (an earlier analysis of a real annual report found about 10 such tables) |
| Database | Postgres 18; the `vector` extension is not installed on the dev cluster |
| Deletion | `deletion.PURGERS` and `documents.providers_used` already exist for new content tables and hosted models |

Measured on the dev Mac, CPU only (`tools/bench.py`): digital pages take 0.6–0.7 s/page and scanned
pages 3.4–7.4 s/page, with peak memory 1.3–2.3 GB. Any model added in M2 shares this budget on the
CPU-only worker the SPEC plans (§11.4), unless it runs on a separate model server (section 7).

## 2. Chunking methods

The reference vendor's documentation (source 1) describes six modes:

| Mode | How it splits | Size | Fits |
|---|---|---|---|
| `variable` | New group at each title or section header. Oversized groups are split where blocks are physically apart on the page; undersized ones are merged | target ±25% (their default 750–1,250 characters) | RAG and semantic search (their default) |
| `section` | Header to next header | unbounded | manuals, legal and other strongly structured documents |
| `page` | One chunk per page | page length | slides, page-specific questions |
| `page_sections` | Page first, then section within the page | varies | when both page origin and structure matter |
| `block` | One block per chunk | one block | finest grain, or custom chunking downstream |
| `disabled` | Everything in one chunk | whole document | small documents (what we return today) |

In `variable` mode, headers stay with the content they introduce, figures with their captions, and
list items with each other. A table can be split if it is larger than the target. Only `page` and
`page_sections` treat page breaks as hard boundaries.

Related options in that design:

- **Chunk size.** Larger keeps more context and splits fewer tables; smaller is more precise.
- **`content` vs `embed`.** `content` is for display (tables as HTML or Markdown); `embed` is the text
  sent to the embedding model.
- **Table summaries for `embed`.** A table is replaced by a natural-language summary for embedding,
  which usually helps table retrieval.
- **Merging tables.** Consecutive tables with the same column structure are joined before chunking.
  This is the cross-page table problem.
- **Filtering blocks.** Headers, footers and page numbers are left out of `content`/`embed`, but kept
  in the chunk's block list with their metadata.

### What this means for us

- **Chunking is a pure function of `(ParseResult, config)`.** It is cheap, so chunk sets are stored
  per parse result and config, and re-chunking never needs a re-parse. A chunk keeps the ordered ids of
  its blocks, so citations and highlights work exactly as they do now.
- **Tables are split better than in the reference.** An oversized table is split by groups of rows,
  never mid-row. The header rows repeat in each part, and every part keeps its cell boxes.
- **Joining tables across pages** follows the rule from the earlier analysis. All of these must hold:
  - the table ends page N, with only the footer after it;
  - the next table starts page N+1, with no heading or caption before it;
  - the column count and column x-positions match;
  - the header row repeats (it is dropped when joining) or is absent.

  Tables B1 and B2 of that annual report would be wrongly joined by a "same columns" rule alone.
- **Context without an LLM.** The heading path ("Annual report › Appendix › Table 3") is
  prepended to `embed`. Optional LLM-written context (section 3) goes in `enriched`.
- **Furniture** (`Header`, `Footer`, page numbers) is filtered out of `embed` by default.

## 3. Storing tables, figures and other visual elements for search

**Principle:** index text that can be searched, and return things that can be cited. Several index
entries can point at the same block.

| Element | Kept for display | Indexed for search | Notes |
|---|---|---|---|
| Text | Markdown | heading path + text (+ LLM context) | |
| Table | HTML/Markdown + cells | LLM summary + caption + column headers; **one row record per table row** ("Region: North; 2025: 1,250; 2026: 1,310" with the table title) | Row records serve exact lookups and keyword search; the summary serves topical questions |
| Figure / chart | crop saved to storage (`image_url` filled) + caption | caption + VLM description + text read inside the figure + chart data as a table | Classify first (chart, diagram, photo, logo, signature) and skip logos. Docling 2.142 has picture classification and chart extraction built in |
| Key-value / form | content | one "label: value" line per field | |
| Handwritten field | transcription + crop | transcription | flagged, with its confidence (section 5) |
| Page (optional, later) | page image | multi-vector page embedding (ColQwen2) | heavy storage; only if evals show text-only search misses |

**Database: Postgres + pgvector.** One database keeps tenancy, deletion and backups simple.

- **Tables:**
  - `chunk_sets(id, org_id, document_id, parse_result_id, config, created_at)`;
  - `chunks(id, org_id, chunk_set_id, ordinal, kind, content, embed, enriched, block_ids[], pages[], tsv tsvector, embedding halfvec(d))`;
  - row records and figure descriptions as extra rows of `kind` `table_row` / `figure`.
- **Indexes:**
  - HNSW on the `halfvec` cast, which halves index size with little loss of recall (source 4);
  - GIN on `tsv`;
  - btree on `(org_id, document_id)`.
- **Filtering:** every search filters by `org_id`. pgvector 0.8 added iterative index scans
  (`hnsw.iterative_scan`), so filtered HNSW queries no longer come back short (source 5).
- **Hybrid search:**
  1. Run vector search and `tsvector` search separately.
  2. Fuse the two lists with Reciprocal Rank Fusion (score = 1/(60 + rank)).
  3. Rerank about 150 candidates.
  4. Return about 20 chunks.

  In Anthropic's contextual-retrieval study (source 2), adding context and BM25 to embeddings cut
  missed retrievals by 49%, and adding a reranker cut them by 67% (from 5.7% to 1.9% of top-20
  misses). It used chunks of about 800 tokens and 50–100 tokens of generated context. Its cost was
  about $1 per million document tokens with prompt caching. It also advises putting a corpus under
  about 200K tokens straight into the prompt instead of building RAG.
- **Embedding model (decided: local, open-weight):**
  - Qwen3-Embedding-0.6B (Apache-2.0, 1,024 dimensions, 32K context) or BGE-M3 (MIT; dense, sparse
    and multi-vector outputs in one model, 8K context) (source 6).
  - Hosted Voyage, including voyage-multimodal-3.5 (source 7), was considered and is ruled out by the
    open-weight decision. Nothing joins `providers_used`, so deletion receipts are unaffected.
- **Reranker:** Qwen3-Reranker-0.6B (released with Qwen3-Embedding, Apache-2.0) or bge-reranker-v2-m3
  (check its card). Both embedding and reranker can run on the model server (section 7).
- **Page-image retrieval (ColPali family):**
  - Licenses:
    - official vidore ColQwen2: Apache-2.0 backbone and MIT adapters;
    - ColPali v1.x: Gemma license;
    - some community fine-tunes: CC BY-NC, so not usable (source 3).
  - It stores one vector per image patch (hundreds per page) and needs MaxSim scoring, which pgvector
    doesn't do natively.
  - Not for M2.
- **Deletion:** chunks, embeddings and crops register in `PURGERS`; crops live under the parse
  result's storage prefix and go with it.

## 4. OCR, VLMs and LLMs: who does what

| Source | Good at | Risk | Our use |
|---|---|---|---|
| Native PDF text | exact characters and positions | text stored out of order (fixed in stage 5b), broken encodings (quality gate) | always first |
| OCR (Tesseract today; PP-OCR candidate) | character boxes and confidences you can check; cheap | handwriting, poor scans | bitmap regions and pages that fail the quality gate |
| Layout and table vision models (Heron, TableFormer) | regions, table structure | no "handwriting" class; some row spans missed | already in the pipeline |
| VLM (open: PaddleOCR-VL-1.6 or GLM-OCR as the OCR specialist; Qwen3.5 or Qwen3-VL as the general model; section 6) | figures, charts, handwriting, messy forms, reading in context | plausible text that isn't on the page, no character boxes, latency, needs a GPU | targeted: figures, low-confidence regions, handwriting |
| LLM (open: the same general model, since Qwen3.5 takes text and images) | summaries, context, normalization, checks, query rewriting, cited answers | inventing facts; must be grounded in blocks | table summaries, chunk context, validation |

**Detecting complex patterns.** A router decides per region, using signals the pipeline already
computes:

- each block's `parse_confidence` and the page's native-text score;
- OCR confidence and the table check score from stage 5b;
- plus two new ones: picture classification, and a "likely handwritten" signal.

Rules:

- **Cheapest reliable source first.** Escalate only below a threshold, and record each block's source
  and cost.
- **A route ships only when evals show it helps.** This is the M5 principle, moved earlier.
- **VLM text is accepted when it agrees with OCR** (normalized edit distance). Otherwise it is kept as
  `source: vlm, verified: false`.
- **LLM checks are rules over the parsed content:** totals equal the sum of their parts (the check run by
  hand to confirm the sideways-table fix), plus date, ID and unit formats and cross-field rules.
- **A VLM never rewrites native text** that passed its checks.

Docling 2.142 (installed) already offers several of these, configured but turned off today:

- picture classification (`do_picture_classification`);
- picture description (`do_picture_description`), with a local VLM preset or an
  OpenAI-compatible API (`PictureDescriptionApiOptions`);
- chart extraction (`do_chart_extraction`);
- a full VLM pipeline (`VlmPipelineOptions`; granite-docling-258M, Apache-2.0, source 8).

With an OpenAI-compatible model server (section 7), Docling's API options call our own models
directly; Docling's own example serves granite-docling with `vllm serve` (source 25).

## 5. Handwriting recognition

**Terms.** ICR reads character by character. Intelligent word recognition (IWR) reads whole words.
Handwritten text recognition (HTR) reads whole lines with sequence models, often helped by a language
model. What you described (whole words, language-model context, cursive letters and forms) is HTR, or
a VLM reading line and field crops.

**Proposed path**

1. **Find handwriting.** Use OCR detection boxes plus a printed-vs-handwritten classifier on line
   crops: a small CNN, or a VLM label. Also use form structure: fields with lines or boxes, and
   checkboxes, which are already a block type.
2. **Read each line or field crop whole.** The open-weight options:

   | Option | License | Evidence |
   |---|---|---|
   | PP-OCRv5/v6 recognizer (via RapidOCR, ONNX, CPU) | Apache-2.0 | Cheap first reader. On Paddle's own test set PP-OCRv5 server scores about 0.58 on handwritten English (source 9): not enough for cursive on its own. RapidOCR 3.10 (installed) defaults to PP-OCRv6, not yet evaluated |
   | PaddleOCR-VL-1.6 (0.9B, released 2026-05-28) | Apache-2.0 | Best open model on printed documents: OmniDocBench v1.6 96.33% (sources 13, 14). On WildHandBench (handwritten documents) text edit distance 41.5, lower is better (source 16) |
   | GLM-OCR (0.9B) | MIT | WildHandBench overall 54.06, close to PaddleOCR-VL-1.6's 54.21; text edit distance 54.2 (sources 15, 16) |
   | Qwen3-VL / Qwen3.5 (general VLMs) | Apache-2.0 | Qwen3-VL text edit distance 34.3 on WildHandBench, better than every OCR-specialist model there (model size not stated in what I read). Takes the field label and allowed values in the prompt. Qwen3.5 comes in 0.8B, 2B, 4B and 9B and takes text and images natively (sources 16, 20) |
   | olmOCR-2-7B (Qwen2.5-VL fine-tune) | Apache-2.0 | Named among the top three in one 100-paragraph cursive test, the other two being hosted models (source 17). A whole-page reader, not a field reader (source 11) |

   Excluded:
   - **Chandra OCR 2.** Its modified OpenRAIL-M license is free only for startups under $2M funding
     or revenue, and the weights "cannot be used competitively" with Datalab's API (source 18). A
     document-parsing product is exactly that.
   - **TrOCR handwriting checkpoints.** Trained on IAM, which is non-commercial only (source 12).
   - **Surya.** GPL, already excluded by the SPEC guardrail.

   **What the benchmark says about errors.** WildHandBench (500 handwritten documents, 18 models)
   found the best model at 71.85% overall against 77.09% for humans. 63–91% of model errors were
   *prior-driven*, meaning the model wrote what its language model expected rather than what was
   written, against 49% for humans (source 16). On a prescription, that is a plausible drug name that
   is not on the page.
3. **Correct with constraints.** Use the field type to limit what a reading can be: dates and numbers,
   a medication lexicon for medical forms, the answer options of a survey question.
   - vLLM's structured outputs constrain decoding itself (source 21): `choice` for a short option
     list, `regex` for dates and IDs, `json` for a whole form's fields.
   - Long lexicons (medications) are matched after reading, never forced during decoding.
   - Keep the raw reading, the corrected one and the confidence; never replace silently.
4. **Confidence.** VLMs give no calibrated confidence. Signals: token log-probabilities (returned by
   the OpenAI-compatible API) and agreement between two readers (the OCR specialist and the general
   VLM). Thresholds are set per profile on the golden set.
5. **Output.** The block gets `source: ocr | vlm`, `handwritten: true`, its confidence and the model
   and revision that read it. The Studio shows the crop next to the transcription for review.
6. **Evaluate first.** The golden set is M2's first task:
   - consented, de-identified handwritten forms, both medical-style and survey;
   - GNHK, 687 camera images of English handwriting, CC BY 4.0 per GoodNotes (confirm the
     repository's LICENSE file) (source 29);
   - character and word error rates per field, plus the rate of prior-driven errors;
   - IAM only for non-commercial research comparisons, never to train product models.

## 6. Different models for different document types

**Short answer: yes.** The pipeline picks a *profile* per document, and a model per region inside it.
Most of the gain comes from the profile's prompt, schema and constraints, not from a different model.

**A profile** is versioned config, like the chunking config. It maps a document class to:

- the model (and later, adapter) for each region type;
- prompts and the output schema;
- field constraints and lexicons;
- confidence thresholds for review.

Examples:

- `medical_intake`: handwriting on, medication lexicon, review below a strict threshold;
- `survey`: checkboxes, answer options as a `choice` constraint;
- `invoice`: key-value schema, totals check;
- `engineering_drawing`: title-block fields (no drawing-specific evidence found yet);
- `general`: the fallback.

**Choosing the profile.**

1. The uploader states it (an API parameter) when they know it.
2. Otherwise classify. One insurance-claims study found a small VLM weak at classifying whole
   documents; having the VLM read the form title and classifying that with a simple trained model
   worked better (source 27). So: rules plus the title first, then a small classifier trained on our
   labeled set.
3. Unknown or low confidence → `general`.

**Routing by region** (inside any profile):

| Region | Reader |
|---|---|
| Printed text, tables | native text → OCR → PaddleOCR-VL-1.6 on low confidence |
| Handwriting | the general VLM with the field's constraints; the OCR specialist as second reader |
| Chart | PaddleOCR-VL's chart prompt, or Docling's chart extraction |
| Seal or stamp | PaddleOCR-VL's seal prompt (improved in 1.6) |
| Figure, photo, diagram | the general VLM's description |

**Three ways to vary the model, cheapest first:**

1. **Same model, different prompt and schema per profile.** No extra memory.
2. **One base model plus a LoRA adapter per industry.** vLLM serves many adapters on one base, picks
   one per request through the `model` field, and mixes adapters in one batch; `--max-loras` caps how
   many sit in GPU memory at once (source 21).
   - Supported on Qwen3.5, Qwen3-VL, GLM-OCR, DeepSeek-OCR and LightOnOCR; not on PaddleOCR-VL.
   - LoRA on the language-model part is the normal path. LoRA on the vision tower and connector is
     experimental.
   - Training an adapter needs licensed, consented data from that industry.
3. **A different base model per industry.** Each holds its own GPU memory. Only when an eval shows
   that an adapter can't close the gap.

**Industry models found.** MedGemma (medical) is under Google's Health AI Developer Foundations
terms, not an open-source license (source 28), so the open-weight decision excludes it. I found no
openly licensed industry-specific document VLM that beats the general ones; industry gains come from
fine-tuning on your own data.

**Decided for M2:** one model, Qwen3.5-4B, for every document type and every reading task; no
OCR specialist, profiles or adapters yet. Profiles and adapters come back only when a golden set shows
a document type that the one model reads badly.

## 7. Inference server

**Recommendation: vLLM (Apache-2.0) on a GPU host, as its own service.** The worker stays CPU-only
and calls it over the OpenAI-compatible HTTP API, with `base_url` in settings, so the server can be
swapped without code changes.

| Server | Fit for us | Verdict |
|---|---|---|
| **vLLM** | Serves every candidate (table below). Multi-LoRA per request. Structured outputs: `choice`, `regex`, `json`, `grammar` (xgrammar or guidance). Its pooling runner serves Qwen3-Embedding (`/v1/embeddings`) and Qwen3-Reranker (rerank and score). The official serving path for PaddleOCR-VL, olmOCR-2 and GLM-OCR. Docling's OpenAI-compatible options target it in Docling's own example | **use** |
| SGLang (Apache-2.0) | Comparable speed, faster when requests share a prompt prefix; cookbooks for PaddleOCR-VL and Qwen3-VL (source 19); fewer architectures than vLLM | fallback; same client code |
| TGI (Hugging Face) | In maintenance mode; Hugging Face itself recommends vLLM or SGLang (source 22) | no |
| llama.cpp / Ollama (MIT) | CPU and Apple silicon, GGUF quantizations. Its multimodal docs list neither Qwen3-VL nor Qwen3.5, and OCR models need special prompts (source 23). Ollama handles one request per model by default | dev-only fallback |
| Triton + TensorRT-LLM / Dynamo (NVIDIA) | Fastest on NVIDIA hardware, more to operate; Dynamo adds runtime LoRA loading for multimodal workers | later, if volume needs it |

**Candidates in vLLM's supported-models list** (source 21):

| Model | Served | LoRA |
|---|---|---|
| Qwen3.5 (incl. MoE) | yes | yes |
| Qwen3-VL | yes | yes |
| PaddleOCR-VL | yes | no |
| GLM-OCR | yes | yes |
| DeepSeek-OCR | yes | yes |
| LightOnOCR | yes | yes |
| granite-docling | through its Idefics3 architecture (Docling's example uses `vllm serve`) | yes |

**Why a GPU.** One write-up measured PaddleOCR-VL (0.9B) on an Apple Silicon CPU at about 33 s per
page, plus 75 s to load (source 26). Our whole parse takes 0.6–7.4 s/page today. On a CPU, VLM work
would have to be limited to a few handwriting crops per document. On the dev Mac:

- vLLM's Apple silicon support is a separate community plugin (vllm-metal) whose maturity is
  unsettled (source 24);
- Docker on the Mac has no GPU access;
- so dev either points `base_url` at the GPU host, or runs a small model locally through vllm-metal or
  Ollama.

**Rough GPU memory, weights only** (parameters × bytes per weight; KV cache and activations come on
top; to be measured):

| Model | BF16 | FP8 |
|---|---|---|
| Qwen3.5-9B | ~18 GB | ~9 GB |
| Qwen3.5-4B (about 5B with its vision encoder, per its card) | ~10 GB | ~5 GB |
| PaddleOCR-VL-1.6 | ~2 GB | — |
| Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B | ~1.2 GB each | — |

One 24 GB GPU holds the 9B in FP8 plus the specialist, embedding and reranker, tightly; 48 GB leaves
room for batching. The 4B fits 24 GB comfortably.

**Operating rules:**

- One vLLM process per base model; several share a GPU by setting each one's memory share
  (`--gpu-memory-utilization`).
- Request logging stays off: no prompt text or images in model-server logs, the same rule as the
  worker's logs.
- Adapters load at startup (`--lora-modules`). vLLM's docs say runtime loading
  (`/v1/load_lora_adapter`) is for isolated, fully trusted environments only.
- Pin each model's revision, and record model and revision on every block a model read, so results
  can be reproduced.
- Search embeds the query at request time, so search depends on the model server being up. A CPU copy
  of the 0.6B embedding model in the API is the fallback.

## 8. Effect on the SPEC

- SPEC §1 lists "RAG chunking and embeddings" under *Not in v1*. That changes: M2 becomes RAG plus
  handwriting.
- The former M2 (scalar extraction) moves later. Retrieval also serves it: the SPEC already planned
  per-field retrieval for long documents.
- M2 scope to detail next:
  - the handwriting golden set (first task);
  - the chunking stage and chunk sets;
  - local embeddings, and hybrid search in Postgres within one document;
  - table and figure representations;
  - document profiles and region routing;
  - the model-server client (vLLM, OpenAI-compatible);
  - the handwriting path, with crops shown next to transcriptions;
  - a search API with block-level citations;
  - Studio search with highlights.
- New guardrail: model weights must carry an OSI-approved license (Apache-2.0, MIT, BSD). Custom
  terms (Gemma, Health AI Developer Foundations, OpenRAIL variants, Llama) are excluded. Training and
  test data licenses are checked separately.
- Infrastructure: pgvector (Homebrew for dev, the Postgres image later) and a GPU host for vLLM.
- Fix the OCR drift: SPEC says RapidOCR; the code runs Tesseract.
- M2 is now large. Splitting it keeps approvals small: **M2a** chunking and search, **M2b**
  handwriting, VLM routing and profiles.

## 9. Decisions

**Decided (2026-11-03):**

1. Open-weight models only, including embeddings, reranker, VLM and LLM.
2. Handwriting is in M2.
3. Search is within one document first.
4. Chunking: `variable` as in the reference (source 1), 750–1,250 characters (`chunk_size` 1,000).
5. Model server GPU: 24 GB.
6. One model for every document type: Qwen3.5-4B (Apache-2.0). Qwen3.5 thinks by default, so
   reading requests turn it off (`chat_template_kwargs: {"enable_thinking": false}`). Its card reports
   OCRBench 85.0, OmniDocBench 1.5 86.2 and CC-OCR 76.7 (source 30). Embedding and reranking stay
   separate small models (Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B), since a chat model can't serve
   as the search embedder.
7. M2 splits into M2a (chunking and search) and M2b (handwriting and VLM reading).

8. The open-weight rule also covers M3 extraction and the M6 VLM fallback (Qwen3.5-4B on the model
   server instead of Claude Haiku 5.5).

9. Model server for M2a: RunPod Secure Cloud RTX A5000. M2a approved (2026-11-03).

**Still open:**

1. The always-on and medical-document host after development (shortlist in section 10).
2. The handwriting golden set: recommended to collect our own (section 11).

## 10. GPU hosting for the model server (24 GB)

On-demand prices as listed in early November 2026, GPU only (storage, egress and tax extra); "per
month" is 730 hours always on.

| Provider | GPU | Price | Per month | Notes |
|---|---|---|---|---|
| RunPod Secure Cloud | RTX A5000 | $0.27/h | ~$197 | Billed per second; stop it when idle. SOC 2 Type II; its trust center lists HIPAA, and it signs a BAA only for eligible customers (confirm) (sources 31, 32) |
| RunPod Secure Cloud | L4 / RTX 4090 | $0.59 / $0.89 per h | ~$431 / ~$650 | Same terms |
| RunPod Serverless | L4, A5000, 3090 | $0.75/h while running | per use | Scales to zero, but a cold start reloads the model, which breaks the 1 s search target |
| Hetzner GEX45 | RTX PRO 4000 Blackwell SFF | €214/month + €209 setup | €214 | Dedicated server, Helsinki only (EU). No HIPAA. Blackwell needs a recent CUDA build of vLLM (source 33) |
| Google Cloud | L4 | ~$0.70/h | ~$511 | HIPAA-eligible with a BAA (source 34) |
| AWS g6.xlarge | L4 | ~$0.80/h (us-east-1) | ~$588 | HIPAA-eligible with a BAA (source 35) |
| Scaleway | L4-1-24G | €0.79/h | ~€577 | EU (source 34) |
| OVHcloud | L4 | ~$1.00/h | ~$730 | HIPAA in US data centers only (source 34) |
| Modal | L4 | ~$0.80/h, serverless | per use | BAA on the Enterprise plan; cold starts as above (source 34) |
| Vast.ai, RunPod Community, SaladCloud | RTX 3090 / 4090 | from about $0.13–0.34/h | — | **Excluded:** marketplace hosts are third-party machines that would see customer documents (source 34) |

Every row fits Qwen3.5-4B in BF16 (~10 GB of weights), the embedding and reranker models (~1.2 GB
each) and a KV cache. The BF16 model needs no FP8 hardware, so older cards (A5000, 3090) are fine.
Search embeds each query on the server, so search needs it always on; serverless suits only batch
work.

**Recommendation:**

- **Now** (development on generated fixtures, no customer data): RunPod Secure Cloud RTX A5000,
  started only while working, at $0.27/h.
- **First always-on deployment** (no medical documents yet): Hetzner GEX45, the cheapest always-on
  option at a flat €214/month on dedicated hardware in the EU.
- **Once medical documents arrive:** a host that signs a BAA (AWS g6 or a Google Cloud L4, or RunPod
  or Modal once a BAA is signed).

## 11. English handwriting data for the golden set

**MNIST is not a fit.** It is 70,000 isolated digits, 28×28 pixels, centered. M2b finds handwriting
on a page and reads whole lines and fields in context, and MNIST has no lines, words, letters, layout
or forms. Models already score above 99% on it, so it can't tell them apart. Its license is reported
as CC BY-SA 3.0 (source 36). EMNIST adds letters, but its publisher's record lists CC BY-ND 4.0, and
it is still isolated characters.

| Source | What it is | License | Use |
|---|---|---|---|
| **Own collection (recommended)** | Our templates (medical intake, prescription-style, survey with free text, a cursive letter), filled with fictional data by paid writers who sign a release; scanned and photographed by phone | ours | Golden set: testing and threshold calibration, and later training data |
| GNHK | Camera-captured English handwriting from around the world, 687 images in its paper | CC BY 4.0 per its README; the official download link now lands on the Goodnotes homepage (source 38) | Extra test set, if a verified copy can be found |
| NIST SD19 | Full-page handprinted forms from 3,600 writers: digits, letters and free-text fields; free download | Standard Reference Data, copyrighted by the US Department of Commerce; its page states no license (source 37) | Only after NIST confirms terms |
| FUNSD | 199 noisy scanned forms from the tobacco-industry archive, mostly printed | not confirmed on its site (source 39) | No |
| IAM | 1,539 pages from 657 writers | non-commercial | Never |
| Small "CC BY 4.0" sets on Hugging Face | A few hundred images; their cards call commercial use "out of scope" (source 40) | contradictory | No |
| Handwriting fonts (OFL, Google Fonts) | Fictional text rendered in handwriting-style fonts | OFL | Unit tests only, never accuracy claims |

**Collection plan:**

- **Size:** 5 templates × 20 writers = 100 pages, about 2,000 fields, to start. Mix print and cursive,
  pens and pencils, 200–300 DPI scans and phone photos.
- **Content:** fictional names, dates, addresses, medications from a public drug list, and survey
  answers. The script each writer copies is the ground truth; a second person checks each page
  against its script, since writers make mistakes.
- **Rights:** a release covering commercial testing and model training; no real personal data.
- **Storage:** outside the repo, like other real documents; the repo keeps generated fixtures only.

## Sources

1. Chunking methods (reference vendor docs): https://docs.reducto.ai/configs/parse/chunking-methods
2. Anthropic, Introducing Contextual Retrieval: https://www.anthropic.com/news/contextual-retrieval
3. ColQwen2 model cards: https://huggingface.co/vidore/colqwen2-v1.0-merged ·
   https://huggingface.co/yydxlv/colqwen2-7b-v1.0 · overview https://dev.co/ai/rag/colpali
4. pgvector halfvec and hybrid search: https://ramnode.com/guides/series/postgres-superstack/pgvector ·
   https://railway.com/guides/hybrid-search-postgres-pgvector.md
5. pgvector iterative index scans: https://docs.pgedge.com/pgvector/v0-8-0/iterative-index-scans/ ·
   https://aws.amazon.com/blogs/database/supercharging-vector-search-performance-and-relevance-with-pgvector-0-8-0-on-amazon-aurora-postgresql
6. Qwen3 Embedding paper: https://arxiv.org/html/2506.05176v1 · comparison https://wz-it.com/en/blog/best-embedding-models-german/
7. voyage-multimodal-3.5: https://www.mongodb.com/docs/voyageai/models/multimodal-embeddings/
8. Granite Docling: https://www.ibm.com/granite/docs/models/docling · https://huggingface.co/ibm-granite/granite-docling-258M
9. PP-OCRv5: https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5.html ·
   https://huggingface.co/PaddlePaddle/PP-OCRv5_server_rec_onnx · RapidOCR models https://rapidai.github.io/RapidOCRDocs/main/model_list.md
10. PaddleOCR-VL: https://arxiv.org/pdf/2510.14528 · https://insiderllm.com/guides/paddleocr-vl-local-document-ocr/
11. olmOCR-2: https://huggingface.co/allenai/olmOCR-2-7B-1025/blob/main/README.md
12. TrOCR card: https://huggingface.co/microsoft/trocr-large-handwritten · IAM terms: https://fki.tic.heia-fr.ch/databases/iam-handwriting-database
13. Open OCR model rankings: https://roboflow.com/blog/best-open-source-ocr-models · https://www.docsumo.com/blog/best-ocr-models
14. PaddleOCR-VL-1.6 card: https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6
15. GLM-OCR card: https://huggingface.co/zai-org/GLM-OCR
16. WildHandBench (handwritten documents, 18 models): https://arxiv.org/abs/2608.22959
17. Cursive handwriting test, 14 systems: https://aimultiple.com/handwriting-recognition
18. Chandra OCR 2 card (license terms): https://huggingface.co/datalab-to/chandra-ocr-2
19. SGLang cookbooks: https://docs.sglang.io/cookbook/autoregressive/Baidu/PaddleOCR-VL ·
    https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3-VL
20. Qwen3.5: https://huggingface.co/Qwen/Qwen3.5-9B · https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.5
21. vLLM docs: supported models https://docs.vllm.ai/en/latest/models/supported_models/ · LoRA
    https://docs.vllm.ai/en/latest/features/lora/ · structured outputs
    https://docs.vllm.ai/en/latest/features/structured_outputs/ · embedding pooling
    https://docs.vllm.ai/projects/vllm-metal/en/latest/text_embedding_pooling/
22. TGI maintenance mode: https://huggingface.co/docs/text-generation-inference/index
23. llama.cpp multimodal: https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md
24. vllm-metal: https://docs.vllm.ai/projects/vllm-metal/en/latest/
25. Docling with a remote VLM: https://docling-project.github.io/docling/examples/vlm_pipeline_api_model ·
    https://docling-project.github.io/docling/examples/pictures_description_api
26. PaddleOCR-VL on a CPU: https://thakicloud.github.io/en/research/paddleocr-vl-09b-multilingual-document-parsing/
27. Claim document routing study: https://arxiv.org/pdf/2601.01897
28. MedGemma license: https://github.com/google-health/medgemma
29. GNHK dataset: https://www.goodnotes.com/gnhk
30. Qwen3.5-4B card: https://huggingface.co/Qwen/Qwen3.5-4B
31. RunPod pricing: https://www.runpod.io/pricing
32. RunPod compliance: https://www.runpod.io/legal/compliance · BAA eligibility https://contact.runpod.io/hc/en-us/articles/50120688006163
33. Hetzner GPU servers: https://www.hetzner.com/gpu
34. Provider comparisons: https://northflank.com/blog/cheapest-cloud-gpu-providers ·
    https://modal.com/resources/best-cloud-platforms-rent-l4-gpus · https://getdeploying.com/ovh-vs-runpod ·
    https://gpuperhour.com/ · https://www.amcompute.com/gpu-cloud-prices/rtx-4090
35. AWS g6.xlarge pricing: https://www.doit.com/compute/spot/us-east-1/g6.xlarge
36. MNIST and EMNIST licenses: https://armory.readthedocs.io/en/latest/dataset_licensing/ ·
    https://research-data.westernsydney.edu.au/published/2df91130519411ecb15399911543e199 · https://arxiv.org/abs/1702.05373
37. NIST SD19: https://www.nist.gov/srd/nist-special-database-19 · SRD copyright
    https://www.nist.gov/open/copyright-fair-use-and-licensing-statements-srd-data-software-and-technical-series-publications
38. GNHK: https://github.com/GoodNotes/GNHK-dataset
39. FUNSD: https://guillaumejaume.github.io/FUNSD/
40. Hugging Face handwriting sets: https://huggingface.co/datasets/humyn-labs/Handwriting_OCR
