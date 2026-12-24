# M4 Part B, phase B1: open document VLMs

Date: 2026-12-10. Scope: which open-weight document models could replace Docling as Lexer Studio's parser (Part B of
`docs/m4-plan.md`, requirements R1-R7; licence rule in SPEC §6).

What was checked: for each model, the Hugging Face model card (`README.md` and the YAML `license:`), the Hub API
record (`/api/models/<repo>`: licence tag, parameter count, repo size, file list), the `LICENSE` file where one
exists, and the official GitHub README. Papers were read only as abstracts. **Nothing was downloaded and no model
was run.** Sizes are the Hub's `usedStorage` for the repo (weights in BF16), not a measured download.

How to read the numbers: scores are as published by the model's own authors. They are self-reported and not
comparable across versions. OmniDocBench v1.5 and v1.6 differ (v1.6 corrected matching biases and added a Hard
subset; MinerU2.5-Pro paper). Where the same model has two scores in different cards (PaddleOCR-VL-1.6: 96.33 in its
own card, 96.34 in OvisOCR3's table; GLM-OCR: 94.62 on v1.5 in its card, 95.22 on v1.6 in OvisOCR3's table), both
are given. "Not verified" means the pages read did not say.

Common to every candidate: **none outputs table cell boxes.** Table cells come out as HTML or OTSL text. Cell
boxes must be built by our adapter (see the shortlist). Block boxes exist for most layout-aware models.

## Table

Licence column: **verified** = YAML and a LICENSE file (or the licence stated in the official repo) agree on an
OSI licence; **verified (YAML only)** = YAML says OSI licence but no LICENSE file in the repo; **conflicting**;
**excluded**.

| Model | Official repo | Params / size | Licence | vLLM | Block boxes | Table cell boxes | OmniDocBench (overall / table) | Notes |
|---|---|---|---|---|---|---|---|---|
| **OvisOCR3** | `ATH-MaaS/OvisOCR3` | 0.85B / 1.72 GB; Qwen3.5-0.8B base | **Verified**: YAML apache-2.0, LICENSE file is Apache 2.0 | Yes, card example uses vllm 0.22.1 | Yes: JSON `[{bbox, category, content}]`, ints 0-999 on the image (x*w/1000), top-left origin; 24 categories; reading order = array order | No. Tables are HTML. `word_spotting` prompt returns a box and text per word, which can place cells | v1.6: 96.74 / table not stated. Real5: 93.63. MDPBench 88.8. PureDocBench 82.31. Own table: no TEDS given | Newest (card updated 2026-12-08). Also KIE, region OCR, cross-page tables. Handwriting: not stated. Languages: not listed (EN/ZH benchmarks, MDPBench 88.8) |
| OvisOCR2 | `ATH-MaaS/OvisOCR2` | 0.8B | Verified (YAML apache-2.0; card says Apache-2.0) | Yes, vllm 0.22.1 | Markdown only; image tags carry 0-1000 boxes for figures | No | v1.6: 96.58 / not stated. Real5 92.29 | Superseded by OvisOCR3 |
| OvisOCR (first) | `AIDC-AI/OvisOCR` | 1.3B | Verified (YAML apache-2.0) | Yes, vllm 0.18.1 | Markdown only; figure boxes 0-1000 | No | v1.5: claimed, number not stated | Superseded |
| **PaddleOCR-VL-1.6** | `PaddlePaddle/PaddleOCR-VL-1.6` | 0.96B / 1.93 GB, plus layout model PP-DocLayoutV3 131 MB | **Verified**: YAML apache-2.0, LICENSE is Apache 2.0; PaddleOCR repo LICENSE is Apache 2.0 | Yes: official `paddleocr genai_server --backend vllm`; image `...vllm0.19.0` | Yes, from the separate layout model: per block `block_bbox`, `block_label`, `block_content`, `block_order`; shapes rect, quad or polygon (`layout_shape_mode`); reading order from the layout model | No (tables saved as HTML/XLSX; cell boxes not documented) | v1.6: 96.33 / table not stated in text. Real5: 93.19 (scan 94.74, warp 92.48, screen photo 92.78, light 93.28, skew 92.66) | Two stages: PP-DocLayoutV3 (YAML apache-2.0, 131 MB, Paddle inference format, so needs PaddlePaddle runtime or its safetensors build) then the 0.9B reader per crop. Handwriting not mentioned. Languages: EN, ZH, "multilingual" |
| PaddleOCR-VL-1.8 | `PaddlePaddle/PaddleOCR-VL-1.8` | 0.96B / 3.85 GB (layout PP-DocLayoutV4, 663 MB) | **Verified (YAML only), unsettled**: YAML apache-2.0, README badge links `./LICENSE` but no LICENSE file in the repo, and the card has a TODO comment "confirm license string" | Yes, vllm 0.19.0 image | Yes: PP-DocLayoutV4 gives quadrilateral boxes + reading order in one pass | Not documented | v1.6: 97.44 (+1.80 table TEDS, +1.20 TEDS-S over 1.6, exact table not in text). Real5 94.67. Wild-OmniDocBench 91.18 (v1.5 protocol). MDPBench 91.02 (17 languages). 4.34 pages/s at concurrency 160 on one A100 80 GB | Newest and highest scores of the Paddle family, but card edited 2026-12-08 and still has draft TODOs; paper arXiv 2612.04209. Recheck LICENSE before B3 |
| PaddleOCR-VL-1.5 | `PaddlePaddle/PaddleOCR-VL-1.5` | 0.9B | Verified (YAML apache-2.0) | Yes, same genai server | Yes (PP-DocLayoutV3) | No | v1.5: 94.5 / "SOTA", number not in text | Superseded by 1.6 |
| **TeleOCR** | `XingChen-AGI/TeleOCR` (HF weights; code `github.com/caipeng328/TeleOCR`; same bytes also under `StarDoc-AI/TeleOCR`, `bbsai/TeleOCR`) | 1.42B / 2.84 GB; Qwen2.5-VL architecture | **Verified (weights)**: YAML apache-2.0 and the HF `LICENSE` file is Apache 2.0, "Copyright (c) 2026 China Telecom AI Technology Co., Ltd." GitHub repo: no LICENSE file found (404 at `main`) and README gives no licence | Repo code has `vllm-engine` and `vllm-async-engine` backends; no version stated | Not verified: README names a `LAYOUT_MODE` (`Detection` or `Segmentation`) but gives no output schema or coordinate system | Not verified | v1.6: 96.87 / TEDS 97.05, TEDS-S 98.52. Wild-OmniDocBench 88.53 (table TEDS 89.05). PureDocBench 78.41 | Built for camera-captured pages (deformation-aware). The README acknowledges MinerU (code likely derives from its framework; AGPL history of MinerU code not checked). EN and ZH only. Several mirrors exist; the paper (arXiv 2608.12898) links no repo |
| **MinerU2.5-Pro-2604-1.2B** | `opendatalab/MinerU2.5-Pro-2604-1.2B` (code `opendatalab/mineru-vl-utils`, `opendatalab/MinerU`) | 1.16B / 4.64 GB (repo, includes extra files); Qwen2-VL architecture | **Conflicting.** Weights card: YAML `license: apache-2.0`, no LICENSE file in the HF repo. GitHub `MinerU/LICENSE.md` (2026): "Apache License 2.0 ... subject to the additional terms below": free commercial use unless the user and affiliates exceed 100M monthly active users or USD 20M monthly revenue; online services built on MinerU must credit it visibly. `mineru-vl-utils` licence: not stated in README. No AGPL found in the files read | Yes: `mineru-vl-utils[vllm]`, vllm >=0.19.1,<0.31.0, needs a logits processor on vllm >=0.10.1; ~2.12 fps on one A100 with `vllm-async-engine` (README) | Yes: `two_step_extract` returns blocks with `type`, `bbox` [xmin,ymin,xmax,ymax] scaled 0-1, `angle` (0/90/180/270), `content`; layout is the model's own first step (decoupled, same model) | No; tables as HTML (OTSL used inside) | v1.6: 95.69 (+2.71 over MinerU2.5). Table: "+5.54 TEDS vs original", no absolute | Rotation per block is useful for photos. Chinese and English only (YAML). 8 GB+ VRAM stated for MinerU `full` |
| **GLM-OCR** | `zai-org/GLM-OCR` | 1.33B / 2.65 GB | **Verified**: YAML mit; GitHub states code Apache-2.0, model MIT, layout model PP-DocLayoutV3 Apache-2.0. No LICENSE file fetched from the HF repo | Yes: vllm >=0.19.0, transformers >=5.3.0 | Yes via layout model PP-DocLayout-V3 (two-stage SDK); JSON schema and units: not verified | Not verified | v1.5: 94.62 (v1.6 per OvisOCR3: 95.22); Real5 90.32 | Reuses the same layout model as PaddleOCR-VL-1.6. Languages: ZH, EN, FR, ES, RU, DE, JA, KO. Handwriting not mentioned |
| Xiaomi-OCR-0 | `xiaomi-research/Xiaomi-OCR-0` | 0.87B / 1.77 GB; Qwen3.5-0.8B-Base | Verified (YAML only): apache-2.0, no LICENSE file | Not mentioned (Transformers, GGUF, Ollama) | No: Markdown, tables as OTSL; boxes not specified | No | v1.6: 96.83 / table TEDS 95.11, TEDS-S 97.19 (ablation row). Real5 92.73. Handwriting: Chronicles-OCR calligraphy 73 | Needs our own word placement; no vLLM guidance |
| LightOnOCR-3-4B | `lightonai/LightOnOCR-3-4B` | 4.54B / 9.1 GB | Verified (YAML only): apache-2.0, no LICENSE file | Yes: `vllm serve ... --trust-remote-code`, version not stated | Yes: `grounding` prompt gives `![label](x1,y1,x2,y2)` per block, 0-1000; 16 labels (text, title, list, header, footer, page_number, footnote, caption, formula, code, table, image, chart, header_image, footer_image, aside_text) | No | Not reported on OmniDocBench (paper claims SOTA on OlmOCR-Bench, no numbers in abstract). Grounding adds about 25% tokens (1,433 vs 1,158 per page) | Handwriting listed as supported, no numbers. Table format not documented. 1B and 0.8B variants exist (0.8B: 0.85B / 1.73 GB) |
| dots.ocr (original) | `rednote-hilab/dots.ocr` | 3.04B / ~6 GB | **Excluded**: YAML says mit, but the repo ships a "dots.ocr LICENSE AGREEMENT" file | Yes: official in vLLM since 0.11.0 | Yes: JSON with bbox [x1,y1,x2,y2], category (11), reading order; tables HTML | No | EN overall edit 0.125, table TEDS 88.6 (EN), 89.0 (ZH); version not stated | See Excluded |
| dots.ocr-1.5 / dots.mocr | `rednote-hilab/dots.mocr` (1.5 is a mirror-only copy) | 3.04B | **Excluded**: YAML mit plus "dots.mocr LICENSE AGREEMENT" file | Yes | Yes | No | v1.5: TextEdit 0.031, ReadOrderEdit 0.029; no overall, tables omitted | See Excluded |
| DeepSeek-OCR-2 | `deepseek-ai/DeepSeek-OCR-2` | 3.39B / 6.78 GB | Verified (YAML apache-2.0); LICENSE file not checked | GitHub scripts use vllm 0.8.5 (old); upstream integration not verified | Grounding prompt exists; box system not verified | Not verified | Not stated in README | 3B-class and slower than the 1B models; not preferred |
| DeepSeek-OCR (first) | `deepseek-ai/DeepSeek-OCR` | 3.34B / 6.71 GB | YAML mit | as above | not verified | not verified | not stated | Superseded. No DeepSeek-OCR-3 found |
| Granite-Docling-258M | `ibm-granite/granite-docling-258M` | 0.26B / 3.05 GB repo | Verified (YAML apache-2.0), no LICENSE file in repo | Limited: needs `--revision untied`; float32 on GPUs without bf16 | Yes, as `<loc_N>` tokens inside DocTags (coordinate range not verified); layout MAP 0.27 | Tables as OTSL; cell boxes not verified | No OmniDocBench. FinTabNet TEDS 0.97 structure / 0.96 with content | English primary; ZH, JA, AR experimental. Same family as our current Docling stack. Weak on photos (no scores) |
| olmOCR-2-7B-1025 | `allenai/olmOCR-2-7B-1025` | 8.29B / 16.6 GB | Verified (YAML apache-2.0) | Via the olmOCR toolkit | No boxes (text with YAML front matter) | No | olmOCR-Bench 82.3 +/- 1.1 (tables 84.3, old scans 48.3) | English only; 7B base. Does not meet R2 |
| MonkeyOCRv2 | `zenosai/MonkeyOCRv2-B-Parsing` (code `Yuliang-Liu/MonkeyOCRv2`; org ownership not stated on the card) | 0.7B parsing | Verified (YAML apache-2.0; card says Apache-2.0) | Yes: vllm 0.11.2, or 0.25.1 with DFlash (CUDA 12.9+) | Boxes in output: not documented (a `--draw-layout` option exists) | No | OmniDocBench 1.6 only for formulas (CDM 90.8). Own MDPBench: 83.3 overall, 88.1 digital, 81.7 photographed | 17 languages. No v1.6 parsing score to compare |
| MonkeyOCR (v1) | `echo840/MonkeyOCR-pro-3B` | 3B / 1.2B | **Excluded / conflicting**: no YAML licence; Apache badge but text says "academic research and non-commercial use only"; layout stage uses DocLayout-YOLO (not checked here, believed AGPL) | Mentioned only as a queue backend | Yes (`middle.json`) | No | EN table TEDS 81.5 (pro-3B) | See Excluded |
| Logics-Parsing-V3 | `Logics-MLLM/Logics-Parsing-V3` | 0.85B / 1.76 GB | **Not verified**: no licence in YAML or file list | Yes, vllm 0.22.1 | Not documented | Not documented | v1.6 "competitive", number not in text | See Excluded |
| Nanonets-OCR2-3B | `nanonets/Nanonets-OCR2-3B` | 3.75B / 7.5 GB; Qwen2.5-VL-3B base | **Not verified**: no licence field | Yes (`vllm serve`) | No boxes (Markdown with tags, HTML tables) | No | Win rates only, no OmniDocBench | See Excluded |
| HunyuanOCR-1.5 | `tencent/HunyuanOCR` | not stated | **Excluded**: `license: other`, `tencent-hunyuan-community` | vllm >=0.25.1 | spotting/layout tasks, format not described | not described | not reported in card | See Excluded |
| Chandra / Chandra-OCR-2 / Surya-OCR-2.5 | `datalab-to/...` | n/a | **Excluded**: Hub licence `openrail`; older Surya models `cc-by-nc-sa-4.0` | n/a | n/a | n/a | n/a | OpenRAIL variants are excluded by SPEC §6 |
| Qwen3.5-4B (generic, our current VLM) | `Qwen/Qwen3.5-4B` | 4.66B / 9.33 GB | Verified (YAML apache-2.0) | Yes, needs recent vllm (nightly per card) | Grounding exists (RefCOCO 88.1); coordinate system for page parsing not verified | No | v1.5: 86.2 (Qwen3.5-9B 87.7); OCRBench 85.0; CC-OCR 76.7 | 201 languages. 10 points below the specialist models on OmniDocBench |
| Qwen3-VL-4B-Instruct (generic) | `Qwen/Qwen3-VL-4B-Instruct` | 4.44B / 8.88 GB | Verified (YAML apache-2.0) | Card does not name a vllm version | "Stronger 2D grounding"; coordinate system not stated in the card | No | no numbers in text | OCR in 32 languages. Handwriting not mentioned |

## Shortlist for B3 (download after the user approves)

All three are small enough for one A10 (24 GB) with room to spare: weights are 1.7 to 2.8 GB in BF16. No source
published a memory figure for an A10. The only published throughput numbers are PaddleOCR-VL-1.8 (4.34 pages/s on an
A100 80 GB, concurrency 160) and MinerU2.5 (about 2.12 fps on an A100); an A10 will be slower. B3 must measure. Our
models app pins vLLM 0.32.0 (`lexer_studio/gpu/models_app.py`) and already serves Qwen3.5-4B, the architecture OvisOCR3
is built on; OvisOCR3's card asks for 0.22.1 and PaddleOCR's image for 0.19.0, so B3 checks each on 0.32.0
first.

### 1. OvisOCR3 (`ATH-MaaS/OvisOCR3`)

- Why: best match to R1 and R2 in a single model. One prompt (`document_structured`) returns a JSON array in reading
  order with a box, a category (24 labels) and content per block; tables are HTML. A second prompt
  (`word_spotting`) returns a box and text per word, which is what the adapter needs for table cells on scans and
  photos. 0.85B, built on Qwen3.5-0.8B, the family of our current Qwen3.5-4B server. Scores: v1.6 96.74, Real5 93.63
  (photos and scans, highest in its own comparison table), MDPBench 88.8.
- Adapter must: scale 0-999 boxes to page points (`x * width / 1000`); map its 24 categories to our block types
  (the card does not list them; read `prompts/document_structured.txt` after download); parse HTML tables into
  rows, columns and spans; place cells and blocks on words (PDF words on born-digital pages, `word_spotting` boxes
  or OCR boxes on images); handle invalid JSON and cap `max_tokens` (card uses 16384); compare with the PDF text
  layer (R3).
- Licence evidence: https://huggingface.co/ATH-MaaS/OvisOCR3/raw/main/LICENSE (Apache 2.0) and YAML
  `license: apache-2.0`.
- Download: 1.72 GB. Risks: newest of the three (card edited 2026-12-08, technical report arXiv 2610.33066),
  self-reported scores, handwriting not stated, vllm 0.22.1 with a `gdn_prefill_backend` setting.

### 2. PaddleOCR-VL-1.6 (`PaddlePaddle/PaddleOCR-VL-1.6` + `PaddlePaddle/PP-DocLayoutV3`)

- Why: the most proven two-stage pipeline with clean licences and official vLLM serving. Layout comes from a separate
  model that returns block boxes (rect, quad or polygon) and reading order; the 0.9B reader runs per crop, so
  boxes are exact and not generated text. v1.6 96.33; Real5 93.19 with per-condition numbers (scan 94.74, skew
  92.66). Languages: EN, ZH, multilingual.
- Adapter must: run the Paddle layout model (PaddlePaddle runtime, or a safetensors build of PP-DocLayoutV3 if
  available; `inference.pdiparams` is the format on the Hub) next to vLLM on the A10; map labels (`doc_title`,
  `paragraph_title`, `text`, `image`, `vision_footnote`, `number`, `header`, `footer`, ...) to our block types;
  parse HTML table output; place cells via PDF words or OCR boxes; convert quad or polygon to our axis-aligned box.
- Licence evidence: https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6/raw/main/LICENSE (Apache 2.0);
  PP-DocLayoutV3 YAML `license: apache-2.0`
  (https://huggingface.co/PaddlePaddle/PP-DocLayoutV3/raw/main/README.md);
  https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/LICENSE (Apache 2.0).
- Download: 1.93 GB + 0.13 GB. Variant: PaddleOCR-VL-1.8 (97.44 on v1.6, Real5 94.67, 3.85 GB with PP-DocLayoutV4
  of 663 MB) is better on paper, but its repo has no LICENSE file and its card still carries a "confirm license
  string" TODO. Benchmark 1.6 now; swap to 1.8 only if the LICENSE file appears.

### 3. TeleOCR (`XingChen-AGI/TeleOCR`)

- Why: highest published OmniDocBench v1.6 score of the verified models (96.87, table TEDS 97.05) and the strongest
  claim on camera-captured pages (Wild-OmniDocBench 88.53; table TEDS 89.05). It is the best test for our 13 invoice
  photos. 1.42B, Qwen2.5-VL architecture, vLLM backends in its code.
- Adapter must: first confirm the output format after download (not documented in the README or card: block
  JSON, coordinates and table format are all "not verified"); likely the same pattern as MinerU's two-step layout
  then content; then the same box scaling, label mapping and cell placement as above.
- Licence evidence: https://huggingface.co/XingChen-AGI/TeleOCR/raw/main/LICENSE (Apache 2.0, China Telecom AI
  Technology Co., Ltd.) and YAML `license: apache-2.0`. The GitHub repo shows no LICENSE file; the HF files are the
  evidence.
- Download: 2.84 GB. Risks: EN and ZH only; output spec undocumented; code uses the MinerU framework (acknowledged),
  so check imports for AGPL before using any of its code; several unofficial mirrors.

Backups if one of these fails in B3: GLM-OCR (MIT; two-stage with the same PP-DocLayout-V3 as Paddle, 2.65 GB) and
MinerU2.5-Pro (needs the licence decision below; the only candidate whose block boxes, rotation angles and HTML
tables are documented in one place).

## Licence questions for the user

1. **MinerU2.5-Pro.** The weights card says Apache-2.0 and nothing else. The MinerU code repo says "Apache 2.0 plus
   additional terms" (attribution when offering an online service built on MinerU, and a commercial licence is
   needed above 100M monthly users or USD 20M monthly revenue). No AGPL was found in the files read. Is Apache-2.0
   with those extra terms acceptable under SPEC §6 ("custom terms are excluded")? If not, MinerU is out. We would
   use only the weights with our own adapter, which the weights card allows, but the extra terms are on the project
   that the card links to.
2. **PaddleOCR-VL-1.8.** Accept the Hub's `apache-2.0` tag without a LICENSE file, or wait for the file?
3. **TeleOCR.** Accept the HF repo's LICENSE file as the evidence, since the GitHub repo has none?

## Excluded

- **dots.ocr (original, 2025) and dots.ocr-1.5 / dots.mocr:** YAML says MIT, but each repo ships a separate "LICENSE
  AGREEMENT" file. For dots.ocr the file says it is "subject to the MIT License" and MIT prevails on conflict, yet it
  adds terms: automatic termination on breach of the use restrictions (section 3.3), informed consent before using
  inputs or outputs to train other models (5.4), and a required "Built with dots.ocr" notice when distributing
  fine-tuned weights (7.3). This is "MIT plus supplementary terms", excluded by the brief. The official 1.5 repo
  was not fetchable (HTTP 401); mirrors tag it `license: other`. dots.mocr (updated 2026-11-16) has the same kind of
  agreement file; its YAML says MIT. Conflict between YAML (MIT) and the agreement file is noted, not resolved.
- **MonkeyOCR v1 (pro-3B, pro-1.2B):** the card says "academic research and non-commercial use only" while showing an
  Apache badge, and its layout stage uses DocLayout-YOLO weights (licence not checked here; the SPEC already
  excludes Ultralytics-style YOLO models). MonkeyOCRv2 is Apache-2.0 per its card, but it documents no box
  output and has no v1.6 parsing score, so it is not shortlisted.
- **HunyuanOCR-1.5:** Hub `license: other`, `tencent-hunyuan-community` (custom community licence).
- **Chandra, Chandra-OCR-2, Surya-OCR-2.5:** Hub licence `openrail`; older Surya models `cc-by-nc-sa-4.0`.
- **Nanonets-OCR2-3B:** no licence in the card or API; based on Qwen2.5-VL-3B (licence not checked). It outputs no boxes
  anyway.
- **Logics-Parsing-V3:** no licence in the card or API; no boxes documented.
- **olmOCR-2-7B:** Apache-2.0 but no boxes (R2), 8.3B parameters, English only.
- **DeepSeek-OCR and DeepSeek-OCR-2:** licences are fine (MIT, Apache-2.0), but they are 3.3-3.4B, the box format is not
  documented in the README, and no OmniDocBench number is published there. Not preferred over the 1B models.
- **Granite-Docling-258M:** Apache-2.0 and tiny, but English-first, no OmniDocBench or photo scores, and it is in the
  same family as our current Docling pipeline, so it adds little over today's parser.
- **Qwen3.5-4B / Qwen3-VL as generic parsers:** Apache-2.0, but OmniDocBench v1.5 86.2 for Qwen3.5-4B against 94.5
  and above for specialist 1B models, and no documented page-parsing box format. Keep Qwen3.5-4B for extraction, not
  parsing.
- **PaddleOCR-VL-1.5, OvisOCR, OvisOCR2:** superseded by newer versions of the same models.
- **Xiaomi-OCR-0, LightOnOCR-3:** licences are acceptable, so they are not excluded for licence. Xiaomi-OCR-0 writes
  Markdown with OTSL tables and no boxes (and no vLLM guidance). LightOnOCR-3 has block boxes (0-1000) and a
  handwriting claim but no published OmniDocBench score and no table format. Reserve candidates.

## Notes for B2 and B3 (from this survey)

- No model gives table cell boxes. The adapter places cells by matching the table's HTML cell text against PDF words
  (born-digital) or OCR/word-spotting boxes (scans, photos), then splits the table box by row and column lines.
  Cells without a match keep no box and are flagged `low`.
- Models write Markdown or HTML of the text they read, so R3 (the PDF text layer wins) is a separate check after
  the model runs.
- Handwriting: no candidate publishes a handwriting score on a test comparable to M2b (Xiaomi-OCR-0 reports a
  calligraphy test; LightOnOCR-3 lists handwriting as supported). Measure on M2b's sets in B3.
- Throughput and A10 memory are not published for any shortlisted model; measure on the dev GPU app.

## Sources (all read on 2026-12-10)

Hugging Face model cards and files:
- https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6 (README, LICENSE, `.eval_results/real5_omnidocbench.yaml`, API record)
- https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8 (README, API record)
- https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5
- https://huggingface.co/PaddlePaddle/PP-DocLayoutV3 and https://huggingface.co/PaddlePaddle/PP-DocLayoutV4 (API records, README)
- https://huggingface.co/zai-org/GLM-OCR
- https://huggingface.co/opendatalab/MinerU2.5-Pro-2604-1.2B (README, API record; `/LICENSE` returns 404)
- https://huggingface.co/rednote-hilab/dots.ocr (README, "dots.ocr LICENSE AGREEMENT", API record)
- https://huggingface.co/rednote-hilab/dots.mocr (README, API record); dots.ocr-1.5 mirror reached only via search results
- https://huggingface.co/ATH-MaaS/OvisOCR3 (README, LICENSE, prompts, `.eval_results`, API record), https://huggingface.co/ATH-MaaS/OvisOCR2, https://huggingface.co/AIDC-AI/OvisOCR
- https://huggingface.co/XingChen-AGI/TeleOCR (README, LICENSE, API record); mirrors StarDoc-AI/TeleOCR and bbsai/TeleOCR (API records)
- https://huggingface.co/xiaomi-research/Xiaomi-OCR-0
- https://huggingface.co/lightonai/LightOnOCR-3-4B, https://huggingface.co/lightonai/LightOnOCR-3-1B, https://huggingface.co/lightonai/LightOnOCR-3-0.8B
- https://huggingface.co/deepseek-ai/DeepSeek-OCR-2, https://huggingface.co/deepseek-ai/DeepSeek-OCR
- https://huggingface.co/ibm-granite/granite-docling-258M
- https://huggingface.co/allenai/olmOCR-2-7B-1025
- https://huggingface.co/zenosai/MonkeyOCRv2-B-Parsing, https://huggingface.co/echo840/MonkeyOCR-pro-3B
- https://huggingface.co/Logics-MLLM/Logics-Parsing-V3
- https://huggingface.co/nanonets/Nanonets-OCR2-3B
- https://huggingface.co/tencent/HunyuanOCR
- https://huggingface.co/api/models?author=datalab-to (Chandra and Surya licence tags)
- https://huggingface.co/Qwen/Qwen3.5-4B, https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct

Code and licence files:
- https://raw.githubusercontent.com/opendatalab/MinerU/master/LICENSE.md and https://raw.githubusercontent.com/opendatalab/MinerU/master/README.md
- https://raw.githubusercontent.com/opendatalab/mineru-vl-utils/main/README.md
- https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/LICENSE and `docs/version3.x/pipeline_usage/PaddleOCR-VL.en.md`
- https://raw.githubusercontent.com/zai-org/GLM-OCR/main/README.md
- https://raw.githubusercontent.com/caipeng328/TeleOCR/main/README.md (its `LICENSE` returns 404)
- https://raw.githubusercontent.com/deepseek-ai/DeepSeek-OCR-2/main/README.md
- https://raw.githubusercontent.com/Yuliang-Liu/MonkeyOCRv2/main/README.md

Papers (abstract pages only):
- https://arxiv.org/abs/2604.04771 (MinerU2.5-Pro), https://arxiv.org/abs/2606.03264 (PaddleOCR-VL-1.6), https://arxiv.org/abs/2612.04209 (PaddleOCR-VL-1.8), https://arxiv.org/abs/2608.12898 (TeleOCR), https://arxiv.org/abs/2601.14251 (LightOnOCR-2)

Caveats: the page text was summarised by a fetch tool, not read raw, so a few details (for example per-card benchmark
tables that are images) could not be read. Search results were used only to find repositories, never as licence
evidence.
