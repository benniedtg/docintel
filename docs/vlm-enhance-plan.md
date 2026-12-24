# VLM enhance plan: figure summaries and low-confidence re-reads

Status: SPEC rev 3.9 approved 2026-12-02. Implementation is in progress. Correction scope defaults follow the
measurements in [VLM enhancement benchmark](vlm-benchmark.md).

This plan takes two pieces out of later milestones and builds them now, on by default:
- **Figure summaries** (M2b step 5, "Figures"): every figure that isn't a logo, icon, signature or the like gets a
  description written by the VLM, and charts get their data as a table.
- **Low-confidence re-reads** (M6 route (a), "VLM re-check of the cropped region"): text blocks, tables and figures
  marked `confidence: low` are read again by the VLM from their image crop.

M2b's handwriting steps stay on hold. Each phase below is self-contained, as in `docs/m2b-plan.md`.

## Decisions (the user's, 2026-12-02)

| # | Question | Decision |
|---|---|---|
| D1 | Which model writes figure descriptions and re-reads blocks | Qwen3.5-4B on the `lexer-studio-models` Modal app, the VLM that already answers questions (M2c). It is separate from the parse models. No new model, GPU memory or licence |
| D2 | Figure summaries' default | On: `enhance.summarize_figures = true` |
| D3 | Low-confidence re-reads' default | On, for all three scopes: `enhance.correct = ["text", "table", "figure"]`. SPEC §5 M6 still applies: a scope ships only when its benchmark (Phase 2) shows a gain. A scope that loses stays off until it gains, and the report says so |
| D4 | Model server down, starting or slow | The parse waits for it. The preliminary result (text and layout) is readable meanwhile; the final result waits for the `vlm` pass. A result is never published partial because of the VLM. Amended 2026-12-02: when the server answers but a block's reply is too slow, or a chunk's guard runs out, the unread blocks keep their base reading and the result is published |

## Proposed rules (to confirm in Phase 1)

- **P1. What a text re-read may change.** A PDF's own text is exact. A block whose only weak signal is the layout
  model's confidence keeps its text. A text block is re-read only when its weak signal is the text itself:
  - the OCR score of its cells (scanned pages, bitmap regions);
  - or the page's native-text score (broken font encodings that give garbage characters).
- **P2. What a table re-read may change.** A table is re-read when its own check is weak (`table_check`: text read
  out of order or direction) or its OCR score is. The VLM writes the table as HTML. It replaces the block only when:
  - the HTML parses into a grid;
  - and its text agrees with the region's text (agreement at least `agree_min`, starting at 0.8, as in M2b).
  - Otherwise the block keeps TableFormer's table.
  - Tables too large for the context (8,192 tokens with the image) are skipped and stay `low`.
- **P3. Nothing replaced silently** (M2b's rule). A block the VLM changed or described carries a `vlm` record with:
  - `scope` (`figure`, `text` or `table`);
  - `model`, `revision`;
  - `before` (the content it replaced; for a figure, its caption);
  - `agreement` (for re-reads) and `mean_logprob`.
- **P4. Confidence after a re-read.** The re-read block's confidence is the lower of `exp(mean_logprob)` and the
  agreement. It becomes `high` only when that reaches `HIGH_CONFIDENCE` (0.8).
- **P5. Figures.** One JSON-schema request per figure gives:
  - `description` (one to three sentences);
  - `figure_text` (the text inside it);
  - `chart` (`{columns, rows}`) for charts when the `figure` scope is on, otherwise null.

  A described figure's block `content` is the description alone (the user's decision, 2026-12-02). Today it holds
  the caption, which is also its own block, so nothing is lost. `figure_text` and `chart` stay in their own fields.
  A figure that isn't described keeps its caption as `content`, as today:
  - logos, icons, bar codes, QR codes, signatures and stamps, which get `figure_class` only
    (DocumentFigureClassifier-v2.5, MIT, as in M2b);
  - any figure when `summarize_figures` is off.
- **P6. Result reuse.** The VLM's model and revision and the document's `enhance` setting join the identity a
  result is reused by (`worker.reusable`). A copy made with other settings is not reused.
- **P7. Privacy.** Crops go only to our own model server on Modal. Logs carry ids only, and tools print numbers
  only. The model server logs no requests (already checked in M2c).

## Phase 0: what is already there (found 2026-12-02)

- **VLM:** Qwen3.5-4B at a pinned revision behind `LEXER_STUDIO_VLM_URL` (`gpu/models_app.py`). `gpu/models.py`
  `chat(image_png, prompt, choice=, regex=, json_schema=, max_tokens=)` returns text, mean log-probability, finish
  reason and token counts.
- **Model server timings** (`docs/model-server.md` §4):
  - a restored start is ready 19–29 s after the first request;
  - a start that saves a snapshot takes 290–723 s;
  - a constrained reply takes 0.36–0.67 s;
  - the container stops a minute after its last request.
- **Confidence:** `parse/adapter.py` `_parse_confidence` takes the weakest of the layout confidence, the OCR score
  (or page native-text score) and, for tables, `table_check`. A block is `high` at 0.8 or more. It keeps only the
  minimum, so P1 needs the weakest part recorded too.
- **Figures:** `Picture` and `Chart` items become `Figure` blocks whose content is the caption. No classifier and no
  crops yet.
- **Phases:** an attempt can publish a `preliminary` result (text and layout) before its `final` one
  (`db.RESULT_FILES`). The `vlm` pass sits between them.
- **Passes:** `ProcessingPass.stage` is `primary | tables | ocr_fallback`; `vlm` is added.
- **Waiting:** `jobs.claim` already holds index jobs until a managed server is ready, with attempts unspent.
- **Low-confidence share** (local results, 3 two-page documents): 9 of 120 text blocks were `low`, all native text.
  Under P1 these keep their text.

## Phase 1: SPEC rev 3.9 (approval gate)

Write D1–D4 and P1–P7 into the SPEC:
- §2 rev note;
- §4 ParseResult: the `vlm` record, `description`, `figure_text`, `chart`, `figure_class`, the `vlm` stage;
- §5: a new "VLM enhance" section ahead of M2b. M2b step 5 and M6 route (a) point to it;
- §6: the figure classifier row;
- §7: the `enhance` setting (upload form field and parse body, like `retrieval`);
- §8: `documents.enhance jsonb`.

Also rewrite SPEC's "parsing never depends on the model server": from rev 3.9 every parse uses it unless a
document turns both switches off.

**Verification:** the user approves rev 3.9.

## Phase 2: benchmarks first

`tools/vlm_bench.py` measures each scope before and after, on public data only. It prints numbers only.
- **Tables:** RD-TableBench dev (already used by `tools/table_bench.py`). TEDS of the `low` tables, TableFormer
  against the VLM re-read. Also the share accepted under P2, and seconds per table.
- **Text:** the 12 public arXiv papers of `docs/symbol-benchmark.md`, each page rasterized so OCR reads it. The
  truth is each block's native text from the original PDF. CER and WER of the `low` OCR'd blocks, OCR against the
  re-read, plus seconds per block. The rate of re-reads that are worse than OCR is reported.
- **Figures:** the same papers' figures. Counts of described, skipped by class, and charts with data, plus seconds
  per figure. Descriptions of public CC BY papers may be read during development; none go into the repo.
- **Cost:** model-server seconds per document, cold and warm, at the A10's price.

Runs against `lexer-studio-models` (production app, read-only use, as `models-check` does) or a dev app.

**Verification:** a table of before and after per scope, recorded in `docs/vlm-benchmark.md`. A scope that loses
stays off (D3).

## Phase 3: figure classifier in the parse

- Download `DocumentFigureClassifier-v2.5` at a pinned commit into the artifacts directory: local, and baked into
  the GPU image (`gpu/parse_app.py`).
- Set `do_picture_classification=True` with `artifacts_path`, so nothing is fetched at run time.
- The adapter reads `item.meta.classification.get_main_prediction()` into `figure_class`.
- The adapter records which part of `_parse_confidence` was weakest (`layout`, `text`, `table`), for P1 and P2.
- `parse_version` changes, so Modal and the VPS deploy from one commit.

**Verification:**
- A generated chart fixture (reportlab bar chart) gets a chart label.
- Parse time on the GPU is measured on the benchmark papers, before and after.

## Phase 4: the `vlm` pass

- **Setting:** `documents.enhance`, by default `{"summarize_figures": true, "correct": ["text", "table", "figure"]}`.
  It is set with the upload and the parse request; a re-parse without a body keeps it.
- **Place:** in the worker's attempt, after the tables pass and before the final result is published. It reads the
  result and `normalized.pdf`, and renders each crop with pypdfium2 (scale 2, 15% padding).
- **Wake early:** when a parse job starts and its document has a switch on, the worker sends the server one cheap
  request, so the 19–29 s restore overlaps parsing.
- **Waiting (D4):**
  - 503 while the server starts: wait and retry, with the attempt unspent.
  - Unreachable or 5xx for `vlm_wait_s` (starting at 900 s, above the slowest measured start): the attempt ends
    with `model_server_unavailable` and retries like other failures. After `max_attempts` the job fails.
  - Never a partial result.
- **Requests:** concurrent, at most 16 (the server's `--max-num-seqs`).
- **Time:** `vlm_per_page_budget_s` joins the chunk guards (budget.py), fixed from Phase 2's seconds.
- **Off:** with both switches off, or without `LEXER_STUDIO_VLM_URL`, the pass doesn't run and the result is what it
  is today.
- `processing.passes[].stage` gains `vlm`.

**Verification:**
- Tests with `FakeModelServer`:
  - switches off: blocks identical to today, no request sent;
  - 503 then ready: the result is final and complete;
  - unreachable past `vlm_wait_s`: the attempt fails and retries, and no partial result is published.

## Phase 5: figure summaries and chart data

- One `models.chat` request per figure not skipped by class, with the P5 schema. `chart` is asked for only for a
  chart label and only with the `figure` scope on.
- Fill `description`, `figure_text`, `chart` and the `vlm` record. The block's `content` becomes the description
  (P5), so chunks, Markdown and search carry the summary. `before` keeps the caption.
- **Crop:** store `{attempt prefix}/figures/{block_id}.webp`. `image_url` is filled at read time. Serve it with
  `GET /v1/parse_results/{id}/blocks/{block_id}/image` (org-checked, `no-store`).

**Verification:**
- The chart fixture gets a description and chart rows.
- The crop is served, and it is purged with the attempt (`test_deletion`).

## Phase 6: text re-reads

- For each `low` text block whose weakest part is `text` (P1): one request with its crop.
  - The prompt asks for the exact text, with no corrections.
  - The OCR or native text goes in as context.
- Compute agreement and confidence (P4). Replace `content` and keep `before` (P3).
- Inline math: the re-read is plain text. A block that held `\(…\)` runs keeps them.

**Verification:**
- Unit tests on generated scanned fixtures: a misread word is fixed, and an agreeing re-read keeps the block's text.
- Phase 2's text numbers hold.

## Phase 7: table re-reads

- For each `low` table whose weakest part is `table` or `text` (P2): one request with its crop, asking for HTML
  with `rowspan`/`colspan` and the region's text as context.
- Parse the HTML into `cells` and check agreement. Accept it or keep TableFormer's table (P2).
- An accepted table is written as Markdown or HTML by the existing size rule.

**Verification:**
- Unit tests on a generated ruled table read sideways (today's known `low` case).
- Phase 2's TEDS numbers hold.

## Phase 8: search and Studio

- **Index:** `kind="figure"` entries citing the figure block. Their embed text is the heading path, caption,
  description, figure text, then chart rows as "Column: value" records (M2b Phase 6, step 5). The caption comes
  from the figure's caption block, now that `content` holds the description.
- **Studio:**
  - A figure's block shows its summary (its `content`), without its crop, text or chart table (the user's decision,
    2026-12-02).
  - A re-read block shows a "Read by VLM" badge and its `before` text on demand.
  - The configuration panel has no enhancement switches: it is always on (the user's decision, 2026-12-02).
  - The low-confidence filter shows what stayed `low`.

**Verification:** `pnpm lint` and `pnpm build` pass. In the in-app browser, on generated fixtures and a public
paper, figures, badges and a figure search hit work.

## Phase 9: rollout

1. Run the full suite in the background.
2. Deploy `lexer-studio-parse` (classifier) and the VPS from one commit, and check that the `parse_version` values
   match.
3. Re-parse the attention paper. Print numbers only: figures described, blocks re-read, tables replaced, seconds
   of the `vlm` pass, and model-server seconds.

## Cost and speed (estimates, fixed in Phase 2)

- **Model server per document when idle:** restore (19–29 s), the pass, then a minute before it stops. That is
  about 1.5–2 A10-minutes, roughly $0.04–0.05 at $1.55/h. Back-to-back parses share one start.
- **Figures:** about 0.5 s each, 16 at a time, so a 10-figure paper adds a few seconds once the server is up.
- **Tables:** HTML replies are long (1,000–2,000 tokens), so 10–30 s per re-read table. Only `low` tables are
  re-read.
- **Text:** a block re-read takes about 1–2 s.

## Order

Phase 1 comes first. Then 2 and 3 can run in parallel. Then 4, then 5, 6 and 7 in any order, then 8 and 9.

## Rules that apply throughout

- The reference vendor is never named in the repo.
- No hosted model sees document content: only our own server on Modal.
- Real documents stay outside the repo. Tools print numbers only, and logs carry ids only.
- Modal and the VPS deploy from one commit.
- The user commits. VPS changes need the user's OK.
