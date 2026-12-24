# M3 plan: extract fields with evidence

Status: draft 2026-12-03, revised the same day: the review's fixes, a backend trial before Studio (Phase 8),
measurement moved ahead of the job and API (Phase 6), and a two-tier golden set with real accounting, legal and arXiv
documents (D12, Phase 2; the user's choice). Approved 2026-12-03: D1–D12 as recommended below. Phases 0–5 are
done: SPEC.md rev 4.0 holds the M3 detail (§5 "M3", and §1, §3, §7–§11), Phase 2 built the golden set and the
scorer, Phase 3 the schema compiler, groups, reply schemas and results, Phase 4 the document view and context, and
Phase 5 extraction and verification (2026-12-04, results under each phase). Phase 6 is next.

Data-schema refinement requested 2026-12-04: D4 and the Data schema section below replace the earlier rule that
ignored `required`. Phase 3 adds the shared schema compiler, Pydantic input, size accounting and validation;
the completed golden set and scorer remain as recorded in Phase 2. SPEC.md rev 4.1 carries the same contract.

Sources:
- research of 2026-12-03 on extraction APIs, condensed in §0.1–§0.3: LlamaExtract (LlamaIndex), the reference
  vendor's extract and its agent mode, Extend, Azure Content Understanding, LandingAI ADE, Google's LangExtract, and
  the ExtractBench papers;
- SPEC.md rev 3.9: §1, §3, §4 (ParseResult), §5 "M2c", "M3" and "M4", §6, §7, §8 and §10;
- `docs/m2c-eval.md`: the measured token ratio and what grounded answers taught (§0.4);
- `docs/field-eval-plan.md` (on hold): the real documents, licences, label method and rules that Tier B reuses (D12);
- `docs/golden-dataset-prompt.md`: how a golden set is versioned, tagged and grown from failures;
- the code at `b7cd8fe` (§0.4).

Each phase below is self-contained: a fresh session can run it from this file alone.

## Why M3

- M2c answers one question from a document. M3 fills a whole schema: many typed fields at once, stored as a result
  that a program can read.
- SPEC already fixes the outline (§5 "M3"): a JSON Schema goes in; each field comes back with a value, the blocks and
  quotes it came from, and a status of `verified`, `unverified` or `not_found`. The model is Qwen3.5-4B on the model
  server, with constrained JSON output.
- This plan fills in what SPEC leaves open: the contract, long documents in an 8,192-token context, how a value is
  checked, what confidence means, and how extractions follow re-parses. It also proposes what Lexer Studio can do that
  extraction vendors don't, because it owns the parse (§"Where Lexer Studio goes further").

## Phase 0: research (done 2026-12-03)

### 0.1 How extraction products work

| | LlamaExtract (v2) | Reference vendor (current extract, agent mode) |
|---|---|---|
| Input | a file, or a finished parse job (`pjb-…`), which skips the parse charge | a file, or the id of a finished parse; several parses in one call |
| Schema | JSON Schema subset; root must be an object; nesting ≤ 7; 5,000 properties; no defaults or format keywords | JSON Schema 2020-12 with keywords sorted into *enforced* (type, enum, required, pattern, bounds, `$ref`…), *best effort* (description, format, const…) and *ignored* (default…); about 50 fields advised |
| Missing values | `required` controls presence, nullability is separate; omitted `required` makes every property required (confirmed by the configuration guide supplied 2026-12-04) | every declared field is returned: null for scalars, `[]` for arrays |
| Grounding | per field: page, `matching_text`, bounding boxes (`cite_sources`, `advanced_citations`) | per field and per array-item field: block type, text, bbox, page, the parent block; found by a separate citation model |
| Confidence | per field, 0–1, method not documented (`confidence_scores`) | `high`/`low` plus `parse_confidence` and `extract_confidence` |
| Long documents | page context window, `target_pages`; v1 had `PER_PAGE` and `PER_TABLE_ROW` targets, now deprecated | old: overlapping page segments for arrays, merged and deduplicated by content; now an agent mode, a loop that checks its result against rules from the prompt ("line items sum to the total") until they pass |
| Tiers | `cost_effective`, `agentic` (default), `agentic_plus` with `effort: max`, `turbo` (no parse) | default, agent mode, a latency option (2× cost); an option adds page images |
| Around it | schema generation from a prompt or a sample file, schema validation endpoint, saved configurations, version pinning, a review API (approve, reject, change fields), webhooks | schema suggestions (proposes changes, asks questions), classify before extract, model version pins |

The other products add one idea each:
- **Extend:** a review agent scores every field and array item 1–5 against user rules; a broken "critical" rule
  forces a 1. Its newer processors drop token logprobs as the confidence signal and lean on OCR confidence and the
  review agent. Large arrays use multiple passes over the document with overlap.
- **Azure Content Understanding:** per-field grounding and confidence are opt-in (`estimateFieldSourceAndConfidence`).
  Its guidance: set acceptance thresholds per field, since score distributions differ by field type, and recalibrate
  them whenever the model changes.
- **LandingAI ADE:** extraction runs on the parse's Markdown and grounds each value by a character span and chunk
  reference ids back into the parse.
- **LangExtract (Google, Apache-2.0):** every extraction maps to exact character offsets in the source; a value it
  cannot find in the text gets no offsets. Long texts are chunked, run in parallel, and run in several passes for
  recall.

### 0.2 What they share, and where they stop

Shared:
1. **Parse first.** The reference vendor states that Extract "can only return what Parse sees"; LlamaExtract and
   LandingAI extract from the parse output too.
2. **Parse once, extract many.** Each accepts a finished parse, so several schemas run on one parse.
3. **Descriptions are the main lever.** Field names act as search hints, descriptions say where a value sits, enums
   force canonical values, nesting stays shallow, and derived values (sums) are computed in code, not by the model.
4. **Missing-value behavior is explicit.** Required keys, optional keys and nullable values must be distinguished;
   the supplied configuration guide documents their separate meanings.
5. **Arrays need their own strategy** (segments with overlap, then a verify loop).

Where they stop, which is where Lexer Studio can go further:
- **Citations are found after the fact**, by a second model or by matching text. Empty citations mean "inferred or
  not localized". LangExtract aligns each extraction to exact positions in its source, but its extractions are
  verbatim spans. None checks a typed value (a number, a date) against the text it cites.
- **Confidence is a model's opinion** (logprobs, a reported score, a review agent). The reference vendor splits parse
  from extract confidence, and Extend reports OCR confidence beside its review score, but none says which side made a
  field low.
- **"Debug the parse first"** is left to the user. No product says whether a miss came from the parser or the
  extractor.
- **Grounding stops at a block or a text span** in a PDF. None cites a table cell there (the reference vendor's
  spreadsheet citations give a row and column).

### 0.3 Evaluation data

- **ExtractBench** (Contextual AI, arXiv 2602.12247): 35 PDFs with JSON Schemas and human labels. Accuracy falls as
  schemas grow, to 0% valid output on a 369-field schema for every model tested. Licence to check.
  **ExtractBench Pro** (arXiv 2611.33791) targets the long tail: document rules, calculations, visual elements.
- **VRDU** (Google, KDD 2023): registration forms and ad-buy forms, with a type-aware matching scorer. Released under
  "a Creative Commons licence"; the variant is to check. Its registration forms are US government filings, which are
  public domain, a question D12 leaves until VRDU is wanted.
- **CORD** (receipts): licence to check.
- `docs/field-eval-plan.md` (on hold) found no openly licensed real invoices, contracts or filled forms; generated
  fixtures are their only cover. It did find real documents in three fields, each with a structured version to label
  from: accounting (CC BY 3.0 AU or CC BY 4.0; `.docx`, `.xlsx`), legal (CC BY 4.0; `.docx`) and 12 arXiv papers
  already on disk (`~/datasets/arxiv-symbols`: CC BY 4.0 or CC0, LaTeX sources, and `meta/chosen.json` with each
  id, subject, year and licence). They become Tier B of the golden set (D12). Nothing for the first two is downloaded
  yet.
- Licence rule (SPEC §6, field-eval F1): CC BY, CC BY-SA or CC0; no non-commercial sets.

### 0.4 What Lexer Studio already has

- **ParseResult** (SPEC §4): block ids (`p1-b3`), types including `Key Value` and `Checkbox`, boxes,
  `parse_confidence`, `weakest_source`, `text_source`; table `cells` with their boxes; and a reserved
  `granular_confidence.extract_confidence` (`schema.py:31`).
- **M2c's quote check** (`retrieval/answer.py`): `normalize`, `match` (exact, then rapidfuzz `partial_ratio` ≥ 90),
  `pieces` (quotes with an ellipsis), `_find` (a quote not in its cited passage is looked for in the others),
  `_locate`, and `_rows`, which narrows an exact quote in a table to its *row*, with all that row's cells; it never
  picks a single cell. SPEC already says M3 uses M2c's status names.
- **Search** (`retrieval/search.run`): hybrid search over a chunk set, with table-row entries. Index jobs
  (`retrieval/indexing.py`) wait, attempts unspent, for the managed model server (`jobs.py:66`); `indexing._index`
  takes an index job and skips documents whose retrieval is off. Since 2026-11-19 `ask` always searches, even when
  the whole document would fit (`WHOLE_DOC_CHARS = 0`, the user's choice).
- **Model client** (`gpu/models.chat`): temperature 0, thinking off, vLLM structured outputs; it returns the mean
  logprob only, not per-token logprobs.
- **Model server** (`gpu/models_app.py:113`): Qwen3.5-4B on vLLM 0.32.0, with `--max-model-len 8192` and
  `--max-num-seqs 16`, on half the GPU, shared with `ask` and the enhance pass. vLLM 0.32 enforces `maxItems` and
  `maxLength`, nested too (`docs/m2c-eval.md`). M2c measured prompt tokens at 0.254 per character plus 362, and up to
  0.47 per character for table text (`docs/m2c-eval.md`, `WHOLE_DOC_CHARS`). After the instructions, the field list
  and a reply of about 1,000 tokens, 8,192 tokens leave room for about 25,000 characters of prose, or about 13,000 of
  tables.
- **Worker** (`worker.py:179`, `jobs.claim`): one job at a time, the oldest runnable job of any kind; compose runs one
  worker (`compose.yaml:54`). Every worker starts the converter (the parse models), whatever it runs. An index job
  queued behind a long parse waits for it today, and an extract job would too.
- **Storage and deletion:** everything under a document's prefix (`storage.doc_key`) is fenced and purged when the
  document is deleted.
- **What answers taught** (`docs/m2c-eval.md`, Phase 9):
  - verified is not right: in whole-document context, the ledger's unanswerable question got an answer quoting a
    real, unrelated table row, and it verified;
  - table quotes: the model quoted whole tables, or rebuilt a header row with one data row, and the citation failed;
  - wrong passage number: a real quote cited from the wrong passage, found by looking in the others;
  - search context beat the whole document on both fixtures, so "send everything when it fits" is not obviously
    better for this model.
- **Database changes** go through `db.py` (`create_all` plus `_ADDED_COLUMNS`); there is no Alembic yet.
- **Eval tools** that trace each miss to a stage: `tools/eval_search.py`, `tools/eval_ask.py`. `eval_search.py` drops
  every table of its database and refuses anything but an `_eval` database; a harness must set that URL before it
  imports anything from lexer_studio.

## What to build

### The core

1. **Schema in, job out:** `POST /v1/extract` takes a document (or a pinned final parse result), a JSON Schema and
   optional instructions, and returns a job. It can be called right after upload: the job waits for the final parse.
   The result gives each field a value, evidence (block, quote, box), a status and a confidence.
2. **Parse once, extract many:** an extraction reads one immutable final parse result and never re-parses.
3. **A schema subset with clear rules:** each keyword is enforced, normalized from the shapes Pydantic and Zod
   write, descriptive, or rejected with its path. Every field has status and evidence metadata; optional result
   keys and nullable values follow the Data schema contract below.
4. **Long documents within the 8K context.**
5. **Studio:** write a schema, run it, click a field to see its evidence on the page.

### Where Lexer Studio goes further

Each item uses something only the owner of the parse has.

- **N1. Checked by code, not by the model.** The model writes its block id and quote *before* the value (field order
  in the constrained JSON, as M2c does). The id is constrained to the ids in the prompt, table rows' ids included
  (N2), so it can't be invented. The server then checks two things:
  1. the quote is in the cited block or row (M2c's `match`; a quote found in another block of the prompt moves its
     citation there, as `_find` does);
  2. the value can be read from the quote: a number parsed from "1,234.50" or "(1,234)", a date read from "3 March
     2026", a string found in it (in the cited block, for a string longer than a quote may be), a checkbox state from
     ☒ or ☐.

  A real quote that doesn't hold the value is `unverified`: this catches the model reading the right line and
  writing the wrong number. No check catches the wrong line: a subtotal quoted as the total verifies, as a real but
  unrelated row did in M2c. So `verified` means "copied faithfully from the document where it is cited", not "the
  right field". The eval measures wrong-field picks on purpose-built decoys (D12).
- **N2. Cell-precise evidence.** Each table row gets its own id in the prompt (`p3-b2.r4`: row 4 of block `p3-b2`,
  numbered as in `cells`), and those ids join the allowed ids, so the model cites one row instead of quoting a whole
  table (M2c's failure). The server then picks the cell in that row that holds the value, with the value normalizers,
  so the evidence is one cell: row, column and box. This is new code: M2c's `_rows` stops at the row. The row ids also
  give M4 its starting point. Word-level boxes inside a text block, from the PDF's characters, are a Phase 10
  candidate.
- **N3. Confidence that names its weak side.** `granular_confidence` holds the parse side (the cited block's
  `parse_confidence`, `weakest_source`, `text_source`) and the extract side (match kind, value check, and the
  probability of the model's choices). `confidence: high` needs both (D7). The field says which side is weak, so the
  fix is clear: re-parse with enhancement for the parse side, reword the description for the extract side. Thresholds
  are calibrated per field type on the eval set (Azure's advice), and each probability signal is kept only if it
  predicts errors there (Extend dropped logprobs).
- **N4. "What the model saw."** Each field records the blocks that were in its prompt. Studio shows them for a
  `not_found` field, so the user sees at once whether the parse holds the value. The eval traces every miss to
  parse, context, extraction or verification: it answers "the parser or the extractor?", which every vendor leaves
  to the user.
- **N5. Structure-aware context.** Blocks are sent as `[p1-b3] Key Value: Invoice No: INV-001`: the block type hints
  where a value sits. Tables are sent one row per line, each with its row id, header row first; a page header or
  footer repeated on every page is sent once; figure text the VLM wrote is marked as not the document's own (rev 3.9
  rule). Smaller prompts fit more document in 8K.
- **N6. A repair pass driven by the verifier.** A field that fails N1 is asked once more, alone, with its cited
  block's real text and the reason ("the quote is not in block p2-b7", "the quote does not hold 1,250.00"). One retry
  at most. The hint invites the model to change the value to fit the quote, which then verifies even when the line is
  wrong, so a repaired field is never `high`, and Phase 6 measures repaired fields' precision on its own. It ships
  only if that precision holds and the eval gains. This is a small, deterministic version of the agent loops above;
  rules across fields (line items sum to the total) belong to M4, where they matter.
- **N7. Schemas drafted from the parse** (Phase 10, optional). Key Value labels, checkboxes and section headings
  already name a document's fields. A draft schema built from them comes with evidence for every proposed field.
- **N8. Extractions follow the parse.** An extraction's identity is (parse result, schema hash, instructions hash,
  model@revision, extractor version): the same request returns the stored or running extraction. A newer final parse
  (a re-parse, a finished enhancement) marks older extractions `stale`, and Studio offers to re-run them.

### Not in M3

- Arrays and tables: line items, continued tables, sums across fields (M4).
- Several documents in one extraction; classify and split (M5).
- Review queue and corrections; a VLM re-check of a low-confidence field on its crop (M6 routes).
- Extraction without a schema; a saved schema library; webhooks; speed or quality tiers.

## Decisions (approved 2026-12-03)

All twelve were approved as recommended. The review changed D3, D4, D5, D6, D7, D9 and D12 before approval.
D4's presence/nullability contract and the related validation/editor steps are refined by the user's schema-feature
request of 2026-12-04; completed Phase 2 work is retained.

- **D1. Scope.** M3 takes scalar leaves (string, number, integer, boolean, date, enum) inside objects nested at most
  3 deep. A schema with an array is rejected (`400 unsupported_schema`, naming M4). Field paths are dotted
  (`buyer.name`) so M4 adds `line_items[0].amount` without changing the contract.
  *Alternative:* bring M4's arrays into M3, since most invoices need line items. Recommended against: arrays need
  their own strategy (segments, merge, deduplication, stitching), and scalars are where the checking machinery is
  proven first.
- **D2. Routes.** As SPEC §7 has them, plus a list:
  - `POST /v1/extract` `{document_id | parse_result_id, schema, instructions?, force?}` → `202 {extraction, job}`;
  - `GET /v1/extractions/{id}`: status, result and fields (below);
  - `GET /v1/documents/{id}/extractions`: newest first, cursor pagination, no values.
  - `POST /v1/extract/validate-schema` `{schema}`: shared compiler, normalized schema, size counts and warnings;
    no extraction, model-server demand or document read.

  It is a job (kind `extract`), not a synchronous call like `ask`: a long document takes several model calls.
- **D3. Which parse.** The document's latest *final* parse result, or the one pinned by `parse_result_id`
  (`409 not_final` when it names a preliminary one). When the document has no final result yet, the request is still
  accepted, and the job waits for one. The wait is a condition on claiming the job, as the model-server wait is
  (`jobs.py:66`), never a wait inside a running job, which would hold the only worker the parse needs. A client can
  upload and ask for an extraction at once. If the parse fails, the extraction fails with `parse_failed`.
  *Before the review:* `409 not_parsed`. With enhancement on by default, every new upload would hit it, and clients
  would poll twice.
- **D4. Data schema** (refined 2026-12-04). The schema defines the requested output, and descriptions actively steer
  extraction. Root is a non-null object. `required` controls key presence; a null branch controls allowed null values.
  An omitted `required` means all properties are required, following the supplied extraction guide rather than
  standard JSON Schema's default. `required: []` makes all properties optional.
  - Enforced: `type`, `properties`, `required`, `enum`, `additionalProperties: false`, and `format: "date"`.
  - Normalized: nullable type pairs or `anyOf` with one concrete branch and null; local non-recursive `$ref`s to
    `#/$defs/…`; omitted `additionalProperties` becomes false. Explicit true or a schema there is rejected.
  - Descriptive: field names, `title`, `description`, `examples`; these guide the model, not a validation guarantee.
  - Metadata only: `default`, `$schema`, `$comment`. Defaults are never inserted into extraction results; a non-null
    default gets a warning that it is for explicit client post-processing, while `default: null`, which Pydantic
    writes on every optional field, is silent. Missing numbers and booleans never become 0 or false.
  - Limits: 100 expanded scalar leaves, 300 expanded properties, 3 object levels (root = 1), 24,000 characters of
    combined expanded string content, 1,000 characters per description, 32,768 UTF-8 bytes of the schema as compact
    JSON, 2,000 characters of instructions. These are initial Lexer Studio limits to measure in Phase 6, not the other
    vendor's larger limits or a promise that 100 fields fit in one model call.
  - Unknown keywords and malformed schemas return `400 invalid_schema` with JSON Pointer paths and keyword/reason;
    arrays return `400 unsupported_schema` until M4. The full rules and examples are in Data schema below.
- **D5. Long documents.** Strategy `auto`:
  - `document`: the whole document view fits the budget B, and every group reads it.
  - `search`: otherwise, each field gets its own search, with its name and description as the query (one query for a
    whole group blurs it). A group reads the union of its fields' hits, best first, up to B, put back in reading
    order.
  - When the document has no chunk set, the extract job builds one at the default size, inline: it calls the indexing
    code itself. Queuing an index job and waiting for it would deadlock a single worker. This stores the document's
    chunks in Postgres even when its retrieval setting is off.
  - Phase 6 sets B and decides whether `document` is used at all (`ask` always searches, §0.4). A `windows` pass over
    the whole document for fields still `not_found` after search is measured there too, and kept only if it gains.

  *Alternatives:* require retrieval to be on (`409 retrieval_disabled` for a long document without it: no surprise
  storage, one more step for the user), or scan page windows for every document (no index, but the calls grow with
  page count: about 90 for 200 pages).
- **D6. Verification and status.** Per field:
  - `verified`: at least one evidence item passes N1: the quote is in the cited block or row, and the value can be
    read from it. It means "copied faithfully from where it is cited", not "the right field" (N1).
  - `unverified`: a value whose evidence fails; returned in `fields` with its status, never in `result` (contract
    below).
  - `not_found`: null value.
  - `error`: its group's reply was cut off or invalid. The other groups are kept, and the extraction is `partial`.

  Types whose value can't be read back from a quote (an enum written in other words, a yes/no answered from prose
  rather than a checkbox) need the quote check only, and record `value_check: "n/a"`.
- **D7. Confidence.** `high` only when all of these hold:
  - the field is verified with `value_check: "match"` (not `n/a`, and not a date that reads two ways, such as
    03/04/2026);
  - every cited block is `high`;
  - the repair pass didn't answer it;
  - `extract_confidence` reaches its type's threshold.

  `extract_confidence` is measured from two signals: the probability of the model's choice of block or row, where its
  real doubt sits, and the probability of the value's tokens. The value comes right after the quote, so it is mostly
  copied and scores near 1 even from the wrong line. Both need per-token logprobs from `models.chat`. Phase 6 keeps a
  signal only if it predicts errors on the eval set; otherwise `high` rests on the rules above.
  Studio may display an available `extract_confidence` as a 0–100% **extraction confidence score**, with the parse
  score shown separately. Token probabilities do not establish the probability that a field is correct. Only
  calibration against independently labelled values can support that interpretation; otherwise the UI explains
  that this is a confidence score. A discarded or unavailable numeric signal is null and displays "Not scored",
  never an invented percentage. The user's slider sets a display/review threshold, separate from D7's measured
  per-type rules; it changes neither scores nor verification status.
- **D8. Storage, deletion and logs.** A row in `extractions` holds ids, status, hashes, model and counts. The values
  and evidence go to `result.json` under the document's prefix (`storage.doc_key(…, "extractions/{id}")`), which
  deletion already fences and purges. The rows are purged with the document. The schema is stored with the row (it
  can describe private matters, so it is deleted with it), including submitted/normalized versions, compiler version
  and size summary. Logs carry ids, counts, tokens and seconds, never a value,
  quote, schema text or instruction.
- **D9. Reuse and staleness** (N8). The identity hash returns an existing extraction that succeeded or is still
  queued or running, so the same request never starts a second job; `force: true` re-runs. `stale` is computed at
  read time: the document has a newer final parse result. Schema identity includes effective required/nullability
  rules, field descriptions and the compiler version (`COMPILER_VERSION`, Phase 3a), so old contracts cannot satisfy
  new requests.
- **D10. Model.** Qwen3.5-4B, thinking off, temperature 0, as SPEC §6 says. Phase 6 measures a longer context
  (16,384 or 32,768 tokens) on the A10's half share; the change goes in only if `ask` doesn't regress. Qwen3.5-9B in
  FP8 only where the eval shows the 4B falls short.
- **D11. Studio.** An Extract panel per document: a Data schema editor with editable examples, JSON syntax checks
  and debounced server validation, required/nullable indicators, size counts and path-specific errors. It also has
  Run and two result views of the same stored extraction: **Results**, a readable schema-driven field table/form
  (value, status, confidence), and **JSON**, a formatted preview with copy/download. JSON defaults to the typed
  `result`; a Full response option includes field confidence, status and evidence. Results also shows values that
  need review, while `result` retains the verified-only contract. Clicking a field highlights its evidence, and
  `not_found` exposes "what the model saw". A confidence threshold slider (for example 80%) reports fields below
  the threshold and unscored fields, with All fields / Below threshold filters; missing, unverified and error fields
  remain accessible in Needs review regardless of their score. Schema validity issues stay visible with the result.
  Earlier runs' schemas can be reused; there is no saved schema library in M3.
- **D12. Golden set and targets** (two tiers, the user's choice of 2026-12-03). The set is built before the
  extractor (Phase 2), so every phase is measured from its first run. It is versioned: runs are compared only on one
  pinned version, and an item is retired with a reason, never rewritten. It grows from failures: every miss found in
  Phase 8 or later becomes an item.
  - **Tier A, generated (the gate):** business documents that no open licence covers: invoices, a purchase order, a
    registration form with checkboxes, a letter, a contract, an annual report's cover page. It controls what real
    documents can't: decoys, absent fields, dates that read two ways, long strings, needles in the 200-page haystack.
    About 500 present and 200 absent fields; it runs in minutes and carries the targets.
  - **Tier B, real (the full tier):** accounting, legal and arXiv documents from `docs/field-eval-plan.md`, single
    values only, labelled from each document's structured version, never from our parser. About 200 labelled values
    and 50 absent fields, split into dev and holdout halves by document, reported per field. Its decoys come with the
    documents: last year's column, several dates on one front page, baseline rows. Its targets are set after the
    first measurement. Approving D12 approves that plan's F2 (a download list the user approves first), F3 (labels)
    and F7 (rules) for this use; its other decisions stay on hold.
  - Provisional targets, on Tier A: copy errors (a verified value its cited text doesn't hold, which N1 should make
    rare) under 1% of verified fields, and at most 2% of absent fields given a value.
  - Wrong-field picks (a decoy cited, such as the subtotal for the total) are reported on their own, for both tiers.
    No check catches them, so their rate is a property of the model and the descriptions, and their target is set
    after the first measurement.
  - Size: Tier A's 500 present and 200 absent fields measure a rate near 1–2% within about ±1 to ±2 points (95%).
  - Arrays (line items, authors, amendments) are labelled later for M4, from the same structured versions.
  - Other public sets (VRDU, ExtractBench, CORD) are optional and later, after their licence check. VRDU's forms are
    US government filings, which are public domain; SPEC §6's rule (CC BY, CC BY-SA, CC0) leaves them out unless the
    user adds public domain. That is decided only if VRDU is wanted.

## Data schema

The `schema` in an extraction request is the output contract: field names become JSON keys, types constrain their
values, and descriptions tell the model which fact to select. Parse still supplies the content and geometry;
schema validation never reparses a document. Keep the existing request name `schema`; `data_schema` in the supplied
guide describes the same concept, not a second Lexer Studio request parameter.

### Field design and supported subset

- Use stable names such as `invoice_number`, with descriptions that distinguish an invoice from a purchase order,
  the supplier from the customer, or this year's total from last year's. State the metric, period, units, format
  or an example when needed. Descriptions, examples and custom titles are included in the extraction prompt; a
  title that only repeats its key (Pydantic writes one on every field, such as "Invoice Number") is dropped.
- Root must be `type: "object"`. M3 permits nested objects with string, number, integer, boolean and enum leaves;
  a date is `type: "string", format: "date"`. Only this format is validated; other formatting instructions belong
  in descriptions and explicit post-processing. Empty objects with no scalar descendants are rejected.
- Accept `type: [T, "null"]` or `anyOf: [{...T...}, {"type": "null"}]` as nullable. T may be an M3 scalar or nested
  object; nullable objects keep `properties`. Root stays non-null. Unions of unrelated types, arbitrary combinators,
  recursive/external references and other unsupported keywords return an error, not an ignored constraint.
- Expand local `$ref`s at every use, including repeated uses. Preserve field-level description/title overrides;
  reject conflicting structural siblings rather than guessing how to merge them. Cycles are errors.
- Enum members must match their declared scalar type. Include null when a nullable enum should allow it;
  effective nullability must satisfy both type and enum constraints. When normalizing `anyOf`, preserve whether
  the enum belongs only to the concrete branch or constrains the whole union.
  JSON booleans do not satisfy integer/number fields. Reject duplicate property keys, unknown names in `required`,
  malformed nullable branches and conflicting constraints before any model call.
- Objects are closed: omit `additionalProperties` or set it to false. Property names remain literal JSON keys;
  validation errors use escaped JSON Pointers. The compiler must retain path segments internally so dotted aliases
  cannot collide with nested fields when writing the existing `fields` map; reject colliding output paths.
- M4 adds variable-length arrays, including arrays of objects, with the same nullable/presence rules. Arrays never
  form the root. In M3, even an array nested in a supported object gets `400 unsupported_schema` naming its path.

### Required and optional are separate from nullable

At each object, `required` is the list of properties that must be present. Explicit `required: []` makes all of
that object's properties optional. For this extraction configuration, omitting `required` makes all properties
required for convenience; the compiler expands that default and the editor explains its difference from standard
JSON Schema. Prefer explicit lists. Optional means a key may be omitted; nullable means its value may be null.

| Property | May omit the key? | May return null? |
|---|---|---|
| Required, non-nullable | No | No |
| Required, nullable | No | Yes |
| Optional, non-nullable | Yes | No |
| Optional, nullable | Yes | Yes |

This example uses all four cases:

```json
{
  "type": "object",
  "properties": {
    "invoice_number": {
      "type": "string",
      "description": "The invoice identifier, not the purchase order number."
    },
    "total_amount": {
      "type": ["number", "null"],
      "description": "Final payable total including tax, as printed; null when absent."
    },
    "purchase_order": {
      "type": "string",
      "description": "An explicitly printed purchase order reference."
    },
    "start_date": {
      "anyOf": [{"type": "string", "format": "date"}, {"type": "null"}],
      "description": "Explicit service start date in YYYY-MM-DD; null when absent."
    }
  },
  "required": ["invoice_number", "total_amount"],
  "additionalProperties": false
}
```

Every leaf always appears in `fields`, including its candidate value, status and evidence. Assemble `result`
recursively from verified values only:

- Keep verified values, including genuine 0 and false.
- For a leaf without a verified value, return null when its schema allows null; omit an optional non-nullable key.
  A required non-nullable leaf gets a null diagnostic placeholder and `missing_required_value`; never invent a value
  or remove its required key. That result deliberately fails validation (`schema_valid: false`).
- If an object has verified descendants, assemble it under the same rules. With none, return null if the object is
  nullable, omit it if optional/non-nullable, or assemble the required non-nullable object. Child requirements are
  conditional on that parent object being present and non-null.
- Validate the assembled result against the normalized input schema. Return `schema_valid` and `schema_issues`
  (JSON Pointer, keyword, code, message) separately from field grounding and the job's execution status. A
  schema-valid nullable miss is still `not_found`; schema validity does not establish extraction accuracy.

This refines the old all-keys/null result contract without hiding any field's status. Existing golden labels
remain valid: their `fields`/`absent` targets do not depend on which optional keys are emitted in `result`.

`default` is accepted as Pydantic metadata. A non-null default gets a `default_not_applied` warning; `default: null`,
which Pydantic writes on every optional field, is silent. A default is never inserted into result values, evidence
or the model prompt as an answer. A caller may apply defaults after inspecting the extraction,
outside the cited result. Missing booleans/integers should generally be nullable rather than default false/0.

### Python input through Pydantic

The Python schema entry point accepts a JSON Schema dict or a Pydantic v2 `BaseModel` class, converted with
`model_json_schema(mode="validation")`. The model adapter materializes every object's required list, including
`required: []` where Pydantic omits it because all properties are optional; it does this before applying Lexer Studio's
raw-JSON required-all convenience rule. HTTP accepts JSON, not Python source or a class. For direct Pydantic/Zod
JSON exports, callers must likewise make each object's required list explicit. Otherwise an omitted list means
required-all to Extract, even if the exporting library originally meant optional-all.
In-process callers (tools, tests) use `schema_from_model(InvoiceFields)` for a safe export when object/definition
required lists would be omitted; HTTP clients, who don't install lexer_studio, copy the same short adapter from the docs
or Studio.
No separate general-purpose SDK is needed for M3. The shared compiler handles emitted `$defs`, local references,
nullable `anyOf`, field titles, required lists and default metadata; Zod-generated JSON uses the same compiler.

```python
from datetime import date
from pydantic import BaseModel, Field

class InvoiceFields(BaseModel):
    invoice_number: str = Field(description="Invoice identifier, not the purchase order number.")
    total_amount: float | None = Field(description="Final payable total including tax, or null if absent.")
    start_date: date | None = Field(default=None, description="Explicit service start date; null if absent.")
    paid: bool | None = Field(default=None, description="Explicit payment state; null if the document is silent.")

schema = InvoiceFields.model_json_schema(mode="validation")
```

Here `total_amount` is required and nullable; `start_date` and `paid` are optional and nullable. A union with None
alone does not make a Pydantic field optional: a default such as None does. The compiler never instantiates this
model to fill missing evidence with Python defaults. Include this distinction in the Python example and editor help.

### Schema size and validation

Keep submission size separate from output volume and each inference prompt's token budget. Count on the normalized
schema, after local reference expansion and before grouping:

- `leaf_fields`: scalar leaves only; objects do not count themselves. An address with city and postcode is 2.
- `properties`: every property occurrence, object or scalar. Three uses of a 10-leaf definition count 30 leaves;
  definitions do not discount repeated occurrences. Apply expansion limits as the tree is traversed, before it
  can grow without bound.
- `object_depth`: root = 1. Nullable wrappers do not add levels. Count the expanded structure, not `$defs` layout.
- `string_characters`: Unicode characters in all expanded keys and string values, including names, descriptions,
  titles, examples and enum members. `raw_schema_bytes`: UTF-8 bytes of the submitted schema before expansion,
  serialized as compact JSON whether it came as a Python dict or over HTTP, so indentation doesn't count. These are
  distinct units.

| Limit | Supplied guide | Initial Lexer Studio M3 |
|---|---|---|
| Scalar leaf fields | Up to 3,200 in the named tiers/versions | 100 |
| Total properties | 5,000 | 300 expanded occurrences |
| Nesting | 7; recommends 3–4 | 3 object levels, root included |
| Combined string content | 120,000 characters | 24,000 expanded characters |
| Raw schema | 150,000 characters | 32,768 UTF-8 bytes |
| Each description | No separate limit stated in the supplied text | 1,000 characters |

The guide's limits are a reference, not Lexer Studio performance claims. Grouping partitions accepted schemas for the
8K model but does not waive document-level limits. Include names/descriptions and the reply schema in budgeting.
Phase 6 measures group size and these initial limits before they are advertised as capacity guarantees.

For M4's future size accounting, an array's item schema counts once, independent of the number of returned rows:
40 line items × 5 columns count as 5 schema leaves. Thirty top-level scalars plus ten table columns count as 40.
This counting rule does not enable arrays in M3.

`POST /v1/extract/validate-schema` returns the normalized schema, schema hash, these counts and annotation warnings
without inference. On failure it returns the existing `400 invalid_schema` or `unsupported_schema` envelope with
all safely discoverable path/keyword/reason issues; stop expansion at a limit or cycle. The Run route calls the
same compiler before creating work. Unsupported constraints never become merely descriptive without notice.
Store the submitted and normalized schema, compiler version and size summary with the extraction. The
compiler version and required/nullability choices join reuse identity; a changed contract must not reuse an old run.

## Contract sketch

`GET /v1/extractions/{id}`:

```jsonc
{
  "extraction_id": "ex_…", "job_id": "job_…", "document_id": "doc_…", "parse_result_id": "pr_…",
  "status": "queued" | "running" | "succeeded" | "partial" | "failed",
  "error": null,                                    // {code, message} when failed: parse_failed, model_server_unavailable, …
  "stale": false,                                   // the document has a newer final parse (D9)
  "schema_hash": "sha256:…", "model": "Qwen/Qwen3.5-4B@…", "extractor_version": 1,
  "schema_valid": true, "schema_issues": [],        // validates result, independently of grounding and job status
  "result": { "invoice_number": "INV-001", "buyer": { "name": "Acme Pty Ltd" }, "due_date": null },
                                                    // verified values only; missing keys/nulls follow Data schema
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
      "context_blocks": ["p1-b1", "p1-b3", …],      // what the model saw (N4); omitted unless ?expand=context
      "repaired": false,                            // answered by the repair pass (N6)
      "error": null                                 // {code: "truncated" | "invalid_reply", message}
    }
  },
  "usage": { "calls": 3, "prompt_tokens": 14200, "completion_tokens": 900, "seconds": 11.4 },
  "processing": { "strategy": "document" | "search", "groups": 3, "repairs": 1 }
}
```

`result` is the plain object for programs and holds verified values only. Missing or unchecked fields follow the
Data schema presence/nullability rules; a required non-nullable diagnostic placeholder sets `schema_valid: false`.
`fields` always holds every leaf's candidate, status and evidence. The model's reply per group is constrained to:

```jsonc
{ "invoice_number": { "evidence": [ { "block": <enum of the prompt's block and row ids>, "quote": "<≤ 200 chars>" } ],  // ≤ 3
                      "value": <the field's type, or null> }, … }
```

## Phase 1: SPEC rev 4.0 and approval (gate, done 2026-12-03)

1. Write the M3 detail into SPEC.md as rev 4.0:
   - §3: the worker that claims only model-bound jobs (Phase 7);
   - §5 "M3": the pipeline, N1–N6 and N8, D4–D7, and the golden set (D12);
   - §7: D2 and D3;
   - §8: `extractions` and `jobs.kind` `extract`;
   - §9: a provisional extraction time target;
   - §10: `lexer_studio/extract/` and `tools/eval_extract.py`;
   - §11: the resolved decisions.
2. The user approves D1–D12 or changes them. No code before approval.

Done: D1–D12 approved as recommended, and SPEC.md rev 4.0 written. SPEC also gained two details the plan implied: the
model-server supervisor counts an extract job whose document has a final parse result as demand (Phase 7), and an
organization-isolation check joins the Definition of Done.

## Phase 2: golden set and scorer

The golden set comes first, so every later phase is measured (D12). The scorer is built and tested here; it runs
extractions once Phases 3–5 exist.

**Done 2026-12-04.** What was built, and where it differs from the steps below:
- **Tier A** (`tests/fixtures/make_extract_fixtures.py`, files in `tests/fixtures/extract_golden/` and
  `tests/fixtures/generated/extract/`): 89 documents (8 layouts × 10 seeds, a scanned twin of each layout's seed 1,
  and `extract_manual.pdf`, the 200-page haystack with 5 needles); 1,226 present fields, 245 absent, 926 decoys, 20
  ambiguous dates. Rebuilds are byte-identical. `test_extract_golden.py` checks the files.
- **Scorer** (`tools/eval_extract.py`): the scoring core only, pure functions that import nothing from lexer_studio. The
  run mode, `main()` and the printed tables come with the extractor. Two conventions later phases must keep: a table
  row id `p3-b2.r4` numbers rows as `cells` does (0-based), and the run mode takes `context_blocks` from the
  extraction library's own output (the API omits it unless `?expand=context`), or the context stage can't fail.
- **Tier B** (`~/datasets/field-eval`): 20 documents, 973 pages, 98 MB downloaded. Licences are in
  `meta/licences.json`, as each PDF prints them: 15 CC BY 4.0, 3 CC BY 3.0 AU, 2 CC0. Values that need judgment are
  curated per document in `sources/<id>.json`. `tools/extract_labels.py` checks each one against the structured
  version (its quote), checks the printed text holds the value, places it through the PDF's text layer as a whole
  token, and writes `labels/<id>.json` in the golden format.
  - 143 present fields (dev 72, holdout 71), 146 decoys, 60 absent fields; every document kept, no label dropped.
  - 9 values are in their documents but can't be labelled (pages printed as images, a name glued to a superscript, a
    year no structured source holds). They are written as `retired` with the reason, so the scorer skips them;
    marking them absent would penalize a model that reads them.
  - Scanned twins: `legal-archives-regs-2018`, `acct-cca-ar-2019-20`, `arxiv-1705.01209`.
  - The user's spot check passed on 2026-12-04.
  - Short of the plan: 143 present fields rather than about 200. Tier B has no ambiguous dates, because the Word
    versions of the legislation omit the cover's "registered dd/mm/yyyy" line. Only one arXiv paper has a single
    headline score. The arXiv dataset, metric and headline fields are null by the schema's own rule when a paper
    singles none out; 14 of the 60 absent fields are of that kind, so their absent-given rate measures how well a
    description is followed, not hallucination.
- **Tier B invoices** (added 2026-12-05, the user's request: invoices are the feature's main use).
  - **Documents:** 26 real tax invoices and receipts billed to parliamentarians' offices, from 8 sellers:
    - Creative Works, 10, in 3 layouts;
    - Whitestone, 4, and Teller, 2, both Xero-made;
    - OpenAI, 5, and Anthropic, 1, Stripe-made;
    - Meta, 2;
    - Mailchimp, 2.
  - **Source:** Department of Finance FOI disclosure-log releases, 206 PDFs (48 MiB) in `invoices-raw/`. Only pages with a text layer were picked.
  - **Licence:** none is stated. The user waived the licence rule for this field (portfolio project), and the documents stay outside the repo.
  - **Labels:**
    - There is no structured version, so values are read by hand from the page.
    - `tools/extract_labels.py` takes a `{"kind": "pdf"}` part, which checks each quote against the PDF's own text layer before placing it.
    - Schema `schemas/invoices.json`: Tier A's invoice fields minus phone, payment method, discount and GST rate, plus currency (AUD/USD).
  - **Counts:**
    - 273 present fields (dev 139, holdout 134), 107 decoys, 85 absent, 6 retired.
    - Many invoice numbers and references are absent because the FOI release redacted them.
    - Scanned twins: `inv-tcw-d15`, `inv-whitestone-117-d1`.
  - **Checks:** labelled by Sonnet agents and reviewed by Opus. Every label file scores perfect against itself. The user's spot check passed on 2026-12-05.

1. **Tier A, generated** (`tests/fixtures/make_fixtures.py` style, reportlab):
   - invoices in three layouts, a purchase order, a registration form with checkboxes, a letter (dates, parties), a
     contract (parties, term, notice period, governing law), a cover page of an annual report;
   - each layout generated with several seeds (other names, values and dates) until the tier holds about 500 present
     fields and 200 absent ones;
   - decoys in each, each labelled so a wrong-field pick can be named: invoice date, due date and order date; seller
     and buyer addresses; subtotal and total; a contract's start date and signing date;
   - fields absent from some documents, to test `not_found`;
   - dates written several ways, some that read two ways (03/04/2026), and strings longer than a quote (a full
     address);
   - scanned twins through `scanify`;
   - needles: a few fields placed deep in the 200-page haystack, for the `search` strategy.

   Labels come from the generator (value, page, the label's box), never from our parser.
2. **Tier B, real.** The documents, licences and label method of `docs/field-eval-plan.md` (its Phases 2 and 3), cut
   to what extraction needs:
   - **Documents:** accounting: one year of the consolidated statements and 2–3 entity annual reports; legal: a long
     Act, a regulation with schedules and a short instrument; arXiv: the 12 papers already in
     `~/datasets/arxiv-symbols`. One document per field also gets a scanned twin. Before anything downloads, every file
     is listed with its size and the user approves the list (F2: at most 250 MB). Licences go to `meta/licences.json`
     with their URLs and dates.
   - **Schemas:** one per field, with 8–15 single-value fields. For example:

     | Field | Single-value fields | Decoys that come with the documents |
     |---|---|---|
     | Accounting | entity, period end, total revenue, total expenses, net result, total assets, cash at year end | last year's column, budget against actual, totals repeated in the notes |
     | Legal | title, Act number and year, compilation number, compilation date, latest amendment, administering department | compilation, registration and commencement dates on one page |
     | arXiv | title, arXiv id, year, first author, main dataset, the proposed model's headline score (a table cell) | baseline rows, other metric columns |

   - **Labels** (`tools/extract_labels.py DATA_DIR`): each value comes from the structured version (`.xlsx` or `.docx`;
     LaTeX for arXiv, with ids and years from `meta/chosen.json`). It is placed on a page by finding its text in the
     PDF's own text layer (pypdfium2, F3). A label that can't be placed is dropped and counted; a document with under
     90% of its labels placed is dropped, with the reason. Amounts are labelled as the PDF prints them, with the
     statement's unit beside them (for example $m), and the schemas ask for the printed number. Decoys are labelled
     too: last year's value, the other dates, the baseline rows.
   - **Absent fields:** schema fields the structured version holds no value for, each confirmed absent at the spot
     check below.
   - **Split:** dev and holdout halves by document (arXiv 6 and 6). Constants are tuned on dev; holdout is run at the
     end of Phase 6 and again in Phase 8, never tuned on.
   - **Spot check:** the user checks 5 labels per field, and every absent field, on a local review page.
   - Everything stays in `~/datasets/field-eval`, outside the repo, and the tools print numbers only (F7). When the
     field-eval plan resumes (parse, search and ask), it reuses the same documents.
3. **Golden format:** one file per document, with a `version`, the schema, expected values, decoys, absent fields,
   and tags from a closed list (`exact-token`, `table-cell`, `decoy`, `absent`, `ambiguous-date`, `long-string`,
   `checkbox`, `scan`, `needle`). An item is retired with a reason, never rewritten. Tier A's files sit next to
   `search_golden.json`; Tier B's in `~/datasets/field-eval/labels/`.
4. **`tools/eval_extract.py`** `--doc --schema [--labels] [--result] [--split dev|holdout]`, in the style of
   `eval_ask.py`. It calls the extraction library directly (no job or API), against the `_eval` database, whose URL is
   set before anything from lexer_studio is imported (an earlier harness wiped the dev database).
   - With labels: field accuracy (type-aware normalized match), copy errors, wrong-field picks, coverage (present
     fields verified and right), absent fields given a value, evidence accuracy (the cited block or cell holds the
     labelled value), per tier and per field.
   - Each miss is attributed to its first failing stage: `parse` (no block holds the value, compared after
     normalizing: a label of 2026-03-03 matches "3 March 2026"), `context` (no block in the group's prompt holds it),
     `extraction` (in the prompt, value wrong or null), `verification` (right value, not verified).
   - Without labels: the field table of Phase 8.
   - Seconds, calls and tokens per document.
5. **Other public sets** (optional, D12): the licences of VRDU, ExtractBench and CORD are checked against SPEC §6
   before anything of theirs downloads.
6. Tests: the scorer and the label tool on small hand-made cases.

## Phase 3: schema compiler

Two tasks, one after the other: 3a compiles and validates a schema; 3b builds the groups, reply schemas and result
from 3a's output. Each writes its failing tests first, then the code until they pass. Existing Phase 2 labels retain
their values/absent-field targets. Add schema-semantic regression cases here rather than rewriting the completed
golden dataset to make the new contract appear to pass.

### 3a. Compile and validate

`lexer_studio/extract/schema.py`, with tests in `tests/test_extract_schema.py`:
1. Define `CompiledSchema`, `SchemaSize`, `SchemaIssue` and `COMPILER_VERSION`: an integer, bumped whenever
   normalization, the schema's prompt rendering or the reply schemas change. It joins the schema hash and the reuse
   identity (D9), and is stored as `extractions.schema_compiler_version`.
2. `load_schema_json(raw: bytes | str) -> dict` parses JSON with an `object_pairs_hook` that rejects duplicate keys,
   naming the JSON Pointer of the object that repeats one. The CLI reads schema files with it, and Phase 7's routes
   parse the whole raw request body with it: FastAPI's own parsing silently keeps the last duplicate.
3. `schema_from_model(model: type[BaseModel]) -> dict`, then
   `compile_schema(schema: dict | type[BaseModel]) -> CompiledSchema`. A model class is converted with
   `model_json_schema(mode="validation")`; its adapter inserts explicit required lists (including empty lists) at
   every object/definition before raw-JSON required-all normalization. JSON/Pydantic/Zod inputs then use one compiler.
   `schema_from_model` serves in-process callers (tools, tests); HTTP clients don't install lexer_studio, so the docs and
   Studio (Phase 9) give them the same adapter as a short copyable snippet. Keep the submitted schema untouched and
   store a separate normalized schema.
4. Validate by D4: root object, supported types/keywords, explicit required names, enum types, date format and
   closed objects. Errors name their JSON Pointer, keyword and reason; arrays are `unsupported_schema`, not a silently
   accepted M4 feature.
5. Expand local references with cycle/size guards; normalize only the supported nullable `anyOf` shape; insert
   required-all when omitted and closed-object defaults. Preserve descriptions, examples and custom titles for the
   prompt; drop a title that only repeats its key in Pydantic's default title case (`invoice_number` → "Invoice
   Number") or its definition's name, which Pydantic writes on every field and definition. Keep `default` as metadata:
   a non-null default warns `default_not_applied`; `default: null`, which Pydantic writes on every optional field, is
   silent. Compile each leaf with its path segments, output path, type, required flag, nullability, description, enum
   and format; retain parent-object requirements/nullability too.
6. Return the five size counts and enforce every D4 limit during traversal. Repeated references count at every use;
   nullable wrappers add no object depth; `raw_schema_bytes` is measured on the schema as compact JSON, so formatting
   doesn't count. Hash the normalized extraction contract plus `COMPILER_VERSION` for D9; descriptions and
   required/nullability changes must invalidate reuse.
7. Tests: `test_pydantic_required_nullable`, `test_reference_expansion_counts`,
   `test_rejects_cycles_and_unsupported_keywords`, `test_schema_size_boundaries`, `test_hash_tracks_schema_contract`,
   `test_duplicate_keys_rejected`, `test_default_warnings`, `test_repeated_titles_dropped`. Cover all-optional
   Pydantic roots and nested definitions (omitted lists must become empty), explicit-list Pydantic/Zod JSON parity,
   nullable objects/enums, alias-path collisions, repeat references, every Tier A golden schema (all compile), and
   each boundary at and one beyond its limit (100/101 leaves, 300/301 properties, depth 3/4, 24,000/24,001
   characters, 32,768/32,769 bytes, 1,000/1,001 description characters). Tier B's schemas, outside the repo, are
   compiled once by hand at the end of 3a.
8. Run `cd backend && uv run pytest tests/test_extract_schema.py -q`.

**Done 2026-12-04.** `lexer_studio/extract/schema.py` (standard library and Pydantic only) and
`tests/test_extract_schema.py` (109 tests), as the steps say. What they left open was settled so:
- The normalized schema is the extraction contract only: no `default`, `$schema` or `$comment`, which stay in the
  submitted schema. The hash covers it with `COMPILER_VERSION`, in property order: reordering fields changes the
  groups and the prompt, so it changes the hash; formatting, keyword order and `required` order don't.
- `string_characters` counts property names, titles, descriptions, string enum members and strings in `examples`;
  keywords and type names don't count.
- Crossing a count limit stops compilation there, so the error lists that limit and the issues found before it. An
  issue inside a reused `$defs` entry points at the entry, not at each use. A schema nested too deeply (a long chain
  of `$ref` aliases) is `invalid_schema`, never a crash.
- `const` (Pydantic's one-value `Literal`) is rejected, and every node needs a `type`, enums included.
- Tier B compiled by hand: legal and arXiv as built. Accounting's `currency_unit` enum had no `type`; the user chose
  to add `"type": "string"` to `schemas/accounting.json` rather than infer types from enums. The rebuilt labels
  differ only in that line of each accounting file's schema, and the perfect-result check still scores perfectly.

### 3b. Groups, reply schemas and results

`lexer_studio/extract/groups.py` and `lexer_studio/extract/result.py`, with tests in `tests/test_extract_groups.py` and
`tests/test_extract_result.py`, on 3a's `CompiledSchema`:
1. Groups. In schema order, each of the root's scalar leaves is a unit of 1, and each top-level object, with
   everything under it, is a unit of its leaf count. Units are packed into groups of at most G leaves (G from
   Phase 6, start at 8): a unit joins the current group when it fits, otherwise it starts the next one; a unit larger
   than G is cut into runs of at most G leaves, in schema order, each its own group. Small objects share a call, and
   an object's fields stay together. Grouping does not reset size limits or drop field descriptions.
2. `reply_schema(group, ids) -> dict` (contract sketch): evidence before value, at most 3 items; block and row ids as
   an enum of `ids`, the prompt's ids, which Phase 4's context builder supplies (tests pass made-up ids); dates as
   `^\d{4}-\d{2}-\d{2}$`; every transport type nullable so the model can abstain. Enum transport constraints allow
   null too; every field still appears in the internal group reply. Transport nullability must never overwrite the
   original result-validation contract.
3. `assemble_result(compiled: CompiledSchema, fields: dict) -> dict` and
   `validate_result(compiled: CompiledSchema, result: dict) -> list[SchemaIssue]`, following Data schema above.
   Missing required non-nullable values become diagnostic placeholders/issues, optional non-nullable keys are
   omitted, nullable misses stay null, and nested requirements are conditional on the parent. No default filling.
4. Tests: `test_group_packing`, `test_reply_schema_shape`, `test_required_nullable_matrix`,
   `test_missing_required_default`, `test_nested_optional_parent`, `test_defaults_never_fill_evidence`. Cover
   groups at and beyond G, an object larger than G, the Tier A invoice schema's groups, 0/false, nullable
   objects/enums and invalid dates.
5. Run `cd backend && uv run pytest tests/test_extract_groups.py tests/test_extract_result.py -q`. Phase 6 separately
   confirms every generated reply schema works on the pinned vLLM server.

**Done 2026-12-04.** `lexer_studio/extract/groups.py`, `lexer_studio/extract/result.py` and their tests (161), as the steps
say. What they left open was settled so:
- The Tier A invoice packs into groups of 8, 8 and 2 leaves. Reply keys are the dotted output paths.
- The reply schema keeps to keywords the server already handles (`anyOf` with null, `enum`, `maxItems`,
  `maxLength`), plus `pattern` for dates, which Phase 6 checks. The pattern alone accepts `2024-02-30`, so
  `validate_result` is the real date check.
- `validate_result` reports `missing_required_value` (a required key absent, or a required non-nullable value
  null), `invalid_value` (wrong type, enum miss, invalid date, null in an optional non-nullable key) and
  `unexpected_key`, with pointers into the result; messages never quote values. A test checks it agrees with a
  standard Draft 2020-12 validator on `normalized`, over 500 results (skipped if `jsonschema`, installed only
  transitively, is missing).
- The review added one compiler rule: an enum with no non-null member is `invalid_schema`, since it gave the reply
  schema an empty enum.

## Phase 4: document view and context

`lexer_studio/extract/context.py`:
1. Render blocks as `[id] Type: text` (N5); tables one row per line, each with its row id (`[p3-b2.r4]`, N2), header
   row first; repeated page headers and footers once (same text on at least half the pages); VLM-written figure text
   marked.
2. Count each view's size with M2c's measured ratio (0.254 tokens per character, 0.47 for table text), which Phase 6
   checks for extraction prompts.
3. `document` strategy: the whole view, document first, fields last.
4. `search` strategy: one search per field (its name and description); hits mapped back to their blocks and rows
   (chunks keep `block_ids`, table-row entries their rows); a group takes the union of its fields' hits, best first,
   up to B, then put back in reading order.
5. A missing chunk set is built inline at the default size, never by queuing an index job (D5). `indexing._index`
   takes an index job and skips documents whose retrieval is off, so its chunk-building part is split out for an
   extract job to call with the default setting.
6. Record each group's blocks (`context_blocks`, N4).
7. Tests on the generated fixtures: header collapse, row ids, budget respected, needle blocks reached by search.

**Done 2026-12-04.** `lexer_studio/extract/context.py` and `tests/test_extract_context.py` (29 tests), and
`indexing.build_set`, the chunk-set build split out of the index job, which behaves as before. What the steps left
open was settled so:
- A table row reads `[p3-b2.r4] Table row: a | b | c`, header rows first as `Table header`. An empty cell keeps its
  slot, a cell merged across columns appears once, and one merged across rows appears on each of its rows. A figure
  a model described is one line, marked "described by a model (not the document's text)".
- A Header or Footer whose text is on at least half the pages is kept once, where it first appears. No parsed fixture
  repeats one (their footers carry page numbers), so that rule is tested on synthetic results only.
- B starts at 5,000 tokens and each field's search at 10 hits (`CONTEXT_TOKENS`, `SEARCH_HITS`), both for Phase 6 to
  measure. A field's query is its name, title and description, with websearch syntax removed. A group takes its
  fields' hits round-robin by rank, so no field is crowded out; it skips a hit that would pass B and puts the lines
  back in reading order. A row hit brings its table's header rows.
- `find_chunk_set` takes the document's own set when its retrieval is on, otherwise the default setting's.
  `build_set(..., RetrievalConfig())` makes the default set without writing it; Phase 7 saves it with the job's
  fencing, and handles an index job building the same set at the same time.
- The needle test runs on a synthetic 60-page haystack: the 200-page manual takes too long to parse in a test.

## Phase 5: extraction and verification

`lexer_studio/extract/run.py` and `lexer_studio/extract/verify.py`:
1. `models.chat` returns per-token logprobs and tokens as well as the mean (needed for D7). Existing callers are
   unchanged.
2. One call per group with the instructions, the context, the fields and the reply schema. Groups run in parallel up
   to a per-job cap C (start at 4; Phase 6 sets it), so an extraction doesn't crowd out `ask` and the enhance pass on
   the shared VLM. A cut-off or invalid reply marks that group's fields `error` (D6).
3. The document's text goes in a fenced block, introduced as data to read, never as instructions. Text in a document
   can still steer the model, but N1 limits it to choosing other real text, which is then cited.
4. Value normalizers: numbers (thousands separators, brackets as negatives, currency signs, percent); dates (any valid
   reading matches; a date that reads two ways is marked ambiguous, never `high`); booleans from checkbox characters;
   strings by `normalize`, fuzzily, and against the cited block's text when longer than the quote. Each says `match`,
   `mismatch` or `n/a` for a value and its evidence.
5. Verify (N1) with M2c's `match` and `pieces`: a quote not in its cited block is looked for in the other blocks of
   the prompt, as `_find` does. For a cited row, pick the cell that holds the value (N2; new, since `_rows` stops at
   the row).
6. Status and confidence (D6, D7); `extract_confidence` from the block or row choice and the value tokens. Assemble
   verified-only `result` and return `schema_valid`/`schema_issues` through the Phase 3 helpers; job completion,
   evidence verification and result-schema validity remain separate.
7. Repair pass (N6), behind a setting that Phase 6 turns on or leaves off; repaired fields are never `high`.
8. Tests with a stub model: fake quotes, right quote with a wrong value, invented ids, a decoy quoted for the right
   field (it verifies: the documented limit), ambiguous dates, long strings, row ids and cells, truncation, partial
   groups.

**Done 2026-12-04.** `lexer_studio/extract/verify.py` and `lexer_studio/extract/run.py`, with `tests/test_extract_verify.py`
(88 tests) and `tests/test_extract_run.py` (36 tests). `models.chat` also returns each reply token with its logprob
(`Reply.tokens`, `Reply.token_logprobs`); its callers are unchanged. What the steps left open was settled so:
- Placing a quote: M2c's `match` tries the cited line, then the first other line of the prompt that holds the quote
  exactly, then fuzzily; the evidence names the line where it was found. A fuzzy quote's value is read from the
  line's matching span, widened to whole words, never from the quote.
- Strings: every digit run in the value must appear whole in the text, even when the rest matches fuzzily. A value
  that differs only in punctuation matches, so "56 Marlin Street, Balmain NSW 2041" verifies against an address
  printed on two lines. A value longer than its quote is checked against the cited block, or the cited row's cells.
- Other types: numbers read thousands separators (a comma, or a plain, non-breaking or thin space; a space-grouped
  number also reads as its parts), brackets and a leading minus as negative, currency signs, and a percent both as
  written and as a fraction. Dates read ISO, numeric in both orders, and month names; a date with two valid readings
  is ambiguous, never `high`. A boolean needs exactly one checkbox character, else `n/a`; an enum is `match` when its
  member is in the quote, else `n/a`.
- A row citation records the row's first cell that holds the value, with the cell's box when it has one.
- `high` as D7 says. `extract_confidence` is the probability of the first evidence item's block id times that of the
  value, from the reply's token logprobs, and None when the tokens don't join up to the reply's text. The per-type
  thresholds (`TYPE_THRESHOLDS`) start empty.
- The prompt: our instruction, the document fenced as data, the requester's instructions, then the fields, one line
  each: path, kind, title, the enclosing objects' descriptions, the description and examples.
- A group's budget is B or what the rest of its prompt leaves of 8,192 tokens after 2,048 for the reply, whichever is
  smaller. The strategy is chosen once, with the smallest budget, so under `document` every group reads the same
  text. A group whose field list alone fills the context makes no call; its fields are `error` (`invalid_reply`).
- Calls run 4 at a time (C), each with a 120 s timeout (`TIMEOUT_S`): the chat default of 30 s is too short for a
  2,048-token reply. A cut-off reply is `truncated`; a refused prompt (an HTTP 400 or the like) or a reply that isn't
  the group's JSON is `invalid_reply`; `ModelServerUnavailable` propagates for the job to retry. A group whose
  context is empty makes no call, and its fields are `not_found`.
- Repair (`REPAIR`, off until Phase 6) asks each unverified field once more, alone, with the reason and the line it
  cited. A repair that verifies replaces the field, marked `repaired` and never `high`; one that fails or errors
  keeps the original.
- The result holds verified values only, through Phase 3's `assemble_result` and `validate_result`. The extraction is
  `partial` when any field is `error`.
- The Tier A invoice runs end to end with a stub model that answers from the golden labels: every field it cites
  verifies, and the result holds the golden values.
- For Phase 6: the signals need the reply's tokens to join up to its text exactly, and a character the tokenizer
  splits into bytes breaks that for the whole reply, so count such replies before judging the signals. A repair
  prompt can outgrow its group's budget, since the note adds the cited line; the server then refuses it and the
  original stays.

## Phase 6: measure on the model server, fix the constants

Measured with `tools/eval_extract.py` on Tier A and Tier B's dev half, before the job and API are built, since the
results shape them. Tier B's holdout runs once, after the constants are fixed. Results in `docs/m3-eval.md`:
1. Context: tokens per character in extraction prompts; B; whether 16,384 or 32,768 tokens fits half the A10
   without hurting `ask` (D10), on a dev copy of the models app (deployed under another name, as `lexer-studio-parse-dev`
   is for parse), never on production.
2. Strategy: `document` against `search` on documents that fit both ways; the `windows` fallback for `not_found`.
3. Group size G, reply `max_tokens`, and the concurrency cap C, against `ask`'s latency while an extraction runs.
4. Prefix caching: if `document` is kept, the second group's prefill time against the first (Qwen3.5's hybrid
   attention may limit it). It only helps when groups read the same context.
5. The repair pass: the gain against the extra calls, and the precision of repaired fields on their own (N6).
6. Confidence: do the block-or-row choice and the value tokens separate right from wrong verified values?
   Thresholds per type (D7). Report observed correctness by score band per field type, with sample counts, before
   interpreting percentages as correctness probabilities. If a numeric signal is rejected, return it as null so
   Studio shows Not scored and retains the rule-based high/low badge.
7. Thinking on against off for the groups that fail most.
8. Time per document by page count, for SPEC §9 and the job's budget.
9. Result-schema validity, reported apart from accuracy. 31 Tier A documents leave absent an enum their schema marks
   non-nullable (currency, payment method and others; with no `required` list, every field is required), so their
   results are `schema_valid: false` by design, not an extraction error. Tier B has none: its absent fields are all
   nullable.

Each constant is fixed in code with a comment pointing to its measurement, as `answer.py` does.

**Done 2026-12-06.** Results in `docs/m3-eval.md`; every constant's comment points to its measurement. Kept: B
5,000 tokens, G 8, 2,048 reply tokens, a 120 s call timeout, 10 search hits, the `document` strategy for a document
that fits B. Changed or set:
- The first page goes into every search context (`FRONT_TOKENS` 1,000) and text is counted at 0.33 tokens a
  character (tables 0.47). The `windows` fallback is not built: at most 3 of 87 Tier B dev fields to gain.
- C is sized by tokens: an extraction's calls in flight hold at most `IN_FLIGHT_TOKENS` (8,192) prompt and reply
  tokens, so a one-page document runs two calls at once and a search document one, which keeps `ask`'s p95 within
  0.34 s of its pace alone (two long calls in flight made it 3.4 times slower). D10's larger model length doesn't
  fit: the VLM's half of the A10 holds 13,777 tokens of KV cache.
- The instruction (`v1`) describes a document line and asks for a value only when the document states it.
- The repair pass stays off: its repaired fields were right 7 times in 11, and it shortens addresses printed over
  two blocks.
- Thinking stays off: Qwen3.5-4B runs past 8,000 reasoning tokens on a group.
- `extract_confidence` keeps both signals (AUROC 0.86 on Tier A, 0.82 on Tier B dev); `TYPE_THRESHOLDS` date 0.5,
  enum 0.9, number 0.9, string 0.95.

Tier B holdout, once: 188 of 230 present fields covered (0.817; 0.891 without 19 fields the parse never held), 61
fields `high` and none wrong. Two findings for outside M3: one invoice issuer's totals box parses to no text, and
Modal stops a models container that serves one call for more than about 90 s with no other request arriving
(`scaledown_window` 60 s, `exit_grace_period` 0). Managed mode's keep-alive covers that in production, as long as
Phase 7 counts extract jobs in `model_server.busy` (step 2 below); unmanaged measurement runs ping `/health`.

## Phase 7: job, API, storage, deletion

1. `extractions` table (D8) and `jobs.kind = "extract"`, through `db.py`.
2. Claiming: an extract job is runnable when the model server is ready (managed mode, as index jobs, `jobs.py:66`)
   and its document has a final parse result, or its parse has failed (the job then fails with `parse_failed`) (D3).
   Both are conditions in `jobs.claim`, never waits inside a running job. In managed mode, `model_server.busy`
   counts an extract job whose document has a final parse result as demand, so the supervisor starts the server for
   it, as it does for index jobs.
3. A worker for model-bound jobs: `lexer-studio worker --kinds index,extract` claims only those kinds and starts no
   converter; compose gets a second, light worker service that runs it. The main worker keeps every kind. Extractions
   and indexing no longer wait behind a long parse.
4. A job budget from Phase 6's times; each call keeps `vlm_timeout_s`.
5. Routes (D2, D3) and errors: `400 invalid_schema`, `400 unsupported_schema`, `409 not_final`. A model server that
   stays down fails the job with `model_server_unavailable` after its retries.
   The validation route and Run use the Phase 3 compiler. Validation returns counts/normalized schema/warnings
   without GPU demand; malformed input queues no job. Store schema versions/counts and surface result-schema issues.
   Both routes read the raw request body and parse it with `load_schema_json` (Phase 3a), so a duplicate key anywhere
   in the body is rejected rather than silently kept. `instructions` over 2,000 characters is `422 invalid_request`,
   as other request errors are.
6. Reuse, including queued and running extractions, and `stale` (D9).
7. Deletion: rows purged with the document and counted in the deletion receipt; `result.json` goes with the
   document's fenced prefix.
8. Logging rule (D8), with a test that no value, quote or schema text reaches the logs.
9. Tests: API end to end with a stub model; a request during the first parse that waits and then runs; a failed
   parse; reuse while running; staleness after a re-parse; the light worker claiming nothing else; deletion.

**Done 2026-12-06.** `lexer_studio/extract/job.py` and `lexer_studio/extract/identity.py`, the `extractions` table, extract
claims, `worker --kinds` and compose's `worker-models`, the four routes in `lexer_studio/api.py`, and the deletion
purger. New tests: `tests/test_extract_job.py` (13), `tests/test_extract_api.py` (30), `tests/test_extract_e2e.py`
(12), and claim, worker and model-server cases in their files; the backend suite passes (1,325). What the steps left
open was settled so:
- `extractions.schema` and `normalized_schema` are JSON, not JSONB: JSONB reorders keys, and a schema's property
  order is its fields' order and part of its hash.
- Claims: an extract job runs once its document has a final parse result (or its extraction pins one), or once the
  parse failed for good (one failed, none queued or running), which it fails at once with `parse_failed`, even in
  managed mode with the server down. `model_server.busy` counts an extract job once a final result exists.
- A request made before the first final result stores no parse result and a pending identity (the document in its
  place); the job resolves the newest final result and rewrites the identity. An identical request after that
  final result appears reuses the still-queued row. A pinned `parse_result_id` never matches a pending row.
- Calls keep `run.TIMEOUT_S` (120 s, Phase 6), not `vlm_timeout_s` (30 s), against step 4. The job's budget is
  120 s for a chunk set (search only) plus 120 s a group: the bound of a run whose calls all go one at a time.
- `POST /v1/extract`: `202` when it queues a job, `200` when it returns an identical queued, running or succeeded
  extraction (a partial or failed one runs again); the document's row lock keeps two identical requests from both
  creating one. Malformed JSON and duplicate keys anywhere in the body are `400 invalid_schema` with body-relative
  pointers; other request errors are `422 invalid_request`; no VLM configured is `503 model_server_unavailable`,
  before anything is created. It records no model-server demand: the job counts as demand once it can run.
- `GET /v1/extractions/{id}` adds `job` (attempts, status) to the contract sketch; an extract job has no ETA yet
  (`eta.estimates` covers parses). `expand` is a comma-separated list of `context` and `schema`; `schema` adds
  `schema` (as submitted, key order kept) and `instructions` (string or null), absent otherwise, for Studio's reuse
  of earlier schemas (Phase 9).
- Deletion: `purge_extractions` joins `deletion.PURGERS`; `result.json` goes with the fenced document prefix, and
  a job that finishes after the fence can write nothing there.
- The logging test runs the whole flow and finds no value, quote, property name, description or instruction text
  in any log record.

## Phase 8: backend trial (gate before Studio, approved 2026-12-08)

Extraction is tried end to end on the backend alone. The user approves it before any Studio work starts.

1. **Try tool:** `tools/eval_extract.py` without `--labels` runs a schema on any document and prints a field table:
   path, value, status, confidence, page and quote, plus the blocks the model saw for each `not_found` field.
   - `--overlay DIR` writes each cited page as a PNG with the field and cell boxes drawn on it, so evidence can be
     checked by eye before Studio exists.
   - `--json` prints the API response unchanged.
2. **Through the API**, with curl against a local API and both workers:
   - the happy path: `POST /v1/extract`, poll `GET /v1/jobs/{id}`, then read `GET /v1/extractions/{id}`;
   - the error paths: an invalid schema, an array schema, a pinned preliminary result, a failed parse, the model
     server down, and a group cut off (forced with a small `max_tokens`);
   - the waits: a request made during the first parse (it waits, then runs), and an extraction while a long parse
     runs (the light worker takes it);
   - reuse (the same request twice, and again while the first runs) and `stale` (after a re-parse).

   This needs the Mac's model-server settings pointed at Modal: `docs/field-eval-plan.md` found they still name the old
   SSH tunnel.
3. **Documents:**
   - both tiers of the golden set, Tier B's holdout included (scored as in Phase 6);
   - a few of the user's own documents (invoices, forms, letters) with schemas the user writes. They stay outside the
     repo, and only counts go into the report;
   - scanned twins of the user's documents, for the OCR path (both tiers have their own).
4. **Report:** a "Backend trial" section in `docs/m3-eval.md` with, per document: fields by status, misses by stage,
   seconds and calls, and anything the contract got wrong. Problems found here are fixed in Phases 3–7 before the
   gate.
5. **Gate:** the user reviews the report and the overlays and approves before Phase 9 starts.

Where it stands (2026-12-08), for the gate; the details are in `docs/m3-eval.md`, "Backend trial":
- Step 1 done: `--try` with `--overlay` and `--json`.
- Step 2 done: every API check passed. Fixed: the log of a model-server failure's last attempt said "retrying".
- Step 3: the golden set as measured in Phase 6 (the extraction code is unchanged since, but for the rule below),
  and the user's 13 invoice photos with a schema written here, not by the user; no forms or letters of the user's,
  no born-digital twins of the photos. Testing on the photos is paused.
- Found and fixed: `high` was wrong on 4 of 15 photo fields, so an image upload is never `high` (extractor
  version 2). Tried and reverted: same-row grouping in the context.
- Open, outside M3: two photos parse to one empty figure (a fix is on a branch); the parse of photos splits a totals
  box from its amounts. SPEC still says each extraction call keeps `vlm_timeout_s` and shows `parse_result_id` as
  always set; the calls keep `run.TIMEOUT_S`, and the id is null on a request made before the first final parse.

## Phase 9: Studio

The Extract panel (D11): a Data schema editor with small editable accounting, legal and research examples. Local
checks catch JSON syntax; debounced `POST /v1/extract/validate-schema` is authoritative for the subset. Display
required versus nullable flags, the omitted-required convenience rule, expanded leaf/property counts, object depth,
string/raw-byte usage and path-specific errors/default warnings. Run is disabled while validation is pending or
invalid. Show the equivalent Pydantic example as copyable documentation, never executable browser input.

Then Run (with model-server warm-up), evidence highlights (cells for table values), "what the model saw" for
`not_found`, and the `stale` banner with Re-run. Present two views:

- **Results:** readable field labels and schema groups, typed values, verification status and a confidence badge or
  gauge per field. Available `extract_confidence` scores appear as percentages, explicitly labelled Extraction
  confidence; source-reading (`parse_confidence`) is separate in the field details. Unscored fields show Not scored,
  and absent/error fields retain their status rather than a fabricated zero confidence. Selecting a field opens
  its source page and highlights the evidence.
- **JSON:** formatted typed `result`, with a Full response option to inspect `fields`, confidence and evidence;
  copy and download match the selected JSON view. Unverified candidates appear only in Results / Full response,
  not as accepted values in `result`.

A confidence threshold slider, illustrated by "Confidence ≥ 80%", is a review/filter control. Show counts of total
fields, scored fields below the threshold, and unscored fields. Offer All fields and Below threshold; keep a Needs
review filter for unverified, not-found, error and rule-based low-confidence fields regardless of numeric score.
Changing the slider never reruns extraction, changes a value/score/status, or truncates the JSON preview/export.
Explain the score's meaning (D7) beside the control; do not label it predicted accuracy before calibration supports
that claim. Keep `schema_valid`/`schema_issues` visible in both result views; do not present required placeholders as
valid values. Editing a schema reuses the same parse.

Built (2026-12-08): the Extract tab (`web/components/ExtractPanel.tsx`, `ExtractRuns.tsx`, `ExtractResults.tsx`,
`web/lib/extractExamples.ts`, `pydanticExample.ts`) and, for reusing an earlier run's schema, `expand=schema` on
`GET /v1/extractions/{id}`. Checked in the browser against a local API, a model-bound worker and the dev model
server, on the API trial's database: a run from queued to its result (through the server's warm-up retries),
evidence boxes on the page for a table cell, the Needs review filter, the JSON view, "what the model saw" for a
`not_found` field, the stale banner and its Re-run, and a schema error from the server. Settled while building it:
- The compiler gives no warning when an object leaves out `required`, so the panel finds those objects itself and
  marks their fields "Required (default)"; its size limits are the compiler's, copied.
- Run sends the schema text as typed (not re-serialized), so key order and duplicate-key errors reach the server.
- Highlights are drawn only when the run's parse result is the one on screen; otherwise the details say to re-run.
- "new" / "reused" is known only for runs started in the open panel: the list endpoint does not say.
- Instructions have no input in Studio; a run's instructions are shown read-only and resent by Re-run.

Reworked into its own workspace (2026-12-09, branch `m3-studio-ui`): Extract in the home menu opens `/extract`, an
upload that starts the parse (default settings) and warms the model server, then the document's pages beside the
Extract panel only: no block list, outlines or parse details. The document viewer's Extract tab became a link there.
The panel has two tabs:
- **Configuration:** a Confidence scores switch (display only: the API always scores), and the schema from Create
  manually (a one-field skeleton whose empty name the compiler reports until it is named) or Browse templates.
  The 13 templates (`web/lib/extract-templates.json`, checked by `tests/test_extract_templates.py`) cover single
  values only: their list and table fields come back with arrays (M4), and a template that is all list is left out.
- **Results:** earlier runs and an Extract Result / JSON toggle. The summary reads "Confidence ≥ N%" (1% steps), the
  field count and "M below N%"; rows below are highlighted. The comparison uses the displayed (rounded) percent. JSON
  is the whole response with the switch on, `result` alone with it off.

## Phase 10 (optional, after the Definition of Done)

- **Schema drafting** (N7): a draft schema from Key Value labels, checkboxes and headings, each proposed field with its
  evidence; the user edits it in the Phase 9 editor.
- **Word-level highlights:** the quote's own box inside a text block, from the PDF's characters (native text only).

## Definition of done

| Item | How it is shown |
|---|---|
| Data schema is explicit | Phase 3 tests prove required/optional and nullable are separate; Pydantic/JSON use one compiler; no defaults fill missing evidence; result-schema issues are visible |
| Schema limits are enforced | Tests at/beyond each D4 limit and repeated-reference expansion; validation and Run return the same pointer-specific issues without model calls |
| Values come with evidence | Automated: every `verified` field cites a block whose text holds its quote, with the block's box; a table value cites its row and the cell holding the value |
| Unverified is never passed off as verified | Automated: invented quotes, invented ids and a wrong value with a real quote come back `unverified`; `result` holds verified values only |
| `not_found` is honest | Absent fields given a value stay under the D12 target |
| Golden set exists | Tier A and Tier B built, versioned and tagged; labels from generators and structured versions only; Tier B's licences recorded; the user's spot check done |
| Accuracy is measured | `docs/m3-eval.md`: per tier and field, field accuracy, copy errors against their target, wrong-field picks, misses by stage; Tier B's holdout beside its dev half |
| Long documents | The haystack's needle fields are found; no prompt exceeds the context; a cut-off group fails only its own fields |
| Extractions follow the parse | Automated: a request made during the first parse waits and runs on the final result; the same request returns the stored or running extraction without a new model call; a re-parse makes it `stale` |
| No waiting behind parses | Automated: with a long parse running, an extraction runs on the model-bound worker |
| Outages degrade cleanly | Automated: model server down → the job waits (managed) or retries, then fails with `model_server_unavailable` |
| Organization isolation | Automated: org B gets `404` for org A's documents and extractions |
| Nothing outlives deletion | Automated: rows and results purged with the document; logs hold no value, quote or schema text |
| Backend trial | The Phase 8 report on generated and the user's own documents, approved by the user before Studio work starts |
| Studio | Define a schema, run it, inspect Results or JSON and click a field to see its evidence; confidence filtering preserves values/exports and keeps review-needed/unscored fields accessible |
| Cost is measured | Seconds, calls and tokens per document by page count |

## Rules that apply throughout

- The reference vendor is never named in the repo.
- Labels never come from our parser.
- No dataset is downloaded before its licence is confirmed against SPEC §6.
- Tier B's documents, labels and stored results stay in `~/datasets/field-eval`, outside the repo. Tools print
  numbers only, downloads wait at least 3 s between requests, and reports credit the CC BY sources (field-eval F7).
- Constants are tuned on dev halves; holdout halves only check them.
- A route or setting ships only when the eval shows it helps.
- Measure model-server and GPU parse changes on a dev Modal app, never on production.
- Eval harnesses set the `_eval` database URL before importing anything from lexer_studio.
- The user's own documents stay outside the repo; only counts go into reports.

## Sources

- LlamaExtract overview: https://developers.llamaindex.ai/llamaparse/extract/
- LlamaExtract configuration guide: https://developers.llamaindex.ai/llamaparse/extract/guides/configuring-extract/
- LlamaExtract response format: https://developers.llamaindex.ai/llamaparse/extract/guides/response-format/
- LlamaExtract schema design (v1): https://developers.llamaindex.ai/llamaparse/extract/v1/features/schema_design/
- LlamaExtract concepts (v1, extraction targets): https://developers.llamaindex.ai/llamaparse/extract/v1/features/concepts/
- LlamaExtract create reference: https://developers.llamaindex.ai/reference/resources/extract/methods/create
- The reference vendor's extract docs: overview, agent mode, citations, schema keywords, best practices and
  changelog (read 2026-12-03; links kept outside the repo)
- Extend review agent: https://docs.extend.ai/extraction/review-agent
- Extend confidence scores: https://docs.extend.ai/extraction/confidence-scores
- Azure Content Understanding, analyzer improvement:
  https://learn.microsoft.com/en-us/azure/ai-services/content-understanding/document/analyzer-improvement
- LandingAI ADE extract: https://docs.landing.ai/dpt3/extract.md
- LangExtract: https://github.com/google/langextract
- ExtractBench: https://arxiv.org/abs/2602.12247
- ExtractBench Pro: https://arxiv.org/pdf/2611.33791
- VRDU: https://arxiv.org/abs/2211.15421
