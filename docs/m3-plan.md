# M3 plan: extract fields with evidence

Status: draft 2026-12-03, revised the same day: the review's fixes, a backend trial before Studio (Phase 8),
measurement moved ahead of the job and API (Phase 6), and a two-tier golden set with real accounting, legal and arXiv
documents (D12, Phase 2; the user's choice). Phase 0 (research) is done. Nothing is approved and
no code is written. Phase 1 is the gate: SPEC.md gets the M3 detail (rev 4.0) and the user approves D1–D12 before any
code is written. Still open from the first discussion: D1, D4, D5 and D11.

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
  checked, what confidence means, and how extractions follow re-parses. It also proposes what docintel can do that
  extraction vendors don't, because it owns the parse (§"Where docintel goes further").

## Phase 0: research (done 2026-12-03)

### 0.1 How extraction products work

| | LlamaExtract (v2) | Reference vendor (current extract, agent mode) |
|---|---|---|
| Input | a file, or a finished parse job (`pjb-…`), which skips the parse charge | a file, or the id of a finished parse; several parses in one call |
| Schema | JSON Schema subset; root must be an object; nesting ≤ 7; 5,000 properties; no defaults or format keywords | JSON Schema 2020-12 with keywords sorted into *enforced* (type, enum, required, pattern, bounds, `$ref`…), *best effort* (description, format, const…) and *ignored* (default…); about 50 fields advised |
| Missing values | nullable through `anyOf` with null; an omitted `required` may make every field required (from a summarized part of the page, not confirmed) | every declared field is returned: null for scalars, `[]` for arrays |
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
4. **Every field comes back**, null when the document doesn't hold it.
5. **Arrays need their own strategy** (segments with overlap, then a verify loop).

Where they stop, which is where docintel can go further:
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

### 0.4 What docintel already has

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
  imports anything from docintel.

## What to build

### The core

1. **Schema in, job out:** `POST /v1/extract` takes a document (or a pinned final parse result), a JSON Schema and
   optional instructions, and returns a job. It can be called right after upload: the job waits for the final parse.
   The result gives each field a value, evidence (block, quote, box), a status and a confidence.
2. **Parse once, extract many:** an extraction reads one immutable final parse result and never re-parses.
3. **A schema subset with clear rules:** each keyword is enforced, accepted in the shapes Pydantic and Zod write,
   descriptive, or rejected with its path. Every field comes back.
4. **Long documents within the 8K context.**
5. **Studio:** write a schema, run it, click a field to see its evidence on the page.

### Where docintel goes further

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

## Decisions (for approval)

Open from the first discussion: D1, D4, D5 and D11. The review changed D3, D4, D5, D6, D7, D9 and D12.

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

  It is a job (kind `extract`), not a synchronous call like `ask`: a long document takes several model calls.
- **D3. Which parse.** The document's latest *final* parse result, or the one pinned by `parse_result_id`
  (`409 not_final` when it names a preliminary one). When the document has no final result yet, the request is still
  accepted, and the job waits for one. The wait is a condition on claiming the job, as the model-server wait is
  (`jobs.py:66`), never a wait inside a running job, which would hold the only worker the parse needs. A client can
  upload and ask for an extraction at once. If the parse fails, the extraction fails with `parse_failed`.
  *Before the review:* `409 not_parsed`. With enhancement on by default, every new upload would hit it, and clients
  would poll twice.
- **D4. Schema rules.** Root is an object.
  - Enforced: `type` (including `["string", "null"]`), `properties`, `enum`, `format: "date"` (returned as
    `YYYY-MM-DD`).
  - Accepted in the shapes Pydantic's `model_json_schema()` and Zod's `toJSONSchema` write: `anyOf` of one type and
    `null` (an optional field); `$ref` to `#/$defs/…`, expanded where used (no recursion); `additionalProperties`
    (objects are closed anyway).
  - Descriptive (sent to the model, not enforced): `description`, `title`, `examples`.
  - Ignored: `required` (every field comes back, null when absent), `default`, `$schema`, `$comment`.
  - Anything else is a `400 invalid_schema` with each offending path, rather than silently ignored.
  - Limits: 100 leaves, depth 3 (after `$ref` expansion), 1,000 characters per description, 32 KB of schema, 2,000
    characters of instructions. Phase 6 may lower the leaf limit.

  *Alternatives:* only the enforced keywords (Pydantic schemas then fail until edited by hand), or accept anything and
  list ignored keywords as warnings (constraints can be skipped without anyone noticing).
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
- **D8. Storage, deletion and logs.** A row in `extractions` holds ids, status, hashes, model and counts. The values
  and evidence go to `result.json` under the document's prefix (`storage.doc_key(…, "extractions/{id}")`), which
  deletion already fences and purges. The rows are purged with the document. The schema is stored with the row (it
  can describe private matters, so it is deleted with it). Logs carry ids, counts, tokens and seconds, never a value,
  quote, schema text or instruction.
- **D9. Reuse and staleness** (N8). The identity hash returns an existing extraction that succeeded or is still
  queued or running, so the same request never starts a second job; `force: true` re-runs. `stale` is computed at
  read time: the document has a newer final parse result.
- **D10. Model.** Qwen3.5-4B, thinking off, temperature 0, as SPEC §6 says. Phase 6 measures a longer context
  (16,384 or 32,768 tokens) on the A10's half share; the change goes in only if `ask` doesn't regress. Qwen3.5-9B in
  FP8 only where the eval shows the 4B falls short.
- **D11. Studio.** An Extract panel per document: a schema editor (JSON, checked as you type by the same rules), Run,
  a field table (value, status, confidence), click to highlight the evidence, and "what the model saw" for
  `not_found`. Earlier runs' schemas can be reused; there is no saved schema library in M3.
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

## Contract sketch

`GET /v1/extractions/{id}`:

```jsonc
{
  "extraction_id": "ex_…", "job_id": "job_…", "document_id": "doc_…", "parse_result_id": "pr_…",
  "status": "queued" | "running" | "succeeded" | "partial" | "failed",
  "error": null,                                    // {code, message} when failed: parse_failed, model_server_unavailable, …
  "stale": false,                                   // the document has a newer final parse (D9)
  "schema_hash": "sha256:…", "model": "Qwen/Qwen3.5-4B@…", "extractor_version": 1,
  "result": { "invoice_number": "INV-001", "buyer": { "name": "Acme Pty Ltd" }, "due_date": null },
                                                    // verified values only: any other field is null here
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

`result` is the plain, schema-shaped object for programs, and it holds verified values only: a program that reads
nothing else never takes an unverified value for a checked one, which SPEC §5 forbids. `fields` holds every value with
its status and evidence. The model's reply per group is constrained to:

```jsonc
{ "invoice_number": { "evidence": [ { "block": <enum of the prompt's block and row ids>, "quote": "<≤ 200 chars>" } ],  // ≤ 3
                      "value": <the field's type, or null> }, … }
```

## Phase 1: SPEC rev 4.0 and approval (gate)

1. Write the M3 detail into SPEC.md as rev 4.0:
   - §3: the worker that claims only model-bound jobs (Phase 7);
   - §5 "M3": the pipeline, N1–N6 and N8, D4–D7, and the golden set (D12);
   - §7: D2 and D3;
   - §8: `extractions` and `jobs.kind` `extract`;
   - §9: a provisional extraction time target;
   - §10: `docintel/extract/` and `tools/eval_extract.py`;
   - §11: the resolved decisions.
2. The user approves D1–D12 or changes them. No code before approval.

## Phase 2: golden set and scorer

The golden set comes first, so every later phase is measured (D12). The scorer is built and tested here; it runs
extractions once Phases 3–5 exist.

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
   set before anything from docintel is imported (an earlier harness wiped the dev database).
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

`docintel/extract/schema.py`:
1. Validate a schema by D4's rules: `400 invalid_schema` with every offending path and keyword at once.
2. Expand `$ref`s and turn `anyOf` with null into a nullable type, then compile to leaves: dotted path, type,
   description, enum, format.
3. Build groups: a nested object is a group; longer groups are cut into runs of at most G leaves (G from Phase 6,
   start at 8).
4. Build each group's reply schema (contract sketch): evidence before value, at most 3 items; block and row ids as an
   enum of the prompt's ids; dates as `^\d{4}-\d{2}-\d{2}$`; every type nullable.
5. Schema and instructions hashes (canonical JSON), for D9.
6. Tests: every keyword class, Pydantic and Zod output for the same model, limits, grouping, and that each reply
   schema compiles in vLLM's structured outputs (checked against the model server in Phase 6).

## Phase 4: document view and context

`docintel/extract/context.py`:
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

## Phase 5: extraction and verification

`docintel/extract/run.py` and `docintel/extract/verify.py`:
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
6. Status and confidence (D6, D7); `extract_confidence` from the block or row choice and the value tokens.
7. Repair pass (N6), behind a setting that Phase 6 turns on or leaves off; repaired fields are never `high`.
8. Tests with a stub model: fake quotes, right quote with a wrong value, invented ids, a decoy quoted for the right
   field (it verifies: the documented limit), ambiguous dates, long strings, row ids and cells, truncation, partial
   groups.

## Phase 6: measure on the model server, fix the constants

Measured with `tools/eval_extract.py` on Tier A and Tier B's dev half, before the job and API are built, since the
results shape them. Tier B's holdout runs once, after the constants are fixed. Results in `docs/m3-eval.md`:
1. Context: tokens per character in extraction prompts; B; whether 16,384 or 32,768 tokens fits half the A10
   without hurting `ask` (D10), on a dev copy of the models app (deployed under another name, as `docintel-parse-dev`
   is for parse), never on production.
2. Strategy: `document` against `search` on documents that fit both ways; the `windows` fallback for `not_found`.
3. Group size G, reply `max_tokens`, and the concurrency cap C, against `ask`'s latency while an extraction runs.
4. Prefix caching: if `document` is kept, the second group's prefill time against the first (Qwen3.5's hybrid
   attention may limit it). It only helps when groups read the same context.
5. The repair pass: the gain against the extra calls, and the precision of repaired fields on their own (N6).
6. Confidence: do the block-or-row choice and the value tokens separate right from wrong verified values?
   Thresholds per type (D7).
7. Thinking on against off for the groups that fail most.
8. Time per document by page count, for SPEC §9 and the job's budget.

Each constant is fixed in code with a comment pointing to its measurement, as `answer.py` does.

## Phase 7: job, API, storage, deletion

1. `extractions` table (D8) and `jobs.kind = "extract"`, through `db.py`.
2. Claiming: an extract job is runnable when the model server is ready (managed mode, as index jobs, `jobs.py:66`)
   and its document has a final parse result, or its parse has failed (the job then fails with `parse_failed`) (D3).
   Both are conditions in `jobs.claim`, never waits inside a running job.
3. A worker for model-bound jobs: `docintel worker --kinds index,extract` claims only those kinds and starts no
   converter; compose gets a second, light worker service that runs it. The main worker keeps every kind. Extractions
   and indexing no longer wait behind a long parse.
4. A job budget from Phase 6's times; each call keeps `vlm_timeout_s`.
5. Routes (D2, D3) and errors: `400 invalid_schema`, `400 unsupported_schema`, `409 not_final`. A model server that
   stays down fails the job with `model_server_unavailable` after its retries.
6. Reuse, including queued and running extractions, and `stale` (D9).
7. Deletion: rows purged with the document and counted in the deletion receipt; `result.json` goes with the
   document's fenced prefix.
8. Logging rule (D8), with a test that no value, quote or schema text reaches the logs.
9. Tests: API end to end with a stub model; a request during the first parse that waits and then runs; a failed
   parse; reuse while running; staleness after a re-parse; the light worker claiming nothing else; deletion.

## Phase 8: backend trial (gate before Studio)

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

## Phase 9: Studio

The Extract panel (D11): schema editor with live validation, Run (with the model server's warm-up as search does),
field table, evidence highlight on the page (the cell for a table value), "what the model saw" for `not_found`, the
`stale` banner with Re-run, and JSON download.

## Phase 10 (optional, after the Definition of Done)

- **Schema drafting** (N7): a draft schema from Key Value labels, checkboxes and headings, each proposed field with its
  evidence; the user edits it in the Phase 9 editor.
- **Word-level highlights:** the quote's own box inside a text block, from the PDF's characters (native text only).

## Definition of done

| Item | How it is shown |
|---|---|
| Values come with evidence | Automated: every `verified` field cites a block whose text holds its quote, with the block's box; a table value cites its row and the cell holding the value |
| Unverified is never passed off as verified | Automated: invented quotes, invented ids and a wrong value with a real quote come back `unverified`; `result` holds verified values only |
| `not_found` is honest | Absent fields given a value stay under the D12 target |
| Golden set exists | Tier A and Tier B built, versioned and tagged; labels from generators and structured versions only; Tier B's licences recorded; the user's spot check done |
| Accuracy is measured | `docs/m3-eval.md`: per tier and field, field accuracy, copy errors against their target, wrong-field picks, misses by stage; Tier B's holdout beside its dev half |
| Long documents | The haystack's needle fields are found; no prompt exceeds the context; a cut-off group fails only its own fields |
| Extractions follow the parse | Automated: a request made during the first parse waits and runs on the final result; the same request returns the stored or running extraction without a new model call; a re-parse makes it `stale` |
| No waiting behind parses | Automated: with a long parse running, an extraction runs on the model-bound worker |
| Outages degrade cleanly | Automated: model server down → the job waits (managed) or retries, then fails with `model_server_unavailable` |
| Nothing outlives deletion | Automated: rows and results purged with the document; logs hold no value, quote or schema text |
| Backend trial | The Phase 8 report on generated and the user's own documents, approved by the user before Studio work starts |
| Studio | Define a schema, run it, click a field and see its evidence on the page |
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
- Eval harnesses set the `_eval` database URL before importing anything from docintel.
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
