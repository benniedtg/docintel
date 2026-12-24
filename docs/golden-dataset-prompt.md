# Prompt: build Lexer Studio's RAG golden dataset

Give everything below the line to the agent, from the repository root.

---

You are working in the Lexer Studio repository. Your task is to turn Lexer Studio's RAG test questions into a **golden
dataset**: a fixed, versioned set of test cases that search and grounded answers are run against before every
meaningful change (prompt, model, chunking, retrieval or parse change), and that keeps representing what Lexer Studio
must handle as the product changes.

Work in phases. Phase 1 ends at an approval gate: build nothing before I approve the plan.

## What a golden dataset means here

- Each item is an input (a question about one document) with reviewed reference outputs: where the evidence is, and
  which answers are acceptable, or that the document doesn't answer it.
- It is scoped per component: **search** (`tools/eval_search.py`: recall@10, MRR, misses by stage) and **ask**
  (`tools/eval_ask.py`: accuracy, grounding, abstention, misses by stage). An item says which it tests.
- It is sized for its job: a **gate** tier of tens of items that runs in minutes before a merge, and a **full** tier
  of hundreds that runs before a release or a model change.
- It covers Lexer Studio's known failure modes on purpose, not by accident.
- It grows: every real failure becomes an item. Items are retired with a reason, never deleted or rewritten in place.
- It is versioned, and two configurations are compared only on the same pinned dataset version, as score deltas
  against a designated baseline run.

## What exists (read these; don't re-derive them)

- `SPEC.md` §5 (M2a search, M2c grounded answers) and §8 (data model).
- `docs/m2c-plan.md` Phase 2 (eval v2, the golden format, the haystack) and D3: checks are deterministic string
  containment, no LLM judge.
- `docs/m2c-eval.md`: the baseline numbers and every later change, including which questions miss and at which stage.
- `docs/field-eval-plan.md` (on hold): openly licensed real documents in accounting, legal and arXiv papers, how to
  label them from structured sources, and its rules. Reuse its sources, label method and rules; don't redo Phase 0.
- `backend/tools/eval_search.py`, `backend/tools/eval_ask.py`: both take `--doc FILE --queries FILE`,
  `--result/--save-result` (stored parse) and `--json OUT`.
- `backend/tests/fixtures/search_golden.json` (handbook: 62 questions; 28 paraphrase, 6 exact, 6 table, 2 list,
  1 figure, 5 vocabulary, 4 multi, 3 scoped, 7 unanswerable; `--haystack` runs them over the 200-page `manual.pdf`)
  and `ledger_golden.json` (11: 8 table, 2 paraphrase, 1 unanswerable). Their `about` field defines the current
  format: `type`, `query`, `expect`, `page`, `answer`, `answerable`, `needs_all`.
- `backend/tests/fixtures/make_fixtures.py`: generates the fictional fixtures (handbook, ledger, manual, rotated
  tables, scans through `scanify`, and others in `fixtures/generated/`).
- `backend/tests/test_chunking.py`: `test_golden_search_texts_are_on_their_pages` checks labels against the parse.

Facts that shape the design:
- **There are no production traces.** Lexer Studio stores no questions or answers (SPEC §8), so items can't come from
  real user traffic today. Sources, in order: existing items; misses recorded in `docs/m2c-eval.md`; new generated
  fixtures aimed at failure modes; real openly licensed documents (if approved); templated and local-VLM questions.
- Only three generated documents are labelled today, all in one fictional domain (a delivery company). Answers already
  meet their targets there, so the set shows little of where Lexer Studio would fail on other documents.
- There is no eval platform (Langfuse or similar). Don't add one: document content must not leave the machine, and
  the JSON files plus the eval tools already cover datasets and experiments. If you think one pays off, say so in the
  plan as a decision.

## Failure modes the set must cover

Each item gets one or more tags from a closed list. Start from this list and extend it in the plan:
- `vocabulary-gap`: the evidence shares no content words with the question (today's main fusion misses);
- `paraphrase`;
- `exact-token`: codes, IDs, amounts, dates;
- `table-row`, `table-continued` (a table running over pages without its header row), `table-notes` (text after a
  table in the same chunk, the ledger GST case), `rotated-table`;
- `multi-section` (`needs_all`, facts from different sections);
- `scoped` (names a table, figure or page), `figure`, `list`;
- `distractor` (a long document with similar but wrong passages, the haystack);
- `near-miss-unanswerable` (the entity exists but the asked attribute doesn't, e.g. a repair that NW-305 never had),
  `out-of-scope-unanswerable`;
- `negative-number` (bracketed negatives), `defined-term`, `cross-reference`, `numbered-provision`, `formula`,
  `two-column`, `scanned`.

Handwriting is out of scope (M2b is on hold).

## Phase 0: discovery (no changes)

1. Read the files above. Check how the eval tools load golden files: which keys they read, whether unknown keys are
   ignored, and what their `--json` output holds per question.
2. Check how to reach the model server from this machine (`docs/model-server.md`, `~/.config/docintel/models.env`);
   `docs/field-eval-plan.md` notes the Mac's settings may be stale.
3. Tag the 73 existing items with the failure-mode list, and print a coverage matrix: tag × document × component,
   counts only. List the empty or thin cells.

## Phase 1: the plan (approval gate)

Write `docs/golden-plan.md` in the style of `docs/field-eval-plan.md`: short phases, each runnable by a fresh
session from the file alone, a decisions section, a Definition of Done table. Decisions to put to me, each with your
recommendation and one alternative:

- **G1, item schema v3,** backward compatible with v2 (the eval tools and tests keep working). Proposed per item:
  `id` (stable, never reused), `component` (`search`, `ask` or both), `tags`, `source` (`existing`, `generator`,
  `template`, `vlm`, `failure`, `manual`), `tier` (`gate` or `full`), `split` (`dev` or `holdout`, by document),
  `status` (`active` or `retired`), `added` and `retired` (dataset versions), `reason` (why retired, or which failure
  added it), `reviewed` (date). Per file: `version`, `changelog`. A JSON Schema file next to the fixtures.
- **G2, sources and size:** how many new generated fixtures, and which failure modes each targets (for example an
  accounting-style statement with bracketed negatives and notes after tables, a legal-style document with numbered
  provisions, defined terms and cross-references, a two-column paper with a formula, a scanned twin of the handbook).
  Whether real documents from `docs/field-eval-plan.md` join the full tier now or later. Proposed sizes: gate
  30–50 items; full 300–600; unanswerable 10–15% of each document's items; every tag at least 5 items in full and
  1 in gate; each real-document field at least 40 answerable and 5 unanswerable.
- **G3, labels:** generated documents are labelled from the generator's own text (the ground truth is known when the
  text is written). Real documents are labelled from their structured version and placed on a page through the PDF
  text layer (pypdfium2). Never from Lexer Studio's parse output.
- **G4, questions:** templates over known facts; paraphrase and vocabulary questions written by our own VLM (Qwen on
  the model server) from one passage, kept only when the evidence sits on one page and the lexical overlap is under a
  threshold (zero shared content words for `vocabulary-gap`); unanswerable questions as near misses or borrowed from
  another document, kept only if their `expect` and `answer` strings are absent from the text layer. Because the same
  VLM answers in `eval_ask`, report accuracy per `source`.
- **G5, review:** I review every gate item and a sample of 20 full-tier items per document field on a local
  `review.html` (question, evidence, page image, keep or drop). Record the drop rate per `source`.
- **G6, where files live:** fixture goldens (fictional text) in `backend/tests/fixtures/`; real-document goldens,
  stored parses and all run JSON in `~/datasets/docintel-golden/`, outside the repo.
- **G7, comparing runs:** each `--json` run records the dataset version and a hash of the files, the git commit, the
  answer prompt hash, the model ids, chunk size and context mode. A compare tool refuses runs on different dataset
  versions and prints metric deltas plus questions that flipped, by `id`. Vector and fused MRR move by about ±0.001 run
  to run, so a delta counts only beyond the spread of two baseline runs, and a question flip only if it flips in both.
- **G8, production questions later:** whether to propose opt-in, org-scoped question logging as a separate product
  change. Recommendation only; don't build it.

## Phase 2: schema and checker

- The JSON Schema (G1), and `backend/tools/golden_check.py FILE...` that checks:
  - the schema, unique ids, tags from the closed list;
  - answerable items have `expect`, `answer` and `page`; unanswerable items have none;
  - each `expect` string is on its `page` in the PDF text layer (each on its own page for `needs_all`);
  - unanswerable items' strings are absent from the text layer;
  - duplicates: the same normalized question, near duplicates (rapidfuzz token set ratio ≥ 90 within a document),
    and the same `expect` and `page` under the same type, reported for review, not dropped;
  - the coverage matrix and the gaps against G2's minimums, counts only.
- The eval tools: skip `retired` items, add `--tier gate|full`, and record G7's run metadata in `--json`.
- Tests: the schema and the checker on small generated cases; extend the fixture label test to the new files.

## Phase 3: migrate the existing items

Add the G1 fields to `search_golden.json` and `ledger_golden.json` as version 1: ids, tags from Phase 0, `source:
existing`, tiers, splits. Change no question, label or answer. Check: the eval tools give the same numbers as the
latest rows of `docs/m2c-eval.md` within the noise rule (G7).

## Phase 4: new items

- New generated fixtures through `make_fixtures.py`, as approved in G2, with their golden files (fictional text,
  committed).
- Real documents, if G2 approved them: follow `docs/field-eval-plan.md` Phases 2, 3 and 5 (file list with sizes for
  my approval before any download, licences recorded, labels from structured sources). Skip its parse measures.
- Every item through `golden_check.py`; then the review page (G5). Only reviewed items are `active`.

## Phase 5: baseline and maintenance guide

- Run the gate and full tiers twice each against the model server; store the runs; designate them the baseline for
  this dataset version. Add the numbers to `docs/m2c-eval.md` (numbers only), per tier, document, component, tag and
  `source`.
- Write `docs/golden-dataset.md`: what the set holds, the versions and changelog, how to run each tier, how to
  compare against the baseline, and the maintenance rules:
  - a bug report or eval miss becomes an item (`source: failure`, `reason` naming it) before the fix merges;
  - an item that is wrong or no longer applies is retired with a reason, never edited in place or deleted; a changed
    label is a new item and the old one retired;
  - any change to items bumps the version and adds a changelog line; a new baseline is run for the new version;
  - a new document type or product feature gets items in the set before it ships;
  - re-check the coverage matrix whenever the version changes.

## Rules

- Change no product behaviour: `backend/lexer_studio/` stays as it is. Tools, tests, fixtures and docs only.
- Never label from Lexer Studio's parse output.
- No real-document text in the repo, in tool output or in run JSON: numbers and ids only. Fixture text is fictional
  and may appear.
- No hosted model sees document content. Questions come from templates, the generator, or our own VLM.
- Any tool that imports `docintel` sets the database URL to `docintel_eval` **before** that import. An earlier
  wrapper wiped the development database by importing first.
- The model server and any Modal run start and stop by script; never wait on a question to me while one runs.
- Downloads: only CC BY, CC BY-SA or CC0; NC and ND excluded; at least 3 s between requests; my approval of the file
  list first; keep 20 GB of disk free.
- Don't commit or push unless I ask.

## Definition of done

| Item | Evidence |
|---|---|
| Plan approved | `docs/golden-plan.md`, decisions recorded |
| Schema v3 and checker, tested | `golden_check.py` passes on every golden file; tests pass |
| Existing items migrated, numbers unchanged | eval runs against `docs/m2c-eval.md` |
| Gate and full tiers meet G2's sizes and coverage minimums, all items reviewed | the checker's coverage matrix, review counts |
| Baseline runs stored and reported | `docs/m2c-eval.md`, run JSON with G7 metadata |
| Compare tool shows deltas and flips by id | one comparison of two baseline runs (deltas within noise) |
| Maintenance guide | `docs/golden-dataset.md` |

## Not in this task

- Fixing any search or answer miss the set reveals.
- An LLM judge, or an eval platform, unless G-decisions add one.
- Question logging in the product (G8 is a recommendation only).
- Handwriting, and parse quality measures (`docs/field-eval-plan.md` Phase 4).
