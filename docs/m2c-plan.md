# M2c plan: search quality and grounded answers

Status: draft 2026-11-16, Phase 2 amended 2026-11-17 (a large-document test and new question types). Approved
2026-11-17: Phase 1 is done, and SPEC.md rev 3.7 holds D1–D11 as recommended below. Built 2026-11-18 to
2026-11-19: Phases 2–6 and 8–10. Phase 7 (table summaries) was paused by the user, then built 2026-12-01 with Phase 8's
"Table summaries" switch and Phase 9 step 3; results in `docs/m2c-eval.md` ("Phase 7"). The default stays off.
Phase 1 is the gate: SPEC.md gets the M2c detail (rev 3.7) and the user approves it before any code is written.
Sources:
- the reference vendor research of 2026-11-13 to 2026-11-15, condensed in §0.6;
- the keyword-search measurement of 2026-11-15, re-run 2026-11-16 (§0.1);
- the review of query rewriting of 2026-11-17, which found that the eval can't show retrieval misses on a large
  document (§0.1, Phase 2);
- SPEC.md rev 3.6: §5 "M2a", "M2b" step 6 and "M3", plus §3, §7, §8 and §9;
- `docs/m2b-plan.md` Phases 3 and 7, which move into M2c;
- `docs/research-m2-rag.md` §2 (joining tables across pages).

Every phase is built. Each phase below is self-contained: a fresh session can run it from this file alone.

## Why M2c

- On 2026-11-13 the user put M2b (handwriting and VLM reading) on hold, to work on retrieval and answers first.
- M2a finds passages but doesn't answer. Users ask questions and want the answer, with the place it came from.
- M2c adds:
  1. a fix for the keyword half of hybrid search, which today finds nothing for most natural questions (§0.1);
  2. an evaluation that traces each miss to the stage that caused it: parse, chunking, retrieval or the answer;
  3. index entries for tables continued on the next page that keep their column names and caption;
  4. `POST /v1/documents/{id}/ask`: an answer from the document's own text, with its quotes checked against the
     source, its blocks highlighted, and "not found" when the document doesn't say;
  5. table summaries for search, as a per-document option.
- It takes two pieces of M2b: the VLM process and its client (M2b Phase 3), and the table summaries (M2b Phase 7,
  moved under the retrieval settings). The rest of M2b (handwriting, figures, the `vlm` pass) stays on hold. When
  M2b resumes, its Phase 3 is done and its Phase 7 is replaced by this plan's Phase 7.

## Where things stand

- **M2a** is built. It met six of its seven Definition of Done items on the generated fixtures (report of
  2026-11-03). The chunking, search, index and model-client tests pass: 79 passed (2026-11-16).
  - Still open: search quality on the user's own documents, which needs the user's questions; and search p95
    measured end to end next to the GPU (measured in two parts, it came to about 0.19 s).
- **The keyword gap** (§0.1): `websearch_to_tsquery` joins every word with AND, so a question finds only entries
  that hold all its words. On the handbook fixture, 32 of the 43 golden queries get no keyword candidates at all.
  Search still works through the vector half, but the keyword half adds nothing for those queries. The effect on the
  full pipeline isn't measured yet; that needs the model server (Phases 2 and 3).
- **M2b** was approved on 2026-11-10 (SPEC rev 3.6). It isn't built, and it's on hold.
- **M1** still has its worker-host measurement open (SPEC §11 item 4). It doesn't block M2c, which changes no parse
  stage.

## Phase 0: documentation discovery (done)

These facts were gathered on 2026-11-16 from the repo, the installed packages and the local Postgres. Later phases
cite this section instead of repeating it.

### 0.1 Measured: the keyword half of search

`websearch_to_tsquery('english', …)` (`retrieval/search.py:34`) ANDs every lexeme. "How many days of annual leave do
new staff get" becomes `'mani' & 'day' & 'annual' & 'leav' & 'new' & 'staff' & 'get'`.

The keyword branch alone, on the handbook fixture at chunk size 1,000 (50 entries, 14 of them chunks), over the 43
golden queries. Recall@10 and MRR are scored as `tools/eval_search.py` scores them. A scratch script, re-run on
2026-11-16:

| Keyword query | recall@10 | MRR | Queries with no keyword hits | MRR, exact-match queries |
|---|---|---|---|---|
| AND of all words (today) | 0.26 | 0.24 | 32 (27 of the 28 paraphrases) | 1.00 |
| OR of the same words | 0.95 | 0.66 | 0 | 0.86 |
| AND first, then OR | 0.95 | 0.68 | 0 | 1.00 |

"AND first, then OR" keeps exact lookups on top and finds candidates for nearly every question. Phase 3 builds it.

The full pipeline, measured for the M2a report on the handbook at size 1,000: recall@10 0.953 and MRR 0.942. Its two
misses are vocabulary mismatches: "Which depot handles sofas and fridges?" (the text says "bulky furniture and white
goods") and "What do guests wear around their neck at the depot?" ("red lanyard"). That is the miss query rewriting
targets, but the fixtures can't show how often it happens in a large document (checked 2026-11-17):
- The handbook index has 50 entries, so the vector top 50 is the whole index and the `candidates` stage can't miss.
- The handbook's chunks total 12,378 characters, under D8's 16,000, so an `auto` ask sends the whole document and
  never retrieves. The ledger is three pages.
- The latency index repeats the handbook: it times search over 200 pages but holds no new text.

Phase 2's haystack (a 200-page document around the handbook) and its new question types close that gap.

### 0.2 Installed versions

- PostgreSQL 18.4 locally (port 5433); `compose.yaml` runs `pgvector/pgvector:pg18`.
- SQLAlchemy 2.1.6, pydantic 2.14.1, FastAPI 0.162.0, httpx 0.28.1.
- rapidfuzz 3.14.6 (MIT), a dev-only dependency today (`backend/pyproject.toml:43`).
- vLLM 0.32.0 and `Qwen/Qwen3.5-4B`, as `docs/m2b-plan.md` §0.3 records them: the pinned commit, image parts,
  thinking off, structured outputs, logprobs and the server flags.

### 0.3 Allowed APIs: Postgres full text (checked on the local server)

- `websearch_to_tsquery('english', q)` joins lexemes with `&`. Quoted phrases give `<->`, a leading `-` gives `!`, and
  `or` gives `|`: `"night shift" -weekend or overtime` becomes `'night' <-> 'shift' & !'weekend' | 'overtim'`.
- Hyphenated words become phrase groups: `e-mail address` gives `'e-mail' <-> 'e' <-> 'mail' & 'address'`.
- **The any-word query** is `replace(websearch_to_tsquery('english', q)::text, ' & ', ' | ')::tsquery`.
  - Phrase groups survive, because `<->` binds tighter than `&` and `|`. The example gives
    `'e-mail' <-> 'e' <-> 'mail' | 'address' | …`, which matches a text holding only "e-mail".
  - **Pitfall:** the same rewrite on a query with `!` turns "and not X" into "or not X", which matches nearly every
    entry. So it applies only to plain queries (Phase 3).
- A query of stop words only gives an empty tsquery: Postgres raises a NOTICE, and no rows match.
- `ts_rank_cd(tsv, query)` ranks and `tsv @@ query` filters. `chunks.tsv` is generated from `embed` (`db.py:251`) and
  has a GIN index (`db.py:239`).
- **Unique keys with nulls:** `CREATE UNIQUE INDEX … NULLS NOT DISTINCT` needs Postgres 15 or later. SQLAlchemy writes
  it from `Index(…, unique=True, postgresql_nulls_not_distinct=True)`; checked, it compiles to that DDL.

### 0.4 Allowed APIs: generation and matching

- **The VLM client** is the one `docs/m2b-plan.md` Phase 3 specifies: `models.chat(image_png: bytes | None, prompt,
  *, choice=None, regex=None, json_schema=None, max_tokens=64) -> Reply`. Phase 5 builds it.
- **Structured output:** the request field is `structured_outputs: {"json": <schema>}` (vLLM 0.32.0), never
  `guided_json`.
  - Which JSON Schema keywords the xgrammar backend enforces isn't confirmed. So limits (the number of citations,
    quote length) are enforced in our code, and the Phase 5 smoke test sends the exact answer schema.
- **Usage and truncation** (OpenAI-compatible responses): `usage.prompt_tokens` and `usage.completion_tokens`;
  `choices[0].finish_reason` is `"length"` when `max_tokens` cut the reply short.
- **Context limit:** the VLM runs with `--max-model-len 8192` (M2b D10). A request whose prompt plus `max_tokens` goes
  over that is expected to get HTTP 400; Phase 5 confirms it. `_post` raises a 400 as `httpx.HTTPStatusError`
  (`models.py:133`).
- **rapidfuzz:** `fuzz.partial_ratio(a, b)` gives 0–100 for the best match of the shorter string inside the longer.
  `fuzz.partial_ratio_alignment(a, b)` also gives the matched span (`dest_start`, `dest_end`). Both were checked on
  the installed 3.14.6.

### 0.5 Allowed APIs: our own code (the patterns to copy)

**Search** (`lexer_studio/retrieval/search.py`):
- `CANDIDATES = 50`, `RRF_K = 60` and `RERANK = 30` (`:21-23`).
- `run(session, chunk_set, query, mode="full", limit=10)` (`:26-61`), with modes `keyword`, `vector`, `fused` and
  `full`. `run` doesn't cap `limit`, so `mode="vector", limit=50` returns the vector candidate list.
- The keyword branch is at `:33-36`. The rerank at `:50-54` scores each entry's `embed` text.

**Model client** (`lexer_studio/models.py`):
- `_post(base_url, path, body, timeout)` at `:109-134`. Outages raise `ModelServerUnavailable`; a 400 raises
  `HTTPStatusError`.
- `embed` at `:39-61`, `rerank` at `:64-80`, `check()` at `:83-102` (`tests/test_models.py:133` asserts its 2 lines).
- Tests swap `models.transport` (`:18`).

**Test doubles** (`tests/conftest.py`):
- `FakeModelServer` (`:86-110`) routes by path and has a `down` flag. Its embeddings are hashed bags of words
  (`bag_vector`, `:74-83`), and its rerank scores are word overlap.
- The `model_server` fixture (`:113-122`), `upload` (`:145-150`) and `work_one` (`:166-174`).
- In `tests/test_search.py`: the `indexed` fixture (`:15`), the error tests (`:113-201`) and
  `test_keyword_mode_needs_no_model_server` (`:247`).

**API** (`lexer_studio/api.py`):
- The search route is `:290-333`:
  - retrieval off gives `409 retrieval_disabled` (`:297-301`);
  - missing model URLs give `503` (`:302-304`);
  - managed mode records demand and gives `503 model_server_starting` with `eta_s` (`:312-321`);
  - a missing chunk set gives `409 not_indexed` with `job_id` (`:322-328`).
- `_read_result` (`:211-215`) reads and re-validates a stored result.

**Schema** (`lexer_studio/schema.py`):
- `Block` at `:42-56` (`confidence` is `"high"` or `"low"`; `id` looks like `"p1-b3"`), `Cite` at `:73-81`,
  `ChunkOut` at `:84-93`.
- `ChunkingConfig` `:106-108`, `RetrievalConfig` `:111-115`, `ParseIn` `:118-119`, `SearchIn` `:122-124`,
  `SearchHit` `:136-142`, `SearchOut` `:145-148`.

**Data model and migrations** (`lexer_studio/db.py`):
- `_DEFAULT_RETRIEVAL` (`:31`). `_ADDED_COLUMNS` (`:35-53`), `_DROPPED_CONSTRAINTS` (`:56-59`) and `_ADDED_INDEXES`
  (`:61-63`) are applied by `init_db` (`:66-89`).
- `ChunkSet` (`:214-231`) is unique on `(parse_result_id, mode, chunk_size, embedding_model)` as
  `uq_chunk_sets_setting` (`:219-221`). In `ChunkRow` (`:234-252`), `embedding` is nullable.

**Indexing** (`lexer_studio/retrieval/indexing.py`):
- `embedding_model()` (`:24-27`), `target()` (`:30-36`) and `find_set()` (`:39-47`).
- `_index` (`:62-110`) retries outages after `RETRY_DELAYS_S = (30, 120)` (`:21`). `reindex()` is at `:113-132`.

**Chunking** (`lexer_studio/retrieval/chunking.py`):
- `entries(response, size)` (`:54-76`).
- `_Table` (`:291-408`): `of` reads header rows from `is_column_header` (`:300-327`); then `record` (`:336-344`) and
  `text` (`:346-351`).
- `_table_captions` (`:411-423`) finds only an adjacent "Table N" text block on the same page.
- `_table_rows` (`:426-452`). `_chunk` (`:474-498`) adds a table's caption to a later part's embed (`:480-482`).

**Eval** (`tools/eval_search.py`):
- It parses the document on every run (`:177`). Then `index()` (`:53-82`), `quality()` (`:85-108`) and `latency()`
  (`:111-144`).
- It refuses a database whose name doesn't end in `_eval` (`:159-160`), and needs both model URLs (`:168-169`).
- The golden queries are in `tests/fixtures/search_golden.json`: 43, of which 28 paraphrase, 6 exact, 6 table,
  2 list and 1 figure. `test_golden_search_texts_are_in_the_handbook` (`tests/test_chunking.py:322`) checks them
  against the parse.

**Fixtures** (`tests/fixtures/make_fixtures.py`):
- `Recorder` (`:78-141`).
- The continued table in `tables.pdf`, which repeats its header (`:291-293`).
- `_Flow.table` (`:708-726`), which also repeats the header on the next page; `handbook` (`:767-816`).
- `_Flow` (`:673-751`), the layout `handbook` uses, and `merge` (`:313-322`), which joins pages of several PDFs:
  both build the haystack (Phase 2).

**Managed server:**
- `model_supervisor.POD_PORTS = (18001, 18002)` (`:30`) and `tunnel()` (`:64-72`).
- `model_server.demand` (`:26-30`), `ready_clause` (`:33-34`) and `busy` (`:37-48`).
- `jobs.claim` lets index jobs wait for the server (`jobs.py:63`).

**Studio:**
- `web/lib/api.ts:99-100` (`searchDocument`); `web/lib/types.ts:129-152` (`Cite`, `SearchHit`, `SearchOut`).
- `web/components/SearchPanel.tsx`: `snippet` (`:23`), `useSearch` (`:39`), `SearchResults` (`:135`), the
  three-line snippet (`:173`) and `SearchError` (`:257`).
- `web/components/Viewer.tsx`:
  - the tabs (`:24-25`);
  - `highlightsByPage`, built from the selected hit's `blocks` (`:135-153`);
  - the scroll to the highlight (`:155-162`);
  - tabs hidden while a document is processing (`:200`);
  - the search tab (`:420-422`).
- `web/components/ConfigPanel.tsx`: the retrieval switch (`:74-97`).

### 0.6 Reference vendor research: what M2c takes

The reference vendor is an ingestion layer: it parses, chunks and extracts, and hosts no search or question
answering. These points from its public docs, its open RAG benchmark and its engineering posts (read 2026-11-13 to
2026-11-15) bear on M2c:

- **Embed one text, answer from another.** Its benchmark embedded a retrieval text in which generated summaries
  replaced the tables, but gave the answering model the plain content. M2a already keeps `embed` apart from
  `content`; answers read `content` (Phase 6).
- **Context size.** The benchmark filled the answer prompt up to 8,000 characters, at temperature 0.1. M2c starts at
  8,000 and temperature 0, and measures (Phase 9).
- **Grading.** The benchmark graded each answer right or wrong with a hosted LLM judge ("extra information is
  fine"), plus manual review. Its later posts found that single-call judges give false positives, and recommend one
  check per criterion, against a reference, compared with a baseline. M2c grades against reference answers with
  deterministic checks, uses no judge (D3), and compares every change question by question against the baseline.
- **Table summaries** for retrieval, **figure summaries**, and **merging tables continued across pages** are options
  of its chunking. In M2c, summaries become an option (D7) and continuations are linked in the index only (D4).
  Figures stay in M2b.
- **Citations:** its newest model returns word and cell boxes, and its extraction returns a page, box, source text
  and confidence. M2c returns a verified quote, its block and, for a table row, the row's cells. Word boxes aren't
  in M2c.
- **Small models at low temperature can loop** until they hit the token limit. It found that in about 0.5% of
  40,000 pages and cuts such runs with a detector. M2c caps an answer at 1,024 tokens and treats a cut-off reply as
  a failure (D6).

### 0.7 Anti-patterns (apply in every phase)

**Search:**
- Don't rewrite a query that uses websearch syntax (quotes, `-`, `or`) into an any-word query (the §0.3 pitfall).
- Don't build tsqueries with `to_tsquery` from raw words: it reads punctuation as operators and can raise.
- Don't change `CANDIDATES`, `RRF_K` or `RERANK` without a measurement that calls for it. Change one thing at a time.
- No approximate vector index: search still runs inside one document (SPEC §5 M2a).

**Answers:**
- Never build the prompt from `embed`. Quotes are checked against `content`, the document's own text.
- Never mark a quote verified unless it passes the Phase 6 check. Never use a passage number from the model without
  a range check.
- Don't store questions, answers or quotes anywhere: no table, file or cache.
- No `guided_*` fields. Don't rely on a JSON Schema keyword the Phase 5 smoke test hasn't proven.

**Index:**
- Don't merge table blocks or rewrite `content` or `cites` for continued tables: stitching is M4.
- Any change to what `entries` writes bumps `chunking.VERSION` (D5).

**Data and models** (as in M2b):
- No hosted model may see document content.
- No real document text, and no question or answer about a real document, goes in the repo, tool output, logs or
  JSON. Only numbers. Generated fixtures are synthetic, so their text may be printed.
- Logs carry ids, counts and timings only.

## Phase 1: SPEC rev 3.7, the M2c detail (approval gate)

**What to do:** write the decisions below into SPEC.md:
- §1: M2c joins the milestone table after M2a, built before M2b resumes; the status line changes;
- §5: a new section, "M2c — Grounded answers in one document", after M2a, with its Definition of Done (the table in
  Phase 10). Also M2a's search step 2 (D2) and chunking rule 6 (D4), M2b's step 6 (D7), and M2b's DoD row "Table
  summaries keep search quality", which moves to M2c;
- §3: the model server also answers questions;
- §7: the ask route, and `retrieval.table_summaries` in the upload and parse rows;
- §8: `chunk_sets.chunker` and `summary_model`, and the new unique key;
- §9: the provisional ask target (D11);
- §11: "Resolved in rev 3.7".

In `docs/m2b-plan.md`, mark Phases 3 and 7 "moved to M2c (`docs/m2c-plan.md`)", one line each.

Each decision has a recommendation. The user approves, amends or rejects each. No code is written in this phase.

| # | Gap in rev 3.6 | Recommendation |
|---|---|---|
| D1 | v1 has no answers, and M2b is on hold | Add **M2c, "Grounded answers in one document"**, to §1 between M2a and M2b: questions answered from the document's own text, each quote checked against it, its blocks highlighted, and "not found" when the document doesn't say. M2c takes M2b's model server (its Phase 3) and its table summaries (step 6, see D7). M2b's other steps wait, unchanged |
| D2 | Keyword search ANDs every word, so most natural questions get no keyword candidates (§0.1) | The keyword candidates for a plain query are the entries that match any of its words: those matching all of them first, then by `ts_rank_cd` on the any-word query. A query written with websearch syntax (quotes, `-`, `or`) keeps today's meaning |
| D3 | The eval parses the document on every run and reports only final ranks, so a miss can't be traced to a stage | Eval v2. Labels don't depend on the parse: the page, a short text the evidence holds, the acceptable answers, or `answerable: false`. Runs can start from a stored parse result. Each miss is put down to one stage: parse, chunking, candidates, rerank, context, generation or grounding. Checks are deterministic: no LLM judge in M2c. The handbook's questions also run inside a 200-page document (the haystack), and the golden set adds vocabulary, multi-part and scoped questions, so retrieval misses in a large document can show |
| D4 | A table continued on the next page without its header row gets records with no column names, and its caption reaches only the first part | Link continuations in the index only. A continuation (the rule in research §2) takes the first part's column names and caption in its `embed` text and its row entries. Blocks stay one per page, and `content` and `cites` don't change. Stitching stays in M4 |
| D5 | A chunker change leaves existing chunk sets with stale `embed` text, and nothing marks them stale | `chunk_sets.chunker`, an integer (`chunking.VERSION`, 1 for sets made before M2c), joins the set's identity, as the embedding model does. A bump makes every set stale: `lexer-studio reindex` rebuilds them, and search answers `409 not_indexed` with the job id in the meantime |
| D6 | No route answers a question | `POST /v1/documents/{id}/ask` with `{question}` (1–1,000 characters) returns `{parse_result_id, chunk_set_id, status, answer, confidence, citations, passages, context, model}`. `status` is `verified`, `unverified` or `not_found`, the names M3 uses for field statuses. It's synchronous, doesn't stream and stores nothing. It gives the same `409` and `503` errors as search, plus `502 answer_failed` when the model's reply is cut off or invalid |
| D7 | Table summaries depend on `reading.vlm`, which isn't built | A new setting, `retrieval.table_summaries` (default false), set like the rest of `retrieval`. With it on and a VLM configured, the index job writes summaries as M2b step 6 describes. `chunk_sets.summary_model` joins the identity, in one unique index with D5's `chunker`, using NULLS NOT DISTINCT. The default turns on only if Phase 9 measures a gain |
| D8 | How an answer is grounded | **Context:** the whole document when its chunks total 16,000 characters or less; otherwise the reranked hits, up to 8,000 characters (always at least the top hit). Passages are chunk `content`, never `embed`. **Reply:** JSON in the order `found`, then the citations (a passage number and an exact quote), then the answer, so the model quotes before it answers. **Check:** after normalization, a quote is verified when it appears in its passage (`exact`), or when it scores `partial_ratio` ≥ 90 against it (`fuzzy`). Phase 9 fixes these three numbers |
| D9 | A citation must point to a block, but chunks don't store each block's text, and SPEC M2a says search reads no `result.json` | The ask route reads the latest final `result.json` once per question, as `GET /parse` does, to find the block that holds each verified quote and that block's confidence. It keeps and caches nothing. Search doesn't change |
| D10 | Confidence, and what to do when retrieval finds little | `confidence` is `high` only when every citation is verified and every cited block has `confidence: high`; otherwise it's `low`. When the best reranker score is below a threshold, ask returns `not_found` without calling the model. The threshold is 0 (off) until Phase 9 fixes it |
| D11 | No speed target for answers | Provisional: ask p95 under 10 s for a 200-page document on the A5000, fixed once Phase 9 has measured it. Search keeps its 1 s target |

**Verification:**
- `grep -n "rev 3.7" SPEC.md` finds the rev note.
- §1 lists M2c, §7 lists `POST /documents/{id}/ask`, and §8 lists `chunk_sets.chunker`.
- The user's approval is recorded in the rev line.

**Anti-pattern guards:**
- Don't name the reference vendor.
- Don't promise numbers before they're measured: thresholds are "fixed in Phase 9".

## Phase 2: eval v2 (before any search change)

**What to do:**

1. **Golden format v2,** backward compatible. Each item in `search_golden.json` may add:
   - `page`: the processed page that holds the evidence;
   - `answer`: acceptable answer strings (an answer is right when its normalized text contains one of them);
   - `answerable`: true by default. Items set to `false` have an empty `expect` and no `answer`;
   - `needs_all`: false by default. When true, the question has several parts: every `expect` string must be found,
     every `answer` string must be in the answer, and `page` is a list with one page per `expect` string.

   Fill in `page` and `answer` for the 43 handbook items from the fixture's own text (the `HANDBOOK_*` constants in
   `make_fixtures.py`), and leave their types as they are, so the numbers by type compare with M2a's. Then add:
   - 6–8 unanswerable questions: ones a handbook could plausibly answer but this one doesn't, on subjects the
     haystack's filler (step 3) doesn't cover either;
   - about 5 of type `vocabulary`: the evidence uses none of the question's content words (synonyms, broader or
     narrower terms), like the two M2a misses (§0.1). Example: "Which branch stockpiles supplies for tropical
     storms?", expecting "emergency stock of water and generators", answer "Darwin Port";
   - about 4 of type `multi`, with `needs_all`: two facts from different sections. Example: "How long is the
     induction for new drivers, and which depot trains them?", expecting "five-day induction" and "trains new
     drivers for the southern region", answers "five-day" and "Adelaide Wingfield";
   - about 3 of type `scoped`: the question names a table, a figure or a page. Example: "In Table 4, who is told
     about a theft from a vehicle?", expecting and answering "Security team". A page-scoped question takes its page
     number from the parse, and the label check confirms it.
2. **A ledger fixture,** `ledger.pdf`, built in `make_fixtures.py` with `Recorder` (`:78-141`):
   - three pages: a short intro, then "Table 1: Van maintenance, September 2026" (columns Date, Van, Work and Cost;
     about 45 rows), continued on pages 2 and 3 **without** a repeated header row or a caption, then a short closing
     section;
   - draw it like `continued_part1` and `continued_part2` (`:291-293`), leaving the header out of the later parts;
   - its ground truth records the parts.

   `tests/fixtures/ledger_golden.json`, in the same format with `"fixture": "ledger.pdf"`, holds about 10 questions.
   At least 6 are about rows on pages 2–3 and need the column names to answer ("What did the brake service on NW-214
   cost?").
3. **A large document, the haystack** (§0.1 says why the fixtures alone can't show retrieval misses):
   - `filler(path)` in `make_fixtures.py`: about 194 pages from a seeded generator (`random.Random` with a fixed
     seed), laid out with `_Flow` (`:673-751`) as `handbook` (`:767-816`) is. About 12 chapters in Northwind's
     voice, on subjects the handbook doesn't cover: procurement, IT equipment, finance and expenses, facilities,
     sustainability reporting, marketing, contracts, records, travel, internal audit, data privacy and customer
     billing. Each has headings, paragraphs built from sentence templates with varied values, bullet lists, and
     captioned tables, some running over a page break.
   - Its captions are numbered from 101 ("Table 101"), so scoped questions stay unambiguous, and its footers go on
     from page 7. It never states a fact a golden question asks about, and never contradicts the handbook.
   - `manual.pdf`: the handbook's 6 pages, then the filler's, joined with `merge` (`:313-322`). The handbook comes
     first, so the golden `page` labels hold for the manual unchanged. Commit `manual.pdf`; the filler on its own
     isn't needed.
4. **Label check:** extend `test_golden_search_texts_are_in_the_handbook` (`tests/test_chunking.py:322`) to both
   golden files. Each `expect` text must be on its `page` in the parse result (for a `needs_all` item, each on its
   own page). A second test checks the filler from the generator's text, without parsing its 194 pages: no golden
   `expect` or `answer` string appears in it (whitespace collapsed, case ignored), and no caption is numbered below
   101.
5. **`tools/eval_search.py` v2:**
   - **Stored results:** `--result FILE` reads a stored parse result (`ParseResponse.model_validate_json`) instead of
     parsing, and `--save-result FILE` writes the one it made. With `--doc`, it refuses a `--save-result` path inside
     the repo.
   - **Modes:** `--modes` picks a subset of `keyword,vector,fused,full`. Keyword alone needs no model server: the rows
     are inserted without vectors (`chunks.embedding` is nullable).
   - **Haystack:** `--haystack` runs the handbook's questions against `manual.pdf` instead of `handbook.pdf`. Parsing
     its 200 pages takes about 2–4 minutes on the Mac (0.3–1.0 s per page on the text fixtures, measured
     2026-11-17); `--save-result` and `--result` skip that on later runs. It goes with the golden set only, not with
     `--doc`.
   - **Several parts:** a `needs_all` item counts as found when every `expect` string is in a top-10 hit. Its rank is
     the rank of the hit that completes the set.
   - **Types:** `--types` limits a run to some query types, and the output gives recall@10 as well as MRR by type.
     The 43 M2a items are the types `paraphrase,exact,table,list,figure`: the checks against §0.1's numbers use
     them, because a `vocabulary` question by definition shares no word a keyword search could find.
   - **Attribution:** each full-mode miss of an item with `expect` counts against the first stage that fails:
     - `parse`: no block's text holds an expected string (normalized as `_norm` does, `:40-41`);
     - `chunking`: no entry's `content` holds it;
     - `candidates`: no relevant entry is in the vector top 50 or the keyword top 50 (`search.run` with
       `mode="vector"` or `mode="keyword"` and `limit=50`). Also report finds made by only one of the two;
     - `rerank`: a relevant entry is in the fused top 30 (`mode="fused"`, `limit=30`) but not in the final top 10.

     A `needs_all` item counts against the earliest stage that loses any of its parts. On the handbook alone,
     `candidates` can't fail: its 50 entries all fit in the vector top 50. On the haystack it can.
   - **Output:** counts per stage, overall and by type; `--json` adds them. Missed fixture queries may still be
     printed, as today; an own document's never are.
   - Unanswerable items are left out of recall and MRR.
6. **Baseline:** run the tool against the model server for both fixtures and for the haystack (`--haystack`), in all
   modes, at size 1,000. Record the numbers in a new `docs/m2c-eval.md`: the baseline first, then one row per later
   change. Numbers only, plus the haystack's page and entry counts.

**References:** §0.5 (eval, fixtures, search modes); `docs/model-server.md`, which explains running the eval through
the tunnel.

**Verification:**
- The label tests pass on both fixtures, and the filler test passes.
- `eval_search.py --modes keyword --types paraphrase,exact,table,list,figure` runs with no model server configured,
  and reproduces the AND row of §0.1 on the handbook (recall@10 0.26).
- A run from `--result` gives the same scores as one that parses.
- `eval_search.py --haystack --modes keyword` runs locally on `manual.pdf`.
- The baseline is in `docs/m2c-eval.md`, including the haystack, and the pod has been deleted.

**Anti-pattern guards:**
- Don't change search, chunking or the index in this phase: the baseline must measure today's code.
- No real-document text in the golden files, the tool's output or its JSON.
- No filler sentence may answer or contradict a golden question, answerable or not.
- Don't parse `manual.pdf` in the test suite: the filler test reads the generator's text.

## Phase 3: keyword candidates (D2)

**What to do:**
1. In `search.py`, add a test for plain queries: no `"`, no word that starts with `-`, and no standalone `or` (in any
   case).
2. For a plain query, the keyword list becomes
   `WHERE tsv @@ any_q ORDER BY (tsv @@ all_q) DESC, ts_rank_cd(tsv, any_q) DESC, ordinal LIMIT 50`.
   - `all_q` is today's `websearch_to_tsquery`.
   - `any_q` is the §0.3 rewrite, built in SQL from `all_q` with `func.replace` and a cast to `TSQUERY`.
   - Other queries keep today's list (`:34-36`).
3. Update the module docstring (`:1-8`). SPEC's search step 2 was already changed in Phase 1.

**References:** §0.1, §0.3; `search.py:26-71`.

**Tests** in `tests/test_search.py`, in keyword mode, which needs no model server (like `:247`):
- a question with a word that no entry holds still gets keyword hits;
- an entry holding every word ranks above one holding fewer, even when the other's `ts_rank_cd` is higher;
- `-word` still excludes, and `"a phrase"` still means the phrase;
- a query of stop words only returns no hits and no error.

**Verification:**
- `eval_search.py --modes keyword --types paraphrase,exact,table,list,figure` on the handbook, locally: recall@10 of
  at least 0.90 (§0.1 measured 0.95 with the same rule), and MRR on exact-match queries still 1.00.
- Against the model server, in full mode, on both fixtures and the haystack: recall@10 and MRR not lower than the
  Phase 2 baseline.
  List the queries that got better and worse, not only the means.
- The numbers go in `docs/m2c-eval.md`.

**Anti-pattern guards:** §0.7 "Search". Don't touch the vector branch, the fusion or the reranker in this phase.

## Phase 4: continued tables in the index (D4, D5)

**What to do:**
1. **First, look.** Parse `ledger.pdf` and record what the parser makes of the parts on pages 2–3. Is there one
   Table block per page, with cells? Which rows have `is_column_header` set? If the parser flags a data row as a
   header on a part that has none, stop and bring it to the user before widening the rule below: research §2 found
   that looser rules join tables that aren't one.
2. **`chunking._continuations(body) -> dict[str, str]`** maps each continuation's block id to the first part's id;
   chains resolve to the first part. A Table block U continues a Table block T when all of these hold
   (`docs/research-m2-rag.md:86-92`):
   - T is the last body block on its page, with only furniture after it;
   - U is the first body block on the next page, with no heading or caption before it;
   - both have cells, and the same number of grid columns;
   - their column left edges match within 0.02 of the page width (per grid column, from cells with `col_span` 1);
   - U's header rows are absent, or repeat T's column names.
3. **`_Table.of(b, first=None)`:** a continuation takes the first part's `names`. Header rows that repeat them stay
   header rows, so records skip them, as today.
4. **Captions:** `_table_captions` maps a continuation to the first part's caption. `_chunk` then adds it to a part
   away from its caption (`:480-482`), and `_table_rows` titles the part's records with it (`:433-434`).
5. **Identity (D5, plus D7's column):** `chunking.VERSION = 2`.
   - Add `chunk_sets.chunker INTEGER NOT NULL DEFAULT 1` and `chunk_sets.summary_model VARCHAR(200)` (null until
     Phase 7) through `_ADDED_COLUMNS`.
   - Drop `uq_chunk_sets_setting` through `_DROPPED_CONSTRAINTS`. Add `uq_chunk_sets_identity` on
     `(parse_result_id, mode, chunk_size, embedding_model, chunker, summary_model)` with NULLS NOT DISTINCT through
     `_ADDED_INDEXES`. The model declares the same `Index` (§0.3).
   - `find_set`, `_index` and `eval_search.index()` write and match `chunker = VERSION` and `summary_model = None`.
6. `content`, `cites` and the Markdown don't change.

**References:** §0.5 (chunking, data model, indexing); `docs/research-m2-rag.md:86-92`.

**Tests** in `tests/test_chunking.py`, first on synthetic blocks, then on the fixtures:
- a headerless continuation's records carry the first part's names, and its chunk's embed text has the caption;
- a continuation that repeats its header gives the same records as today, plus the caption;
- no link for a next-page table after a heading or caption, with a different column count, with columns shifted
  beyond the tolerance, or after a table that isn't last on its page;
- `ledger.pdf`: every row record on pages 2–3 has the column names;
- every other fixture's entries change only by the captions added to continuation parts (compare before and after);
- in `tests/test_index.py`: a set made with chunker 1 counts as missing, and `reindex` queues it. `init_db` on a
  database with the old constraint ends with the new index only.

**Verification:**
- `uv run pytest tests/test_chunking.py tests/test_index.py tests/test_search.py` passes.
- `eval_search.py` on `ledger.pdf`: the questions about pages 2–3 are found in full mode (model server) and in
  keyword mode (locally). The handbook scores no lower than after Phase 3. The numbers go in `docs/m2c-eval.md`.

**Anti-pattern guards:** §0.7 "Index". Don't link across more than one page, or when either part lacks cells.

## Phase 5: the VLM on the model server and in the client (M2b Phase 3)

**What to do:** carry out `docs/m2b-plan.md` Phase 3 (lines 408–461) as written:
- the third vLLM process on `VLM_PORT=18003`, with M2b's flags (thinking off server-wide, one image per prompt,
  `--max-model-len 8192`, 0.5 of the GPU, started last);
- `vlm_url`, `vlm_model`, `vlm_revision` and `vlm_timeout_s` in config;
- three ports in the supervisor;
- `models.chat` and the third `check()` line;
- the tests and the pod smoke test.

Three additions, for answers:
1. `Reply` also carries `prompt_tokens` and `completion_tokens`, from `usage`. Phase 9 needs them to fix D8's sizes.
2. With `image_png=None`, the user message is a plain string (text only).
3. The smoke test also sends:
   - the Phase 6 answer schema with a prompt made from a generated fixture, checking that the reply parses and keeps
     the field order;
   - a prompt of about 16,000 characters of handbook text, recording its prompt tokens, seconds and
     `finish_reason`;
   - a prompt over 8,192 tokens, to confirm the HTTP 400 of §0.4.

**References:** §0.4; `docs/m2b-plan.md` §0.3, §0.4 and Phase 3.

**Verification**, as in M2b Phase 3:
- the model, supervisor and server tests pass;
- `lexer-studio models-check` prints three lines against the pod;
- the smoke test's JSON (numbers only) is saved locally, the script deletes the pod, and `runpod.find_pods()` comes
  back empty.

**Anti-pattern guards:** as in M2b Phase 3: no `--enable-log-requests`, no `--language-model-only` and no `guided_*`.
Never block on a question while a pod runs.

## Phase 6: the ask route (D6, D8, D9, D10)

**What to do:**

1. **Shared checks.** Move the search route's checks (`api.py:296-328`) into one helper that both routes call; it
   returns the document, the result and the chunk set.
   - Ask also needs `settings.vlm_url`. Without it: `503 model_server_unavailable`, "Answers are unavailable: …".
   - `tests/test_search.py` must pass unchanged.
2. **Schema** (`schema.py`):
   - `AskIn(question: str)`, 1–1,000 characters;
   - `AskCitation(passage: int, quote: str, match: Literal["exact", "fuzzy"] | None, blocks: list[Cite])`;
   - `AskOut(parse_result_id, chunk_set_id, status: Literal["verified", "unverified", "not_found"],
     answer: str | None, confidence: Literal["high", "low"], citations: list[AskCitation],
     passages: list[SearchHit], context: Literal["document", "search"], model: str)`.
3. **Context**, in a new `lexer_studio/retrieval/answer.py`. Its constants sit at the top, as in `search.py`:
   `WHOLE_DOC_CHARS = 16_000`, `CONTEXT_CHARS = 8_000`, `MIN_SCORE = 0.0` and `QUOTE_MIN = 90`.
   - `document`: every `chunk` entry of the set, in `ordinal` order, when their `content` totals `WHOLE_DOC_CHARS` or
     less. Their score is 0.
   - `search`: otherwise, `search.run(session, chunk_set, question, limit=search.RERANK)`, taken in score order up to
     `CONTEXT_CHARS`, always including the top hit whatever its size.
     - Skip a `table_row` hit whose row is in a chunk already taken: that chunk cites the same block with no `rows`,
       or with `rows` covering it.
     - When the best score is below `MIN_SCORE`, the status is `not_found` and the model isn't called.
   - `run(…, context="auto")` also accepts `"document"` or `"search"`, for the eval only.
4. **Prompt:**
   - a fixed English instruction: answer only from the passages; if they don't say, set `found` to false; quote
     exactly; use no outside knowledge;
   - then the passages, each as `[n] (page p)` followed by its `content`;
   - then the question.
5. **Call:** `models.chat(None, prompt, json_schema=ANSWER_SCHEMA, max_tokens=1024)`. `ANSWER_SCHEMA` has three
   fields, in this order: `found` (boolean), `citations` (an array of `{passage: integer, quote: string}`) and
   `answer` (a string).
   - `finish_reason == "length"`, an HTTP 400, or a reply that doesn't validate gives `502 answer_failed`.
   - `ModelServerUnavailable` gives `503 model_server_unavailable`.
   - Only the first 3 citations count, and a quote over 400 characters is unverified.
6. **Check** (D8). Both sides are normalized first: HTML tags, Markdown table pipes and emphasis markers removed;
   quote marks and dashes unified; casefolded; whitespace collapsed.
   - `exact` when the normalized quote is inside the normalized passage;
   - otherwise `fuzzy` when `fuzz.partial_ratio` is at least `QUOTE_MIN`;
   - otherwise unverified (`match: null`). A passage number out of range is unverified too.
   - Move `rapidfuzz` from the dev to the main dependencies (MIT).
7. **Locate** (D9), for verified citations only (an unverified one has no `blocks`):
   - a `table_row` passage: its cite, with the row's cells;
   - a chunk passage: the passage's non-furniture blocks whose normalized `block_markdown` (`lexer_studio/markdown.py`)
     holds the quote. For a `fuzzy` match, the block with the best `partial_ratio`. If none matches, all the
     passage's cites;
   - block text and `confidence` come from the result's `result.json`, read once per question.
8. **Status and confidence** (D6, D10):
   - `not_found` when `found` is false; `answer` is then null;
   - `verified` when there's at least one citation and every one is verified;
   - `unverified` otherwise. The answer is still returned, marked as such;
   - `confidence` is `high` only for a `verified` answer whose cited blocks are all `high`.
9. **Route:** `POST /v1/documents/{doc_id}/ask` returns `AskOut`. It logs one line: the document id, status, context,
   number of passages, prompt and completion tokens, and seconds. No text.

**References:** §0.4 and §0.5 (search route, schema, model client); Phase 5 (`models.chat`).

**Tests** in a new `tests/test_ask.py`. `FakeModelServer` gains `/v1/chat/completions`, which answers from a function
each test sets.
- `document` context on a small fixture; `search` context on the handbook at size 600, with `WHOLE_DOC_CHARS` patched
  low.
- An exact quote is `verified` and cites the block that holds it; a table-row passage cites the row's cells.
- A quote that isn't in its passage, or a passage number out of range, is unverified. `found: false` gives
  `not_found` with a null answer.
- Errors:
  - a cut-off reply → `502 answer_failed`;
  - the VLM down → `503`; no `vlm_url` → `503`;
  - retrieval off → `409 retrieval_disabled`; not indexed → `409 not_indexed` with the job id;
  - org B asking about org A's document → `404`.
- The request carries `structured_outputs.json`, no `guided_*`, `enable_thinking: false` and temperature 0. The
  prompt holds passage `content` and no `embed` text.
- Nothing is stored: every table's row count and the storage tree are the same after an ask, and the captured logs
  don't contain the question.

**Verification:** `uv run pytest tests/test_ask.py tests/test_search.py tests/test_models.py` passes.

**Anti-pattern guards:** §0.7 "Answers".

## Phase 7: table summaries as a retrieval option (D7; M2b Phase 7)

**Done 2026-12-01.** Summaries are made 8 requests at a time (`indexing.SUMMARY_REQUESTS`; the VLM runs 16
sequences), from at most 6,000 characters of table text (`chunking.SUMMARY_CHARS`, inside the VLM's 8,192 tokens).
A chunk holding two parts of one table gets its summary once. Measured on and off in `docs/m2c-eval.md`: full mode
unchanged on both fixtures, no gain, so the default stays off.

**What to do:** carry out `docs/m2b-plan.md` Phase 7 (lines 611–629), with the switch moved:
- **Setting:** `RetrievalConfig.table_summaries: bool = False`. The upload and parse requests already carry
  `retrieval`, and stored documents without the key read it as false.
- **Identity:** the target summary model is `vlm_model@vlm_revision` when the switch is on and `vlm_url` is set,
  otherwise null. `find_set` and `_index` match and write it; the column exists since Phase 4.
- **Summaries:** one text-only `models.chat` request per table with cells. It sends the caption, the column names (a
  continuation's come from its first part, Phase 4) and the first 20 row records, and asks for one to three
  sentences.
  - `entries` takes the summaries and puts each into the `embed` text of every chunk and table part holding that
    table, after its caption. Never into `content`, and never into row entries.
- **Outage:** an unreachable VLM retries like embeddings (`RETRY_DELAYS_S`), then fails with
  `model_server_unavailable`.
- **Eval:** `eval_search.py --table-summaries` builds the set with summaries through the same function the index job
  uses.
- A summary's text never appears in logs.

**References:** `docs/m2b-plan.md` Phase 7; §0.5 (indexing, chunking).

**Tests:**
- summaries are in `embed`, not in `content`;
- a set without summaries counts as missing once the switch is on and a VLM is configured;
- an outage retries, then fails with `model_server_unavailable`;
- with the switch off, entries are byte-identical to before.

**Verification:** against the model server, `eval_search.py` with summaries on and off, on both fixtures: no query
does worse with them on. The default stays off unless Phase 9 shows a gain (D7).

## Phase 8: Studio

**What to do:**
- **Types and API:** `types.ts` gains `AskCitation`, `AskOut` and `RetrievalConfig.table_summaries`. `api.ts` gains
  `askDocument(docId, question)`, like `searchDocument` (`:99-100`).
- **Ask, in the search tab** (changed 2026-11-18 at the user's request: one tab, "Explore", instead of an Ask
  tab): a toggle above the box picks "Find passages" or "Ask a question". The two share the box, and each keeps its
  own results. Built in `SearchPanel.tsx`; hidden while processing as search is (`Viewer.tsx:200`).
  - A question box, and the answer with numbered citation markers.
  - A status line: "Verified", "Not verified: check the quotes", or "Not found in this document". A "Low confidence"
    badge.
  - Selecting a citation sets the viewer's selected hit to that passage, with the citation's `blocks`. So
    `highlightsByPage` (`:135-153`) highlights and scrolls with no change.
  - Each citation shows its quote. Unverified ones have no highlight.
  - For `not_found`, the passages that were read, shown with `SearchResults` (`SearchPanel.tsx:135`).
  - Errors go through `SearchError` (`:257`), including the retry while the model server starts.
- **Search snippets:** show the three lines of a hit with the most query words, instead of its first three
  (`SearchPanel.tsx:23, 173`).
- **Configuration panel:** a "Table summaries" switch under the retrieval switch, built like it
  (`ConfigPanel.tsx:74-97`).

**References:** §0.5 (Studio).

**Verification:**
- In the in-app browser, on the handbook and ledger fixtures:
  - an answerable question gives a verified answer whose citation highlights the right block;
  - a ledger question about page 2 highlights the row's cells;
  - an unanswerable question shows "Not found" and the passages.
- Screenshots of generated fixtures only.
- `pnpm lint` and `pnpm build` pass. Stop the Studio when done.

## Phase 9: measurement and calibration on the model server

**Done 2026-11-19, without step 3** (table summaries wait for Phase 7, which the user paused). Results and the
calibrated values are in `docs/m2c-eval.md`. The user chose search context for every document
(`WHOLE_DOC_CHARS = 0`): it answered more questions right than the whole document on both small fixtures.

**When:** after Phases 3, 4, 6 and 7.

**What to do:**

1. **`tools/eval_ask.py`** reuses `eval_search.py`'s setup: `index()`, the `_eval` database, `--result`,
   `--haystack`, and `--doc` with `--queries`. On the haystack, `auto` context picks search mode, since the manual is
   far over `WHOLE_DOC_CHARS`. It runs `answer.run` on every question and prints numbers only:
   - answer accuracy: for answerable items, an acceptable string in the answer, and a status other than `not_found`;
   - grounding: the share of answers whose citations are all verified, and the share of verified citations whose
     passage holds an `expect` string;
   - abstention: `not_found` on unanswerable items, and wrong `not_found` on answerable ones;
   - attribution of each wrong answer:
     - retrieval: no passage holds an `expect` string (then broken down by the Phase 2 stages);
     - context: a relevant entry was in the reranked 30 but cut by the budget;
     - generation: a relevant passage was there, but the answer is wrong;
     - grounding: the answer is right, but its citations don't verify;
   - latency p50 and p95 on the haystack, a 200-page document, split into search and generation;
   - prompt tokens per character.

   `--context auto|document|search` picks the context mode.
2. **Calibrate** on the handbook. Report on the ledger, on the haystack (it shares the handbook's questions, so it
   shows how answers hold up in 200 pages; it isn't a holdout) and, if the user provides questions, on their own
   documents (locally, through the tunnel, numbers only).
   - `WHOLE_DOC_CHARS`: the largest size whose prompt, at the measured tokens per character, stays under 7,000
     tokens. That leaves room for the 1,024-token reply.
   - `CONTEXT_CHARS`: compare 4,000, 8,000 and 12,000 on accuracy and latency.
   - `MIN_SCORE`: the highest value that keeps wrong `not_found` on answerable questions at 5% or less, if it catches
     any unanswerable ones. Otherwise it stays 0.
   - `QUOTE_MIN`: print the fuzzy-verified quotes on the fixtures (synthetic text) and check them by hand.
   - `vlm_timeout_s`: it must cover a 1,024-token reply at the measured tokens per second.
3. **Table summaries:** compare on and off (Phase 7), question by question.
4. **Retrieval misses:** from the haystack's attribution, count the answerable questions lost at `candidates` and
   at `rerank`, by type (`vocabulary`, `multi` and `scoped` above all). These counts decide whether query rewriting
   comes next (see "Not in M2c").
5. **Record** everything in `docs/m2c-eval.md`. Fill in SPEC's "fixed in Phase 9" values and the ask target (D11).

**Where it runs:** a Secure Cloud pod, created, fetched and deleted by script, never left waiting on a question.

**Verification:** the DoD rows "Answers are right", "Answers are grounded", "Abstains" and "Speed measured" each have
a number and a pass or fail, and the haystack's retrieval-miss counts are in `docs/m2c-eval.md`.

**Anti-pattern guards:**
- Never report numbers on the set the thresholds were tuned on.
- No real-document text in output.
- Compare changes question by question, not only by their means.

## Phase 10: verification and the Definition of Done report

1. **Tests:** run the full suite (`uv run pytest -q`) in the background, plus `pnpm lint` and `pnpm build`.
2. **Greps:**
   - `guided_` and `language-model-only` in code, and `enable-log-requests` in scripts;
   - `.embed` in the prompt code of `retrieval/answer.py`;
   - `to_tsquery(` in `search.py`;
   - the vendor's name anywhere;
   - any `print` or log of question, answer or quote text in tools and routes.
3. **Report:** the M2c Definition of Done, each row with its evidence, and a demo on the generated fixtures.

The Definition of Done that Phase 1 writes into SPEC:

| Criterion | How it is verified |
|---|---|
| Keyword search finds candidates | `eval_search.py --modes keyword` on the handbook's 43 M2a questions: recall@10 at least 0.90, and MRR 1.00 on exact-match queries |
| Search doesn't get worse | Full mode on both fixtures and the haystack: recall@10 and MRR not lower than the Phase 2 baseline |
| Misses are attributed | The eval names a stage for every miss, on both fixtures and the haystack, recorded in `docs/m2c-eval.md` |
| Continued tables are searchable | `ledger.pdf`: every continued row record has its column names, and the questions about pages 2–3 are found |
| Answers are right | `eval_ask.py`: answer accuracy on both fixtures and the haystack, against a target fixed in Phase 9 |
| Answers are grounded | Automated: no citation is `verified` unless its quote passes the check, and every verified citation's blocks exist in the parse result. Visual check: Studio highlights them |
| Abstains | Unanswerable questions get `not_found`, and answerable ones rarely do; the rates are fixed in Phase 9 |
| Organization isolation | Automated: org B gets `404` asking about org A's document |
| Failures are reported | Automated: VLM down or not configured → `503`; a cut-off reply → `502 answer_failed`; the index job retries table summaries, then fails with `model_server_unavailable` (moved from M2b); search is unaffected |
| Nothing kept | Automated: an ask adds no rows or files, and the logs hold no question text. The model server logs no requests (M2b's configuration check) |
| Speed measured | Ask p50 and p95 for a 200-page document on the A5000; the D11 target is fixed |
| Table summaries keep search quality | With summaries on, recall@10 and MRR are not lower than without (moved from M2b) |

## Order and parallel work

1. Phase 1 must be approved first.
2. Phase 2 comes next, so the baseline measures today's code.
3. Phases 3 and 4 follow, in either order or in parallel (`search.py` and `chunking.py`). Each records its numbers.
4. Phase 5 can run any time after Phase 1, alongside Phases 2–4.
5. Phase 6 needs Phases 3 and 5. Phase 7 needs Phases 4 and 5.
6. Phase 8 needs Phases 6 and 7. Phase 9 needs Phases 3, 4, 6 and 7.
7. Phase 10 comes last.

Pod time, at $0.27/h, roughly $2 in all:
- about 1.5 h for the Phase 2 baseline (the haystack adds a third run and its entries to embed);
- about 1 h for Phase 5's smoke test;
- about 1 h for the checks in Phases 3, 4, 6 and 7;
- about 2–3 h for Phase 9.

## Not in M2c

- Handwriting, figure descriptions and the `vlm` pass (M2b).
- LLM-written context for each chunk, query rewriting, or several queries per question. Phase 9's attribution on
  the haystack shows first whether retrieval misses are what's left. If they are, the first candidate is one model
  call in the ask route that writes up to three search queries (rewordings, and sub-questions for a multi-part
  question), searched together, fused by RRF and reranked against the original question. Searching with a written
  answer instead (HyDE) isn't a candidate: a 4B model invents the numbers and codes that tables and forms hold.
- Search or answers across documents; conversations and follow-up questions; streaming; a stored question history.
- Answers from outside the document: no web search, and no answers from the model's own knowledge. A question the
  document doesn't answer gets `not_found`.
- Word-level boxes in citations.
- An LLM judge for answers.

## Rules that apply throughout

- No git: no commits or git commands unless the user asks.
- The reference vendor is never named in the repo (the M2b rule).
- Open-weight models only. No hosted model sees document content.
- Pods are Secure Cloud only. They're created, fetched and deleted by script, and never left waiting on a question.
- Real documents, and questions and answers about them, stay outside the repo. Tools print numbers only.
- English only.
- Approval goes milestone by milestone. This plan's Phase 1 is the M2c approval.
