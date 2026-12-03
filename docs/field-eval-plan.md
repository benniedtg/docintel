# Plan: the multi-field evaluation

Status: draft 2026-12-01, on hold the same day (user); fields narrowed to accounting, legal and arXiv papers the
same day (user). Phase 0 is done. F1–F7 are not approved, nothing is downloaded.

**Why:** every quality number we have for search and answers comes from three generated documents (the handbook,
the ledger and the 200-page haystack, `docs/m2c-eval.md`). Real documents from other fields fail in other ways:
- accounting: wide statements, bracketed negatives, notes and tables that run over pages;
- legal: numbered and nested provisions, defined terms, cross-references and long compilations;
- arXiv papers: tables, symbols, formulas and two-column layout;
- every field: scans.

The 12 arXiv papers (`docs/symbol-benchmark.md`) measured symbols only. This plan builds a set of real,
openly licensed documents from three fields (accounting, legal, arXiv papers), with labels that come from each document's own source files and
never from our parser. It then measures parsing, search and answers per field. The output is a ranked list of where
each field loses information, and the next thing to build. Nothing is fixed in this plan.

Each phase is self-contained: a fresh session can run it from this file alone.

## Phase 0: facts gathered (done 2026-12-01)

**Sources.** Each has the PDF and a second, structured version of the same document, from which the labels come:

| Field | Source | Licence | Structured version |
|---|---|---|---|
| Legal | Federal Register of Legislation (legislation.gov.au): Acts, regulations, instruments | CC BY 4.0, Coat of Arms excepted ([terms](https://legislation.gov.au/terms-of-use)) | .doc/.docx/.rtf of the same compilation ([downloads](https://www.legislation.gov.au/help-and-resources/using-the-legislation-register/linking-and-downloads)); API at `api.prod.legislation.gov.au/v1/`; robots.txt sets a crawl delay |
| Accounting | Australian Government Consolidated Financial Statements (finance.gov.au) | CC BY 3.0 AU ([dataset](https://www.data.gov.au/data/dataset/93881fc9-1b6b-42f6-a21a-3448673510c0)) | the statements as .docx parts; a historical series as .xlsx on data.gov.au |
| Accounting | Commonwealth entities' annual reports (with financial statements) | varies by entity: Finance's is CC BY 4.0, one ANAO report is CC BY-NC-ND (excluded), so each is checked | .docx where the entity publishes one |
| arXiv papers | the 12 papers already in `~/datasets/arxiv-symbols` (268 pages, 104 MB on disk, nothing to download) | CC BY 4.0 (10), CC0 (2) | LaTeX sources (headings, text, tables) |
| Scans | "Scanned twins": one document per field above, rendered at 200 dpi through `make_fixtures.scanify` | as its source | the source's labels, unchanged |

Checked on 2026-12-01: the financial dataset's licence comes from data.gov.au's API.

**Our tools to reuse:**
- `tools/eval_search.py` and `tools/eval_ask.py` already take `--doc FILE --queries FILE --result FILE`. They print
  only numbers for such documents and attribute each miss to a stage (parse, chunking, candidates, fusion, rerank;
  retrieval, context, generation, grounding).
- The golden format (`tests/fixtures/search_golden.json`, `about`): `type`, `query`, `expect`, `page`, `answer`,
  `answerable`, `needs_all`.
- `tools/table_bench.py`: TEDS and TEDS-struct against an HTML reference table.
- `tools/symbol_bench.py`: the pypdfium2 text layer per page, and `fold`.
- `tools/modal_bench.py`: parsing through the deployed Modal parse app (`gpu/remote.call`), as the worker does.
- Block types (`schema.BlockType`) include `Title` and `Section Header`, which headings are checked against.

**Not available:**
- Real contracts, invoices and filled forms under an open licence. The generated fixtures stay their only cover.
- US federal works (court opinions, the CFR) are public domain, which is not one of the licences we accept (CC BY,
  CC BY-SA, CC0). F1 leaves them out unless you add them.
- The Mac's `~/.config/docintel/models.env` still names the old SSH tunnel, so search and ask can't reach the model
  server from the Mac today (F5).

## Decisions (for approval)

- **F1, fields and sources:** accounting, legal (legislation) and arXiv papers, from the sources above, each with a
  scanned twin of one document. All three get parse, search and ask measures. Each document's licence is checked and
  recorded with its URL and date. NC and ND documents are left out. Alternative: add US public-domain court opinions
  to legal as case law.
- **F2, size:** accounting and legal each get 4–6 documents and 150–400 pages, at most 250 MB downloaded in all, in
  `~/datasets/field-eval`. The arXiv papers are used where they are. That makes about 800 pages in all. Before
  downloading, I list every file with its size and you approve the list. Each field is split into dev and holdout
  halves by document (arXiv: 6 and 6), so later fixes are tuned on dev and checked on holdout.
- **F3, labels:** labels come only from the structured version, never from our parser. Each label is placed on a
  page by finding its text in the PDF's own text layer (pypdfium2), which is independent of our parser. A label that
  can't be placed is dropped and counted. A document with under 90% of its labels placed is dropped, with the reason.
- **F4, questions** for search and ask, in the golden format, from three sources:
  1. Templates over the structure: a table cell (row and column headers), a defined term in legislation (its definition), a
     line item and year in accounting (its amount, as the PDF prints it), and a section's subject (its number).
  2. Our own VLM (Qwen3.5-4B on the model server) writes paraphrase questions about one source paragraph. A script
     keeps a question only when its evidence sits on one page and shares few content words with it.
  3. Unanswerable questions are taken from another document in the same field, and kept only if their expected
     strings are absent from this document's text layer.

  No hosted model, and nobody but you, reads the text. You check 20 questions per field on a local review page
  (about 15 minutes) before the runs. Because the VLM that writes the type 2 questions also answers in `eval_ask`,
  answer accuracy is reported per question source. *Recommended.* Alternative: templates only, which is fully
  automatic but covers only lookup questions.
- **F5, where it runs:** parsing goes through the deployed Modal parse app, as production does, and each result is
  kept for reuse (`--result`). Search and ask run from the Mac against the Modal model server once
  `~/.config/docintel/models.env` holds the Modal settings, a step that is already yours. *Recommended.* Alternative:
  run them on the VPS with the set mounted, as Phase 6 of `modal-models-plan.md` did.
- **F6, measures** (no targets: this is a baseline):
  - Parse, per document, then per field, digital and scanned twin side by side:
    - text recall: words of the source found in the parse, folded;
    - order: the source's word order kept (longest common subsequence over source length);
    - headings: source headings found as `Title` or `Section Header` blocks;
    - tables: TEDS and TEDS-struct per source table, matched to the parsed table that overlaps it most;
    - numbers: numeric tokens of the source found (accounting).
  - Search: recall@10 and MRR, and misses by stage (`eval_search.py`).
  - Ask: accuracy, grounding, abstention, and misses by stage (`eval_ask.py`).
- **F7, rules:**
  - The set, the labels, the questions and the stored results stay in `~/datasets/field-eval`, outside the repo.
  - Tools print and write numbers only. The review page (F4) and examples stay local.
  - The report credits the CC BY sources as they require.
  - Downloads respect each site's crawl delay, with at least 3 s between requests.

## Phase 1: approval (gate)

You approve F1–F7 or change them. This file records the decisions. SPEC needs no change: this plan measures and
builds nothing in the product.

## Phase 2: the set

1. `tools/make_field_set.py MANIFEST OUT`. The manifest lists each document: field, split, PDF and structured version
   (a URL, or a local path for the arXiv papers), licence URL, and licence as read. The tool:
   - downloads with a delay between requests and resumes after an interruption;
   - writes `meta/licences.json` with the URLs and dates;
   - makes the scanned twins.

   No parsing yet.
2. Pick the documents. Legal: one long Act, a regulation with schedules and tables, and a short instrument.
   Accounting: one year of the consolidated statements and 2–3 entity annual reports. arXiv: the 12 papers, split
   so each half mixes subjects. Scans: one twin per field.
3. List every file with its size (HTTP HEAD). You approve the list (F2), and only then the download runs.

Check: every document has both files and a recorded licence; the page counts and the total size are within F2.

## Phase 3: labels

`tools/field_labels.py DATA_DIR` writes `labels/<doc>.json` from each structured version:
- **paragraphs:** text in source order;
- **headings:** text and level;
- **tables:** an HTML reference each, as `table_bench` expects;
- **numbers** and **defined terms;**
- **page:** each label placed on a page through the text layer (F3).

It prints numbers only: labels per kind, and the share placed per document.

Check: at least 90% of labels placed on every document kept; the dropped documents are listed with their reasons.
Spot-check five labels per field yourself, on the review page that Phase 5 also uses.

## Phase 4: parse measures

`tools/field_bench.py DATA_DIR [--parse modal|keep] [--json OUT]`:
- parses each PDF through the Modal parse app (`gpu/remote.call`), or reuses the stored result;
- scores F6's parse measures;
- prints them per document, per field, and digital against scanned twin;
- records Modal's seconds and pages.

Tests: the measures on a tiny synthetic document with known answers (in `backend/tests`, generated text only).

Check: every kept document scored; the scanned twins below their digital originals (if not, the twin is suspect);
the arXiv numbers consistent with `docs/symbol-benchmark.md`.

## Phase 5: questions

`tools/field_questions.py DATA_DIR` writes `golden/<doc>.json` (F4):
- template questions;
- VLM paraphrase questions;
- unanswerable ones.

It also writes `review.html` in the data directory: 20 questions per field, each with its evidence and page image,
which you mark keep or drop.

Check:
- each field has at least 40 answerable and 5 unanswerable questions after your review;
- each question's evidence is placed on a page (F3);
- your drop rate is recorded per question source.

## Phase 6: search and ask

`tools/field_eval.py DATA_DIR`:
- runs `eval_search.py` and `eval_ask.py` per document with `--doc --queries --result`;
- reads their JSON;
- aggregates per field and split, misses by stage included.

The model server is started and released by script, and nothing waits on a question while it runs.

Check: every field reported, with dev and holdout apart; a fixture run (the handbook) through the same wrapper
matches `docs/m2c-eval.md`.

## Phase 7: the report

`docs/field-eval.md`:
- the set (fields, documents, pages, licences, credits);
- per-field parse, search and ask numbers, digital and scanned;
- the misses by stage;
- the five biggest losses ranked by questions lost.

For each loss it names what would fix it: a VLM table re-read, formula LaTeX, OCR or layout changes, chunking
by provisions, and so on. It recommends the next build. The memory and `docs/m2c-plan.md` link to it.

## Definition of done

| Item | Evidence |
|---|---|
| Accounting, legal and arXiv; accounting and legal 4+ documents and 150+ pages each; licences recorded | `meta/licences.json`, the report's set table |
| Labels from structured sources, 90%+ placed per document kept | Phase 3 output in the report |
| Parse measures per field, digital and scanned | `field_bench.py` JSON |
| 40+ answerable and 5+ unanswerable questions per field, reviewed | `golden/`, the review counts |
| Search and ask per field, dev and holdout, misses by stage | `field_eval.py` JSON |
| Ranked losses and a recommended next build | `docs/field-eval.md` |

## Not in this plan

- Fixing what it finds. Each fix gets its own plan, measured on dev and checked on holdout.
- Contracts, invoices and filled forms: no openly licensed real sources were found.
- Medicine and historical scans, dropped 2026-12-01 (user). For a later plan: PubMed Central's S3 bucket
  `pmc-oa-opendata` has each article's PDF, JATS XML and a `license_code`, and CC0 historical OCR articles.
- Handwriting (M2b, on hold), and formula LaTeX (`docs/symbol-benchmark.md`, option 2).
- US public-domain sources, unless F1 adds them.

## Rules that apply throughout

- Never label from our own parse output; the structured version or the text layer only.
- No document text in the repo, in tool output or in JSON; numbers only. Tests use generated text.
- No hosted model sees document content: questions come from templates or our own VLM.
- Every Modal run stops by script. No download starts before you approve its file list.
