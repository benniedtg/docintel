<div align="center">

# Lexer Studio

**Turn documents into data you can check against the original page.**

Lexer Studio is a document processing API and review workspace for PDFs and scans. It parses page layouts, extracts
fields and line items into JSON using a schema you supply, and lets you search or ask questions about an indexed
document or notebook. In Studio, citations open the supporting passage or table cell on the source page.


<p>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="Next.js 16" src="https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white">
  <img alt="PostgreSQL 18 + pgvector" src="https://img.shields.io/badge/PostgreSQL_18-pgvector-4169E1?logo=postgresql&logoColor=white">
  <img alt="Docling" src="https://img.shields.io/badge/parser-Docling-5A4FCF">
  <img alt="vLLM on Modal" src="https://img.shields.io/badge/models-vLLM_on_Modal-7C3AED">
  <img alt="uv" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json">
</p>

[Features](#features) · [Run it locally](#run-it-locally) · [Results](#results-at-a-glance) ·
[Architecture](#architecture) · [RAG evaluation](#rag-evaluation) ·
[Postgres storage](#how-postgres-stores-documents-and-answers-questions) · [Extraction and parsing](#extraction-and-parsing-benchmarks) ·
[Docs](#documentation) · [Project writeup](docs/project-writeup.md) · [Case studies](docs/case-studies.md)

</div>

---

## Features

### Parse

Get structured page content for search, analysis, or review.

- **Layout in reading order.** Read headings, paragraphs, lists, figures, key-value regions, and checkboxes as
  JSON blocks with page locations.
- **Tables, figures, and formulas.** Keep rows, columns, merged cells, and headers in Markdown or HTML tables.
  Read display equations as LaTeX and optionally generate figure summaries.
- **Tables as a spreadsheet.** A result with a table gets a Spreadsheet tab and an Excel download: one sheet per table, and a
  table that goes on over several pages as one sheet. Standard and Agentic only. Extract's values download as Excel too
  ([`docs/spreadsheet-plan.md`](docs/spreadsheet-plan.md)).
- **Signatures, in Agentic mode.** A handwritten signature becomes a block of its own, `[Signature: Ann Lee]`, with the
  name printed under or beside it. It says that a page is signed and by whom, not that the signature is genuine.
- **PDFs and scanned images.** Apply OCR, straighten rotated pages, and split two-page spreads. Accepts PDF, PNG,
  JPEG, and TIFF, up to 50 MB and 500 pages per file by default.
- **Excel and CSV files.** In Standard and Agentic mode, `.xlsx`, `.xlsm` and `.csv` files are read without a model: each
  sheet is a page, and every cell keeps its address. Studio shows the sheet as a grid beside the result, with a search for a
  column or a position such as `E:19`. Up to 500 sheets and 50,000 filled cells per file.
- **Three parse modes.** Standard is the default. Fast reads text-only PDFs by rules, with no AI model
  ([`docs/fast-mode.md`](docs/fast-mode.md)); it cannot read scans. Agentic reads each page with a vision model, with
  Standard as a per-page fallback. Identical uploads in the same organization reuse a compatible parse.

### Extract

Choose the fields you need and get JSON shaped by your schema.

- **Custom schemas and templates.** Supply a JSON Schema or adapt one of 20 Studio templates for invoices, bills
  of lading, bank statements, contracts, lab reports, and other document types. Validate the schema before running
  extraction.
- **Line items and nested records.** Read invoice line items and transactions across multi-page tables. Capture
  lists within records, such as each provider's specialties in a directory.
- **Evidence for each field.** Review supporting quotes, page locations, and table cell references where
  available. Export verified values as JSON and inspect confidence, unverified candidates, and schema issues in
  Studio.

### Split

Find the separate documents inside one PDF, such as a run of invoices followed by a contract. Check its results before
you rely on them: see the last point.

- **Categories in your own words.** Name each kind of document and describe it. Pages that fit none go to
  `uncategorized`, unless you turn that off. Start from a template, such as shipping, insurance, or healthcare, and edit
  it as a table or as JSON.
- **One segment per document, a score for every page.** Three invoices in a row are three segments, and each page belongs
  to exactly one. In Studio, a slider sets the confidence below which a page is marked for checking, and the result
  downloads as JSON or CSV.
- **Corrected by hand.** Drag a page to the document or category it belongs to. Each move is saved, shows in the JSON and
  CSV files, and can be undone.
- **Off until you give it a model server.** Split runs a larger model on a server of its own
  ([setup](docs/deploy.md#split-m6)). Until that is set, Studio shows it as "coming soon". Its accuracy target has not
  been met on files it had not seen; the results so far are in [`docs/m6-eval.md`](docs/m6-eval.md).

### Search and ask

- **Find a section or an individual row.** Search an indexed document by keyword or meaning. Table rows stay
  searchable with their column names, including when the table continues across pages.
- **Search and chat across a notebook.** Group files under one configuration and scope questions by file selection,
  metadata, or tags. A question that asks for more than a fact gets an overview and cited points under headings. A chat
  citation opens the cited file and highlights the passage in Studio.
- **Check the answer on the page.** Lexer Studio checks quoted citations against the retrieved passages and marks
  each answer as `verified`, `unverified`, or `not_found`.

### Review and automate

- **Studio and REST API.** Upload files, follow job progress, and review extracted values beside the page in
  Studio. Integrate the same document workflows through the API.
- **Batch jobs.** Parse or extract a set of documents, track progress per file, retry individual items, and
  export the results as JSON. An Extract batch also becomes one Excel file, a row per document.
- **Deployment controls.** Run open-weight models on GPU infrastructure you configure. Use organization-scoped
  API keys and set how long documents are kept after their first parse finishes.

## Results at a glance

| What | Result | Measured on |
|---|---|---|
| Search in a 200-page document | recall@10 **0.945**, MRR **0.897** | 55 golden questions, hybrid search + reranker |
| Single-document answers with checked quotes | accuracy **0.87–0.91**, **100%** of unanswerable questions answered "not found" | 3 golden documents, 135 questions |
| Answers across a notebook's files | accuracy **0.86** on the golden questions and **0.96** on ten other files | [`docs/notebook-plan.md`](docs/notebook-plan.md) |
| Answer latency, 200 pages | ask p95 **2.82 s**, search p95 **1.02 s** | production host (VPS) calling an A10 on Modal |
| Field extraction | **0.944** of values right on 89 generated documents; **0** wrong high-confidence values on the real holdout | `tools/eval_extract.py` |
| Line items and other lists | **0.999** of 2,904 cells right on generated documents | `tools/eval_extract.py --lists` |
| Parse speed | a 245-page 10-K in **about 28 s** on one A10; a re-upload in **0.04 s** | `docs/parse-speed.md` |

## Architecture

<a href="docs/assets/architecture-light.svg">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
    <img alt="Studio, FastAPI, PostgreSQL, file storage, and workers on the Docker Compose host, with separate parsing and inference services on Modal" src="docs/assets/architecture-light.svg" width="100%">
  </picture>
</a>


1. **Upload.** Studio proxies the request to FastAPI. The API saves the original to the shared file volume before
   committing the document and any parse job to Postgres.
2. **Parse.** The main worker claims the job with `FOR UPDATE SKIP LOCKED`. Standard mode can use the GPU parse
   service or run Docling locally. Fast mode runs in the worker, on the CPU. Agentic mode sends page images to a
   separate model endpoint and uses local Docling for pages it cannot read. The worker saves immutable parse
   artifacts. A second worker takes only index, extraction and split jobs, so they keep moving during a long
   parse.
3. **Index.** With retrieval enabled, the worker chunks the final result, embeds the entries on the model server,
   and writes them to Postgres. Notebook files enable retrieval automatically.
4. **Search, ask, extract, or split.** The API combines vector and keyword matches in Postgres and calls the model server
   for reranking and answers. It checks answer quotes against the retrieved passages. Extraction jobs use the same
   model server and save values with their evidence. Split jobs call a larger model on a server of its own.
5. **Expire.** The janitor deletes documents when their retention ends and finishes requested deletions.

The API never runs a model. Embedding, reranking and the VLM are three vLLM processes in one container on one GPU
(Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B and Qwen3.5-4B), reached over HTTPS with a proxy token; the server logs
no requests and writes no document text to disk.

## RAG evaluation

Search and answers are measured with `backend/tools/eval_search.py` and `backend/tools/eval_ask.py` on golden
question sets, each change compared question by question with the code before it. The full log, with every run,
is in [`docs/m2c-eval.md`](docs/m2c-eval.md).

### Test documents

| Document | Pages | Index entries | Answerable questions | Unanswerable |
|---|---:|---:|---:|---:|
| Handbook: policies, prose and tables | 6 | 50 | 55 | 7 |
| Ledger: a maintenance table over three pages | 3 | 51 | 10 | 1 |
| Haystack: the handbook's facts inside 200 pages | 200 | 1,500 | 55 | 7 |

Questions are typed: exact wording, paraphrase, other vocabulary, table lookup, multi-part, list, scoped and figure.

**Metrics.** *recall@10*: the share of answerable questions whose answer is in the top 10 hits. *MRR*: the mean of
1 / rank of the first hit that holds the answer. *Accuracy*: the answer holds an accepted answer string. *Grounded*:
every citation of the answer verifies. *Abstains*: unanswerable questions answered `not_found`.

### Retrieval quality by search mode

recall@10 / MRR with the shipped settings (50 candidates from each list, RRF k = 10, 30 reranked, chunks of 1,000
characters). The API runs `full`.

| Document | Keyword only | Vector only | Fused (RRF) | **Full (fused + reranker)** |
|---|---|---|---|---|
| Handbook | 0.855 / 0.580 | 0.873 / 0.767 | 0.909 / 0.718 | **0.945 / 0.900** |
| Ledger | 1.000 / 0.723 | 0.900 / 0.850 | 1.000 / 0.860 | **1.000 / 1.000** |
| Haystack, 200 pages | 0.709 / 0.440 | 0.818 / 0.698 | 0.855 / 0.657 | **0.945 / 0.897** |

```text
Haystack, recall@10
keyword   ███████▏    0.709
vector    ████████▏   0.818
fused     ████████▌   0.855
full      █████████▍  0.945
```

### What moved the numbers

Full mode, recall@10 / MRR (2026-11-17):

| | Handbook | Ledger | Haystack |
|---|---|---|---|
| Before: keyword list needs every word, RRF k = 60 | 0.909 / 0.873 | 1.000 / 1.000 | 0.891 / 0.852 |
| **Shipped** | **0.945 / 0.900** | **1.000 / 1.000** | **0.945 / 0.897** |

- **Any-word keyword search.** The keyword list takes any word of the question and ranks entries with every word
  first. Alone, it took keyword-mode recall@10 from 0.200 to 0.855 (handbook), 0.300 to 1.000 (ledger) and 0.200
  to 0.709 (haystack).
- **Continued tables keep their column names.** Each row of a table that runs across pages is indexed with the
  first part's column names, so rows on later pages stay searchable by column.
- **RRF k 60 → 10.** An entry found by one list alone competes with entries found by both. The value was chosen by
  replaying every question's recorded candidate lists and reranker scores offline against several variants.
- Each change was compared question by question against the code before it, in the same GPU session.

### Answer quality

Qwen3.5-4B at temperature 0, thinking off, answering from the reranked passages (up to 8,000 characters):

| Document | Accuracy | Grounded | Abstains |
|---|---:|---:|---:|
| Handbook | 0.909 | 0.902 | 1.000 |
| Ledger | 0.900 | 1.000 | 1.000 |
| Haystack, 200 pages | 0.891 | 0.940 | 1.000 |
| Haystack, production host and models | 0.873 | 1.000 | 1.000 |

Targets (fixed before these runs): accuracy at least 0.85 on each document and at least 0.85 of unanswerable
questions answered `not_found`. Every row meets them, and every unanswerable question was answered `not_found`.

Calibration choices, each measured:

- **Search context beats the whole document** for small files: on the handbook, 50 of 55 right against 48.
- **A score floor of 0.02** on the best reranked passage answers `not_found` without calling the VLM: 6 of 7
  unanswerable handbook questions skip the generation call (about 2.7 s), and no answerable question is lost.
- **Quotes must match** exactly or at `partial_ratio` ≥ 90 after normalizing; no quote in any run scored between 84
  and 99, so the threshold separates real quotes from near misses.

### Latency and cost of the model server

The production host is a VPS in Australia. Moving the model server from a GPU in Romania to an A10 on Modal in
Asia-Pacific (2026-11-25) cut search and answer time by more than half with the same quality:

| Haystack, 200 pages, 62 queries | GPU in Romania | A10 on Modal, Asia-Pacific |
|---|---:|---:|
| search p50 / p95 | 1.55 / 2.16 s | **0.62 / 1.02 s** |
| model calls p95 | 2.06 s | 0.69 s |
| ask p50 / p95 | 5.14 / 6.13 s | **2.03 / 2.82 s** |
| index 1,500 entries | 36.7 s | 14.2 s |
| VLM decode speed, p50 | 33.4 tokens/s | 58.6 tokens/s |

The answer target is ask p95 under 10 s for a 200-page document. The A10 runs on demand at about $1.55 an hour,
billed per second, and stops after 5 idle minutes.

## How Postgres stores documents and answers questions

One PostgreSQL 18 database holds metadata, the job queue, and the search index. The shared file volume holds
originals and immutable artifacts such as parse JSON, normalized PDFs, and page images.

| PostgreSQL | Shared file volume |
|---|---|
| organizations, hashed API keys and scopes | original uploads |
| documents and their settings (retrieval, parse mode, retention) | `result.json` of every parse attempt, page images, normalized PDF |
| jobs: the queue, leases, stage, time left, stats | extraction `result.json`: values, quotes and boxes |
| parse results: pointers to immutable files | |
| notebooks, conversations and messages | |
| chunk sets and chunks: text, `halfvec(1024)` embeddings, `tsvector` | |
| extractions: schema, reuse hash, counts | |
| splits: categories, and segments as page numbers with scores | |
| deletions, batch processes, model server state | |

### Core tables

```mermaid
erDiagram
    organizations ||--o{ api_keys : "hashed keys + scopes"
    organizations ||--o{ documents : owns
    organizations ||--o{ notebooks : owns
    notebooks |o--o{ documents : "files"
    notebooks ||--o{ conversations : has
    conversations ||--o{ messages : contains
    documents ||--o{ jobs : "parse / index / extract / split"
    documents ||--o{ parse_results : "immutable versions"
    jobs ||--o{ parse_results : publishes
    documents |o--o| parse_results : "latest_parse_result_id"
    parse_results ||--o{ chunk_sets : "indexed as"
    chunk_sets ||--o{ chunks : contains
    parse_results ||--o{ extractions : "extracted from"
    parse_results |o--o{ splits : "split from"
    processes ||--o{ process_items : batches
    process_items }o--o| documents : "one per file"

    documents {
        string id PK
        string org_id FK
        string sha256 "identical files reuse a result"
        int page_count
        jsonb retrieval "chunking settings"
        jsonb parsing "fast, standard or agentic"
        timestamptz expires_at "48 h after first parse"
    }
    jobs {
        string id PK
        string kind "parse, index, extract, split"
        string feature "what the user started"
        string status "queued to succeeded"
        timestamptz locked_until "lease, claimed with SKIP LOCKED"
        int attempts
        string stage "live progress"
        timestamptz eta_at
        jsonb stats
    }
    parse_results {
        string id PK
        string phase "preliminary or final"
        string storage_prefix "result.json lives here"
        string parse_version "hash of parser code and settings"
    }
    chunk_sets {
        string id PK
        string parse_result_id FK
        int chunk_size
        string embedding_model "model at revision"
        int chunker
    }
    chunks {
        string id PK
        string chunk_set_id FK
        string kind "chunk, table_row, figure, page"
        text content "shown to the reader"
        text embed "text that is embedded and indexed"
        halfvec embedding "1024 dims, pgvector"
        tsvector tsv "generated from embed, GIN index"
        jsonb cites "block ids and bounding boxes"
    }
    extractions {
        string id PK
        string identity "reuse hash"
        json schema "field order preserved"
        string storage_prefix "values and evidence in result.json"
    }
    splits {
        string id PK
        string identity "reuse hash"
        jsonb categories "the user's names and descriptions"
        jsonb segments "category, pages and scores, no document text"
    }
```

### One row per searchable entry

```sql
CREATE TABLE chunks (
  id            varchar(40) PRIMARY KEY,
  org_id        varchar(40) REFERENCES organizations,
  chunk_set_id  varchar(40) REFERENCES chunk_sets,  -- btree index
  ordinal       integer,
  kind          varchar(20),     -- chunk | table_row | figure | page (a notebook file's page summary)
  content       text,            -- what the reader sees
  embed         text,            -- what is searched: content plus caption, column names, heading path
  block_ids     text[],
  pages         integer[],
  cites         jsonb,           -- block ids and boxes to highlight; never text
  tsv           tsvector GENERATED ALWAYS AS (to_tsvector('english', embed)) STORED,  -- GIN index
  embedding     halfvec(1024)    -- Qwen3-Embedding-0.6B
);
```

A chunk set is the index of one parse result for one setting. It is immutable and unique on (parse result,
chunking mode, size, embedding model, chunker version, summary models, file context), so a re-parse or a new model
builds a new set while old citations keep resolving.

### How a question is answered

```mermaid
sequenceDiagram
    autonumber
    actor U as Studio / API client
    participant A as API (FastAPI)
    participant M as Model server (vLLM)
    participant P as PostgreSQL + pgvector
    U->>A: POST /v1/documents/{id}/ask
    A->>M: embed the question (Qwen3-Embedding-0.6B)
    A->>P: one SQL query in the document's chunk set
    Note over P: vector top 50 (cosine) + full-text top 50<br/>fused by reciprocal rank (k = 10) → top 30
    P-->>A: 30 candidates with block ids and boxes
    A->>M: rerank the 30 (Qwen3-Reranker-0.6B)
    alt best score below 0.02
        A-->>U: not_found (no generation call)
    else
        A->>M: passages up to 8,000 chars → Qwen3.5-4B, JSON schema
        M-->>A: citations (passage + quote) then answer
        Note over A: each quote checked against its passage<br/>exact, or fuzzy at partial_ratio ≥ 90
        A-->>U: verified / unverified answer + cited boxes
    end
```

The retrieval step is a single statement. In SQL terms, what `backend/lexer_studio/retrieval/search.py` builds is:

```sql
WITH candidates AS (
  (SELECT id, row_number() OVER (ORDER BY embedding <=> :question_vector, ordinal) AS rank
     FROM chunks
    WHERE org_id = :org AND chunk_set_id = :set
    ORDER BY embedding <=> :question_vector, ordinal
    LIMIT 50)
  UNION ALL
  (SELECT id, row_number() OVER (ORDER BY tsv @@ :all_words DESC, ts_rank_cd(tsv, :any_word) DESC, ordinal) AS rank
     FROM chunks
    WHERE org_id = :org AND chunk_set_id = :set AND tsv @@ :any_word
    ORDER BY tsv @@ :all_words DESC, ts_rank_cd(tsv, :any_word) DESC, ordinal
    LIMIT 50)
), fused AS (
  SELECT id, sum(1.0 / (10 + rank)) AS score   -- reciprocal rank fusion, k = 10
    FROM candidates GROUP BY id
)
SELECT chunks.*, fused.score
  FROM chunks JOIN fused USING (id)
 ORDER BY fused.score DESC, chunks.ordinal
 LIMIT 30;                                      -- the reranker sees these 30
```

`:all_words` is `websearch_to_tsquery('english', question)`; `:any_word` is the same query with `&` turned into `|`,
for plain questions. A query with quotes, `-word` or `or` keeps its websearch meaning.

**Design choices**

- **Exact vector search, no ANN index.** A document search runs inside one chunk set, at most a few thousand rows,
  so exact cosine distance is fast (database share p50 0.09 s on 1,500 entries) and recall is not traded away.
  `halfvec` halves the vector storage. A notebook search covers the chunk sets of the files in scope: the same share is
  p95 1.15–1.52 s in a worst case of 200 files, where the keyword list costs as much as the vectors.
- **Tenancy in every query.** Rows carry `org_id` (or belong to a row that does), and every query filters on it.
- **The queue is a table.** Workers claim with `FOR UPDATE SKIP LOCKED` and a 60 s lease renewed every 20 s, at most
  3 attempts; renewal and completion are fenced on the attempt number. Enqueuing shares the upload's transaction,
  so there is no document without its job, and no Redis or broker to run.
- **Results are immutable.** Each attempt writes under its own prefix; publishing records a `parse_results` row
  and moves `documents.latest_parse_result_id` in one transaction. Citations name `(parse_result_id, block id)`,
  so they still resolve after a re-parse.
- **Values stay out of columns.** Extraction values and evidence live in storage, and deletion removes the rows and
  the files together.

## Extraction and parsing benchmarks

Field extraction is scored with `tools/eval_extract.py` on Tier A (generated, 89 documents) and Tier B (real
documents, tuned on a dev half, the holdout half run once). Details: [`docs/m3-eval.md`](docs/m3-eval.md),
[`docs/m4-eval.md`](docs/m4-eval.md).

| Set | Measure | Result |
|---|---|---|
| Fields, Tier A (89 documents, 1,226 values) | accuracy | 0.944 |
| Fields, Tier B holdout (25 real documents) | `high` confidence right / wrong | 61 / 0 |
| Lists, Tier A (55 lists, 737 items, 2,904 cells) | item recall / precision / cells right | 0.999 / 1.000 / 0.999 |
| Time per document | 1 page / 11–50 pages / 51–150 pages, p50 | 12.1 s / 34.2 s / 53.7 s |

Parsing is measured with `tools/table_bench.py` and `tools/label_bench.py`. `agentic` mode (OvisOCR3) against `standard`
(Docling), on the same documents ([`docs/m4-eval.md`](docs/m4-eval.md), [`docs/table-benchmark.md`](docs/table-benchmark.md)):

| Set | Measure | `standard` | `agentic` |
|---|---|---:|---:|
| 90 generated tables | TEDS | 0.995 | 0.985 |
| Bookmarked headings, 7 documents | found as headings | 0.928 | 0.920 |
| Running headers and footers | typed as such | 0.815 | 0.951 |
| Fields, Tier B dev (26 documents) | accuracy | 0.865 | 0.928 |
| Fields, Tier B dev, scanned values | accuracy | 0.846 | 0.962 |

These are from December 2026. Since then `agentic` mode has gained headings, scanned tables and signatures:
[`docs/agentic-eval.md`](docs/agentic-eval.md).

## Run it locally

macOS with Apple silicon, as below; Linux works the same with its own package manager, and Windows through WSL2
(see below). For one server with Docker Compose, see [`docs/deploy.md`](docs/deploy.md).

### 1. Prerequisites

| Tool | Why | Install (macOS) |
|---|---|---|
| Python 3.12 + uv | backend | `curl -LsSf https://astral.sh/uv/install.sh \| sh` (uv fetches Python 3.12 itself) |
| PostgreSQL 18 + pgvector | metadata, job queue, search index | `brew install postgresql@18 pgvector` |
| Tesseract | page orientation of scanned pages (skipped with a warning if missing) | `brew install tesseract` |
| Node.js 22 + pnpm | Studio | `brew install node pnpm` (or nvm + `corepack enable`) |

Put Postgres 18's tools first on your `PATH`, so `scripts/dev_db.sh` finds `initdb` and `pg_ctl`:

```bash
echo 'export PATH="/opt/homebrew/opt/postgresql@18/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc
```

Check: `pg_ctl --version` prints 18.x.

### 2. Database

```bash
scripts/dev_db.sh
```

It creates a cluster in `.pgdata/` on port 5433 (first run only), starts it, and creates the `docintel`,
`docintel_test` and `docintel_eval` databases. The backend's default `LEXER_STUDIO_DATABASE_URL` already points at it
(`postgresql+psycopg://postgres@localhost:5433/docintel`). Stop it with `scripts/dev_db.sh stop`.

### 3. Backend

```bash
cd backend
uv sync                                   # installs the backend and its dev tools into backend/.venv
uv run lexer-studio init-db               # creates the tables (and the pgvector extension)
uv run lexer-studio create-org "Local"    # prints an org id and an API key, once: copy the key
```

The databases, the Compose project (it names the data volumes) and the server's folders keep the product's earlier name,
`docintel`.

The key starts with `dik_`. To allow deleting documents from Studio, give it that permission:

```bash
uv run lexer-studio grant-scope <first 12 characters of the key> documents:delete
```

Run each of these in its own terminal, from `backend/`:

```bash
uv run lexer-studio api      # HTTP API on http://127.0.0.1:8000 (docs at /docs)
```

```bash
uv run lexer-studio worker   # parses uploads; loads the models once, about 10 s
```

```bash
uv run lexer-studio janitor  # optional: finishes document deletions
```

The first parse downloads the layout and table models from Hugging Face.
On Apple silicon the layout model runs on the GPU (MPS); set `LEXER_STUDIO_DEVICE=cpu` to measure CPU-only speed.

The backend reads settings from `LEXER_STUDIO_*` environment variables only (it does not load `.env`). The defaults
suit a laptop; the full list is in `backend/lexer_studio/config.py`. Files and results go to `storage/`.

### 4. Studio (web)

```bash
cd web
pnpm install
cat > .env.local <<'EOF'
LEXER_STUDIO_API_URL=http://127.0.0.1:8000
LEXER_STUDIO_API_KEY=<the dik_... key from step 3>
EOF
pnpm dev
```

Open http://localhost:3000, upload a PDF, an image, an Excel or a CSV file, and watch it parse. Studio calls the API through its
own server (`web/app/api/[...path]/route.ts`), so the key never reaches the browser.

### 5. Search and answers

Standard and Fast parsing can run locally. Indexing needs an embedding endpoint, search also needs a reranker, and
answers need a vision-language model. The documented deployment runs all three on a GPU model server on Modal.
Configure the endpoints and a proxy token, then load the model settings before starting the API and worker.
[Model server setup](docs/model-server.md)

```bash
set -a; . ~/.config/docintel/models.env; set +a
uv run lexer-studio models-check  # the three models answer as search and answers need
uv run python -m lexer_studio.parse.figure_classifier   # once: installs the model that labels figures for the VLM
```

For a standalone document, turn retrieval on in Studio's Configuration panel. Use `uv run lexer-studio reindex` to
queue indexing for previously parsed documents with retrieval enabled and a missing current index. To search and
chat across files, create a notebook in Studio and add files or a folder. Queries can use each file as soon as its
index is ready.
With `LEXER_STUDIO_MODELS_MANAGED=true`, run `uv run lexer-studio models-supervisor` alongside the API and workers to keep
the server available while jobs and queries need it.

Split needs a model server of its own, a 27B model on an H100. Set it up with
[`docs/deploy.md`](docs/deploy.md#split-m6), or leave `LEXER_STUDIO_SPLIT_URL` empty to keep Split off.

### 6. Tests and tools

From `backend/`, with the database from step 2 running:

```bash
uv run pytest                      # uses the docintel_test database
uv run python tools/bench.py       # speed and memory per fixture type
uv run python tools/eval_search.py # search quality; needs the model server (step 5)
```

<details>
<summary><b>Windows (WSL2)</b></summary>

For browser access to a hosted instance or a local setup overview, see [Using Lexer Studio on Windows](docs/windows.md).

On Windows, Lexer Studio runs in WSL2.

1. In PowerShell as administrator, install Ubuntu, restart when asked, then open the Ubuntu terminal:

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

2. Clone the repo inside the Linux home folder (`~/docintel`), not under `/mnt/c/...`.

3. Install the tools (Ubuntu 24.04 ships Postgres 16, so Postgres 18 comes from the PostgreSQL apt repository):

   ```bash
   sudo apt update && sudo apt install -y curl git tesseract-ocr postgresql-common
   sudo /usr/share/postgresql-common/pgdg/apt.postgresql.org.sh
   sudo apt install -y postgresql-18 postgresql-18-pgvector
   sudo locale-gen en_US.UTF-8     # dev_db.sh starts Postgres with this locale
   echo 'export PATH="/usr/lib/postgresql/18/bin:$PATH"' >> ~/.bashrc
   curl -LsSf https://astral.sh/uv/install.sh | sh
   curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash
   source ~/.bashrc
   nvm install 22 && corepack enable   # Node 22 and pnpm
   ```

   The Postgres package also starts its own server on port 5432; Lexer Studio's runs separately on 5433.

4. Follow steps 2–6 above unchanged, in the Ubuntu terminal. Open Studio at http://localhost:3000 in a Windows
   browser (WSL2 forwards localhost).

**Alternative: Docker Desktop** (with its WSL2 backend) runs the whole stack from `compose.yaml`; follow
`docs/deploy.md` from step 5, in the repo folder.

</details>

## Tech stack

| Layer | Choice |
|---|---|
| API | Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2, psycopg 3, uv |
| Database and queue | PostgreSQL 18, pgvector (`halfvec`), full-text search, `SKIP LOCKED` jobs |
| Parsing | Docling, docling-layout-heron (RT-DETRv2), TableFormer, RapidOCR (PP-OCRv6), CodeFormulaV2, pypdfium2 |
| Agentic parsing | OvisOCR3 on vLLM |
| Search and answers | Qwen3-Embedding-0.6B, Qwen3-Reranker-0.6B, Qwen3.5-4B on vLLM; rapidfuzz quote checks |
| Split | Qwen3.5-27B-FP8 on vLLM, reading page text and page images |
| GPUs | Modal: A10 (or L40S), memory snapshots for fast starts, on demand; an H100 for Split |
| Studio | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS, KaTeX |
| Deployment | Docker Compose on one VPS, GitHub Actions for checks and deploys |

No AGPL, GPL or non-commercial dependency is in the product path (so no PyMuPDF, Surya or Marker).

## Repository layout

```text
backend/lexer_studio/
  api.py, auth.py, jobs.py, worker.py, deletion.py, db.py, storage.py
  parse/        the Docling pipeline: layout, OCR, tables, figures, orientation, chunked parsing
  vlmparse/     agentic mode: the document VLM client and its adapter to the same result format
  signatures/   agentic mode: where a page is signed, and the name printed with it
  retrieval/    chunking, indexing, hybrid search, grounded answers
  extract/      schema compiler, context, model calls, value checks, lists
  notebooks/    notebooks: files, tags and filters, search, chat, removal
  split/        finding the documents inside one PDF: page questions, whole-file outline, scores, the split job
  history/      what was run in each feature, and the pages parsed and extracted
  sheets/       a result's tables and an extraction's values as spreadsheets and Excel files
  gpu/          Modal apps (parse service, model server, vision parser, Split's model server), clients and the supervisor
backend/tools/  benchmarks and eval harnesses (eval_search, eval_ask, eval_extract, eval_split, table_bench, label_bench, bench)
backend/tests/  pytest suite with generated PDF fixtures and golden sets
web/            Studio (Next.js)
docs/           design, plans, evaluations and runbooks
SPEC.md         product and technical spec
```

## Documentation

| Topic | Where |
|---|---|
| Project overview | [Project writeup](docs/project-writeup.md) |
| Engineering case studies | [Parsing, extraction, and cited search](docs/case-studies.md) |
| Product and technical spec | [`SPEC.md`](SPEC.md) |
| Deploy on one server, GPU apps, CI/CD | [`docs/deploy.md`](docs/deploy.md), [`docs/model-server.md`](docs/model-server.md), [`docs/worker.md`](docs/worker.md) |
| Search and answer evaluation | [`docs/m2c-eval.md`](docs/m2c-eval.md) |
| Field and list extraction evaluation | [`docs/m3-eval.md`](docs/m3-eval.md), [`docs/m4-eval.md`](docs/m4-eval.md) |
| Notebooks: design and evaluation | [`docs/notebook-plan.md`](docs/notebook-plan.md) |
| Split: design and evaluation | [`docs/m6-plan.md`](docs/m6-plan.md), [`docs/m6-eval.md`](docs/m6-eval.md) |
| Parsing benchmarks | [`docs/table-benchmark.md`](docs/table-benchmark.md), [`docs/label-benchmark.md`](docs/label-benchmark.md), [`docs/symbol-benchmark.md`](docs/symbol-benchmark.md) |
| How parsing went from 2,000 s to 28 s | [`docs/parse-speed.md`](docs/parse-speed.md) |
