# Notebook plan: a folder of documents you can chat with

Status: approved 2026-12-16. D1–D4 chosen by the user on 2026-12-15, D11 (file info and tags) on 2026-12-16, and
D5–D10 approved as recommended on 2026-12-16. N0 done: SPEC.md rev 4.2 holds the contract (§5 "Notebooks", §7, §8,
§11), including details settled there (a pending replacement is `documents.replaces_id`; `409 notebook_full`). Work
is on branch `notebook`, built phase by phase by subagents.

A notebook is a folder of documents inside docintel. Its parse configuration is chosen once, before any file is
parsed. Every file added is then parsed, chunked and embedded on its own, and the index stays in step as files are
added, replaced or removed. A chat answers from the notebook's files, with each quote checked and highlighted on its
page, as M2c does for one document.

Sources:
- research of 2026-12-15: LlamaCloud Index v2 (directories and indexes) and the deprecated v1 (pipelines), from the
  LlamaIndex developer docs; NotebookLM, from Google's help center (it now calls the product "Gemini Notebook").
  Condensed in §0, URLs at the end;
- SPEC.md rev 4.1: §1 (cross-document answers listed as not yet scheduled), §3, §5 "M2a" and "M2c", §7, §8;
- the code at `7fd699f` (§1).

## 0. What others do

### 0.1 LlamaCloud Index

| | v2 (current) | v1 (deprecated) |
|---|---|---|
| Objects | **Directory** holds files; **Index** is made from one directory (`source_directory_id`). Creating the index starts its first sync | **Pipeline** with data sources, a data sink, `transform_config`, `embedding_config`, `llama_parse_parameters` |
| Parse config | A saved configuration (`parse_v2`, `tier`: `cost_effective` by default, `agentic`, ...), referenced from the index at creation. Changing it later: not documented; "an index can't be updated after creation" | `llama_parse_parameters` on the pipeline; editable in the UI, effect on existing files not documented |
| Chunking | Fixed: sentences, 1,024 tokens, 200 overlap. Not configurable | `auto` (`chunk_size`, `chunk_overlap`) or `advanced`: segmentation `none`/`page`/`element`, then chunking `none`/`character`/`token`/`sentence` |
| Embedding | Managed, no choice | Chosen (OpenAI and others), the user's key |
| Sync | `POST /indexes/{id}/sync`, async; one at a time (`409`), rapid calls `429`; cancel endpoint. Unchanged files skipped by content fingerprint and `source_modified_at`; a metadata-only change doesn't re-parse; files removed from the directory lose their chunks. No schedule: call sync yourself (they suggest daily cron) | `sync_interval` per data source (6, 12 or 24 h), or a manual sync ("incremental ingestion") |
| File identity | Re-uploading with the same `unique_id` replaces the file | — |
| Connectors | Connected folders (Google Drive, SharePoint, S3, Confluence), refreshed about daily or "Sync now". A folder refresh does not sync the index | Nine connector types |
| Status | Index-level only: `ready`, `failed`, others in progress; `error_message`, `last_synced_at` | Per file `SUCCESS`/`ERROR`/`PENDING` with a counts endpoint; the index is queryable once one file succeeds |
| Metadata | A `metadata` JSON object per file, set at upload. Search filters it with `custom_filters` (`eq`, `ne`, `gt`, `lt`, `gte`, `lte`, `in`, `nin`); `static_filters` pick files by id. A metadata-only change doesn't re-parse | `search_filters` (key, value, operator, and/or). `files_via_metadata`: an LLM picks files by name and metadata. Filters can be inferred from the question (`search_filters_inference_schema`) |
| Retrieval | `POST /retrieval/retrieve`: hybrid by default (vector and full-text weights), rerank on by default, `top_k` up to 500, metadata filters. A hit gives content, scores, file id and a page range; no citation object | Dense and sparse top-k, `alpha`, reranking, and four modes: `chunks`, `files_via_metadata`, `files_via_content`, `auto_routed` (an LLM picks files) |
| Chat | Sessions over up to 10 indexes, streamed (SSE) with tool calls; can look at page screenshots when stored | Playground tests retrieval only |
| Limits | 2,000 files per directory (pay as you go), 20,000 (Pro); 512 MB and 10,000 pages per file | — |

### 0.2 NotebookLM

- **Sources:** PDF, Office files, text, Markdown, Google Docs/Slides/Sheets, images, audio, web and YouTube URLs. Up to
  50 sources (free) of up to 500,000 words or 200 MB each. Sources get labels of their own once there are 5 or more.
- **Sync:** Google Drive sources update every few minutes and when the notebook opens, or with "sync" on the source.
  Outputs made before a source changed stay as they were.
- **Chat:** answers only from the sources; inline citations show the quote on hover and open it in context. The user
  ticks which sources a question uses. History is kept per user and can be cleared. "Configure chat" sets a style and
  a length.
- **Notes:** a reply can be saved as a note, with its citations; notes can become sources.
- **Generated outputs:** mind maps, audio and video overviews, flashcards and quizzes, reports, slide decks, and more.

### 0.3 What we take

- **Taken:**
  - the config is chosen before the first parse, for the whole notebook;
  - unchanged files are skipped by fingerprint (we have SHA256), and a file is replaced by path, like `unique_id`;
  - removing a file removes its chunks;
  - status per file plus counts for the notebook, which answers once one file is ready (v1's rule);
  - hybrid search and reranking on by default;
  - source ticking to scope a question;
  - key/value metadata per file, filtered with LlamaCloud's operators, and editable without a re-parse (D11);
  - stored chat history;
  - one configuration change at a time (`409`, like one sync at a time).
- **Not taken:**
  - fixed token chunking: we keep our structure-aware chunker, with its size in the notebook config;
  - hosted embeddings: the model server stays ours;
  - LLM file routing (`files_via_*`, `auto_routed`): only if the eval shows whole-file questions failing (§5);
  - metadata written by a model (summaries, document types, labels) and filters inferred from the question: later,
    on top of D11;
  - connectors in the first version (D1);
  - generated outputs and notes.
- **Kept from docintel:** every answer's quotes are checked against the passage and highlighted on the page (block
  boxes, table cells). Neither product documents box-level citations; LlamaCloud gives a page range.

## 1. What we have (code at `7fd699f`)

- **One pipeline per document.** Upload → parse job (`documents.parsing`: `fast` or `vision`; `documents.enhance`) →
  a final result is published → with `documents.retrieval.enabled`, an index job → an immutable chunk set
  (`chunk_sets`, `chunks` with `halfvec(1024)` and `tsvector`).
- **Search and ask are per document.** `retrieval/search.py` `run(session, chunk_set, ...)` takes one chunk set:
  50 vector + 50 keyword candidates, RRF (k = 10), rerank 30. `retrieval/answer.py`: 8,000 characters of context,
  abstain below a reranker score of 0.02, JSON reply with at most 3 quotes, quote check and block location.
- **An identical file is parsed once** per organization (SHA256 reuse, §3).
- **Batches** (`/v1/processes`, `processes.py`): up to 1,000 documents with one config chosen before parsing, run in
  order. Immutable once made, parse or extract only, no index. Studio's `BatchProcessForm` already has multi-file
  upload and the Fast/Vision choice.
- **Expiry:** a new upload stores `retention_hours` (48 by default); the janitor deletes it 48 h after its first parse.
- **Deletion** is one pipeline (`deletion.py`), with a purger per content table.
- **Missing:** a lasting group of documents, search over many chunk sets, conversations, and serving an old chunk set
  while a new one is built (today a changed retrieval setting answers `409 not_indexed` until reindexing ends).
- **Metadata today:** a document row has its filename, content type, size, SHA256, page count and upload time. The
  ParseResult has no document title or dates. A chunk's `embed` text starts with its heading path, not the file's
  name, so a question that names a file can't match on it.

## 2. Decisions

Chosen by the user, 2026-12-15:

- **D1 — The folder is in docintel.** A notebook owns its files. Studio uploads files or a whole local folder
  (`webkitdirectory`), keeping each file's relative path. Cloud connectors come later, on top (§4, not scheduled).
- **D2 — Notebook files don't expire.** They are uploaded with `retention_hours` null and kept until removed or the
  notebook is deleted. Loose uploads keep the 48 h rule.
- **D3 — One config per notebook, re-processed on change.** Changing it re-parses (parsing or enhance changed) or
  re-indexes (only retrieval changed) every file; each file's old index keeps answering until its new one is ready.
- **D4 — Conversations are stored** with the notebook and purged with it. Logs keep ids and counts only, never text.

Chosen by the user, 2026-12-16:

- **D11 — File info and tags, with filters.** Two kinds of metadata, designed in §3 "Metadata and filters":
  - **file info** comes from what docintel already knows (path, type, pages, upload time, parse mode) plus a title.
    The file's title and path go into each chunk's `embed` text, so questions naming a file find it;
  - **tags** are key/value pairs the user sets per file, at upload or later. They are never embedded, so editing them
    re-parses and re-indexes nothing.

  Search and chat take `filters` over both. Metadata written by a model, and filters inferred from the question, are
  later and not scheduled.

Recommended, open:

- **D5 — A document belongs to at most one notebook** (`documents.notebook_id`). The same file in two notebooks is
  two documents; SHA256 reuse means it is parsed once. Removing a file is then deleting its document, through the
  pipeline that exists.
- **D6 — A file is identified by its path in the notebook.** Same path, same SHA256: unchanged, no job. Same path, new
  SHA256: a replacement. The new document is parsed and indexed, then the old one is deleted. A path absent from a
  re-uploaded folder is removed only when the user confirms it.
- **D7 — Limits:** 200 files per notebook (`DOCINTEL_NOTEBOOK_MAX_FILES`), with the existing 50 MB and 500 pages per
  file. Rough size: 200 files of 50 pages at about 300 index rows each is 60,000 rows.
- **D8 — Search over the notebook is today's search over many chunk sets.** It uses exact distance first. HNSW (with
  pgvector's iterative scan for the filter) comes only if p95 at 200 files misses the target. Candidate counts and a
  per-file cap are set by the eval.
- **D9 — Chat turns are rewritten, then asked.** With history, the VLM (Qwen3.5-4B) first rewrites the message into
  a standalone question from the last 6 turns. The M2c pipeline then answers it over the notebook. It is synchronous
  like ask; streaming comes later. Passages are labelled with file and page.
- **D10 — Studio:** a Notebooks page. "New notebook" asks for a name, then the configuration, then files.

## 3. Design

### Data model

- `notebooks(id, org_id, name, config jsonb, config_version int, lifecycle, created_at, updated_at)`. `config` is
  `{parsing, enhance, retrieval: {chunking, table_summaries}}`, validated by the existing `ParseConfig`,
  `EnhanceConfig` and `RetrievalConfig`. `retrieval.enabled` is always true in a notebook.
- `documents.notebook_id` (nullable), `documents.notebook_path` (relative path), `documents.notebook_config_version`
  (the config its current result and chunk set were made with). The notebook copies its config into the document's
  existing `parsing`, `enhance` and `retrieval` columns, so the parse and index jobs run unchanged.
- One current document per path: unique on `(notebook_id, notebook_path)` among current documents. A replacement is
  marked as pending until its index is ready.
- D11: `documents.tags jsonb` (default `{}`) and `documents.title` (written by the index job). A new retrieval setting,
  `retrieval.file_context` (false by default, always true in a notebook). `chunk_sets.file_context` (the prefix text,
  or null) joins the chunk set's identity, as `summary_model` does.
- `conversations(id, org_id, notebook_id, title, created_at, updated_at)` and
  `messages(id, org_id, conversation_id, role, content, document_ids, filters jsonb, citations jsonb, status,
  created_at)`.
  `citations` hold ids (document, parse result, block, cells), as search hits do.

### Files and their status

A file's status comes from its jobs, not from a new column:

| Status | When |
|---|---|
| `queued` | Its parse job is queued |
| `parsing` | Its parse job runs; `stage` and `eta_s` come from the job |
| `indexing` | Final result published, index job queued or running |
| `ready` | A chunk set for the notebook's config exists |
| `updating` | Ready with an older config or file version, its new parse or index in progress (still searchable) |
| `failed` | Parse or index failed; the error code comes from the job, and the file can be retried |

The notebook reports counts per status and is searchable once one file is ready. A chat answer says how many files
are still processing.

### Keeping in step

- **Add:** `POST /v1/notebooks/{id}/files` (multipart, with `path`) makes a document with the notebook's config and
  enqueues its parse. The index job follows on its own (retrieval is on).
- **Re-upload a folder:** Studio computes each file's SHA256 in the browser (Web Crypto) and sends a manifest
  (`POST /v1/notebooks/{id}/sync-plan`: path, size, sha256). The answer lists files to upload, unchanged files, and
  paths missing from the folder. Only changed and new files are sent, and missing ones are removed only on the user's
  confirmation.
- **Replace:** the same path with new bytes makes a new document. When its chunk set is ready the old document is
  deleted. Until then the old one answers.
- **Remove:** `DELETE /v1/notebooks/{id}/files/{document_id}` deletes the document through `deletion.py`: gone from
  search at once, purged by the janitor.
- **Config change:** `PATCH /v1/notebooks/{id}` with a new config raises `config_version` and enqueues per file:
  - a re-parse when `parsing` or `enhance` changed;
  - otherwise a reindex when only `retrieval` changed.

  Studio shows the estimated time first (the ETA model's seconds per page times the pages). A second change while
  one is running gets `409 config_change_running`.
- **Serving the old index:** a notebook search uses, per file, the chunk set for the current config when it exists,
  else that file's newest chunk set. Single-document search keeps its `409 not_indexed`.

### Metadata and filters (D11)

**File info** is what docintel already knows about each file, plus a title:

| Field | From |
|---|---|
| `file.path` | The relative path the file was uploaded with |
| `file.type` | `content_type` |
| `file.pages` | `page_count` |
| `file.uploaded_at` | `created_at` |
| `file.mode` | `parsing.mode` (`fast` or `vision`) |
| `file.title` | The first `Title` block on the first two pages of the final result, else the filename without its extension. The index job writes it to `documents.title` |

**File context in the index.** With `retrieval.file_context` on, each entry's `embed` text starts with the file's
title and path ("Annual report 2024 — reports / 2024 / annual (pdf) › Appendix › Table 3"), before the heading path. Its
`content` doesn't change. `tsv` is made from `embed`, so keyword search matches file names too. The prefix only changes
with a new document (a re-upload or a move is a new document by D6) or a re-parse that finds another title. Loose
documents keep the setting off, so their chunk sets stay valid.

**Tags** are key/value pairs on a file:
- keys match `[a-z0-9_]{1,40}`, at most 20 per file;
- a value is a string of up to 200 characters, a number or a boolean. A date is a `YYYY-MM-DD` string, so it sorts
  correctly as text.

Where tags come from:
- **at upload:** a `tags` form field (JSON) on `POST /v1/notebooks/{id}/files`. Studio can give one set of tags to
  every file in an upload or folder;
- **edited later:** `PATCH /v1/notebooks/{id}/files/{document_id}` `{tags}` replaces a file's tags.
  `POST /v1/notebooks/{id}/files/tags` `{document_ids, set?, unset?}` changes many files at once;
- **listing:** `GET /v1/notebooks/{id}/tags` lists the keys in use, with each value's file count, for the filter bar.

Tags are never embedded, so an edit is a row update: nothing is re-parsed or re-indexed.

**Filters.** Notebook search and chat messages take `filters`, a list of up to 10 `{field, op, value}`, all of which
must hold:
- **fields:** `tags.<key>` and the `file.*` fields above;
- **operators:** LlamaCloud's `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `in` and `nin`, plus `prefix` for `file.path` (a
  folder). Comparisons are numeric for numbers and textual for strings;
- **a missing tag:** a file without the tag matches no condition on it;
- **errors:** an unknown field, an operator that doesn't fit the field, or a value of the wrong type gives
  `400 invalid_filter`, naming the filter's position.

**Scope first, then search.** Filters and the ticked `document_ids` pick the notebook's documents in one query on
`documents`. Search then runs over those documents' chunk sets only, so a filter never drops a hit after ranking.
Responses carry `scope: {files, ready}`. With no file in scope, search returns no hits and chat answers `not_found`,
saying no file matches.

Tag values and filters are user content: they are purged with their document and never logged (counts only).

### Search

`POST /v1/notebooks/{id}/search` `{query, document_ids?, filters?, limit?}`:
- the chunk sets resolved above, narrowed by the scope (ticked `document_ids` and `filters`);
- vector and keyword candidates filtered by `chunk_set_id = ANY(...)` and `org_id`, then RRF and rerank as today;
- each hit also carries `document_id`, `filename`, `path` and `title`.

`search.run` takes a list of chunk sets, and the per-document route passes one.

### Chat

- `POST /v1/notebooks/{id}/conversations` makes a conversation.
- `POST /v1/notebooks/{id}/conversations/{cid}/messages` `{content, document_ids?, filters?}` runs:
  1. **Rewrite** (when there are earlier turns): the last 6 turns and the message give a standalone question,
     constrained JSON, temperature 0;
  2. **Search** the notebook with that question;
  3. **Answer** with the M2c pipeline: context budget, abstain threshold, JSON reply with quotes first, quote check,
     block location. Passages read `[n] (file name, page p)`. Since N7 a question that asks for more than a fact gets
     a detailed answer (§4, N7);
  4. **Store** both messages: content, citations and status (`verified`, `unverified`, `not_found`). The user's message
     keeps its `document_ids` and `filters`, so the history shows what each question was asked over.
- `GET` lists conversations and messages, and `DELETE` removes a conversation.
- A citation whose document was later replaced or removed is shown as "source removed".
- Errors are the M2c ones (`503 model_server_starting`, `503 model_server_unavailable`, `502 answer_failed`), plus
  `409 notebook_not_ready` when no file is ready.

### Deletion and retention

- Notebook files have `retention_hours` null (D2).
- `DELETE /v1/notebooks/{id}` makes the notebook `deleting` (404 everywhere at once), deletes every member document
  through the deletion pipeline, purges messages and conversations (new purgers), then deletes the notebook row. A
  receipt like a document's.

### Studio

- **Notebooks page:** a list with names, file counts and status counts.
- **New notebook:**
  1. a name;
  2. the configuration: the Fast/Vision choice and figure summaries from `BatchProcessForm`, chunk size and table
     summaries from `ConfigPanel`;
  3. files or a folder, with optional tags for all of them;
  4. the file list with live status.
- **Notebook view:**
  - **Sources** (left): files grouped by folder, each with its title, path, status, pages and tag chips, a tick for
    scoping, and Replace or Remove. A tag editor per file, and "Tag" for several selected files;
  - **Filter bar** (above the chat): chips for folder, type and `tag = value`, filled from `GET .../tags`, and
    "N of M files in scope";
  - **Chat** (centre): conversations and messages with numbered citations. A citation opens the document viewer in
    a split pane, scrolled to its page with the blocks highlighted;
  - **Settings:** the config, with a change confirmed against its re-process estimate.

## 4. Phases

Each phase is self-contained, ends with tests and a short result note here, and is committed by the user.

- **N0 — Approve.** D5–D10 decided. SPEC rev 4.2 adds notebooks to §1, §5, §7 and §8. No code.
- **N1 — Notebooks and files (API).**
  - Build: the tables and columns; create, read, list, rename and delete; add and remove files; config copied into
    documents; expiry exemption; file status and counts. D11: tags at upload, `PATCH` and bulk tag edits,
    `GET .../tags`, file info and `documents.title` in the file list.
  - Done when: tests cover org isolation, config validation (vision refused when unavailable, as batches do), the
    file limit, tag validation (keys, count, value types), a tag edit enqueuing no job, status from job states, and
    deletion purging everything.
- **N2 — Keeping in step.**
  - Build: identity by path, unchanged skip, replacement, the sync plan, config change with re-parse or reindex, and
    serving the old chunk set meanwhile.
  - Done when tests show:
    - replacing a file never leaves its path unsearchable;
    - a config change re-processes every file once;
    - an unchanged re-upload enqueues nothing.
- **Result N1–N2 (2026-12-16):** built in `backend/docintel/notebooks.py`, the notebook routes in `api.py`, and hooks
  in `indexing.py` (title, swap, config version) and `deletion.py` (janitor sweep). Tests:
  `tests/test_notebooks.py` and `tests/test_notebook_sync.py`, 118 tests. The full suite passes: 2,414 passed, 1
  skipped, 1 expected failure. Each phase was reviewed and its findings fixed. Main ones:
  - notebook files can't be given other settings through the document re-parse route or batches (`409 notebook_file`);
  - `DELETE /v1/documents/{id}` on a notebook file also removes its pending replacement;
  - the janitor finishes swaps a crash missed, and retries failed file deletions of a deleting notebook;
  - the notebook row is always locked first.

  Settled while building:
  - `POST /v1/notebooks` returns 201;
  - `DELETE /v1/notebooks/{id}` is idempotent: `202 {id, status, files_remaining}`;
  - a config `PATCH` keeps the sections it leaves out;
  - a config change while any file still has a queued or running job is `409 config_change_running`;
  - notebooks need an embedding URL (`503 model_server_unavailable`);
  - a replacement takes its file's tags unless the upload sends tags.
- **N3 — Search over the notebook and its eval.**
  - Build: `search.run` over many chunk sets, the notebook route, and scoping. D11: `filters`, scope resolved before
    search, and `retrieval.file_context` in the chunker and the chunk set identity. A multi-document golden set: the
    handbook, the ledger, the 200-page manual, plus public documents, with tags. Its questions find one file among
    many, ask "which file says", name a file by its title, need two files, or come with filters.
  - Done when:
    - recall@10 and MRR are no lower than per-document search on the same questions;
    - file context is measured on and off. It must help the questions that name a file and not lower the others;
      if it lowers them, the choice comes back to the user;
    - every filtered question's hits come only from files in scope (automated), and `invalid_filter` names the
      filter;
    - p95 at 50 and 200 files is measured on the VPS. HNSW is added only if p95 is over 1 s.
  - **Result, code part (2026-12-17):**
    - Built: `search.run` over many chunk sets, `POST /v1/notebooks/{id}/search` with scope and filters, and file
      context in the chunker and the chunk-set identity (`uq_chunk_sets_identity_fc`).
    - Tools: `tools/eval_search.py --notebook --file-context on|off|both` with `tests/fixtures/notebook_golden.json`
      (10 files, 44 questions; labels checked against the fixtures' own text layer), and `tools/notebook_bench.py`.
    - Tests: `tests/test_notebook_search.py` and `tests/test_notebook_eval.py`. Full suite: 2,556 passed, 1 skipped,
      1 expected failure.
    - Review fixes:
      - the path is written as words (`reports / 2024 / annual (pdf)`), because Postgres reads a plain path as one
        token;
      - the per-document baseline always comes from sets without file context;
      - status counts only sets search can serve;
      - `file_context` is refused on loose documents.
    - On the Mac, the database part of search at 50 files × 300 rows: p95 101 ms.
    - **Eval (2026-12-18, Modal `docintel-models`, run twice, 44 questions):**

      | | recall@10 | MRR, run 1 / run 2 |
      |---|---|---|
      | File context on | 0.955 | 0.857 / 0.868 |
      | File context off | 0.955 | 0.867 / 0.866 |
      | Single questions, notebook | 0.929 | 0.929 / 0.929 |
      | Single questions, own file alone | 0.929 | 0.929 / 0.929 |

      - Met: no lower than per-document search; no filtered question had a hit out of scope.
      - File context: no measurable effect. The gap between on and off is no bigger than the change between runs (one
        rank). Questions naming a file score 1.000 either way. On finds "maintenance ledger for September 2026" and
        loses "cargo-bike fleet"; off does the reverse.
    - Not run yet: the bench on the VPS at 50 and 200 files.
    - Caveat: the golden notebook is small (10 files, mostly one page), so "one file among many" is easy at this
      size.
- **N4 — Chat.**
  - Build: conversations, messages (with their scope), the rewrite, ask over the notebook, purgers, and logs with
    ids only.
  - Done when: `eval_ask.py --notebook` gets answer accuracy ≥ 0.85 and the M2c abstain bars on the N3 set, follow-up
    questions are right after the rewrite (a scripted multi-turn set), and no message text reaches the logs.
  - **Result (2026-12-17):**
    - Built: `backend/docintel/chat.py`, the conversation and message routes, and `Conversation`/`Message` tables.
    - `answer.py` split so the generation, check and location steps take hits from many files. The per-document
      prompt is unchanged, and a test pins it.
    - Deletion: notebook and conversation ledger kinds, and conversations purged before the notebook row.
    - Eval: `tools/eval_ask.py --notebook [--chat]`, with answers and 10 unanswerable questions added to
      `notebook_golden.json`, and 15 scripted conversations in `notebook_chat_golden.json`.
    - Tests: `tests/test_notebook_chat.py`, `tests/test_notebook_ask_eval.py`. Full suite: 2,640 passed, 1 skipped,
      1 expected failure.
    - Review fixes:
      - the conversation lock is taken after the model server is asked for (in managed mode that request commits,
        which had released the lock), and held through the model calls;
      - the context budget no longer drops a passage because another file has a block with the same id;
      - failed messages log ids and an error code;
      - two-file answers take alternatives per part.
    - **Eval (2026-12-18, Modal `docintel-models`; questions run twice, conversations three times, same scores):**

      | | Target | Questions (44 + 10 unanswerable) | Conversations (15) |
      |---|---|---|---|
      | Accuracy | ≥ 0.85 | **0.795, missed** (35 of 44) | 0.933 (14 of 15) |
      | Abstains | 1.000 | **0.900, missed** (9 of 10) | — |
      | Wrong `not_found` | ≤ 0.10 | 0.091 / 0.068 | 0.000 |
      | Cites the expected file | — | not scored | 1.000 |

      - Five of the nine wrong answers are "which file" questions that cite the right file but don't name it: "Passage
        [1] lists the transactions", "PO-922766", the parties to the agreement, the company of the annual report, and
        one that is plainly wrong ("Yuki Quiroga"; `not_found` in the first run).
      - Two are search misses (sofas and fridges; cargo-bike fleet). One is a wrong `not_found` with the answer found
        by search (the client's ABN). One is right but marked wrong: "do not include GST" where the label wants
        "exclude".
      - The abstention miss says in words that the phone number isn't there, but sets `found`, so it shows as Verified.
      - The conversation miss: the rewrite left "And the red blood cell count?" as it was, so the answer gave the
        result, not the reference range asked about before.
    - **Answer prompt fix (2026-12-18).** Two changes, for notebooks only; one document's prompt is as M2c measured it:
      - the reply decides `found` after the answer, not before it. Deciding first, the model said yes and then wrote
        that nothing was stated;
      - a passage's label has its file's path as well as its title, and the answer may not mention passage numbers.

      Written against the golden set, then checked on `notebook_check.json`: ten other files, 24 answerable and 12
      unanswerable questions (most ask for something next to what a file says) and 14 conversations.

      | | Target | Golden, before → after | Check set, before → after |
      |---|---|---|---|
      | Accuracy | ≥ 0.85 | 0.795 → 0.864 | 0.750 → 0.958 |
      | Abstains | 1.000 | 0.900 → 1.000 | 0.750 → 0.917 (11 of 12) |
      | Wrong `not_found` | ≤ 0.10 | 0.068–0.091 → 0.045 | 0.000 → 0.000 |
      | Conversations | ≥ 0.85 | 0.933 → 1.000 | 1.000 → 1.000 |

      - The "after" question scores are the same in two runs; the conversations were run once on the final code.
      - Still wrong: the check set's emergency contact's name (only a phone number is given; the answer shows as
        unverified), and "which purchase order / report / agreement" questions answered with its number, title or
        parties instead of the file's name, while citing the right file.
      - Tried and dropped: more wording about naming the file (no gain, or worse: abstention fell to 0.800), and a new
        rewrite of follow-ups (39 of 40 fresh dialogues, the same as the one we have).
      - The check set is for checking: don't tune a prompt on it.
      - Full suite: 2,643 passed, 1 skipped, 1 expected failure, and one new test that was wrong and is fixed.
- **N5 — Studio.** The pages above, tag editing and the filter bar included, checked in the browser on a 20-file
  folder.
  - **Result (2026-12-18):**
    - Built: `/notebooks` (list), `/notebooks/new` (name and configuration, then the notebook page opens the upload
      dialog), `/notebooks/[id]` (Sources by folder with ticks, tags, Replace, Remove and Retry; a filter bar of
      chips; Chat with conversations, citations and the scope note; Settings with rename, configuration change and
      delete). Header links to Documents and Notebooks. The Studio proxy forwards PATCH.
    - Shared pieces: the configuration controls moved out of `ConfigPanel` and `BatchProcessForm` into
      `NotebookConfigFields`/`ParseModeField` with the same markup; `Viewer` takes an optional `highlight` for the
      cited blocks.
    - Upload: SHA256 in the browser, the sync plan over every file in the dialog, 3 uploads at a time, paths checked
      with the server's rules first, files missing from a re-synced folder removed only after a confirmation and
      only with `documents:delete`. Tags given for an upload are also set on unchanged files.
    - Backend: `GET /v1/documents` lists loose documents only (notebook files filled the Documents page).
    - Review fixes: the re-sync manifest (it held only the pending files, so the rest showed as missing), the
      `model_server_starting` retry restarting every poll, arrow keys in the question box moving the viewer, one bad
      path blocking the upload, Escape closing both dialogs, ticks lost on Replace, tag values changing type on edit,
      polling stopping after one error, a hidden empty conversation after a failed first question, dialog focus.
    - Browser check on local servers with stand-in models (5 files, not 20): create, upload with tags, folders and
      chips, a question with a verified citation opening the highlighted page (beside the chat at 1440 px, in its
      place at 1024 px), a follow-up scoped by a chip, a configuration change (Updating, then Ready), tag
      validation, Remove, re-adding an unchanged file. A whole-folder upload was not driven (the browser tool cannot
      pick a folder), so the folder paths and the re-sync removal are covered by review only.
- **N6 — Deploy and measure.** On the VPS with the Modal models: ingest time per page for a notebook in each mode,
  model-server hours, chat p50 and p95.
  - **Search at 50 and 200 files on the VPS (2026-12-18), before the deploy.** `tools/notebook_bench.py` in a throwaway
    Postgres beside the live stack: 300 entries a file copied from the handbook's parse result, 20 questions x 3. The
    database part of search, vector and keyword candidates together; the models add 0.69 s at p95 (`docs/m2c-eval.md`).
    Each cell is two or three runs:

    | | 50 files p50 | 50 files p95 | 200 files p50 | 200 files p95 |
    |---|---|---|---|---|
    | As built in N3 | 0.29 s | 1.11–1.34 s | 1.28–2.03 s | 3.58–6.55 s |
    | Planned with the query's values | 0.21 s | 0.56–0.85 s | 0.75–0.81 s | 1.15–1.52 s |
    | and 1 GB `shared_buffers` (now 128 MB) | 0.16–0.19 s | 0.35–0.39 s | 0.45–0.48 s | 0.80–0.81 s |

    - The cause was not the exact distance. A statement sent five times is prepared, Postgres then planned the keyword
      query without its words, and parsed them again for every row. `search.plan_with_values` stops that; the rows and
      their order are the same.
    - **No HNSW.** At 200 files the keyword list costs as much as the vector list, and HNSW would not change it. Storing
      the embeddings in the row halves the time at 50 files but showed no clear gain at 200, so it is not done either.
    - `shared_buffers` needs a line in `compose.yaml`, so a new approved copy on the VPS: not in this release.
    - The entries are the same text in every file, so a word matches far more rows than in a real notebook: a worst case.
  - **Still to measure after the deploy:** `scripts/measure_notebook.py` on the host (both question sets, both modes).
- **N7 — Detailed answers.** Asked to summarise a paper's main terms, the chat answered in one sentence. Its prompt, its
  8,000 characters and its evals were all made for facts. Now a question that asks for more gets an overview and cited
  points under headings (SPEC.md §5, Chat). Built 2026-12-18/19 on branch `notebook-detailed`.
  - **Broad questions eval.** `tools/notebook_broad_eval.py` (`check`, `run`, `score`): 318 questions over 20 public
    documents of 766 pages (14 arXiv papers, 3 annual reports, 3 laws), in `~/datasets/notebook-broad`, outside the repo.
    Types: summary, terms, explain, steps, compare, results, reasons, two or more files, unanswerable.
    - 284 answerable questions hold 2,180 key points. A point is written from the PDF's text, never from our parser, with
      its page and an evidence string the tool finds there. It counts when every group of its accepted words is in the
      answer; the score, *coverage*, is the share of a question's points that count. No model judges.
    - Split by document: 8 files to tune on (138 questions), 12 held back (180) and looked at once, at the end. After
      that look only the refusal rule changed, chosen on the tuning questions, and the 18 refused questions were asked
      again (0.542 before).
    - The first comparison of wordings for "fact or more?" also read the questions of `notebook_check.json`. The choice
      was then made again without them, on the golden set (68 of 69 right) and the tuning questions (117 of 120).
    - How far to trust it: an answer about another document holds 0.6% of a question's points, so length alone earns
      nothing. Read by hand, 15 of 16 points counted were there, and 2 of 14 not counted were there too.
    - The comparison answer the user pasted holds 8 of 12 points of "Summarise the main terms in Attention Is All You
      Need"; ours held 0, and now holds 8.
  - **Result, held-back questions, the code of `057d297` against N7:**

    | | `057d297` | N7 |
    |---|---|---|
    | Coverage of key points | 0.232 | **0.553** |
    | Questions with half their points or more | 0.129 | 0.641 |
    | Unanswerable questions refused | 10 of 10 | 9 of 10 |
    | Answerable questions refused | 0.076 | 0.018 |
    | Quotes found in the files | 0.852 | 0.887 |
    | Summary / terms | 0.190 / 0.242 | 0.546 / 0.486 |
    | Explain / reasons | 0.289 / 0.268 | 0.613 / 0.555 |
    | Steps / compare / results | 0.204 / 0.264 / 0.213 | 0.598 / 0.677 / 0.549 |
    | Two or more files | 0.138 | 0.420 |

    The tuning questions reach 0.658: the held-back files are harder, or part of the gain is tuning. Expect 0.55.

    Questions for facts are unchanged: golden 0.864 and abstains 1.000, check set 0.958 and 0.917, conversations 1.000.
  - **Time, one question at a time on the live model server:** nine broad questions take a median of
    17 s, 13–25 s in all (before: 4 s, 2–7 s), a refusal 3 s, eight facts a median of 2.3 s (before: 2.2 s).
  - **What made the difference** (coverage on the tuning questions):

    | Step | Coverage |
    |---|---|
    | `057d297` | 0.255 |
    | Own prompt, 16,000 characters, points as lines of text | 0.530 |
    | Search for five topics too, 32,000 characters in two calls, split by page | 0.591 |
    | Split by score instead: the best passages in one call | 0.638 |
    | Ask first whether the passages answer it | 0.658 |

    - The limit was search, not writing: the model used 71% of the points whose evidence it read, but one search found the
      evidence of 59%. With topics and 32,000 characters it is 78%. The reranker on the topic searches added one point,
      so they go without. Reading whole files would reach 92%, at about four calls for a paper and 16 for an annual report.
    - **JSON broke formulas**: the model writes `\frac` with one backslash, which JSON reads as an escape. A regex over
      plain lines has no escapes. Length limits in that regex (`{1,400}`) cut the model server from 365 to 57 tokens a
      second with six requests at once, so it has none.
    - **Refusing.** Without the last step 4 of 6 unanswerable questions got a rich answer about something near. Any
      "no" of the model also refused 8 to 26 of 114 good questions, so only one it is 0.9 sure of counts, and only from
      both parts: the best one alone may hold one of the two files a question compares. It refuses 24 of 24 and 2 of 114.
    - **Not done: cutting points that stray from the question.** Reranking or asking the model, by point or by heading:
      each rule lost 1 to 14 points of coverage for a shorter answer. Late headings can stray.
  - **Studio** shows headings, bullets with their citation, and formulas. More than three quotes are folded, and the
    banner says how many were found in the files: most long answers have one or two that the model shortened.
- **N8 — Page summaries and four writers.** The user asked for a summary of every page, to search with. The index job now
  writes them for a notebook's files, and a detailed answer uses them to find pages (SPEC.md §5, Page summaries and
  Chat). Built 2026-12-19 on branch `notebook-detailed`.
  - **Result** (coverage of key points; held-back questions, 170 answerable and 10 not):

    | | N7 | Four writers | And page summaries | And arranged (built) |
    |---|---|---|---|---|
    | Coverage | 0.553 | 0.657 | 0.695 | **0.686** |
    | Questions with half their points or more | 0.641 | 0.835 | 0.841 | 0.829 |
    | Unanswerable questions refused | 9 of 10 | 10 of 10 | 10 of 10 | 10 of 10 |
    | Answerable questions refused | 0.018 | 0.024 | 0.000 | 0.000 |
    | Quotes found in the files | 0.887 | 0.890 | 0.892 | 0.892 |
    | Summary / terms | 0.546 / 0.486 | 0.633 / 0.645 | 0.707 / 0.720 | 0.699 / 0.711 |
    | Explain / reasons | 0.613 / 0.555 | 0.730 / 0.654 | 0.747 / 0.684 | 0.728 / 0.684 |
    | Steps / compare / results | 0.598 / 0.677 / 0.549 | 0.687 / 0.724 / 0.589 | 0.735 / 0.667 / 0.618 | 0.710 / 0.667 / 0.618 |
    | Two or more files | 0.420 | 0.580 | 0.637 | 0.629 |
    | Characters of an answer (median) | 3,876 | 6,490 | 6,670 | 6,230 |

    Only the second column refused at 0.8 (below), the others at 0.9, so part of the third one's lead is three questions
    no longer refused: at 0.8 it was 0.684. The last column arranges the third one's answers.
  - **Four writers are the larger gain.** One call writes about eight points however much it reads. The same 32,000
    characters in four calls of 8,000 instead of two of 16,000 gave 0.061 more on the tuning questions (95% interval
    0.021 to 0.100) and 0.104 more held back. Three calls gave 0.044 less than four.
  - **Page summaries add 0.026** over all 284 answerable questions at the same setting (0.001 to 0.050; 15 of 20 files
    better). The rule set before the held-back run was to keep them only if the interval was above zero: it is, barely.
    The gain is in summaries, main terms and reasons (0.065, 0.030 to 0.102). Other kinds gain nothing, and comparisons
    lost 0.076 over 20 questions.
    - Searching them as one more kind of entry, fused with the rest, moved the evidence read from 79% to 81%. Letting
      the model pick pages from the best of them moves it to 88%. With two writers that gave no better answers: the
      writing was the limit.
    - No sign of use in the first 27 questions, then stopped: an outline for the writers made from the picked pages'
      summaries, and the passages in page order.
  - **Arranging.** Four writers don't see each other's headings: the median answer had 15, many the same, and up to 23.
    One more call, beside the overview, names three to seven and gives every point one: 4 in the median answer. Asked for
    each heading's numbers, the model left out 6,005 of 8,743 points; asked for each point's heading, in a form with a
    line for every point, none. It costs 0.009 to 0.014 of coverage: the words of 15 headings had counted too.
  - **Cost.** 0.35 s a page when a file is indexed (0.4 to 0.9 s with other work on the model server): 33 s for a 113-page
    report. Nine broad questions take a median of 21 s, 18 to 32 s in all (N7: 17 s, 13 to 25 s), eight facts 2.6 s.
  - **Refusing** is asked of two halves, as before: in four parts it refuses less of what it should. The tuning questions
    chose 0.8, but questions naming two files are then refused 5 times in 17 ("Compare the Transformer's attention with
    the attention in RNNsearch"), as each half is mostly about one of them. At 0.9: 1 of 17, 0 of 114 other answerable
    questions, and 31 of 32 unanswerable ones refused. Two other wordings did no better. The 13 held-back questions
    refused at 0.8 were asked again.
  - **Facts are unchanged:** golden 0.864 and abstains 1.000, check set 0.958 and 1.000 (0.917 before),
    conversations 1.000. One fact wobbles with or without this change: "What dropout rate does the base Transformer
    use?" is `not_found` in 6 of 8 tries of the N7 code, with the right passage in front of the model.
  - **Not solved:** late points can still come from a file the question is not about.
  - **After the deploy:** `docintel reindex` queues the files already in notebooks (an index job each, no parse). Until
    theirs has run they answer from their old index. Going back to an older release then needs a step first
    (docs/deploy.md, Roll back past page summaries).
- **N9 — Shorter answers.** After N8 the median answer had 894 words, and the comparison answer the user liked 191 in 21
  bullets of 9 words. The points are now written again as short notes, the overview is 40 words at most, and the first
  24 points stay (SPEC.md §5, Chat). Built 2026-12-20 on branch `notebook-detailed`.
  - **Result, held-back questions** (the built last step, on the points N8's writers had written):

    | | N7 | N8 | Short notes | And at most 24 (built) |
    |---|---|---|---|---|
    | Words of an answer (median) | 554 | 894 | 582 | **442** |
    | Coverage | 0.553 | 0.686 | 0.670 | 0.619 |
    | Summary / two or more files | 0.546 / 0.420 | 0.699 / 0.629 | 0.677 / 0.601 | 0.579 / 0.515 |
    | Points (median) | 17 | 32 | 32 | 24 |

    Short notes cost 0.016 of coverage (95% interval 0.006 to 0.025), the cap another 0.051 (0.038 to 0.064). Refusals
    and facts come before these steps and don't change.
  - **Ways compared** on 113 tuning answers (coverage, median words; N8: 0.737, 794):

    | Way | Coverage | Words |
    |---|---|---|
    | Best 20 / 16 points, by relevance and difference | 0.694 / 0.655 | 584 / 488 |
    | Best 16 / 12 points, chosen by the model | 0.633 / 0.606 | 483 / 388 |
    | The model merges points | 0.639 to 0.660 | 850, with numbers no point had |
    | Every point again, 12 words at most | 0.678 | 460 |
    | Every point again, "as few words as you can without losing a fact" | 0.725 | 561 |
    | The same, and an overview of 40 words (built, before the cap) | 0.718 | 510 |

    - Points hardly repeat each other: dropping near-repeats took one of 30. The length was in the sentences.
    - Asked for short points at once, the writers kept 18 words of 22 and lost more coverage: they also have to find
      and copy quotes.
  - **The cap** is the user's choice, made on the estimate from the tuning questions (0.718 to 0.683). Held back it costs
    more, most in summaries and questions over several files. Which 24 stay matters little: on the tuning notes, the
    first 24 cost 0.033, the best by relevance and difference 0.029 to 0.036, those adding most new words 0.033 to 0.066,
    a random 24 0.052. Held back, the first 24 gave 0.619 and relevance and difference 0.608, so the rule without a model
    call was built. `answer.POINTS` sets the number.
  - **Time:** the cap changes nothing: nine broad questions asked twice with it and twice without, in turn, take a median
    of 20 s both ways (17 to 35 s and 14 to 34 s). The slow third write 1,000 tokens or more above the others. Facts
    take 2.3 s.
  - **Formulas** in headings are typeset too, and forms such as `$O(1)$` no longer show their dollar signs.
  - **Next, if wanted:** a larger model, streaming.
- **N10 — Source guide.** Asked for the annual profits of two companies, a notebook didn't know which company a file was
  from. A passage's label was the path and title, and the titles were "Annual Report 2025-26" and "ANNUAL REPORT"; only 8
  and 17% of two reports' chunks named the organization, and few of those with the figures. The index job now has the
  model write one line on what each file is (SPEC.md §5, Guide): one call a file, no kinds of document named in the
  prompt. Built 2026-12-22 on branch `notebook-source-guide`.
  - **Where it goes:** before every entry's search text in place of the title, and once in a list of files at the top of
    the answer prompt, whose instruction says that a passage's facts are about whom its file is about. The file's name as
    written joined the search text too: Postgres reads `file-7.pdf` as one word, which the split path doesn't have.
  - **Result.** Two notebooks of eight files with names such as `report-1.pdf`: three long reports and five short files
    (contract, letter, order, invoice, paper). Answers read off the PDFs; for "each company" a value counts only after the
    right name. Means of the runs (tuning: before 1, after 2; held back: 3 each):

    | | Tuning, before | Tuning, after | Held back, before | Held back, after |
    |---|---|---|---|---|
    | Right, of 25 and 28 | 9 | **20** | 19.7 | **21.3** |
    | A named organization's figure (10, 11) | 5 | 8 | 10 | 11 |
    | Each organization's (5, 8) | 1 | 4 | 3 | 3.7 |
    | Which is larger (2, 2) | 0 | 1.5 | 2 | 1 |
    | What or which file (8, 7) | 3 | 6.5 | 4.7 | 5.7 |
    | Every quote verified | 15 | 22 | 22.3 | 20 |
    | Refused, of 5 without an answer | 5 | 5 | 5 | 5 |

    The held-back reports (two US annual reports, one government's accounts) print their name on most pages, so there was
    less to gain. The set was looked at twice: the first design had the guide in every passage's label and got 20.7
    right with only 16.7 verified, because the model quoted the label as if it were the passage. That was found and fixed
    on the tuning set, then measured again held back.
  - **No clear change elsewhere** (one run each): the golden questions 37 of 44 right (38 before) and 0.952 verified
    (0.929), all 10 unanswerable ones refused; follow-ups 14 of 15 (15 before); the check set 23 of 24 both times, 11 of
    12 refused (12 before; asked again, that question goes wrong two times in three with either version). Detailed
    answers to N7's 58 questions about the tuning reports and the paper: coverage 0.513 (0.511 before; 95% interval of
    the change -0.053 to 0.058). 28 of them are of N7's held-back split; nothing was changed after seeing them.
  - **Not built:** 60 passages for the reranker instead of 30 brought one more figure among the passages, but not more
    right answers (15 against 16); asking the model not to quote labels changed nothing.
  - **What is left** is mostly questions over several files: with both figures among its passages the 4B model still says
    that they aren't there, or takes the wrong row or year. Next, if wanted: one search and one short answer for each file
    in such a question, then a call that joins them; or a larger model.
  - **Cost:** one short call a file at indexing, none at a question. The list of files is cut to 2,400 characters of
    descriptions together: uncut, 30 passages from 30 files with long paths were 950 tokens too many. Files already in notebooks get a guide from `docintel reindex`, which also writes
    their page summaries again; there is no new parse and no Modal deploy.
- **Later, not scheduled:**
  - connected folders (Google Drive, S3) with a sync job and schedule;
  - metadata written by a model: key fields per file (possibly an M3 schema run on every file), and filters inferred from
    the question;
  - streaming replies;
  - chat style;
  - notes.

## 5. Risks

- **Questions over many files.** "Compare" and "summarize all" need more than 8,000 characters from a 4B model. N4
  measures them separately; a per-file summary step is the fallback.
- **File names in keyword search (D11).** Every entry of a file holds its title and path, so a question sharing a word
  with a file name pulls that file's entries into the keyword candidates. N3 measures file context on and off.
- **Search speed.** Exact distance over 60,000 rows is unmeasured on the VPS CPU. N3 measures it before anything
  else is built on it.
- **GPU cost.** Ingesting 200 files keeps the Modal container up for the whole run, and vision mode reads every page.
  Studio shows the estimate before a notebook is processed or re-processed.
- **Storage grows.** Notebook files don't expire (D2). A per-organization quota may be needed once there are users.
- **Rolling back past N3.** Code from before N3 recreates `uq_chunk_sets_identity` at startup. That fails once a
  document has two chunk sets that differ only in file context (an extraction on a notebook file builds the default
  set beside the prefixed one), and the app won't start. Reproduced on 2026-12-18 with the code of `f4abbb7`. The way
  back is in `docs/deploy.md`, "Roll back past notebooks". Without such a document, rolling back and forward works.
- **Stored text.** Conversations are the first stored content that is not a document. They need their own purger,
  inclusion in the deletion receipts, and no text in logs.

## Sources

- LlamaCloud Index v2: https://developers.llamaindex.ai/llamaparse/cloud-index-v2/migration-v1-to-v2/,
  /cloud-index-v2/getting_started/, /syncing/, /retrieval/, /chat/, /file_operations/
- LlamaCloud connectors and limits: https://developers.llamaindex.ai/llamaparse/connectors/,
  https://developers.llamaindex.ai/llamaparse/general/limitations/, /general/billing/
- LlamaCloud Index v1 (deprecated): https://developers.llamaindex.ai/llamaparse/deprecated/cloud-index/guides/api_sdk/,
  /guides/ui/, /guides/parsing_transformation/, /guides/retrieval/modes/, /guides/index_status_monitoring/
- NotebookLM help: https://support.google.com/gemininotebook/answer/16215270 (sources),
  /answer/16179559 (chat), /answer/16262519 (notes), /answer/17670842 (usage limits)
