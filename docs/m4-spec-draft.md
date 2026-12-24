# SPEC text drafted for M4 (for the user to place)

SPEC.md holds the user's own uncommitted edits, so M4's changes to it are drafted here rather than written in. Each
part names the SPEC section it belongs to; wording follows SPEC's own.

## §5, M4 (replaces the M4 outline under "M4–M6")

**M4 — Lists and parse modes.** Built 2026-12-09 to 2026-12-14 (docs/m4-plan.md, results in docs/m4-eval.md).

*Lists in extraction.* A schema field may be an array of objects (line items, a statement's transactions), and an
array may sit inside a list item, two levels at most (a provider's specialties). A list read from tables maps the
table's columns to the item's fields with one model call, then reads every row by code, each cell its own evidence;
a table continued on the next page is joined when its header repeats or its column structure matches, and a
statement's sections are capped so one section is not read as the whole list. A list in prose is read by the model
with a quote per value. Each list has a record in `extraction_metadata.lists` (route, tables, columns, item count,
truncation, sum checks).

*Parse modes.* Each document is parsed in one of two modes, its `parsing` setting:

- `fast` (the default): the M1 parser.
- `vision`: a document VLM (OvisOCR3, Apache-2.0, 0.85B parameters, revision pinned) reads every page on its own GPU
  app; on born-digital pages the PDF's own characters replace the model's where they agree (the M2b rule), table cells
  are placed on the PDF's words or OCR word boxes, and a page the model cannot read is parsed `fast`.
  `processing.passes` names the engine of each page and `processing.mode` the mode of the result.

The two modes have separate parse versions, so a result of one is never reused for the other. Measured on the dev
app (docs/m4-eval.md, B3 and after): on real documents vision reads fields better (0.928 against 0.865, the fast
figure from M3's extraction code) and scanned tables better (TEDS 0.738 against 0.659), while lists from real
born-digital tables are still behind (recall 0.656 against 0.740); about 1.75 s a page at four pages in flight and
$0.70 per 1,000 pages on a saturated A10.

## §7, API (rows to change)

| Method | Path | Change |
|---|---|---|
| POST | `/documents` | optional JSON form field `parsing` (`{"mode": "fast" \| "vision"}`, default fast) |
| GET | `/documents/{id}` | returns `parsing` |
| POST | `/documents/{id}/parse` | optional body field `parsing`, kept when omitted |
| POST | `/processes` | optional `parsing`, applied to each document the batch parses; without it each keeps its own |

Errors: `422 vision_unavailable` when `vision` is asked of a server without a document VLM.

Also on `GET /documents/{id}`: `expires_at`, when the document is permanently deleted (see §9); null when it has no
retention or its first parse has not finished. On `GET /jobs/{id}`: `mode`, the parse mode a parse job was queued
with (null for other kinds of job).

## §8, Data model

`jobs.mode` (parse jobs: `fast` or `vision`, as queued). `documents.retention_hours` (the retention in force at
upload; null: none) and `documents.expires_at`.

## §9, Security (retention; settles §11 open decision 6)

Documents expire: one uploaded while `LEXER_STUDIO_DOCUMENT_RETENTION_HOURS` is set (default 48) is permanently deleted
that many hours after its first parse finished, whatever its outcome; re-parses and extractions never extend it.
The janitor runs the deletion as for a user's `DELETE` (§3, actor `retention`), so jobs, results, page images, the
search index and extractions go with it. Documents uploaded before this, or with it set to 0, are kept until deleted
by hand.

## §4, ParseResult

`processing.mode`: `fast` or `vision`, the mode that made this result (older results have none: `fast`).

## §6, Tech stack

Document VLM for vision parsing: OvisOCR3 (`ATH-MaaS/OvisOCR3`, Apache-2.0) on vLLM 0.32.0, one A10 on Modal, scale to
zero; weights pinned by revision.
