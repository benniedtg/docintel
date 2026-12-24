# Lexer Studio

Lexer Studio turns PDFs and scans into structured data you can check against the source page. It combines a document
processing API with Studio, a web workspace for reviewing results. An analyst can upload a multi-page invoice,
extract its line items into JSON, and click a returned value to see the supporting cell on the page.

## What it does

- **Parse.** Read page layouts into structured blocks with page coordinates. The parser handles scanned pages,
  reading order, and tables with merged cells. Fast mode uses Docling. Vision mode sends page images to a
  configured document model and falls back to local parsing for individual pages.
- **Extract.** Use a JSON Schema to pull out fields, line items, or nested records. Studio shows the values beside
  the source pages, with evidence and confidence where available. Batch jobs let users track and retry files
  individually.
- **Search and ask.** Find passages or table rows by keywords and meaning. Notebooks group files for search and
  chat, with file selection and tags to narrow the sources. Lexer Studio checks quotes from answers against the
  retrieved passages and links readers to the source.

## How it works

Next.js serves Studio and proxies requests to FastAPI. PostgreSQL holds job state and the search index, while a
shared file volume holds originals and parse artifacts. Workers handle parsing, indexing, and extraction in the
background. A dedicated index and extraction worker can keep claiming jobs during a long parse. Configured GPU
services handle parsing and model inference. [Architecture](../README.md#architecture)

The search index stores individual table rows. When a table continues onto a new page, later rows can inherit
the original column names for search. Their citations keep the page and cell references for the row that matched.
[Retrieval evaluation](m2c-eval.md#phase-4-continued-tables-2026-11-17)

## Measured results

| Workflow | Result | Benchmark |
| --- | --- | --- |
| Parse | About **28 seconds** | A 245-page public 10-K inside an already-running A10 container. [Parse benchmark](parse-speed.md#before-and-after) |
| Extract | **94.4%** field accuracy | 1,226 present fields across 89 generated documents. [Extraction evaluation](m4-eval.md#fields-and-lists) |
| Search | **94.5% recall@10** | 55 answerable queries against a 200-page test document. [Retrieval evaluation](m2c-eval.md#on-the-host-modal-2026-11-25) |

## Explore the project

[Run Lexer Studio locally](../README.md#run-it-locally) · [Read the API contract](../SPEC.md#7-api-v1) · [Read the engineering case studies](case-studies.md)
