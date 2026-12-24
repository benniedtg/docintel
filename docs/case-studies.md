# Lexer Studio engineering case studies

[Parse](#parse) · [Extract](#extract) · [Notebook](#notebook) · [Architecture diagram](assets/architecture-light.svg) · [Project writeup](project-writeup.md)

## Parse

### Parsing a 245-page financial filing

Before GPU offload, a 245-page public 10-K took 2,000–3,000 seconds to parse on the VPS CPU. The accelerated path
had to preserve the table cells, reading order, and page geometry used for extraction and citations.
[Parsing investigation](parse-speed.md)

Moving layout and table inference to an A10 produced the largest gain. The subsequent work targeted stages that
still ran in sequence. Parser processes took page chunks as they became free, page-image rendering overlapped
conversion, and orientation checks for text pages ran inside the parser processes. The GPU service also began
returning a reconstruction recipe so the worker could rebuild the normalized PDF from the original it already
held. [Optimization details](parse-speed.md#what-made-the-difference-in-order)

| Version | Environment | Parse time for the same 10-K |
| --- | --- | --- |
| Baseline | VPS CPU | 2,000–3,000 s |
| First GPU version | Running A10 container | 35–37 s |
| After pipeline changes | Running A10 container | About 28 s |

The GPU figures measure parsing inside the container. A full remote call includes transfer time, and the
benchmark reported another 15–35 seconds for a cold start. Before-and-after checks on the benchmark documents
found the same table cells and heading levels, with a word F1 score of 1.0. [Benchmark conditions](parse-speed.md#before-and-after)

The API keeps the original on the shared volume. Each attempt writes to its own directory, and the worker
publishes the result while it still holds the job lease. It can parse locally when the configured remote service
is unavailable. For a fresh upload, it can also copy a compatible successful parse of identical bytes within
the same organization. The reuse check includes the parse version and enhancement settings. The measured copy
took 0.04 seconds. [Worker behavior](worker.md#how-it-behaves), [Reuse check](../backend/lexer_studio/worker.py), [Copy timing](parse-speed.md#before-and-after)

### Search and ask in a 200-page PDF

The retrieval benchmark placed facts from a handbook inside a 200-page test document with 1,500 index entries.
Requiring every word in a plain question to match left useful rows out of the keyword candidates. Later pages of
a table could also lose the column names that gave each value its context.
[Benchmark setup](m2c-eval.md#documents), [Keyword analysis](m2c-eval.md#phase-3-keyword-candidates-2026-11-17)

The keyword query began accepting any query term and ranking entries with every term first. When adjacent table
parts passed a continuation check, later rows inherited the original headers in their search text. PostgreSQL
combined keyword and vector rankings using reciprocal rank fusion. A reranker then scored the best candidates
before the answer model received its passages.
[Continued tables](m2c-eval.md#phase-4-continued-tables-2026-11-17), [Search implementation](../backend/lexer_studio/retrieval/search.py)

| Full retrieval on the same 55 answerable questions | Baseline | Final |
| --- | ---: | ---: |
| Recall@10 | 89.1% | 94.5% |
| Mean reciprocal rank | 0.852 | 0.897 |

Recall@10 measures how often the expected evidence appears in the first ten hits. Mean reciprocal rank gives more
credit when the first correct hit appears higher.
[Baseline](m2c-eval.md#recall10-and-mrr-by-mode), [Final retrieval run](m2c-eval.md#on-the-host-modal-2026-11-25)

Lexer Studio checks the model's quoted citations against the retrieved passages and locates matches on the page.
In the single-document VPS run against a warm A10 model server, search p95 was 1.02 seconds across 62 queries.
Answer p95 was 2.82 seconds for the 54 questions that reached generation. The system answered 48 of 55 answerable
questions correctly and abstained on all seven unanswerable questions.
[Answer verification](../backend/lexer_studio/retrieval/answer.py), [VPS benchmark](m2c-eval.md#on-the-host-modal-2026-11-25)

## Extract

### Extracting line items with evidence

An invoice can start its item table on page one, omit column headers on page two, and finish with tax and
subtotal rows. The schema names the expected fields. The extractor has to identify the table, decide which rows
are items, and trace values back to their cells. [Extraction evaluation](m4-eval.md#tier-a-how-0985-became-0999)

When a table can be mapped to the schema, the model selects the table and its columns and the extractor reads
the parsed cells. A text route handles prose lists and cases without a usable table mapping. Tests on long
invoices led to changes that preserve the first data row on a continuation page and exclude tax and rounding
rows after the subtotal. In Studio, selecting an extracted cell brings its source into view.
[Table routing](m4-eval.md#tier-a-how-0985-became-0999), [Studio evaluation](m4-eval.md#phase-8-studio-2026-12-10)

| Evaluation set | Lists | Item recall | Item precision | Cell accuracy |
| --- | ---: | ---: | ---: | ---: |
| Generated fixtures | 55 | 99.9% | 100% | 99.9% |
| Real holdout | 23 | 87.5% | 59.6% | 81.7% |

The rules were fixed before the holdout run. In the annual reports, the extractor sometimes chose note tables and
returned extra records. In the legal examples, some cells contained both a name and a register ID, which the
extractor could return as a single value. The holdout recorded 53 wrong values among 268 high-confidence cells.
The source highlight shows where a value came from. Item precision measures how often a returned record matched a
labeled record. [Held-out results](m4-eval.md#tier-b-holdout-once-2026-12-10)

## Notebook

Notebooks reuse the same retrieval path across selected, indexed files and apply metadata filters before ranking.
Notebook chat was evaluated separately. A revised prompt added file paths to passage labels, asked the model to
omit passage numbers from its answer, and moved the `found` decision after the answer. The benchmark went from
35 to 38 correct out of 44 answerable questions. On a separate check set, it answered 23 of 24 answerable
questions correctly and abstained on 11 of 12 unanswerable questions. [Notebook evaluation](notebook-plan.md#4-phases)
