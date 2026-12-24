# M4 evaluation

Lists in extraction (M4 Part A) measured with `tools/eval_extract.py --lists` against the golden lists of
`docs/m4-plan.md` (Phase 6): Tier A, generated (55 documents in `backend/tests/fixtures/extract_golden_lists/`, 737
items, 2,904 cells), and Tier B, real (`~/datasets/field-eval/labels-lists/`, dev and holdout halves). Rules are tuned
on Tier A and Tier B's dev half; the holdout half ran once, after they were fixed. Numbers only: no value, quote or
document text.

Model server: the dev copy of the models app, `lexer-studio-models-dev` on an A10, never production; a `/health` ping
every 15 s keeps a lone long call's container alive (`docs/m3-eval.md`). Parse results are M3's cache (parsed once on
the Mac, by PDF hash and parse version), so every run reads the same blocks.

Scoring (Phase 6): items matched in order by value (at least half of a golden item's cells equal), giving recall and
precision; cell accuracy (M3's normalized match) and coverage; `high` cells wrong, where cells of extra items and
values given for empty cells count as wrong.

## Phase 7: measure and tune (2026-12-09 to 2026-12-10)

### Results with the final rules

| | Lists | Items golden / read / matched | Recall | Precision | Cells | Accuracy | `high` | `high` wrong |
|---|---|---|---|---|---|---|---|---|
| Tier A | 55 | 737 / 736 / 736 | 0.999 | 1.000 | 2,904 | 0.999 | 2,701 | 0 |
| Tier B dev | 24 | 96 / 190 / 71 | 0.740 | 0.374 | 161 | 0.665 | 62 | 13 (0.21) |
| Tier B holdout | 23 | 160 / 235 / 140 | 0.875 | 0.596 | 355 | 0.817 | 268 | 53 (0.198) |

Tier B dev's `high` counts are its last run's results with the section cap (below) applied to the stored values: the
cap changes only confidence, so this is exact; the holdout ran the code itself.

- **Generated documents meet the targets** (cell accuracy 0.97 or more, `high` wrong under 1%): every table layout
  and every long-invoice variant reads 1.000 (ruled or not, header repeated or not, an info box at the top, bottom or
  none, the totals alone on the last page), continued cells 1,378 of 1,378, scans 361 of 361. Prose lists (the compact
  layout, text route) read 0.976 with 12 `high` cells, none wrong. Every list took the expected route (55 of 55);
  sum checks: 42 passed, 2 failed.
- **Real documents don't.** Invoices and multi-page legal tables read well; financial statements don't, and cells
  holding two facts are wrong at `high`. Details below.

### Tier A: how 0.985 became 0.999

The first full run (`20261209-m4-A`) read 0.985 of cells, tables 0.998, prose 0.774, with 0.2% of `high` cells
wrong. Fixes, each checked on the run that found it:

- **A header row the parser didn't flag was read as an item** (unruled long invoices): the top row of a part whose
  number and date columns hold no digit is a header.
- **A tax row after the subtotal was read as an item** ("GST | 10% | 356.88", three filled cells): after a total,
  rows labelled GST, tax, VAT, discount or rounding are part of the totals whatever their cell count.
- **A table the model named with no column mapped was read** (8 empty items): such a table is dropped, and the list
  falls back to the text route. Later also: a table with none of the list's number, date or boolean fields mapped is
  dropped when the list has any (an info box mapped by its description column alone).
- **A continuation page's first item was lost:** the parser flagged it as the page's header row, so it neither
  joined the table nor counted as data. A part whose "header" holds digits in the table's number columns joins by
  its place and columns, and the row is read as data, as search chunking already does.
- **Prose lists put the whole line in `description`** ("7 x Steel shelving unit at $88.43 = $619.01"): the text
  prompt now says each value is only its own part of a line; the generated schemas' `description` says "the item's
  name or description only".

Second run 0.990, tables 0.998, `high` wrong 0. The final run (`20261210-m4-A4`), with every fix here and the
Tier B ones below: 0.999.

### Tier B dev

| Run | Cells right | Recall / precision | `high` wrong |
|---|---|---|---|
| First (`20261209-m4-Bdev`) | 0.590 | 0.615 / 0.527 | 30% of 63 |
| Final rules, no cap (`20261210-m4-Bdev3`) | 0.665 | 0.740 / 0.374 | 78% of 273 |
| Final rules with the section cap | 0.665 | 0.740 / 0.374 | 21% of 62 |

By kind, final: invoices 0.857 of cells (13 lists), arXiv authors 0.655 (6, prose), legal 0.686 (3), accounting
0.294 (2).

- **Tables ranked by every row.** When the table menu is over budget, tables are kept by the words they share with
  the list; they used to be scored on their two sample rows only, so a 146-row statement holding the expenses ranked
  71st of 108 and never reached the model. Ranking by all cells brings the right table in.
- **Prose lists stopped after the first item** when the context also held the paper's reference list (a page of
  author names): "A line may hold several items: give each as its own item" took one paper from 1 author to all 11
  in a replay of its call. arXiv recall 0.345 to 0.655.
- **The section cap.** Reading a whole financial statement turns its income, asset and total lines into "expenses",
  and the column mapping is confident, so they came out `high` (211 of them, 95% wrong). A table where items start
  both before and after a "total..." row holds sections, and a list may be only one of them, which code can't tell:
  nothing read from such a table is `high`. Carried-forward rows (long invoices) and totals after the last item
  (every invoice) are not sections. Tier A: no table flagged.
- **What's left wrong at `high` (13):** 9 legal names whose cell also holds the Act's register id ("... Act 2013
  (C2013A00123)"), read whole because the table route takes the cell as it is; 3 prose-route values from one
  regulation; one extra prose item on an invoice.

### Row ranges: tried, reverted

To read a list that is one section of a table, the mapping call was asked for the rows the items span (the menu
listing every row by its first cell), guarded so a range was used only when it changed the items and met a heading,
a total or the table's edge on both sides. With the dev model it made reading worse on every real document checked:

| Document kind | Without ranges | With ranges |
|---|---|---|
| Annual report | right table, 5 of 5 items matched (38 read), every matched cell right | range = the "Total expenses" row alone |
| Financial statement | wrong table | right table, a one-row range, nothing right |
| Ad platform receipt | 10 items read, 3 cells right | 4 items, 1 cell right |
| Act's legislation history | right table, 18 of 27 cells | wrong table, nothing right |

Listing every row also made the column mapping worse (the annual report's amount column left unmapped), and the
range's token probability, split between `null` and an equivalent row number, cut `high` on generated invoices from
2,142 to 732 cells on the first 32 documents. Reverted on 2026-12-10, the user's choice; ranking by every row was kept. Lists that are one
section of a statement are left for a stronger model (Part B, or the larger extraction model SPEC §6 allows where
evals show the 4B falls short).

### The mapping threshold

`MAPPING_THRESHOLD` stays 0.9 (D6). On Tier A no `high` cell is wrong at it; on Tier B the wrong `high` cells come
from what the table holds (a statement's other sections, a cell with two facts), not from an unsure mapping, so a
higher threshold would cut right cells without removing those.

### Tier B holdout, once (2026-12-10)

`20261210-m4-Bholdout`: 23 lists (13 invoices, 5 arXiv author lists, 3 annual reports, 2 legal histories), with the
rules fixed above. The run stopped once on its first document (the model server's cold start answered 503) and
resumed with the same code.

| Kind | Lists | Recall / precision | Cells right | `high` wrong |
|---|---|---|---|---|
| Legal | 2 | 0.990 / 0.990 (104 of 105 items) | 0.861 | 18 of 210 |
| arXiv authors (prose) | 5 | 0.842 / 1.000 | 0.842 | 0 of 4 |
| Invoices | 13 | 0.533 / 0.571 | 0.680 | 2 of 20 |
| Annual reports | 3 | 0.667 / 0.047 (6 golden, 86 read) | 0.333 | 33 of 34 |
| All | 23 | 0.875 / 0.596 | 0.817 | 53 of 268 (0.198) |

Route right 19 of 23; sum checks 7 passed, 2 failed, 7 incomplete.

- **Multi-page tables hold.** The 64-row history continued over 9 pages reads 104 of 105 items across both legal
  lists; continued cells 0.892 right. Its wrong `high` cells are 16 names with the register id in the same cell (the
  dev finding) and 2 others.
- **Annual reports fail the same way as on dev, past the cap.** The model maps up to five tables of the notes
  instead of the statement that holds the expenses. The cap catches the notes that have sections; small notes with
  a single section ("Wages and salaries ... Total employee benefits") pass it, and their "Total ..." line is read as
  an item at `high`.
- **Invoices: most misses are the parse's or the route's.** Four invoices (three of one issuer) have no table in
  the parse, so their items go to the text route (1 of 7 items matched); one 8-item table gave a single item, not a
  golden one; one ad receipt read 8 items for 4 (campaign rows). Two wrong `high` cells.

### Cost

| Run | Mapping calls (median prompt / reply tokens, seconds) | Text-route calls (median prompt / reply tokens, seconds) |
|---|---|---|
| Tier A | 45: 389 / 72, 1.8 s | 11: 949 / 1,112, 23 s |
| Tier B dev | 22: 698 / 70, 1.7 s (largest prompt 4,871) | 13: 2,233 / 343, 8 s (longest 45 s) |

A table-route list costs one mapping call of about 2 s whatever its length: the 75-item invoices take the same model
time as a 3-item one. A prose list costs one call whose time grows with what it writes: a 4-item prose invoice about
23 s.

### Known limits and follow-ups

- **Lists that are one section of a table** (a statement's expenses): code can't tell the section, and the dev model
  can't name it (row ranges, above). The cap keeps most such reads from `high`; single-section note tables slip
  through. A candidate rule, to check on dev before use: a row whose label starts "Total" is never an item (D4 now
  drops only rows reading exactly a total label).
- **A cell holding two facts** (a name with its register id): the table route takes the cell whole. Splitting needs
  the field's own description to say what to keep; phase 10's cell splits (D11) cover lists of single values only.
- **Prose author lines** glued to affiliation marks in scans can come back as one value (unverified, `low`).
- **Routing follows the parse:** where the parse finds no table, the items go to the text route, which reads short
  invoice tables worse.

## Phase 8: Studio (2026-12-10)

Checked in the browser on the trial database with the dev model server, on the generated 75-item invoice
(`invoice_long_s4`, the Invoice template with its new `line_items`): the list shows as a table with its source tables
and the sum check (passed), each cell with its value and confidence; selecting a cell highlights that cell's box on
the page and shows its details (table cell row and column); 50 rows a page (rows 51-75 of 75 on the second); the JSON
view nests 75 items in `data` and in `field_metadata`, with the list record in `extraction_metadata.lists`; no
console errors. The 13 templates have their list fields back (`tests/test_extract_templates.py`).

## Phase 10: lists inside list items (2026-12-10)

Measured on the 16 generated nested documents (`tests/fixtures/extract_golden_lists/`, `make_extract_fixtures --lists`):
lab reports with panel rows over their results (5, one scanned twin), statements of 2-4 accounts each followed by its
transactions table (4), provider directories with specialties in one cell separated by commas, semicolons, line
breaks or bullets (5, one scanned twin). 498 outer and inner items, 1,157 printed cells. Each parent's inner list is
matched inside that parent; an inner item under a wrong parent counts as missed and extra.

| | Items golden / read / matched | Recall | Precision | Cells right | `high` | `high` wrong |
|---|---|---|---|---|---|---|
| First run (`20261210-m4-N1`) | 498 / 459 / 403 | 0.809 | 0.878 | 0.769 | 709 | 146 (0.206) |
| Final rules | 498 / 484 / 475 | 0.954 | 0.981 | 0.973 | 704 | 5 (0.007) |

By list, final: lab panels 28 of 28 and results 86 of 87 (cells 0.975); accounts 12 of 12 and transactions 108 of 108
(every cell right); providers 77 of 77, specialties 164 of 186. The final numbers combine `20261210-m4-N2` (statements,
directories) and `20261210-m4-N3` (lab reports, after the last two fixes below, which change only lists read one
table per parent; the statements' tables still read that way, checked by tests).

Fixes from the first run:

- **Tables joined across pages only next to the break.** A table on the next page whose header matched joined any
  table of the page before, so a statement's third account was glued to its first. Now only the first table of its
  width on a page continues, and only the last table of that width on the page before (D5's rule for parts without
  a header, now for all). On every cached parse (167 generated and real) this split two wrongly joined tables in a
  generated handbook, joined a long invoice's third page, and on real reports moved joins to the table next to the
  break; the 9-page legislation history now ends at a table the parse cut in two on one page (the model named both
  halves in the holdout run already).
- **A table belongs to the nearest parent above it.** An account with no transactions took the next account's
  table; a parent now owns every named table between it and the next parent.
- **A header row the parse flagged only partly.** A lab table whose "Test" cell wasn't flagged had no column names,
  so its continuation couldn't join; a first row mostly flagged as header and holding no digit is the header
  (extraction only; search's chunker keeps its rule).
- **Group rows found by code.** Run to run, the model sometimes mapped a lab table's result columns without naming
  its group rows, and the list then lost every result. When the reply maps only an inner list's columns and the
  table's first row and at least one more only name something in the first column, code reads them as groups; the
  names are never `high`. A statement's table starts with a transaction, so it is never taken for one.
- **Nothing read one table per parent:** the list is read whole by the text route instead (one more call).
- **The group's probability** counts only its two values, like a column's, not the keys the schema forces.

Known limits:

- **Values stacked on lines in one cell** (a specialty per line) are read as one value: the parse joins a cell's
  lines with spaces (11 of 23 on that directory, all single-specialty providers).
- **Split values are never `high`**: the dev model is about 74% sure of a separator (0 of 186 specialties `high`,
  none wrong).
- **The five wrong `high` cells** are reference ranges on the scanned lab report read "4.5-6.5" where the page prints
  "4.5 - 6.5": OCR spacing, the values themselves right.
- **Real nested documents** are not measured: Tier B has no nested lists labelled.

The same rules on the three real dev documents whose joins changed (two annual reports, one paper,
`20261210-m4-Bdev4`): the same items as before, and the section cap now running in the code takes their `high` cells
from 201 wrong to none.

Studio, checked in the browser on the trial database with the dev model server (2026-12-10): the generated directory
`provider_directory_s1` with the Provider Directory template read 11 providers and 29 specialties in 11 of 11 parents,
both from table p1-b3, in 6.5 s (2 calls). Each provider row has an expander with its count; an opened row shows its
specialties as selectable values, `low` as split values are; selecting one highlights its cell on the page and shows
its details (quote, value check, table cell row and column). The JSON view nests `data.providers[0].specialties` and
`extraction_metadata.field_metadata` the same way, each specialty with its cell's box, and lists both list records.

## Part B, phase B3: document VLMs against today's parser (2026-12-10/11)

Both shortlisted models ran on the dev app `lexer-studio-vlmparse-dev`, one A10 each, vLLM 0.32.0: OvisOCR3 (revision
`5836ee0`) and PaddleOCR-VL-1.6 with its layout model PP-DocLayoutV3 (`7eb299a`, `241f8bd`). Extraction used the dev
model server, `LEXER_STUDIO_PARSER=vlm`. Not run: the Tier B holdout, the 13 invoice photos (kept paused), and handwriting
(R7: no handwriting set on disk). Today's parser's numbers come from `docs/table-benchmark.md` and
`docs/label-benchmark.md` for tables and labels, from this milestone's runs for lists (same extraction code), and
from M3's final runs for fields (`a-final`, `b-dev-final`). Those ran with M3's extraction code, so part of a field
difference may be the extraction code rather than the parser.

### Tables and labels

| Set | Measure | Today's parser | OvisOCR3 | PaddleOCR-VL |
|---|---|---|---|---|
| Generated tables (90) | TEDS | 0.995 | 0.985 | 1.000 |
| Generated figures (98) | false tables | 4 | 0 | 0 |
| RD-TableBench dev, first 50 (scans) | TEDS (tables found) | 0.659 | 0.738 (43 of 50) | 0.816 (48 of 50) |
| | Latin scripts (42) | 0.656 | 0.755 | 0.804 |
| Papers (12 arXiv, 268 pages) | tables / figures typed right | 55 of 55 / 68 of 68 | 55 of 55 / 82 of 82 | 56 of 56 / 80 of 80 |

Neither model typed a figure as a table or a table as a figure. The VLM counts are its own Table and Figure
blocks (there is no layout-model step to label), so their figure totals differ from today's.

### Speed and cost (25 mixed pages, one A10)

| | Pages/s at 1 / 4 / 8 in flight | Model seconds a page (median, 4 in flight) | Per 1,000 pages at 4 / 8 in flight |
|---|---|---|---|
| OvisOCR3 | 0.13 / 0.57 / 0.78 | 4.5 | $0.70 / $0.51 |
| PaddleOCR-VL | 0.32 / 1.07 / 1.40 | 1.9 | $0.37 / $0.29 |

Costs assume a saturated container at Modal's A10 rate with the app's 4 cores and 32 GiB ($1.43 an hour; the
Asia-Pacific multiplier adds 15%). Idle time is extra. Today's parser costs about $1.19 per 1,000 table pages
(`docs/table-benchmark.md`). Fallbacks to today's parser (R6):
- OvisOCR3: none of 1,634 pages in the benchmark and eval runs; one page in the speed runs hit its 16,384-token cap.
- PaddleOCR-VL: 14 of 268 paper pages and 1 of 100 RD-TableBench pages, chart and table replies stopped at the
  4,096-token crop cap; 11 of 524 pages in the Tier B dev list run.

An OvisOCR3 cold start took 4.5 minutes end to end. On 2026-12-10 the `ap` region had no free A10 for 17 minutes; on
2026-12-11 one came within minutes.

### Headings and running text (2026-12-11)

Measured afterwards, without the GPU, on the cached parses of the Tier B dev documents (born-digital and scanned)
that all three parsers read. The ground truth is the PDF's own bookmarks: 374 in seven documents (an annual report,
five papers, an Act). Running text is the same line, digits aside, on at least 3 pages and 30% of a document's
pages (12 documents of 3+ pages; equation numbers left out).

| | Today's parser | OvisOCR3 | PaddleOCR-VL |
|---|---|---|---|
| Bookmarked headings found as a heading | 347 of 374 (0.928) | 344 (0.920) | 341 (0.912) |
| Headings that are not a bookmark | 304 of 686 | 226 of 580 | 185 of 539 |
| Running text typed page header or footer | 1,313 of 1,611 (0.815) | 1,561 of 1,641 (0.951) | 1,555 of 1,647 (0.944) |
| Running text typed as a heading | 54 | 27 | 13 |

- **Headings:** all three find the same sections. Today's parser adds more headings that are not sections, among
  them an Act's running "Section N" lines and "Compilation date" lines it leaves in the body.
- **Heading levels:** not a model comparison. Today's parser ranks levels from the PDF's bookmarks and the
  headings' numbering after the layout step (`adapter._heading_levels`); the VLM adapter does not yet. OvisOCR3
  writes its own levels (Markdown `#`), right on about two thirds of the steps between bookmarks. PaddleOCR-VL gives
  none: every section header is level 1. The same ranking can run on either model's headings.
- **Page numbers:** on the annual report, PaddleOCR-VL and today's parser leave 15-16 page numbers as body text;
  OvisOCR3 none.

### Fields and lists

| Run | Measure | Today's parser | OvisOCR3 | PaddleOCR-VL first run | PaddleOCR-VL after fixes |
|---|---|---|---|---|---|
| Tier A fields (89 docs) | accuracy | 0.944 | 0.970 | 0.752 | 0.949 |
| | copy errors | 0.004 | 0.008 | 0.077 | 0.008 |
| | scanned values (113) | 0.894 | 0.965 | 0.699 | 0.894 |
| Tier B dev fields (26 docs) | accuracy | 0.865 | 0.899 | 0.679 | 0.823 |
| | copy errors | 0.000 | 0.010 | 0.000 | 0.020 |
| | scanned values (26) | 0.846 | 0.962 | 0.846 | 0.923 |
| Tier A lists (71 goldens) | recall / precision | 0.981 / 0.993 | 0.983 / 0.990 | 0.921 / 0.979 | 0.983 / 0.993 |
| | cells right | 0.992 | 0.983 | 0.929 | 0.983 |
| | `high` wrong | 0.15% | 0 | 0 | 0 |
| | lab reports recall | 0.991 | 0.991 | 0.487 | 0.991 |
| Tier B dev lists (24 lists) | recall / precision | 0.740 / 0.374 | 0.552 / 0.398 | 0.562 / 0.593 | 0.740 / 0.763 |
| | cells right | 0.665 | 0.522 | 0.559 | 0.665 |
| | `high` wrong | 0.21 | 0.28 | 0.49 | 0.39 |

OvisOCR3's lists are after the fixes; on its first run Tier A list recall was 0.895 (lab reports 0.304) and Tier B
dev cells 0.497. Its field runs were not repeated after the fixes. PaddleOCR-VL's equal Tier B dev list recall and
cells with today's parser is a coincidence: 513 of its 524 pages were read by the VLM, and it matched a different 71
of the 96 items, with far fewer extra ones.

### OvisOCR3 after the B4 decision (2026-12-13)

The user chose OvisOCR3 at B4. Its Tier B dev list gap had three causes, read from the cached runs:

- **LaTeX marks (an adapter fault, fixed).** OvisOCR3 writes affiliation and footnote marks as inline LaTeX
  (`D. Massarotti,$^{1,2,*}$`), which failed R3, so the markup stayed in the text. An inline-math span that is only a
  superscript or subscript of marks (digits, letters, `*`, commas, `\dagger`, `\ddagger`, `\S`, ...) is now the
  characters the page prints, before R3 and on scans; real formulas are left as written. R3 also takes the PDF's
  asterisk operator (U+2217) for `*`. 8 of the 25 Tier B dev documents have such marks; no Tier A document has.
- **A three-row table without numbers got two header rows** (fixed after the B3 runs), which hid a legislation
  history's first entry.
- **Extraction, not the parser:** one invoice's price column has no header, and the dev model maps it to
  `unit_price` or `amount` run to run (0, then 6 of 12 items); one paper prints 11 authors on one line, and the dev
  model gives only the first (today's parser splits that line into two blocks; a line break inside one block does
  not help, tried on the cached parse).

Re-measured on Tier B dev (the runs above are kept):

| | Today's parser | OvisOCR3 at B3 | OvisOCR3 now |
|---|---|---|---|
| Fields: accuracy / coverage | 0.865 / 0.857 | 0.899 / 0.865 | 0.928 / 0.920 |
| Lists: recall / precision | 0.740 / 0.374 | 0.552 / 0.398 | 0.656 / 0.317 |
| Lists: cells right | 0.665 | 0.522 | 0.602 |
| Lists: `high` wrong | 0.21 | 0.28 | 0.24 |

By kind, lists now: invoices recall 0.811 (today's 0.919), legislation histories 1.000 (1.000), arXiv authors 0.517
(0.655), accounting expenses 0.294 (0.294). The fields baseline is still M3-era extraction code.

### What the first run found

- **PaddleOCR-VL lost text.** On registration forms its layout model boxed only the title, so the form's fields were
  never sent to the model, and the adapter dropped every word outside a box. Invoices, report covers and purchase
  orders lost party blocks the same way. Words outside every region now come back as Text blocks in reading order:
  the PDF's own words on born-digital pages (`high`), the OCR words on scans (`low`). A registration form went from
  23 to 402 of its 402 characters. Falling back to today's parser for the whole page was rejected: it would throw away
  the model's good regions.
- **Copy errors were R3 failing on spaces.** A cell holding a label and its value on two lines ("Invoice number" over
  "INV-67369") was run together by the model one way and by the PDF's words the other, so agreement fell to
  0.91-0.96. Agreement now ignores spaces, and the kept text has a space wherever either reading has one.
- **Header rows.** A lab report's group row ("Full Blood Count" over its tests) was flagged as a second header row,
  and a totals box or a table's continuation got a header it does not have, which broke list extraction on lab
  reports. Header rows now stop above the first row holding a number that is not a year (at most three) and before a
  group row; a first row of amounts is not a header. PaddleOCR-VL writes a group row as one cell merged across the
  table; it is now a cell of the first column, as today's parser has it. A table without any number has one header
  row (fixed after the runs; it affects only three-row tables without numbers).
- **Cell text.** List items in a cell keep their bullets ("• Oncology • Respiratory Medicine"), and PaddleOCR-VL's
  inline math for units (`10^{12}/L`) is plain text.
- **Not a fault:** the "empty fifth column" on lab reports is the page's Flag column, which today's parser keeps too.

### Reading the results

- **Scans:** both models beat today's parser on scanned tables (RD-TableBench 0.738 and 0.816 against 0.659) and on
  scanned field values. OvisOCR3 is the most accurate on scanned fields; PaddleOCR-VL reads scanned tables best.
- **Born-digital generated documents (Tier A):** after the fixes both match today's parser on lists. On fields,
  OvisOCR3 is ahead and PaddleOCR-VL level.
- **Real documents (Tier B dev):** neither model is ahead everywhere. OvisOCR3 reads fields best but lists worst
  (recall 0.552; invoices 0.649 against 0.919), a gap the fixes did not touch and not yet investigated.
  PaddleOCR-VL matches today's list recall with twice the precision, but its `high` list cells are wrong more often
  (0.39 against 0.21) and its fields are lower (0.823 against 0.865). Its 4 Tier B copy errors are not examined.
- **Cost:** PaddleOCR-VL runs at about half OvisOCR3's cost per page and about twice its speed; both cost less per
  page than today's parser's $1.19 per 1,000 table pages.
