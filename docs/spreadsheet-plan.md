# Spreadsheets: tables out of documents, then Excel files in

Status: **part one merged 2027-01-02, not deployed. Part two approved and built the same day** (see "Part two as built" at the
end). Part one is tables out of PDFs and photos. Part two is reading Excel and CSV uploads, and one more way out to Excel: a
whole batch. They are deployed together.

**Goal:** when a parse finds a table, a Spreadsheet tab is there by itself, and Download on it gives an Excel file. A
document that is only text gets no tab.

**Tables stay Markdown.** The Markdown tab, the JSON and search keep today's rule: a table is Markdown, and HTML only when it
is too complex for Markdown. The spreadsheet is one more view of the same cells and replaces nothing.

## Where it stood before part one

Standard and Agentic already store every table's cells: row, column, merged cells and place on the page. Fast stores no
tables. No Excel file was written or read.

Measured on 236 saved Standard parses (3,918 pages, 1,883 tables):

| What | Result | What it means for the plan |
|---|---|---|
| Files without any table | 64 (27%) | No tab for these |
| Tables of one column | 43 | Left out: they are boxed texts and lists of contents |
| Sheets per file | median 2, nine in ten files 24 or fewer, most 247 | The list of sheets must scroll |
| Cells that are a number | 37,583 | All of them, as a number with a format, print back exactly as in the document |
| Cells with digits that are no single number | "2025-26", "126, 2015", dates, codes | Stay text |
| Cells starting with `=`, `+` or `@` | 28 | Must be written as text, or Excel would run them as formulas |
| Writing the 247-table file | 0.2 s | No job or queue needed: made when asked for |

Saved Agentic parses have cells on 510 of 519 tables, so the same code serves both modes.

## Which features get it

| Feature | Part one: Excel out | Part two: Excel in |
|---|---|---|
| **Parse** | Spreadsheet tab and Download | Yes |
| **Extract** | Excel download only. Its lists, such as invoice items, already show as tables on screen | Yes |
| **Notebooks** | No: a notebook answers questions | Not now, see S19 |
| **Split** | No: it finds where documents begin, and has CSV | No: it reads pictures of pages |

## `has_table`

Yes, and it needs no setting. The parse result answers it: true when at least one table has two columns or more.

- **Worked out from the stored tables when the result is read.** It can't disagree with them, and results that exist today
  get it without a new parse.
- **In the JSON** as `job.has_table`: null until there is a result, always false in Fast mode.
- **In History** the row needs it without opening the result, so the parse also saves the number of tables with the job's
  statistics.

It is known only after the parse. Before that, no one can tell whether a PDF holds a table.

**A limit:** it repeats what the parse calls a table. A long report's list of contents is often read as one, so a
document that is nearly all text can still get the tab.

## Decisions to approve

| # | Question | Recommended |
|---|---|---|
| S1 | When does the tab show? | By itself when `has_table` is true. No switch. Hidden otherwise |
| S2 | What is in it? | Tables only. Text stays in the Markdown tab |
| S3 | One sheet per table or per page? | Per table, named after its page and heading: `p12 Cash flow statement` |
| S4 | A table that runs over several pages | One sheet, only when the next page opens with the same header row |
| S5 | Charts | Not included: numbers read from charts are on hold |
| S6 | Can cells be edited? | No, it is a view |
| S7 | Excel uploads: which files? | `.xlsx`, `.xlsm` (macros never run) and `.csv`. Old `.xls` is refused with a clear message |
| S8 | Hidden sheets, rows and columns | Skipped, and the page says how many. A switch includes them |
| S9 | Several tables on one sheet | Kept as one sheet. A switch splits them at empty rows and columns |
| S10 | Formulas | The results saved in the file. Calculating them again needs an extra tool: not in this plan |
| S11 | Size limit for Excel uploads | 50,000 filled cells, about 11 MB of result |

# Part one: tables out

## Phase 1: tables to sheets

New folder `backend/lexer_studio/sheets/`, as classes:

- **`SheetBook`** (`book.py`) turns a parse result into sheets: names, rows, and for each row its block and page.
- **`NumberReader`** (`values.py`) decides number or text. A cell becomes a number only if its Excel format prints exactly
  what the document shows. Codes with a leading zero, more than 15 digits, dates and ranges stay text. `1.234` can be one and
  a bit or over a thousand, so the document's other numbers decide which mark it puts before decimals.
- **`SheetNames`** (`names.py`) gives names Excel accepts: 31 characters, none twice.
- **`ExcelFile`** (`excel.py`) writes the workbook with openpyxl (MIT, already installed by Docling; it becomes a direct
  dependency). Merged cells and header rows are kept. Text that looks like a formula is written as text.
- **`ExtractionBook`** (`extraction.py`) does the same for Extract's values.
- **`Looks`** (`looks.py`) and **`PlainText`** (`plain.py`) came after the test on hard tables below. The first decides which
  side a column stands on and how far a label is set in, the second writes math in plain characters with pylatexenc (MIT,
  already installed by Docling). The tab and the Excel file both draw what these decide.

**Joining over pages.** The last block of one page and the first of the next are both tables, with the same number of
columns and the same header row, and the first does not end in a total. On the saved parses, 47 different pairs had the same
header: 46 are one table, read by eye, and the one that is not ends in a total. The rule was written on these files, so new
ones may do worse. Extract has its own, looser joining (`extract/tables.py`). It is right for finding list items but made 77
joins without a repeated header here, some of them a balance sheet with an income statement, so it is not used. A
continued table without its header stays a sheet of its own: one sheet too many, never a wrong one.

**Routes:** `GET /v1/parse_results/{id}/spreadsheet` gives the sheets as JSON for the tab, and
`GET /v1/parse_results/{id}/spreadsheet.xlsx` the file. `job.has_table` goes in `result.py`.

None of this is in the files that make up the parse version, so stored results stay valid and no Modal app is deployed.

**Check:** tests with made-up documents for each rule above. On the saved parses: `has_table` true for 171 files and false
for 65, every number prints back the same, the 46 pairs joined and the one left apart. The file opens in a real spreadsheet
app.

## Phase 2: the Spreadsheet tab

- Results shows Blocks, Markdown, **Spreadsheet** and `{ }`. The tab appears with the result, also on results made before
  the release.
- Sheets are chosen in a row that scrolls under the grid. The grid has A, B, C and 1, 2, 3 like a spreadsheet and shows all
  rows (the largest table in the saved parses has 415 cells), so part two can build on it.
- A click on a row shows its place on the page. A click on a table on the page opens its sheet.
- **Download** keeps following the open tab: on Spreadsheet it gives the `.xlsx`. History's Download list gets Excel for
  rows with a table.

**Check:** in Studio by eye: a PDF with tables, a photo of a receipt, a text-only contract (no tab), a Fast result (no tab),
a table over three pages, a file with more than 100 sheets.

## Phase 3: Extract's lists, and release

An Excel button beside Extract's fields, and Excel in History's Download list: one sheet with the fields, one per list,
using phase 1's classes. Then the full tests, the pull request, the deploy, and one PDF and one contract parsed on the live
site.

## As built

Checked on 332 saved parses, 236 Standard and 96 Agentic:

| Check | Result |
|---|---|
| Parses with a table | 171 of 236 Standard, 95 of 96 Agentic |
| Cells that became numbers | 48,827; every one prints back as in the document |
| Cells missing from the Excel files | 0 |
| Cells Excel would run as a formula | 0 |
| Tables joined over pages | 95 places, 56 of them different; all right, read by eye |
| Slowest file (247 sheets) | 0.7 s |

Different from the plan above as first written:

- **A table of one row counts.** It sometimes holds data, such as an invoice with a single line. Only tables of one column are
  left out.
- **Only rows marked as headers are dropped when pages are joined.** A test showed that a first line of data that is the same
  on both pages would have been lost.
- **The grid is new** (`web/components/SpreadsheetView.tsx`) rather than `TableGrid` in pages of 50 rows.

**Tables with tables inside.** 155 of the 1,839 Standard tables have a second header or a title row in the middle. Each stays
one sheet, laid out as the parse read it, and no cell is lost. What the parse read is the limit:

- **Clean ones are right.** Compared with the page: a repair estimate with its totals, and a ferry booking with four small
  tables inside.
- **Two tables under each other can come out as one sheet**, when the parse reads them as one table.
- **Dense forms and poor scans are wrong in Standard.** On a travel claim of five grids, amounts stand under the wrong
  headings. Three scanned forms came out as noise.
- **Agentic does better where there is a parse to compare.** Of five hard pages read in both modes, it kept two tables apart
  that Standard had mixed into nonsense, all 16 rows right. On one invoice it put amounts in one cell with their labels. The
  worst forms above have no Agentic parse yet.

## Hard tables from the internet

Tested 2027-01-02 on public tables, pages compared with their sheets by eye. The rules for the looks were written while reading
these pages, so new documents may still show faults that these don't:

- 188 pages in Standard: the whole table part of
  [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench) (ODC-BY). About 40 were looked at.
- 100 scanned tables in Agentic, from replies saved in an earlier trial. About 35 were looked at.

What was shown badly, and is fixed in both the tab and the Excel file:

| Before | Now |
|---|---|
| Math as its source, `$\Delta$8-THC`, `H^{1}` | As on the page: Δ8-THC, H¹. An unknown command stays as it was read |
| Columns of figures with a unit, a star or a decimal comma stood on the left, between others on the right | The whole column and its heading on the right. Codes such as `rs1052501` stay left |
| Sub-items on a level with their group | Set in as on the page, when the labels share clear left edges |
| Headings hard to tell from values | Shaded and bold, and centred over the columns they cover |
| Sheets named `Table (2)` | Named after the table's caption when one stands beside it |
| Long texts made a sheet several screens wide | Long texts wrap, so that most sheets fit one screen |
| Merged cells cut long texts, and the Mac's preview moved the cells beside them | Rows are high enough and cells stay in place |
| In 41 of 2,449 sheets a merged cell lay over others, which moved a row in the tab | It ends before the next cell |

**What is left is in the parse, not the sheet.** The data set has 1,020 questions, such as "what stands right of this
value?". The Excel files answer 833 right (82%). Asked of the parse's own cells, the same 187 fail, so the sheets lose nothing.

- **12 of the 188 pages got no sheet**, because Standard saw no table there: it took nine for a picture, two for plain text
  and one for a table of one column.
- Standard glues or shifts rows on some dense tables: two rows in one, a footnote inside the table, two columns as one. A
  calendar and two academic tables looked at are wrong in this way.
- Agentic made fewer such faults on the scans looked at, but those are other pages, so the two can't be compared by this.

# Part two: Excel files in, and more ways out

What part two adds:

1. Parse and Extract take `.xlsx`, `.xlsm` and `.csv` files.
2. The left side shows the sheet as a grid, with a search bar on top for a column or a position.
3. The right side shows long tables 100 rows at a time.
4. A batch of invoices, or of any other document, becomes one Excel file.
5. A form's fields and checkboxes become a sheet too.

## The screen

```
+--------------------------------------+--------------------------------------+
| [ Find a column or E:19        ] 1/3 |  Blocks | Markdown | { } | Spreadsheet |
|        A         B         C         |                                      |
|  1  Region    Date      Amount       |  Sales                               |
|  2  North     1 Mar 26  $1,200.50    |  Region   Date       Amount          |
|  3  South     2 Mar 26    $310.00    |  North    1 Mar 26   $1,200.50       |
|  4  ...                              |  ...                                 |
|                                      |                                      |
| [ Sales ] [ Costs ] [ Staff ]        |  Rows 1-100 of 1,000        <    >   |
| 1 hidden sheet left out              |                                      |
+--------------------------------------+--------------------------------------+
  the file as it is                       what the parse made of it
```

## What can become a spreadsheet

| From | How | State |
|---|---|---|
| Tables in a PDF or photo | Spreadsheet tab, Excel download | Done, part one |
| One invoice, receipt, bank statement, purchase order, packing list, lab report: any of the 20 Extract templates, or your own fields | Extract, then Excel: one sheet of fields, one per list | Done, part one |
| Many invoices at once | One Excel file for the whole batch | Phase 9, in its own pull request |
| A form's fields and checkboxes | One more sheet in the Spreadsheet tab | Left out: too many wrong rows, see phase 10 |
| Charts | Numbers read from the picture | On hold, as you decided |
| Plain text, lists, contracts as such | No: one column of text is no spreadsheet. Extract gets their facts out | Not planned |

## Decisions, approved 2027-01-02

S7 to S11 above stay as they are. New ones:

| # | Question | Recommended | The other way |
|---|---|---|---|
| S12 | What does "100 rows per page" cut? | **Only the view on the right.** JSON, Markdown download, Excel and Extract keep the table whole | Cut the result itself: every download would hold ten tables in place of one |
| S13 | Which tables get the pages? | Every table over 100 rows, from PDFs too | Spreadsheets only |
| S14 | `Q1` can be a column's name or a position | The name wins when a column is called exactly that. `Q:1`, with the colon, is always the position | |
| S15 | Does the search find values too, such as an invoice number? | Yes, after columns and positions: it is the same search | Columns and positions only, as you described |
| S16 | How is a spreadsheet's table written? | Markdown, whatever its length. HTML only with more than 4 merged cells | HTML over 30 cells, as for PDFs: nearly every sheet would be HTML |
| S17 | Lists over 1,000 rows in Extract | Keep today's limit of 1,000 items a list, and say so on screen | Raise it: larger results, slower page |
| S18 | Search entries for a long table | One per row up to 1,000 rows. Longer tables are searched by groups of rows | One per row always: 25,000 rows take the GPU about 4 minutes |
| S19 | Spreadsheets in Notebooks | Not now: refused with a clear message. A notebook cites page pictures, and a sheet has none | Its own plan later |
| S20 | Fields and checkboxes sheet: when? | With 3 or more in the file. A field repeated on many pages is left out | Always, with more noise |

## Phase 4: read the file

`sheets/`, as classes:

- **`SheetFile`**: what kind of file it is, and a clear message for the ones that can't be read: old `.xls`, `.xlsb`, a
  password-protected file, a CSV that is no text.
- **`ExcelSource`, `CsvSource`**: the cells. Macros, pictures and links to other files are never opened.
- **`CellFormat`**: a value as Excel shows it: `$1,200.50`, `25%`, `1 Mar 2026`.
- **`Regions`**: the tables on a sheet, its titles, and which rows are headers.
- **`WorkbookReader`**: all of it as the same parse result a PDF gives.

One sheet is one page. A page's size is its columns and rows, so each cell's place on the page is its cell address. No model and
no GPU: Standard and Agentic give the same result.

- **Formula without a saved result:** the cell is empty, and the page says how many there are.
- **Limits:** 50 MB a file, as today; 500 sheets; 50,000 filled cells; 200 MB unpacked. Over a limit gives a message that names it.
- **Not read:** charts, pictures and comments inside a workbook.

A draft of these classes exists, uncommitted. Tried so far: all 30,142 numbers from 956 saved parses show exactly as printed;
a sheet of 50,000 cells is read in 0.7 s and gives a 10 MB result.

**Done when:** a made-up workbook for each case gives every address and shown value right, and damaged or hostile files (a
200-fold zip, a merged cell over a million rows, cells far apart) end in a message, not a stuck worker.

## Phase 5: upload and settings

- Parse and Extract accept the files in Standard and Agentic. With a spreadsheet loaded, Fast can't be chosen: "Fast mode can't
  read spreadsheets. Choose Standard or Agentic."
- Configuration gets two switches, both off: **Detect subtables** and **Include hidden sheets**. They can be switched on only when
  a spreadsheet is loaded and the mode is Standard or Agentic.
- A spreadsheet never starts the GPU for reading.
- The same file with the same switches is copied, not read again.

**Done when:** each file type goes through both forms, alone and in a batch with PDFs, and a PDF can't switch the two on.

## Phase 6: the left side, grid and search bar

The grid takes the place of the page pictures: A, B, C and 1, 2, 3 stay in sight, sheets are tabs at the bottom, and only the
cells in view are drawn. A line says what was left out: hidden sheets, rows and columns, and formulas without a result.

The search bar:

| Typed | Goes to |
|---|---|
| `E:19`, `E19`, `e19` | That cell |
| `Costs!E19` | That cell on that sheet |
| `E` | Column E, when no column is called that |
| `amount` | The first column with "amount" in its name, then the next with Enter. Shows `1/3` |
| `INV-204` | The first cell that holds it, when no column does (S15) |
| something not there | "Nothing found", and the grid stays where it is |

The open sheet is searched first, then the others. The cell found is marked on the left, and the right side turns to the 100
rows that hold it. It works the other way too: a click on the right marks the cell on the left.

**Done when:** every row of this table works in Studio on a workbook with three sheets and 5,000 rows, and scrolling stays smooth.

## Phase 7: the right side, 100 rows at a time

- Tables over 100 rows show `Rows 1-100 of 1,000` with back and forward, in the Blocks, Markdown and Spreadsheet tabs.
- The header row stays on top of every page of rows.
- A table that Extract or the search bar points into opens on the right rows.
- In the JSON tab a long sheet starts folded.

**Done when:** a table of 1,000 rows shows ten pages, the last row is right, and a table of 100 rows shows no pages at all.

## Phase 8: the features around it

- **Extract** shows where a value came from as a cell address, `Sales!C5`, and marks it in the grid. It skips its step that
  looks at page pictures.
- **Search entries:** the limit of S18. Making them for 1,000 rows takes 2.3 s today and grows with the square of the rows: about
  a minute for 5,000. The cause is found (every row goes through all cells again) and is fixed here, with the same entries.
- **Split:** "Split reads PDFs only."
- **Notebooks:** S19.
- **History and Home:** a sheet counts as one page, and is called a sheet.

**Done when:** Extract on a made-up sales workbook cites the right cell for every value, and the entries for saved parses are the
same before and after the fix.

## Phase 9: many documents, one Excel file

A batch in Extract gets **Download Excel** next to "Download batch JSON":

- Sheet `Files`: one row per document, one column per field, the file's name first.
- One sheet per list, such as `line_items`: every item of every document, with its file's name.
- A document that failed keeps its row, with the reason.
- Numbers are numbers, so a sum over all invoices works.

Over 500,000 cells the download says to use the JSON.

**Done when:** a batch of three invoices, one of them failed, gives the right rows, and a batch of 1,000 stays under the
server's memory.

## Phase 10: fields and checkboxes as a sheet

One more sheet, `Fields`, in the Spreadsheet tab and its download: page, name, value. A checkbox is a name with `Yes` or `No`.
The JSON says so as `job.has_fields`, beside `has_table`, and the tab shows when either is true.

On 236 saved Standard parses, 72 files (31%) have 3 or more. Of 42 rows read by eye, 2 were wrong, and 11 held several boxes on
one line (`Yes [ ] No [x]`), which the sheet must take apart. So this is useful for forms and lab reports, and rough on letters
and laws. For exact fields, Extract stays the better way.

**Done when:** the lines with several boxes come out right on those files, and the share of wrong rows, read by eye on 100
rows, is under 5%. Otherwise this phase is left out and I tell you.

## Phase 11: release

1. Full tests, then two pull requests: **A** phases 4 to 8, **B** phases 9 and 10.
2. You merge them. Nothing is deployed until you say so; then part one, A and B go out together.
3. On the live site: one PDF with tables, one workbook through Parse and Extract, one batch to Excel.

The deploy updates the Modal parse app by itself, because `schema.py` changes. Files uploaded before it are parsed again, not
copied, when they are uploaded anew.

## Order and cost

Phases run in this order. **No paid run:** the checks use made-up files and saved parses. The check on the live site uses the
GPU as any parse does.

## Not in this plan

Calculating formulas ("Compute formula values": needs a download you approve first), editing cells, `.xls`, `.xlsb`, `.ods`,
Numbers and Google Sheets files, charts, camera photo correction.

## Part two as built

**Checked:** 4 to 8 in Studio by eye on made-up files, a workbook of three sheets and 5,000 rows among them, and by tests.

- **Extract:** of 451 values read from a made-up sales workbook with a stand-in for the model, all 451 name the cell that holds
  the value.
- **Search entries:** the same as before for all 520 saved parses with a table. Making them for 1,000 rows takes 0.08 s (2.3 s
  before), for 5,000 rows 0.13 s.
- **Scrolling** the 5,000 rows: 5 ms a step on average, 11 ms at most.

**Found on the way:**

- Two sheets that hold the same table, or whose columns fit, are never joined or dropped as a repeat in Extract.
- A batch's long result scrolled the whole page and took the document out of view. It scrolls in its own panel now.
- In the JSON tab, a table over 100 rows starts folded, and at most 20,000 lines of it are drawn. The download has all.

**Phase 10 is left out.** The limit was 5 wrong rows in 100, read by eye. The last of three rounds had about 14 in 100 on real
documents: titles such as "Printer faults: who does what" read as fields, words of a scan that were misread, and lines whose
boxes are not all told apart. Lines with several boxes came out right in most files, and made-up forms were nearly free of
faults, but real ones are what counts. For exact fields, use Extract.

**Not read in a workbook:** charts, pictures, comments, and formulas that were saved without a result.
