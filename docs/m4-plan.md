# M4 plan: line items, multi-page tables, and a VLM parser

Status: approved by the user on 2026-12-09 (D1-D11, Part B's requirements and phases; lists inside list items added
the same day at the user's request). Built on branch `m4`, from `m3-studio-ui`.

M4 has two parts, built in this order (the user's choice, 2026-12-09):

- **Part A. Lists in extraction.** Schemas accept arrays: line items, transactions, test results, parties, and lists
  inside list items. Values in tables are read cell by cell, each citing its cell; a table continued over several
  pages is read as one.
- **Part B. A VLM as the main parsing engine.** A document VLM reads every page in place of today's parser, behind
  the same parse output, once a benchmark shows it does at least as well.

## Why

Where M3's misses came from (`docs/m3-eval.md`, and the Studio trial of 2026-12-09):

| Documents | What went wrong |
|---|---|
| A 9-page born-digital invoice, 37 line items | Not the parse: every item was in a table row on pages 1-7. The template had no `line_items` because arrays wait for M4. The other misses were extraction's: two dates the verifier could not read (fixed, extractor version 3) and a buyer's tax id, email and phone copied from the seller. |
| Tier B holdout, 25 documents | 19 of 42 misses were the parse (one issuer's totals box had no text), 18 extraction, 4 verification. |
| 13 phone photos of invoices | 26 of 37 misses were the parse: a photographed sheet read as one picture, the totals box split apart, small digits misread. Lexer Studio 0.60 right against a hosted service's 0.92. |

Lists are the largest gap on clean documents; reading the image is the largest gap on photos and scans.

## Part A. Lists in extraction

### How it works

1. The compiler accepts arrays (D1) and counts an item schema once (M3's data schema rule).
2. Each array is routed (D3). The model sees the document's tables, each as its id, its header row and two sample
   rows, and names the tables that hold the array's items with a column for each item field, or says the items are
   not in a table.
3. **Table route.** Code reads every data row of the named tables, continuation parts included (D5), into one item,
   taking each field from its mapped cell. No model call per row: a 300-row statement costs the same model time as a
   3-row one. Each value cites its cell (row, column, box).
4. **Text route.** Items written as prose or a bulleted list are extracted by the model with block citations and
   verified as scalars are today.
5. Report-only checks across fields run on the result (D7).

### Decisions

- **D1. Schema scope.** Arrays of objects and arrays of scalars, inside the root object, a nested object or an array
  item (never the root), at most two array levels deep: a list inside a list item (a provider's specialties, a
  panel's test results, an account's transactions), not a list inside that one. Nullable and required rules are M3's.
  Built in two steps: one array level first (phases 1-9), then lists inside items (phase 10, D11), once flat lists
  are measured. An array takes `items` (one schema: a scalar, an object, or a `$ref` to one) and annotations; items
  can't be null. `minItems`, `maxItems`, `uniqueItems`, `prefixItems` and `contains` are not supported, like M3's
  unsupported scalar keywords. An array adds no object depth: its item object is one level below the array's parent.
- **D2. Paths and result.** `fields` keys add indexes: `line_items[3].amount`, and for a list inside an item
  `providers[2].specialties[0]`; the schema's own paths write `[]` (`line_items[].amount`). Property names can't
  contain `[` or `]`, so a key can never collide with a list position (M3 already rejects colliding dotted paths).
  `result` nests arrays and holds every item read, in order, with only verified values (others `null`, as for
  scalars), so `result.line_items[3]` and `fields["line_items[3].amount"]` share an index; a list with no items, or
  whose reading failed, is `[]`. Each array also gets one record of its own, in a `lists` map beside `fields` under
  its path (`line_items`): the route taken, the tables and columns read, the item count, whether it was cut, an error,
  and the checks (D7). Keeping it out of `fields` leaves M3's per-field counts and clients unchanged.
- **D3. Routing by the model, reading by code.** One model call per array (not per row) chooses the tables and maps
  columns to fields; its token probabilities give the mapping a confidence. Rows, cells and normalization are code.
  The model sees each logical table (D5) as its id, pages, row count, numbered column names and first two rows; when
  they don't all fit, the tables sharing most words with the list's fields are kept. Cells become values with M3's
  readers: one number per cell (a minus or brackets make it negative), one date (a day/month order left open by a
  cell is taken from the other cells of its column), an enum member by its text; wrapped text joins with a space.
- **D4. Rows.** A table's header rows are skipped, and so is a header repeated inside the table. A row whose mapped
  non-text columns (numbers, dates, booleans: the anchors) are all empty continues the item above (a description
  wrapped over two lines, at the top of the next page too); with no item above it, it is dropped. With no anchors,
  every row is an item. A row with a cell reading only a total label ("Subtotal", "Total", "Amount due") is not an
  item, nor are the short rows after it in its part (two filled cells or fewer: tax, freight, the total); a fuller row
  starts items again (a section's subtotal). Balance rows ("Opening balance", "Brought forward") are not items. A field
  with no mapped column is `null`; nothing is computed (an amount is never quantity × price).
- **D5. Tables continued over pages.** Parts on consecutive pages join when they have the same number of grid columns
  and either a header row naming more than half of the columns the same way, or no header row, aligned left edges and
  no table before them on their page, wherever they sit on the page. A table right under a heading of its own (a
  Section Header or Title that the page before doesn't have) starts a new table: a statement's Withdrawals after its
  Deposits, with the same columns. Joining errs towards not joining: the model can still name several tables (D3). Today's rule for search
  (`_continuations`: the last block on one page and the first on the next) misses invoices that repeat a page header
  above each part and a totals box below it, which is how the 9-page invoice above is laid out. Joining happens in
  extraction, so the parse output and `parse_version` don't change; the same rule can move into the parse later.
  Measured on that invoice's parse (structure only, 2026-12-09): the items are one 7-column table per page on pages
  1-7, each part with its own header row, at the same height on the page and followed by a second table; every
  consecutive pair is aligned, and pages 2-7 share the same header text while page 1 names its first column
  differently (so alignment, not the header, joins page 1). The 37 items take 49 data rows: 12 of the 18 rows on
  page 2 have an empty first column and continue the item above (D4).
  A table with the same cells and text as one on the page before is a repeated page element, not a continuation: the
  invoice repeats a 4-row, 6-column box on all 9 pages, which is read once.
- **D6. Confidence per cell.** A table-route value is the cell's own text, so it verifies by construction. `high`
  needs the column mapping's confidence over a threshold set on the eval, the cell's parse confidence `high`, and a
  document that is not an image upload (M3's rule). The mapping's confidence is the probability of the column
  number's tokens (provisional threshold 0.9); the table choice's own probability is not in it yet. A date whose
  day/month order came from its column, and a yes/no cell (M3's boolean check reads only tick boxes), verify but are
  never `high`.
- **D7. Checks across fields, report only.** A schema can declare a sum on a number field:
  `"x-lexer-studio-sum": "line_items[].amount"` on `subtotal`. The run reports `sum` against the field's value as passed
  or failed; it never changes a value. Undeclared, nothing is guessed from field names. *Alternative:* leave checks to
  M6's review triggers. *Amended 2026-12-15 (extractor version 6):* a declared sum now makes two corrections
  before the check. An item whose amount equals the sum of the other items (at least two) and a verified number field
  is a total row read as an item: it is removed and listed in the list's `removed`. A sum field left null is filled
  with the items' sum when a line naming a total prints it, cited and verified like any value and marked `derived`.
  A value the model gave is never replaced. Separately, `x-lexer-studio-infer` (a hint, on a field outside lists) lets
  the model infer that one field when the document doesn't print it, e.g. a currency from its symbol and country.
- **D8. Limits.** At most 1,000 items per array on the table route, 100 on the text route; past that the array is
  cut and says so. A list inside an item counts its items across all parent items toward the same limits. Leaf and
  property limits stay M3's, counting each item schema once.
- **D9. Studio.** Extract Result shows an array as a table: item fields as columns, one row per item, each cell with
  its value and confidence; selecting a cell highlights it on the page; cells below the threshold are highlighted.
  Long arrays show 50 rows at a time. A list inside an item shows within its row: a cell's values listed, or the
  item's own table under the row. The tidy JSON nests arrays in `data` and in `field_metadata`. The templates get
  their list fields back; Provider Directory returns with its nested lists after phase 10.
- **D10. Measuring lists.** Tier A's generator already knows each invoice's items (`_items` in
  `make_extract_fixtures.py`), so its labels come from the generator. New generated invoices put 20-80 items over 2-5
  pages with a repeated page header, wrapped descriptions and a totals box; phase 10 adds generated lab reports
  grouped by panel, statements with several accounts, and a provider directory. Tier B's arrays are labelled from the
  same structured versions as its scalars (M3 plan). Metrics: items found and extra (precision and recall, items
  matched in order by their values), cell accuracy (M3's normalized match), and how often `high` cells are wrong.
  Provisional targets, set properly after the first run: cell accuracy 0.97 or more on Tier A born-digital, `high`
  cells wrong under 1%.
- **D11. Lists inside list items** (phase 10):
  - A list of single values in one cell ("Cardiology, Internal Medicine") is split by code on the separator the
    mapping call names from the sample rows (comma, semicolon, line break or bullet). Each part cites the cell.
  - **Group rows:** a table whose rows sit under rows naming their group ("Lipid Panel") gives one parent item per
    group row, and its list from the rows below it. The mapping call says which rows are group rows and which parent
    field they fill.
  - **One table per parent:** when each parent has its own table (one transactions table per account), the parent
    comes from the text above the table (text route), and its list from the first matching table after that text in
    reading order, continuation parts included.
  - In prose, the text route returns the nested items directly, and each value is verified as a scalar is.

### Phases

| Phase | Work | Done when |
|---|---|---|
| 1 | Compiler: arrays at one level (D1, D8), size accounting, `validate-schema` showing `[]` paths, result validation of lists; `POST /extract` keeps refusing lists until phase 5 | Compiler tests pass on list schemas shaped like the templates' (line items, transactions, lists of names); array-free schemas hash as before |
| 2 | Logical tables: continuation joining (D5) and the row model (D4), pure code on parse results | Tests on generated multi-page invoices, including one laid out like the 9-page invoice |
| 3 | Table route: routing and column mapping prompt, cell reading, evidence and confidence (D3, D6) | Unit tests on recorded model replies; scored in phase 7, once phase 6 has labels |
| 4 | Text route: lists in prose or bullets | Unit tests; Tier B dev lists scored |
| 5 | Result and API: indexed paths, nesting, array records, checks (D2, D7), `EXTRACTOR_VERSION` 4 | API tests; SPEC §7 text drafted for the user |
| 6 | Golden lists (D10) and the eval harness | Tier A and Tier B array labels versioned; the user's spot check |
| 7 | Measure on the dev model server, tune thresholds, then the holdout once | Report in `docs/m4-eval.md` |
| 8 | Studio (D9) | Checked in the browser on the trial database |
| 9 | Deploy lists | VPS and model server on one commit; a real multi-page invoice checked by the user |
| 10 | Lists inside list items (D11): the compiler's second level, cell splits, group rows, one table per parent, nested text route; generated nested golden documents; Studio; deploy | Measured on the generated nested documents, reported in `docs/m4-eval.md`, deployed |

### Status (2026-12-09)

Phases 1-5 are built and pass the full suite (1480 tests): the compiler takes lists, logical tables join parts across
pages, the table route maps columns once and reads every cell, the text route reads lists in prose, and the run, the
result, the API and `EXTRACTOR_VERSION` 4 carry them, with `lists` records and sum checks. Not yet measured with the
model: the column choices of the dry run below were given by a script, not the model. Dry run on the 9-page invoice's
parse (structure and counts only): 37 of 37 items, every description, quantity, unit price and amount verified; at
every position the quantity, unit price and amount equal a hosted service's export of the same invoice, its
descriptions are contained in ours (ours keep the wrapped lines), and the amounts add up to the subtotal.

Phase 6 is built (full suite 1578 tests) and passed the user's spot check on 2026-12-09:
- **Golden format version 2:**
  - version 1 plus `lists`: array path -> `{route, items, variant?}`;
  - each item maps an item leaf key (`"value"` for single values) to a cell labelled like a field;
  - a nullable leaf missing from an item is an empty cell;
  - `retired` may name a concrete cell or a whole list;
  - an item whose labelled cells are all retired holds its place and is scored nowhere;
  - nested lists (phase 10): the outer list's entry adds `inner`, inner key -> `{route}`, and each outer item holds
    its inner items under the inner key, cells labelled the same way; still version 2, older files read the same.
- **Tier A:** `tests/fixtures/extract_golden_lists/`, 55 files (`make_extract_fixtures --lists`; M3's 89 files are
  byte-identical). They are the three invoice layouts, the purchase order and their scan twins, plus ten `invoice_long`
  invoices: 2-4 pages, 23-75 items, ruled or not, header repeated or not, an info box at the top, bottom or none, and
  the totals alone on the last page in three of them. 737 items, 2,904 cells; the compact layout's items are prose
  (text route).
- **Tier B:**
  - `~/datasets/field-eval/labels-lists/`, built by `tools/extract_labels.py --lists` from the `lists` key of
    `sources/<id>.json` and `schemas-lists/<field>.json`;
  - 44 lists kept of 46, 249 items, 504 cells placed, 70 cells retired;
  - the lists: invoice `line_items`, arXiv `paper.authors` (two lists retired whole: every name glued to a
    superscript), accounting `expenses` (each adds up to `total_expenses`) and legal `legislation_history` (Archives
    Act 64 rows over 9 pages; Corporations (Fees) Regulations two tables as one list);
  - the large multi-page tables are both in the holdout, so the dev split's multi-page cases are Tier A's.
  - **Labelling rules decided in review:**
    - invoice cells under redaction boxes are retired;
    - Meta's impressions counts are retired, not labelled as quantities;
    - author names glued to a letter or dagger mark keep the bare name, as M3's `first_author` did.
- **Scoring:** `tools/eval_extract.py --lists` scores lists:
  - items matched in order by value (at least half of a golden item's cells equal), giving precision and recall;
  - cell accuracy and coverage;
  - `high` cells wrong, where cells of extra items and values given for empty cells count as wrong;
  - copy errors, evidence and misses by stage;
  - route, truncation, errors and check outcomes;
  - all of these by kind, layout, route, item field, cell tag and long-invoice variant.

Phase 7 is measured (`docs/m4-eval.md`, 2026-12-10). Tier A reads 0.999 of cells with no `high` cell wrong; Tier B's
holdout 0.817, with 19.8% of `high` cells wrong, from financial statements (a list that is one section of a table)
and cells holding two facts. Fixes from the runs: unflagged header rows, tax rows after a total, a table with no
column or no anchor field mapped, a continuation page's first row flagged as its header, tables ranked by all their
cells, a prose prompt for several items on one line, and no `high` from a table with sections. Row ranges in the
mapping call were tried and reverted (the user's choice). `MAPPING_THRESHOLD` stays 0.9.

Phase 8 is built and checked in the browser (`docs/m4-eval.md`): lists as tables in Extract Result, cell highlights,
50 rows a page, nested JSON, and list fields back in the 13 templates.

Phase 10 is built and measured (`docs/m4-eval.md`): a list inside a list item, read from prose in one call or from
tables by cell splits, group rows or one table per parent; 16 generated nested documents read 0.954 of items and 0.973
of cells, 0.7% of `high` cells wrong. Studio shows inner lists under an expander per row; the Provider Directory
template is new. Deploying (with phase 9) waits for the user's commit.

Phase B1's survey is in `docs/m4-vlm-survey.md`: shortlist OvisOCR3, PaddleOCR-VL-1.6 (with PP-DocLayoutV3) and
TeleOCR, all Apache-2.0 on their Hub cards; none gives table cell boxes, so the adapter places cells from the PDF's
words or OCR boxes. Downloads wait for the user.

On 2026-12-10 the user approved downloading OvisOCR3 and PaddleOCR-VL-1.6 with PP-DocLayoutV3 (not TeleOCR), pinned by
revision. B2's first step is built: a dev-only Modal app (`lexer_studio/gpu/vlmparse_app.py`, `lexer-studio-vlmparse-dev`,
one A10 per model, vLLM 0.32.0, neither model needs its repo's code) and `tools/vlm_capture.py`, which recorded both
models' raw replies on 16 generated pages (`tests/fixtures/vlm_recorded/`). On an A10 at 200 dpi: OvisOCR3 a median
5.6 s a page warm (17.6 of 23 GB GPU memory at a 0.8 share), PaddleOCR-VL with its layout model 2.6 s (13.5 GB).
Neither gives cell boxes; OvisOCR3 gives block boxes on a 0-999 scale with HTML tables, PaddleOCR-VL pixel boxes from
the layout model, tables as OTSL and no reading order for tables, headers and footers. A10s in the `ap` region were
short that day: the first start waited about 15 minutes. B2 is built (`lexer_studio/vlmparse/`): readers for both models'
replies, blocks as today's parser writes them, R3 (where the VLM's text agrees with the PDF's at 0.98 or more, the
block keeps the PDF's exact characters; otherwise it is `low` and `vlm.before` keeps the PDF's text), table cells
placed on the PDF's words (or RapidOCR's word boxes on scans, about 1-2 s a page on the Mac's CPU), and the pipeline:
`parse_document` hands over only when `LEXER_STUDIO_PARSER=vlm` (since B5, the document's `vision` mode), a page whose model call fails, times out or returns an
unreadable reply is parsed by today's parser (R6), and `processing.passes` names the pages each engine read (stage
`vlm_parse` with the model and revision). The parse version includes the engine and the model, so results of one
are never reused for another. Contract tests pass on the recorded fixtures for both models, fallback pages included
(full suite 1,991). B3 ran on the dev app for both models (2026-12-10/11; results in `docs/m4-eval.md`, run files
kept in ~/datasets/m4-b3). Its first run found adapter faults, since fixed and re-measured: PaddleOCR-VL pages lost
the text its layout model left outside every region (whole form tables on registration forms), now read from the
text layer or, on scans, the OCR words; both models' tables had a lab report's group row, a totals box or a
continued table's first row flagged as a header, which broke list extraction on lab reports; and R3 counted spaces,
so a cell holding a label and its value on two lines failed it (full suite 2,193). B4, the user's decision
(2026-12-13): OvisOCR3 reads every page, born-digital PDFs included; PaddleOCR-VL and a two-model hybrid are not
taken further. Before rollout, OvisOCR3's lower list recall on real born-digital documents (Tier B dev 0.552 against
0.740) is looked into.

## Part B. A VLM as the main parser

The user's choice (2026-12-09): a document VLM reads every page, born-digital PDFs included. Today's parser stays as
the fallback and as the baseline until the gate (phase B4) shows the VLM does at least as well.

### What the VLM parser must do

- **R1. Same output.** The same parse result as today: typed blocks in reading order, each with a box, tables with
  cells and cell boxes, confidence. Extraction, search, answers and Studio don't change.
- **R2. Positions.** Every block and table cell needs a box, or evidence can't be highlighted. A model that writes
  only Markdown qualifies only if its text can be placed on the page (the PDF's words, or OCR word boxes for images).
- **R3. The PDF's own text wins.** On born-digital pages the VLM's text is compared with the PDF's text layer. Where
  they agree, the text layer's exact characters are kept; where they differ, the block is `low` and keeps both
  readings, never silently replaced (the M2b rule).
- **R4. Runs on our GPUs.** On the A10 parse service or its own GPU app, with pages per second and cost per page
  measured on the dev app before production.
- **R5. Open licence.** SPEC §6's licences, weights pinned by revision. Nothing is downloaded before the licence is
  checked and the user approves.
- **R6. Falls back.** A timeout, GPU shortage or model error parses the page with today's parser, and the result
  says which engine read it.
- **R7. Handwriting.** If the model reads handwriting, M2b's goal (handwritten lines read and flagged) is measured on
  M2b's sets too.

### Phases

| Phase | Work | Done when |
|---|---|---|
| B1 | Survey open document VLMs: licence, size, vLLM support, boxes, tables, published scores; shortlist 2-3 | Shortlist with licences; the user approves downloads |
| B2 | Adapter: model output to blocks, cells and boxes (R1, R2), the text-layer check (R3), fallback (R6) | Parse contract tests pass on the fixtures |
| B3 | Benchmark against today's parser on the dev app: table benchmark, label benchmark, M3 field eval, M4 list eval, scans, the 13 invoice photos, handwriting; speed and cost per page | Report in `docs/m4-eval.md` |
| B4 | Gate (the user): switch every page, switch scans and photos only, or keep today's parser | Decision recorded |
| B5 | Roll out: `parse_version` bump, Modal parse app and VPS from one commit, existing documents keep their results until re-parsed | Production parse checked on real documents |

### B5 as the user set it (2026-12-13): two parse modes

The VLM does not replace today's parser. Each document is parsed in one of two modes, chosen per document:

- **`fast`** (the default): today's parser, no document VLM. What every document gets now, at today's speed and cost.
- **`vision`**: OvisOCR3 reads every page, born-digital PDFs included; a page it cannot read falls back to today's
  parser (R6), and `processing.passes` says which engine read each page.

How it fits what exists:

- **The setting:** a per-document `parsing` config (`{"mode": "fast" | "vision"}`), stored like `retrieval` and
  `enhance` (a JSONB column, default `fast`), sent on upload (a JSON form field), on re-parse (`ParseIn`) and on
  batches, and returned with the document. It replaces the server-wide `LEXER_STUDIO_PARSER` switch; the
  `LEXER_STUDIO_VLM_PARSER_*` settings stay. A `vision` request on a server without a VLM parser URL is refused (422),
  not silently parsed `fast`.
- **The parse version** depends on the mode, so a `fast` result is never reused for a `vision` request or the
  other way round.
- **Studio:** a Fast / Vision choice on upload and re-parse; the document shows which mode parsed it.
- **The GPU:** `vision` needs the OvisOCR3 app in production (one A10, scale to zero). A first page after idle waits
  for a cold start (about 4.5 minutes measured), so the app is started when a `vision` job is queued, as the model
  server is for retrieval, and the job's estimate uses the measured speed (about 0.57 pages a second at 4 in flight).
- **SPEC:** the API change (§5) and the parser section are drafted for the user, not written into SPEC.md (docs/m4-spec-draft.md).

Status (2026-12-14): built, waiting on the rollout. Vision runs in the worker, never on the GPU parse service (the
service's GPU would only wait on the VLM's, billing two GPUs a page); a page the model can't read falls back to the
worker's CPU parser. `LEXER_STUDIO_PARSER` is gone: the eval tools take `--parse-mode`. Studio's New parse and New extract
form has a Fast / Vision choice, and the document view names the mode of the shown result (checked in the browser on
the trial setup, with a vision request refused there as `vision_unavailable`). Full suite 2,247. The rollout needs a
commit: the parse app again (the fast parse version changed in M4), the VLM app under its production name, and the
VPS with `LEXER_STUDIO_VLM_PARSER_URL` (docs/deploy.md, "Vision parsing").

## Not in M4

- Lists more than two levels deep.
- One answer merged from several documents (a contract and its amendments): it would change an extraction's
  identity, citations, deletion and context, and SPEC keeps work across documents outside v1. One schema on several
  documents, one result each, already works as one extraction per document; a Studio button for it can come any
  time.
- Classify and split (M5); the review queue (M6).
- Re-parsing existing documents automatically.

## Needs the user

- **Approval** of D1-D11 and of Part B's requirements and phases.
- **SPEC.** §5 (M4 outline) and §7 (schema rules, `fields` paths) need updating; SPEC.md holds your uncommitted
  edits, so say whether to edit it or leave the text for you.
- **The photo set.** Part B's benchmark needs the 13 invoice photos, whose testing is paused since 2026-12-08.
- **Downloads.** Part B's shortlist (B1) is downloaded only after your approval.
- **Branch.** `m4`, from `m3-studio-ui`, committed when you ask; one pull request for all of M4 once every phase is done.
