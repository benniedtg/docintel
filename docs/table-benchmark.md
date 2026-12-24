# Table benchmark

`backend/tools/table_bench.py` measures how well the parser reads tables: TEDS per table against a reference
(1 is identical; TEDS-struct ignores the text), and seconds per page. Run it before changing OCR, layout or table
recognition. By default it measures the parser as it is; flags swap in variants for comparison only.

## Running it

From `backend/`:

```bash
uv run python tools/make_table_set.py ~/datasets/docintel-tables
uv run python tools/table_bench.py ~/datasets/docintel-tables/tables --json tables.json
uv run python tools/table_bench.py ~/datasets/docintel-tables/figures --json figures.json
uv run python tools/table_bench.py ~/datasets/rd-tablebench/rd-tablebench --split dev --limit 50 --json rd.json
```

- `--split dev|holdout` keeps one half of a set, chosen by a hash of the file name. Tune on dev, report on holdout.
- `--ocr tesseract --no-rescue` is the parser before SPEC rev 3.3 (Tesseract, figures never become tables).
- `--tables fast|v2` swaps TableFormer ACCURATE for FAST or V2.
- `LEXER_STUDIO_DEVICE=cpu` measures CPU-only speed. The worker's 4 threads (`LEXER_STUDIO_WORKER_THREADS`) apply.
- `--json` writes scores, causes and seconds per file, never table text.

## The sets

- **Generated tables** (90 pages): ruled, borderless, financial statement, merged headers, long, and between
  paragraphs, 15 of each, with native PDF text. Fictional, and rebuilt identically by `make_table_set.py`.
- **Generated figures** (98 pages): bar, line and pie charts, flowcharts, pictures with a sign in them, boxed notes
  of prose (half bulleted) and pictures of a two-column page; 7 of each, native and scanned. None has a table, so any
  table found is a false one.
- **RD-TableBench** (1,000 pages): image-only pages of real tables, scanned and photographed, each with an HTML
  reference, mostly Latin script, some Cyrillic and CJK. Its license (CC BY-NC-ND 4.0) allows noncommercial use
  only, so it is used to measure, never to train or tune a model. It stays outside the repo
  (`~/datasets/rd-tablebench`), and none of its content is committed.

## Results

English comes first, so the yardstick is Latin-script tables.

### RD-TableBench holdout (508 tables, 395 Latin script)

Measured on a GPU pod: layout and tables on the GPU, OCR on the CPU.

| Parser | Latin TEDS | Latin TEDS-struct | All TEDS | Tables found | Lost as figures |
|---|---|---|---|---|---|
| Tesseract (before rev 3.3) | 0.517 | 0.660 | 0.469 | 428 | 61 |
| RapidOCR | 0.649 | 0.712 | 0.635 | 431 | 61 |
| RapidOCR + figure rescue | 0.716 | 0.787 | 0.696 | 474 | 18 |

Two changes came after this run. Both were re-checked on the Mac:

- **RapidOCR's line-direction check is off.** It turned an upright line of the scanned fixture upside down, and
  pages already reach OCR upright. On the first 50 dev pages, Latin TEDS is 0.656 with it off and 0.655 with it on.
- **Figure rescue skips prose.** Without this condition, boxed notes and pictures of a page became tables (10 of
  the 28 such generated pages). On the 58 holdout pages where rescue had fired, it now skips 4. Three of those were
  real tables with long cells: about −0.004 on the holdout mean.

### Generated sets (Mac, parser as it is)

| Set | Result |
|---|---|
| Tables (90) | TEDS 0.995, all 90 found (34 of them recovered by figure rescue; 24 were lost as figures before rev 3.3, TEDS 0.733) |
| Figures (98) | 4 false tables, all where the layout model itself labels a native prose note or page picture a table; none from figure rescue |

## Speed

Seconds per page on table-heavy scans, unless noted.

| Host | Before rev 3.3 | After |
|---|---|---|
| Mac M1, layout on MPS, OCR and tables on CPU (20 dev scans) | 6.4 (median 5.0) | 7.9 (median 6.3) |
| Mac M1, same (first 50 dev scans) | — | 8.3 (median 6.6) |
| Linux pod, OCR on CPU, layout and tables on GPU (holdout, 508) | 4.3 | 3.5 |
| Linux x86 (AMD EPYC), CPU only, 4 threads (first 50 dev scans) | 8.7 (median 7.5) | 8.2 (median 6.2) |

On Linux CPU the same 50 scans went from TEDS 0.368 to 0.659 (Latin 0.389 to 0.656), with all 50 tables found
instead of 45. OCR and layout got faster (about 5.2 to 4.0 s/page); table structure got slower (3.5 to 4.2 s/page),
because TableFormer now also reads the tables recovered from figures.

Table structure dominates on the CPU: TableFormer ACCURATE took 4.3 s per table on x86 CPU, 2.8 on the Mac and
0.6 on the GPU. RapidOCR was slower than Tesseract on the Mac's ARM CPU but faster on Linux x86. Speed is therefore
tuned on Linux, the CPU the workers run on, not on the Mac. These table-heavy scans miss SPEC §9's scanned target
(p50 ≤ 5 s/page) before and after; a digital 80-page annual report parsed at 1.7 to 2.0 s/page on the Mac, against
2.2 to 3.0 with the parser before rev 3.3.
