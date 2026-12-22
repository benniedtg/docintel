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
- `DOCINTEL_DEVICE=cpu` measures CPU-only speed. The worker's 4 threads (`DOCINTEL_WORKER_THREADS`) apply.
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

### Qwen3-VL-4B, zero-shot, against the parser (2026-11-20)

**How it was measured:**

- Qwen3-VL-4B-Instruct (Apache-2.0) read each page image, 1,600 px on the long side, with one prompt: the
  table as HTML, or NO_TABLE.
- It ran on vLLM 0.11.2 on one A100 40 GB (Modal), greedy, with up to 8,192 output tokens. Its largest table
  was scored with this tool's TEDS.
- The parser ran the same day with `table_bench.py` as it is, on L4s: layout and tables on the GPU, OCR on
  the CPU.
- Nothing was tuned; RD-TableBench was only measured.
- The script ran from a scratch folder; it is not in the repo.

| Set | Measure | Parser | Qwen3-VL-4B |
|---|---|---|---|
| RD-TableBench holdout (508) | TEDS, all | 0.695 | 0.776 |
| | Latin TEDS (395) | 0.713 | 0.769 |
| | Latin TEDS-struct | 0.780 | 0.825 |
| | Cyrillic TEDS (62) | 0.539 | 0.844 |
| | CJK TEDS (45) | 0.737 | 0.748 |
| | Tables found | 471 (21 lost as figures, 16 other) | 508 |
| | Seconds per page | 2.99 (one process, L4) | 1.05 (batched, A100) |
| Generated tables (90) | TEDS | 0.995 | 0.987 |
| Generated figures (70 pages, no tables) | Pages with a false table | 0 | 29 |

- **Most of the gain is tables the parser loses.**
  - On the 363 Latin tables both found, they tie: 0.776 for the parser, 0.774 for Qwen.
  - Qwen scores 0.691 on the 37 tables the parser loses.
  - Cyrillic is where Qwen reads better (0.539 → 0.844); RapidOCR reads Latin script.
- **Per table it's mixed:** Qwen beat the parser by more than 0.05 on 212 of 508 tables and lost by as much on
  147, so choosing per table could beat both.
- **Qwen makes tables out of charts:** all 14 bar charts, 11 of 14 pie charts, 2 flowcharts and 2 line charts.
  It can't decide on its own whether a page has a table. The layout model should choose the regions it reads.
- **10 holdout tables hit the 8,192-token cap** (looping or very long output) and score 0.33 on average.
- **Born-digital tables don't need it:** the parser reads their native text (0.995).
- **Speed and cost:** about $0.84 per 1,000 table pages at the A100 container's ~$2.86/h, against $1.19 for the
  parser in one process on an L4 container (~$1.43/h). Several processes per GPU would cut the parser's cost;
  that wasn't measured on scans.
- **The figures set here is a 70-page copy:** charts, flowcharts and pictures. It lacks the boxed-note and
  two-column pages of the 98-page set, which is where the parser's 4 false tables came from.

**Scanned fixtures, text** (13 pages with ground truth; word F1, and CER over the word sequence):

- Parser: F1 0.996, CER 0.006, 1.82 s/page.
- Qwen: F1 0.902, CER 0.118.
- **On the 10 upright pages they score the same.** The gap is `rotated_scans.pdf`: Qwen got the pages as
  stored, while the parser straightens them first.
- One upside-down page made Qwen loop to the token cap (F1 0.03). A VLM reader needs the parser's orientation
  step in front of it.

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
