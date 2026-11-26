# Symbols and formulas: an arXiv benchmark

Measured 2026-11-26 with `backend/tools/symbol_bench.py`. **Why:** in Studio, math in arXiv papers came out as plain
letters. The question was where the parser loses special and mathematical symbols, and whether a VLM is needed to
read tables with them.

## Set

- 12 arXiv papers, 268 pages: 10 under CC BY 4.0, 2 under CC0. Fields: cs.LG, cs.CV, statistics, numerical
  analysis, condensed matter, q-bio; 4 papers from 2016–18.
- Picked from 59 licensed candidates (arXiv's OAI-PMH metadata, CC BY / CC BY-SA / CC0 only) by the number of
  symbols in their tables, keeping every field in.
- Outside the repo: `~/datasets/arxiv-symbols` holds the PDFs, the LaTeX sources and `meta/chosen.json` (IDs,
  fields, licences). The other 47 sources were deleted after the pick.

## Method

For each paper the tool counts symbols in six classes: Greek letters, relations (≤ ≈ ∈ …), operators (± × ∑ ∫ …),
arrows, letterlike (ℓ ℝ …) and marks (✓ † ° …). It counts them three ways:

- **Reference:** the LaTeX source's body, each command mapped to its character (`\alpha` → α, `\pm` → ±), plus the
  characters typed directly, with simple macros expanded. "Tables" counts only inside tabular environments.
- **Text layer:** the PDF's own text as pypdfium2 reads it, a second reader of the native text. Inside tables it
  takes the text within the parser's table boxes.
- **Parser:** the parse result as the worker makes it, run three ways:
  - as it is;
  - every page through full-page OCR, as a scan of the paper would be;
  - display formulas given Docling's raw formula text (see finding 1). This was an option for measuring; since
    2026-11-27 it is what the parser does.

Recall is a bag match: for each symbol, min(found, reference) over the reference, summed per class. 5,751 symbols
in the bodies, 1,359 in 81 tables.

Also measured: what the parser wrote in place of each symbol that the text layer has, from a character alignment of
each page's text. Only single characters are recorded.

Limits:
- No reader reaches 1.0. The reference also counts symbols the PDF never shows, such as unused macros and figure
  code.
- pypdfium2 is not a ceiling: Docling's own reader maps more math glyphs.
- One paper (2202.06121) has a text layer that holds only 0.275 of its body symbols. Its fonts don't map them.

## Results

Whole papers:

| | Greek | Relations | Operators | Arrows | Letterlike | Marks | All |
|---|---|---|---|---|---|---|---|
| Text layer (pypdfium2) | 0.652 | 0.797 | 0.913 | 1.0 | 0.652 | 0.973 | 0.772 |
| **Parser as it is** | **0.385** | 0.585 | 0.687 | 0.854 | 0.539 | 0.973 | **0.550** |
| Parser, formula text kept (as of 2026-11-27) | 0.646 | 0.815 | 0.944 | 1.0 | 0.737 | 0.973 | 0.787 |
| Parser, every page OCR'd | 0.422 | 0.566 | 0.676 | 0.837 | 0.060 | 0.979 | 0.524 |

Tables:

| | Greek | Relations | Operators | Arrows | Letterlike | Marks | All |
|---|---|---|---|---|---|---|---|
| Text layer in table boxes | 0.79 | 1.0 | 0.969 | 1.0 | 0.818 | 0.978 | 0.946 |
| Parser as it is | 0.64 | 1.0 | 0.981 | 1.0 | 1.0 | 0.978 | 0.934 |
| Parser, every page OCR'd | 0.76 | 1.0 | 0.986 | 1.0 | 0.909 | 0.978 | 0.953 |

Run times on the Mac: 566 s as it is, 2,337 s with every page OCR'd.

## Findings

1. **Display formulas are dropped.** Docling stores a formula's text in `orig` and leaves `text` empty unless its
   formula model runs (`readingorder_model.py`). The adapter reads `text` (`parse/adapter.py`, `_content`), so every
   display formula came out empty: 360–362 per run, depending on the layout found. That is most of the loss:
   keeping `orig` lifts the whole-paper recall from 0.550 to 0.787, Greek from 0.385 to 0.646 and operators from
   0.687 to 0.944. `orig` is the formula's characters in reading order, without structure (x² reads as x2,
   fractions flattened).
2. **Digital tables keep their symbols:** 0.934 in all. ± and arrows are 1.0, and so are ✓ and ✗ (182 of 186
   marks). Greek in table cells is the gap (0.64). In 2202.06121 every μ, ν and ε in the tables was lost, though
   the text layer has them inside the same table boxes; × and ≤ there were kept.
3. **Docling's native reading is mostly right:** 3,893 of 4,058 aligned symbols (95.9%) match the text layer. The
   misreadings are π → p (24), ε → ∈ or € (21), ε dropped (12) and bullets dropped (37, mostly list markers).
4. **The OCR fallback is rare on digital papers:** 4 of 268 pages, all in one numerical-analysis paper whose math
   fonts Docling grades POOR. Those pages are what Studio showed: the whole page is read by OCR, and its formulas are
   dropped as in finding 1.
5. **OCR keeps tables but loses math in text.** With every page OCR'd, tables score 0.953 and Greek in tables
   0.76, better than native reading. The whole-paper score is 0.524.
   - OCR read 1,787 of 2,300 aligned symbols right (77.7%).
   - ℓ became e or l (127). ℓ, ℝ and ✗ are not in its character set; 18,708 others are, including Greek and most
     math symbols, so `lang=["en"]` does not limit it to Latin letters.
   - ε became ∈, € or e (108), and · became `.` (25).
   - These counts include formula regions, which OCR'd pages drop as well.

## What it means

- **The big fix is formulas, not tables.** Options, from cheapest:
  1. Keep `orig` as the formula block's text: **done 2026-11-27** (`parse/adapter.py`, `_content`). It recovers
     most symbols (finding 1) but not structure. It changed `parse_version`, so files parsed before are parsed
     again rather than reused.
  2. Read formulas into LaTeX with a formula model: Docling's CodeFormulaV2 (316M parameters, CDLA-Permissive-2.0)
     on the GPU parse path, or Qwen3-VL on formula crops through the model server. Either needs its own measurement
     of LaTeX accuracy against the sources here.
- **A VLM for tables** helps less than expected on digital papers (0.934 already). Where it would help: Greek in
  cells read wrongly from native text (finding 2), scans, and fonts that don't map (2202.06121). The table benchmark
  of 2026-11-20 (`docs/table-benchmark.md`) has Qwen3-VL's strengths and risks for whole tables.
