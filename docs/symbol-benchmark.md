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
     on the GPU parse path, or Qwen3-VL on formula crops through the model server. **Done 2026-12-01 with
     CodeFormulaV2** (`parse/engine.py`), on both paths: a display formula block holds `$$LaTeX$$`, and `orig`
     stays the fallback. The symbol counts above don't apply to it as they stand (the tool counts characters, the
     blocks now hold `\alpha`). Cost and settings: the next section.
- **A VLM for tables** helps less than expected on digital papers (0.934 already). Where it would help: Greek in
  cells read wrongly from native text (finding 2), scans, and fonts that don't map (2202.06121). The table benchmark
  of 2026-11-20 (`docs/table-benchmark.md`) has Qwen3-VL's strengths and risks for whole tables.

## Formulas to LaTeX: cost and settings (2026-12-01)

CodeFormulaV2 through Docling, on Transformers (bfloat16 on the GPU, float32 on the CPU), measured on the 12 papers
above and the 15-page attention paper (283 pages) on a separate deployment of the GPU parse service (one A10, four
converter processes, no helpers), against the production service without formulas.

| Setting | Time in container, 13 papers | Peak GPU memory | Formulas lost to out-of-memory |
|---|---|---|---|
| Without formulas (production) | 131.9 s | 10.6 GB | — |
| Docling's defaults: images to 2048 px, batches of 5 | 484.0 s | 14.3 GB | none |
| Batches of 8 or 16, 2048 px | not run on all 13 | 22.5 GB of 23 | several batches (CUDA out of memory) |
| Batches of 8, images to 1024 px | 512.7 s | 12.8 GB | none |

- **Cost: about 1 s of GPU time per display formula** (368 formulas here). These papers parse 2–11× slower:
  2202.06121 (37 pages, 86 formulas) 9.4 → 101.4 s. Documents without display formulas are unaffected. Batches of
  16 took the four heaviest papers from 244 s to 119 s, but ran the GPU out of memory, and failed batches keep the
  PDF's characters instead.
- **Memory:** the model's processor scales each formula's image to 2048 px on its long side and cuts it into up to
  16 tiles of 512 px plus an overview, all through the image encoder at once; one process needed up to 5.4 GB for a
  batch of 16. Each converter process now gives back the GPU memory it keeps reserved before and after its formulas
  (`torch.cuda.empty_cache`), and the service runs with `expandable_segments`. A 37-page scan of 2202.06121 parsed
  without errors at the defaults (89.2 s).
- **Smaller images read worse.** LaTeX of each run was scored against the papers' own sources: each formula matched
  to the source's display equation (or one line of it) closest to both runs' outputs, normalized (labels, spacing,
  `\left`/`\right`, `\mathrm`, braces around one character), token edit similarity. 316 of 367 formulas matched.

  | | 50 formulas (seeded sample, 12 papers) | All 316 matched |
  |---|---|---|
  | 2048 px (defaults) | 0.788 mean similarity, 9 exact | 0.791, 57 exact |
  | 1024 px | 0.698, 4 exact | 0.729, 31 exact |
  | Better on | 2048: 30, 1024: 1, tie 19 | 2048: 165, 1024: 22, tie 129 |

  A similarity of about 0.8 is not an error rate: notation the normalization does not cover (macros with
  arguments, `\mathcal`, alignment) counts as a difference too. It compares the two settings; it is not an absolute
  score. The defaults read the same formulas identically on two runs (368 of 368).
- **CPU (the fallback):** about 4 s a formula on a Mac's CPU in float32 (bfloat16, which it has no native support
  for, was 6× slower), so a math-heavy paper is slow there.
- **Rendering (2026-12-02).** KaTeX 0.19.1 rejected 94 of the 362 formulas of the 12 papers as the model wrote them:
  74 were multi-line equations with their rows (`&`, `\\`) and no environment, 8 used `\intertext` (not in KaTeX),
  7 were cut short (a group or `\left` left open), the rest typos (`\sinom`). The parser now makes each formula well
  formed by rules (`parse/adapter.py`, `well_formed_latex`): bare rows go into `aligned` (`gathered` without `&`),
  open groups and `\left` are closed, a `\left ... \right` around a row break keeps plain delimiters. Studio
  defines `\intertext`. 13 still fail (3.6%: typos and broken scripts), and Studio shows those as their source.

## Inline math to LaTeX (2026-12-02)

Docling read math inside sentences and table cells as plain characters on a line: scripts flattened beside their
base (`θ2t` for θ_t², `Lx,ty` for 𝓛_{x,t}y), calligraphic and blackboard letters as plain capitals, TeX symbol font
codes as ASCII (`kWk` for ‖W‖, `0` for a prime), and Libertine's math letters as glyph names (`u1D44Eu1D45B` for
𝑎𝑛). The parser now rebuilds each run of inline math from the PDF's own characters and writes it as `\(LaTeX\)` in
place of what Docling read (`parse/inline_math.py`; SPEC §4 says what counts as a run and how it is written).
No model: fonts, sizes, baselines, and the rules drawn for fraction bars and roots.

Measured with `tools/inline_math_bench.py` on the 12 papers above: every run on their pages, kept when it lies in a
text block or a table of an earlier parse, against the inline math of each paper's source (4,902 formulas).

| | |
|---|---|
| Runs of math found | 5,791 |
| Matched to a formula of the source | 3,311: 2,369 identical after normalization, 942 similar (≥ 0.5) |
| Mean token similarity of the matched runs | **0.924**, against **0.615** for the same characters as Docling had them |
| Located in their block's text (and so replaced) | 4,493 of 4,777 in text blocks (94%), 765 of 1,014 in tables (75%) |
| Not typeset by KaTeX 0.19.1 (Studio) | 10 of 5,791 (0.2%), all from one paper whose math font maps Greek to Latin-1 |
| CPU time | about 23 ms a page (Mac) |

- **What a run is.** Anchored on characters in a math font, or on scripts raised from a number or a letter; a word
  in a text font ends it, and so does a text font's comma or period where the page's math has its own (TeX sets
  math punctuation in CMMI). Math with no letter and no script (`0.91 ± 0.02`) is left as text: its Unicode already
  reads right.
- **Unmatched runs are mostly display math Docling left in text blocks** (algorithm boxes, unnumbered equations):
  their source is a display equation, which counts for matching. They read better too, but broken into lines.
- **Not found in the block's text (6% of text runs, 25% of table runs):** docling-parse reads some glyphs as others
  (ϵ as `∈`, `€` or `e` in one paper) or drops them (fraction numerators, a norm's bars); the parser then looks
  again with those characters free (the letters and digits around them must match), and leaves the rest as Docling
  read it. In tables, Docling's cells sometimes lack the scripts (one paper's table reads its superscripts as `♥`).
- **Known gaps:** multi-line constructs (a display-style sum's limits above and below it, matrices) stay in pieces;
  an accent over several letters (`\widehat{xy}`) goes on one. 61.6% of the source's inline formulas are matched;
  in a sample of the others: `$\pm$` alone in tables (left as text on purpose), formulas the PDF runs together with
  their neighbours, and macros with arguments the benchmark cannot expand.

