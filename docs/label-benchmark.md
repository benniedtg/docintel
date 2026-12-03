# Tables and figures: which is which

Measured 2026-12-03 with `backend/tools/label_bench.py`. **Why:** documents came back with figures read as tables. The
question was which step of the parser decides wrongly, and whether a model has to be trained to fix it.

## Sets

| Set | Labels | Pages |
|---|---|---|
| Papers: the 12 arXiv papers of `docs/symbol-benchmark.md` (native text) | the numbered caption nearest to each region; 68 figures, 55 tables | 268 |
| RD-TableBench (image-only scans; measuring only) | every page holds a table | 1,000 |
| Generated tables | every page holds a table | 90 |
| Generated figures | no page holds a table | 98 |
| Captioned tables: 71 generated tables with a "Figure 1." caption stamped beneath | every page holds a table | 71 |

- In the papers' LaTeX, every figure float holds images and every table float a tabular, so a caption's word is the
  truth. Captions are read from the PDF's text layer, not from the parse.
- Checked by eye: every region where a step disagreed with the label, and 24 others at random. Two labels were wrong (a
  photo inside a table, a page of prose the layout model called a picture) and are left out.
- The captioned tables were made in a scratch folder; they are not in the repo.
- GPU parse image, one A10 container per shard, the whole pipeline with figure classification on.

## The step that decides

| Step | Paper figures right | Paper tables right | RD-TableBench pages with a table | Generated tables |
|---|---|---|---|---|
| Layout model | **68 of 68** | 54 of 55 | 841 of 1,000 | 79 of 90 |
| After the grid rule (`figures.relabel_tables`) | **44 of 68** | 55 of 55 | 948 | 90 |

- **The layout model is not the problem on figures.** The grid rule breaks 24 of the 68 figures it got right.
- **The rule is needed on tables:** it recovers 107 RD-TableBench pages and 11 generated ones.
- **One clause does the damage:** a grid with `TABLE_MANY_ROWS` (6) text rows becomes a table even when its text covers
  less than 20% of the region. Axis labels of panelled charts and flowchart boxes pass it.

| Clause of the grid rule | RD-TableBench pages recovered (dev, holdout) | Paper figures broken |
|---|---|---|
| ruled into a grid | 59 (27, 32) | 2 |
| text covers 20% or more | 40 (22, 18) | 0 |
| **6 or more rows only** | **8 (7, 1)** | **22** |

Four more figures without a caption in reach were broken by the last clause, and no paper table was recovered by it.

## Rules compared

The caption rule (`figure_classifier.captioned_regions`) turns a table back into a figure when its caption says
"Figure N". What differs is which tables it leaves alone.

| Variant | Paper figures | Paper tables | Captioned tables kept | RD-TableBench | Generated tables |
|---|---|---|---|---|---|
| f51be4d: any recognized grid | 44 of 68 | 55 of 55 | 71 of 71 | not run | 90 of 90 |
| 9a33e15: grids read with high confidence | 54 | 55 | 70 | 956 of 1,000 | 90 |
| None (ae5e79f) | 64 | 55 | 56 | not run | 90 |
| Tables the layout model itself called tables | 64 | 55 | 71 | not run | 90 |
| No grid rule, grids read with high confidence | 68 | 54 | 70 | not run | 79 |
| Without the 6-row clause, grids read with high confidence | 66 | 55 | 70 | not run | 90 |
| Without the 6-row clause, tables the layout model itself called tables | 67 | 55 | 71 | 948 | 90 |
| Without the 6-row clause, any recognized grid | 66 | 55 | not run | 948 | 90 |
| **Built: without the 6-row clause, the grid rule skips a region captioned as a figure, any recognized grid** | **68** | **55** | **71** | **948** | **90** |

- The built rule costs 8 RD-TableBench pages (7 dev, 1 holdout) against 9a33e15, all from the 6-row clause.
- Its caption check reads the caption nearest above or below the figure region, before table recognition: a region
  whose caption is numbered as a figure's ("Figure 3:") is not relabelled. It is what turns the last two paper figures
  (ruled grids) back. With it, the caption rule after the parse needs no confidence: it again leaves every recognized
  grid alone, as f51be4d did.
- **Confidence does not tell the two apart.** With 9a33e15, 11 of the 14 wrong paper figures are `high`: a
  region the grid rule relabels keeps the layout model's score for calling it a *picture*. Of the 20 RD-TableBench pages
  whose table ended as a figure, 14 are `high`. So asking a VLM about `low` blocks only would miss most mistakes.
- Generated figures: 7 or 8 pages with a false table in every variant, all from the layout model itself (native
  boxed notes and pictures of a page) and all `low`.

## Built (2026-12-03)

- `figures.is_table`: the 6-row clause is gone. `figures.relabel_tables`: a region captioned as a figure is not
  relabelled (`figure_captioned`).
- `figure_classifier.captioned_regions`: back to f51be4d's guard, any recognized grid stays a table.
- Table accuracy (`tools/table_bench.py`, RD-TableBench, same day, same GPU image), 9a33e15 → built:

  | Half | TEDS | Latin TEDS | Tables found | Lost as figures |
  |---|---|---|---|---|
  | Holdout (508) | 0.712 → 0.711 | 0.731 → 0.731 | 482 → 481 | 10 → 11 |
  | Dev (492) | 0.726 → 0.715 | 0.736 → 0.725 | 474 → 467 | 10 → 17 |

  Only the 8 pages the 6-row clause had recovered changed; the other 992 scored the same.

## Limits

- The clause was found on the same 12 papers it is scored on. RD-TableBench's holdout half is the independent check on
  its cost; figures from other kinds of documents (reports, slides, forms) are not measured.
- The papers are native and RD-TableBench is all scans, so this does not say how the clause behaves on scanned figures.
- A figure with no caption has only the layout model and the grid rule.
