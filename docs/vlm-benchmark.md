# VLM enhancement benchmark

Calibration for SPEC rev 3.9. Results must show a gain for a correction scope to be enabled by default.

| Scope | Public reference | Baseline | Enhanced | Default decision |
|---|---|---|---|---|
| Tables | RD-TableBench dev, weak tables | Pending TEDS | Pending TEDS and acceptance share | Off pending calibration |
| Text | 12 arXiv papers rasterized for OCR, original text by region | Pending CER and WER | Pending CER, WER and regression rates | Off pending calibration |
| Figures | Same papers, source labels for figure text and chart data | Figure captions, no chart rows | Pending description, skip and chart counts and source scoring | Chart correction off pending calibration |

Figure summaries have their own default-on setting. A synthetic request to the configured Modal VLM on
2026-12-02 returned the expected constrained reply in 1.038 s. This verifies access to the server.

## Run the calibration

From `backend/`, with the pinned classifier installed according to the setup instructions and the local settings
for the private model server loaded. Use the documented public sets outside the checkout.

```sh
set -a
. ~/.config/docintel/models.env
set +a
.venv/bin/python -m tools.vlm_bench \
  --tables ~/datasets/rd-tablebench/rd-tablebench \
  --papers ~/datasets/arxiv-symbols \
  --figure-reference /path/outside/the/repo/figure-reference.json
```

The figure reference file holds manual source labels by paper filename stem and parse block id. A label may
provide `figure_text`, `chart` with string `columns` and `rows`, or both. Omit `--figure-reference` to collect
figure output counts without scoring against source labels. Use `--limit N` for smoke runs on the first N
inputs of each corpus.

The tool uses production crop rendering and acceptance rules. Table scores include all low tables found on the
dev split. The enhanced score keeps the baseline when TableFormer's reading is retained. Text scores use summed
edit distances over reference lengths, with whitespace collapsed. Blocks without aligned native text are counted
separately. Figure scoring reports exact chart matches and text error rates when references are supplied.

Timing is client-observed. Warm seconds per document are measured across request batches and include the round
trip. A probe that first encounters an unavailable server measures time until service readiness. The standalone
cold estimate adds that time and the 60 s idle window to the warm average. Dollar estimates use the plan's
$1.55/h A10 allocation rate. These estimates do not come from Modal billing records.

Stdout contains aggregate numeric metrics. The tool keeps crops, parsed outputs and document names out of its
report. Temporary artifacts are removed at exit.
