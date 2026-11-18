# M2c evaluation

Search quality as `tools/eval_search.py` (eval v2) measures it: chunk size 1,000; recall@10 and MRR over the answerable
queries (`tests/fixtures/search_golden.json` for the handbook and the haystack, `ledger_golden.json` for the ledger).
Model server: the pinned models of `docs/model-server.md` on a managed pod (NVIDIA RTX PRO 4000 Blackwell, Secure
Cloud, EU-RO-1, $0.57/h), reached through the SSH tunnel. The baseline comes first; each later change adds a row under "Changes". Numbers only.

## Baseline: today's search (Phase 2, 2026-11-17)

### Documents

| Document | Pages | Entries | Chunks | Table rows | Answerable queries | Unanswerable (left out) |
|---|---|---|---|---|---|---|
| Handbook | 6 | 50 | 14 | 36 | 55 | 7 |
| Ledger | 3 | 51 | 6 | 45 | 10 | 1 |
| Haystack | 200 | 1,500 | 662 | 838 | 55 | 7 |

### Recall@10 and MRR by mode

| Document | Queries | keyword recall@10 | keyword MRR | vector recall@10 | vector MRR | fused recall@10 | fused MRR | full recall@10 | full MRR |
|---|---|---|---|---|---|---|---|---|---|
| Handbook | 55 | 0.200 | 0.191 | 0.873 | 0.758 | 0.909 | 0.819 | 0.909 | 0.873 |
| Handbook, M2a questions | 43 | 0.256 | 0.244 | 0.907 | 0.812 | 0.953 | 0.902 | 0.953 | 0.942 |
| Ledger | 10 | 0.300 | 0.250 | 0.800 | 0.717 | 0.900 | 0.767 | 1.000 | 1.000 |
| Haystack | 55 | 0.200 | 0.191 | 0.818 | 0.689 | 0.873 | 0.761 | 0.891 | 0.852 |
| Haystack, M2a questions | 43 | 0.256 | 0.244 | 0.860 | 0.759 | 0.930 | 0.840 | 0.930 | 0.915 |

### Handbook: by query type (recall@10 / MRR)

| Type | n | keyword | vector | fused | full |
|---|---|---|---|---|---|
| exact | 6 | 1.000 / 1.000 | 0.667 / 0.440 | 1.000 / 1.000 | 1.000 / 1.000 |
| figure | 1 | 0.000 / 0.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| list | 2 | 0.000 / 0.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| multi | 4 | 0.000 / 0.000 | 0.750 / 0.188 | 0.750 / 0.188 | 0.750 / 0.375 |
| paraphrase | 28 | 0.036 / 0.018 | 0.929 / 0.867 | 0.929 / 0.867 | 0.929 / 0.911 |
| scoped | 3 | 0.000 / 0.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| table | 6 | 0.667 / 0.667 | 1.000 / 0.917 | 1.000 / 0.917 | 1.000 / 1.000 |
| vocabulary | 5 | 0.000 / 0.000 | 0.600 / 0.500 | 0.600 / 0.500 | 0.600 / 0.600 |

### Ledger: by query type (recall@10 / MRR)

| Type | n | keyword | vector | fused | full |
|---|---|---|---|---|---|
| paraphrase | 2 | 0.500 / 0.500 | 0.500 / 0.500 | 1.000 / 1.000 | 1.000 / 1.000 |
| table | 8 | 0.250 / 0.188 | 0.875 / 0.771 | 0.875 / 0.708 | 1.000 / 1.000 |

### Haystack: by query type (recall@10 / MRR)

| Type | n | keyword | vector | fused | full |
|---|---|---|---|---|---|
| exact | 6 | 1.000 / 1.000 | 0.500 / 0.333 | 1.000 / 1.000 | 1.000 / 1.000 |
| figure | 1 | 0.000 / 0.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| list | 2 | 0.000 / 0.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| multi | 4 | 0.000 / 0.000 | 0.750 / 0.188 | 0.750 / 0.188 | 0.750 / 0.375 |
| paraphrase | 28 | 0.036 / 0.018 | 0.893 / 0.772 | 0.893 / 0.772 | 0.893 / 0.869 |
| scoped | 3 | 0.000 / 0.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| table | 6 | 0.667 / 0.667 | 1.000 / 0.917 | 1.000 / 0.917 | 1.000 / 1.000 |
| vocabulary | 5 | 0.000 / 0.000 | 0.400 / 0.400 | 0.400 / 0.400 | 0.600 / 0.600 |

### Full-mode misses by stage

Each miss counts against the first stage that loses it (a `needs_all` query: the earliest stage that loses any
of its strings). `fusion`: a relevant entry was in the vector or keyword top 50, but not in the fused top 30 the
reranker sees; the plan's four stages leave this case out, so it is counted on its own.

| Document | Type | n | parse | chunking | candidates | fusion | rerank |
|---|---|---|---|---|---|---|---|
| Handbook | all | 55 | 0 | 0 | 0 | 5 | 0 |
| Handbook | multi | 4 | 0 | 0 | 0 | 1 | 0 |
| Handbook | paraphrase | 28 | 0 | 0 | 0 | 2 | 0 |
| Handbook | vocabulary | 5 | 0 | 0 | 0 | 2 | 0 |
| Ledger | all | 10 | 0 | 0 | 0 | 0 | 0 |
| Haystack | all | 55 | 0 | 0 | 3 | 3 | 0 |
| Haystack | multi | 4 | 0 | 0 | 0 | 1 | 0 |
| Haystack | paraphrase | 28 | 0 | 0 | 1 | 2 | 0 |
| Haystack | vocabulary | 5 | 0 | 0 | 2 | 0 | 0 |

Queries whose candidates hold every expected string in only one of the two lists (top 50 each):

| Document | Vector only | Keyword only |
|---|---|---|
| Handbook | 44 | 0 |
| Ledger | 7 | 0 |
| Haystack | 41 | 3 |

### Search latency, full mode, through the tunnel

GPU: NVIDIA RTX PRO 4000 Blackwell, not the RTX A5000 that SPEC §6 assumes (none could be placed in the volume's data
center), and model calls include the round trip from the Mac to the pod, so these figures are not comparable with the
SPEC's.
Eval runs used a search timeout of 30 s instead of 5 s: at 5 s the rerank call timed out through the tunnel.

| Document | Index pages | Index entries | Queries | search p50 | search p95 | models p50 | models p95 | database p50 | database p95 |
|---|---|---|---|---|---|---|---|---|---|
| Handbook | 204 | 1,700 | 62 | 1.339 s | 1.946 s | 1.300 s | 1.899 s | 0.038 s | 0.063 s |
| Ledger | 201 | 3,417 | 11 | 1.325 s | 1.796 s | 1.243 s | 1.713 s | 0.076 s | 0.095 s |
| Haystack | 200 | 1,500 | 62 | 1.318 s | 1.679 s | 1.285 s | 1.641 s | 0.037 s | 0.044 s |

## Changes

One row per later change, compared question by question with the code before it, run again in the same pod session
(Phase 3 onward).

| Date | Phase | Change | Document | Mode | recall@10 | MRR | Better | Worse |
|---|---|---|---|---|---|---|---|---|
| 2026-11-17 | 3 | AND-then-OR keyword list | Handbook | keyword | 0.200 → 0.855 | 0.191 → 0.580 | 36 | 0 |
| 2026-11-17 | 3 | AND-then-OR keyword list | Handbook | vector | 0.873 → 0.873 | 0.758 → 0.758 | 0 | 0 |
| 2026-11-17 | 3 | AND-then-OR keyword list | Handbook | fused | 0.909 → 0.909 | 0.819 → 0.707 | 3 | 13 |
| 2026-11-17 | 3 | AND-then-OR keyword list | Handbook | full | 0.909 → 0.945 | 0.873 → 0.900 | 2 | 0 |
| 2026-11-17 | 3 | AND-then-OR keyword list | Ledger | keyword | 0.300 → 1.000 | 0.250 → 0.600 | 7 | 0 |
| 2026-11-17 | 3 | AND-then-OR keyword list | Ledger | vector | 0.800 → 0.800 | 0.717 → 0.717 | 0 | 0 |
| 2026-11-17 | 3 | AND-then-OR keyword list | Ledger | fused | 0.900 → 1.000 | 0.767 → 0.701 | 3 | 3 |
| 2026-11-17 | 3 | AND-then-OR keyword list | Ledger | full | 1.000 → 1.000 | 1.000 → 1.000 | 0 | 0 |
| 2026-11-17 | 3 | AND-then-OR keyword list | Haystack | keyword | 0.200 → 0.709 | 0.191 → 0.440 | 28 | 0 |
| 2026-11-17 | 3 | AND-then-OR keyword list | Haystack | vector | 0.818 → 0.818 | 0.689 → 0.698 | 1 | 0 |
| 2026-11-17 | 3 | AND-then-OR keyword list | Haystack | fused | 0.873 → 0.855 | 0.761 → 0.650 | 6 | 13 |
| 2026-11-17 | 3 | AND-then-OR keyword list | Haystack | full | 0.891 → 0.945 | 0.852 → 0.888 | 3 | 0 |
| 2026-11-17 | 4 | continued tables (chunker 2) | Handbook | keyword | 0.855 → 0.855 | 0.580 → 0.580 | 0 | 0 |
| 2026-11-17 | 4 | continued tables (chunker 2) | Handbook | vector | 0.873 → 0.873 | 0.758 → 0.767 | 1 | 0 |
| 2026-11-17 | 4 | continued tables (chunker 2) | Handbook | fused | 0.909 → 0.909 | 0.707 → 0.707 | 0 | 0 |
| 2026-11-17 | 4 | continued tables (chunker 2) | Handbook | full | 0.945 → 0.945 | 0.891 → 0.900 | 1 | 0 |
| 2026-11-17 | 4 | continued tables (chunker 2) | Ledger | keyword | 1.000 → 1.000 | 0.600 → 0.723 | 3 | 3 |
| 2026-11-17 | 4 | continued tables (chunker 2) | Ledger | vector | 0.800 → 0.900 | 0.717 → 0.850 | 2 | 0 |
| 2026-11-17 | 4 | continued tables (chunker 2) | Ledger | fused | 1.000 → 0.900 | 0.701 → 0.850 | 3 | 2 |
| 2026-11-17 | 4 | continued tables (chunker 2) | Ledger | full | 1.000 → 0.900 | 1.000 → 0.900 | 0 | 1 |
| 2026-11-17 | 4 | continued tables (chunker 2) | Haystack | keyword | 0.709 → 0.709 | 0.440 → 0.440 | 0 | 0 |
| 2026-11-17 | 4 | continued tables (chunker 2) | Haystack | vector | 0.818 → 0.818 | 0.698 → 0.698 | 1 | 1 |
| 2026-11-17 | 4 | continued tables (chunker 2) | Haystack | fused | 0.855 → 0.855 | 0.650 → 0.649 | 0 | 2 |
| 2026-11-17 | 4 | continued tables (chunker 2) | Haystack | full | 0.945 → 0.945 | 0.897 → 0.897 | 0 | 0 |
| 2026-11-17 | 4 | RRF k 60 → 10 | Handbook | keyword | 0.855 → 0.855 | 0.580 → 0.580 | 0 | 0 |
| 2026-11-17 | 4 | RRF k 60 → 10 | Handbook | vector | 0.873 → 0.873 | 0.767 → 0.767 | 0 | 0 |
| 2026-11-17 | 4 | RRF k 60 → 10 | Handbook | fused | 0.909 → 0.909 | 0.707 → 0.718 | 2 | 0 |
| 2026-11-17 | 4 | RRF k 60 → 10 | Handbook | full | 0.945 → 0.945 | 0.900 → 0.900 | 0 | 0 |
| 2026-11-17 | 4 | RRF k 60 → 10 | Ledger | keyword | 1.000 → 1.000 | 0.723 → 0.723 | 0 | 0 |
| 2026-11-17 | 4 | RRF k 60 → 10 | Ledger | vector | 0.900 → 0.900 | 0.850 → 0.850 | 0 | 0 |
| 2026-11-17 | 4 | RRF k 60 → 10 | Ledger | fused | 0.900 → 1.000 | 0.850 → 0.860 | 1 | 0 |
| 2026-11-17 | 4 | RRF k 60 → 10 | Ledger | full | 0.900 → 1.000 | 0.900 → 1.000 | 1 | 0 |
| 2026-11-17 | 4 | RRF k 60 → 10 | Haystack | keyword | 0.709 → 0.709 | 0.440 → 0.440 | 0 | 0 |
| 2026-11-17 | 4 | RRF k 60 → 10 | Haystack | vector | 0.818 → 0.818 | 0.698 → 0.698 | 0 | 0 |
| 2026-11-17 | 4 | RRF k 60 → 10 | Haystack | fused | 0.855 → 0.855 | 0.649 → 0.657 | 5 | 1 |
| 2026-11-17 | 4 | RRF k 60 → 10 | Haystack | full | 0.945 → 0.945 | 0.897 → 0.897 | 0 | 0 |

"Better" and "Worse": answerable questions whose rank in the top 10 rose or fell (a miss counts as below rank 10).

### Phase 3: keyword candidates (2026-11-17)

A plain question's keyword list now holds entries with any of its words, those with every word first
(`search.py`); queries with quotes, `-word` or `or` are unchanged. The baseline search code was run again in the same
pod session, so the two compare question by question; its scores equal the Phase 2 baseline's above.

Locally, keyword mode on the handbook's M2a questions: recall@10 0.953, MRR 0.677, exact-match MRR 1.000 (the plan
asks for at least 0.90 and 1.00; §0.1 measured 0.95 and 0.68).

M2a questions only:

| Document | Mode | Queries | recall@10 | MRR |
|---|---|---|---|---|
| Handbook | keyword | 43 | 0.256 → 0.953 | 0.244 → 0.677 |
| Handbook | full | 43 | 0.953 → 0.977 | 0.942 → 0.965 |
| Haystack | keyword | 43 | 0.256 → 0.791 | 0.244 → 0.506 |
| Haystack | full | 43 | 0.930 → 0.977 | 0.915 → 0.950 |

Full-mode misses by stage, baseline → Phase 3 ("keyword only": queries whose expected strings only the keyword top 50
held):

| Document | parse | chunking | candidates | fusion | rerank | keyword only |
|---|---|---|---|---|---|---|
| Handbook | 0 → 0 | 0 → 0 | 0 → 0 | 5 → 3 | 0 → 0 | 0 → 0 |
| Ledger | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| Haystack | 0 → 0 | 0 → 0 | 3 → 3 | 3 → 0 | 0 → 0 | 3 → 3 |

Questions whose full-mode rank changed (in keyword mode 71 questions rose and none fell; the table above counts them):

| Document | Mode | Type | Question | Baseline | Phase 3 |
|---|---|---|---|---|---|
| Handbook | full | paraphrase | What do guests wear around their neck at the depot? | miss | 1 |
| Handbook | full | multi | How long is the induction for new drivers, and which depot trains them? | miss | 2 |
| Haystack | full | paraphrase | How long is camera footage kept? | miss | 1 |
| Haystack | full | paraphrase | What do guests wear around their neck at the depot? | miss | 2 |
| Haystack | full | multi | How long is the induction for new drivers, and which depot trains them? | miss | 2 |

Latency, full mode, Phase 3 (GPU and tunnel as for the baseline; another pod session, so the model share moves with
the tunnel; the database share is local):

| Document | Index pages | Index entries | search p50 | search p95 | models p50 | models p95 | database p50 | database p95 |
|---|---|---|---|---|---|---|---|---|
| Handbook | 204 | 1,700 | 1.613 s | 2.062 s | 1.556 s | 2.013 s | 0.058 s | 0.110 s |
| Haystack | 200 | 1,500 | 1.645 s | 3.124 s | 1.593 s | 3.048 s | 0.053 s | 0.080 s |

Notes: the ledger's Phase 3 run timed out on a rerank call twice (30 s cap) and was run a third time, without the
latency step, so the ledger has no Phase 3 latency row. Fused mode alone loses rank on some questions (13 worse on
the handbook and on the haystack), as the fuller keyword list now competes with the vector list; full mode, which the
API uses, has none worse.

### Phase 4: continued tables (2026-11-17)

A table part that continues one from the page before now takes the first part's column names and caption
(`chunking.py`, chunker version 2). Part U continues T when T is the last body block on its page (its own caption may
follow it), U is the first body block on the next page and has no caption of its own, both have cells, the same
number of grid columns, and column left edges within 0.02 of the page width; chains resolve to the first part. Header
rows that repeat the first part's names stay header rows; any other row the parser flagged as a header is read as
data. Chunk `content`, `cites` and the Markdown are unchanged. A chunk set's identity now includes its chunker and
summary model, so sets made by chunker 1 count as missing and `docintel reindex` rebuilds them.

What the parser makes of the fixtures: the ledger's page-2 part has its first data row flagged as a column header, the
page-3 part has no flags; every first part is followed in reading order by its own caption. Links found: handbook 1
(page 4 → 5), ledger 2 (pages 2 and 3 → page 1), haystack 11. Rule decisions (user, 2026-11-17): a flagged header row
that doesn't repeat the names is read as data; a table's own caption after it doesn't block the link. Because U may
have no caption of its own, a next-page table with its own caption stays a separate table.

Locally, keyword mode: ledger recall@10 1.000, MRR 0.600 → 0.723 (every page-2 and page-3 question found); handbook
0.855 / 0.580, no question changed.

Pod check: the Phase 3 chunking (the same code with no links) and Phase 4 ran in one pod session (RTX PRO 4000
Blackwell, as before), without the latency step. The Phase 3 runs here differ slightly from the last pod session's
(handbook full MRR 0.900 → 0.891, haystack 0.888 → 0.897; one rerank order each): run-to-run noise across pods, so
each phase is compared with a run from its own session.

M2a questions only:

| Document | Mode | Queries | recall@10 | MRR |
|---|---|---|---|---|
| Handbook | keyword | 43 | 0.953 → 0.953 | 0.677 → 0.677 |
| Handbook | full | 43 | 0.977 → 0.977 | 0.953 → 0.965 |
| Haystack | keyword | 43 | 0.791 → 0.791 | 0.506 → 0.506 |
| Haystack | full | 43 | 0.977 → 0.977 | 0.961 → 0.961 |

Full-mode misses by stage, Phase 3 → Phase 4 (and queries found by the keyword list only):

| Document | parse | chunking | candidates | fusion | rerank | keyword only |
|---|---|---|---|---|---|---|
| Handbook | 0 → 0 | 0 → 0 | 0 → 0 | 3 → 3 | 0 → 0 | 0 → 0 |
| Ledger | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 1 | 0 → 0 | 0 → 1 |
| Haystack | 0 → 0 | 0 → 0 | 3 → 3 | 0 → 0 | 0 → 0 | 3 → 3 |

Questions whose rank changed (full, fused, keyword mode; rank in the top 10, or miss):

| Document | Mode | Type | Question | Phase 3 | Phase 4 |
|---|---|---|---|---|---|
| Handbook | full | paraphrase | What do guests wear around their neck at the depot? | 2 | 1 |
| Ledger | keyword | table | What did the brake service on NW-305 cost? | 3 | 1 |
| Ledger | keyword | table | What work was done on NW-117 on 2026-09-17? | 4 | 2 |
| Ledger | keyword | table | On what date was the suspension repair on NW-108 finished? | 3 | 1 |
| Ledger | keyword | table | What did the clutch repair on NW-108 cost? | 2 | 3 |
| Ledger | keyword | table | How much did the mirror replacement on NW-156 cost? | 3 | 5 |
| Ledger | keyword | paraphrase | Do the costs in the ledger include GST? | 4 | 5 |
| Ledger | fused | table | Which van had its battery replaced on 2026-09-25? | 6 | 1 |
| Ledger | fused | table | What did the clutch repair on NW-108 cost? | 2 | 1 |
| Ledger | fused | table | How much did the mirror replacement on NW-156 cost? | 5 | 1 |
| Ledger | fused | table | What work was done on NW-117 on 2026-09-17? | 1 | 2 |
| Ledger | fused | paraphrase | Who bills the van maintenance work? | 7 | miss |
| Ledger | full | paraphrase | Who bills the van maintenance work? | 1 | miss |
| Haystack | fused | paraphrase | What happens to things people leave behind in vans? | 4 | 5 |
| Haystack | fused | paraphrase | deadline to book a weekend pickup | 7 | 8 |

Ledger by the page the answer is on (recall@10 / MRR), Phase 3 → Phase 4:

| Mode | page 1 | page 2 | page 3 |
|---|---|---|---|
| keyword | 2 q: 1.000/1.000 → 1.000/1.000 | 5 q: 1.000/0.583 → 1.000/0.900 | 3 q: 1.000/0.361 → 1.000/0.244 |
| vector | 2 q: 0.500/0.500 → 0.500/0.500 | 5 q: 0.800/0.633 → 1.000/0.900 | 3 q: 1.000/1.000 → 1.000/1.000 |
| fused | 2 q: 1.000/0.571 → 0.500/0.500 | 5 q: 1.000/0.833 → 1.000/0.900 | 3 q: 1.000/0.567 → 1.000/1.000 |
| full | 2 q: 1.000/1.000 → 0.500/0.500 | 5 q: 1.000/1.000 → 1.000/1.000 | 3 q: 1.000/1.000 → 1.000/1.000 |

Notes: the ledger's questions about pages 2–3 are all found in full mode (rank 1), and the handbook scores no lower.
One ledger question about page 1 is lost in full mode, at the fusion stage: its answer is in a prose chunk that only
the keyword list holds (rank 1, RRF score 1/61 ≈ 0.0164). The caption and column names now put "van",
"maintenance" and "work" in all 46 row records, so every row is in both lists, and an entry in both top 50s scores at
least 2/110 ≈ 0.0182: the chunk falls below the fused top 30 the reranker sees. This is the fusion gap noted at the
baseline (an entry in one list only loses to many in both). The next section fixes it.

### Phase 4 follow-up: RRF k 60 → 10 (2026-11-17)

The ledger question lost to continued tables was first in the keyword list and outside the vector top 50 (fused rank
49 of 52); the reranker scores it 0.968, the pool's 10th best 0.407. To choose a fix, one pod session recorded, for
each question, both top-50 lists and the reranker's scores for their union; replaying a variant offline gives the real
full-mode answer rank on all 120 questions. Full mode, recall@10 / MRR, questions better / worse:

| Variant | Ledger recall@10 / MRR | better / worse | Handbook recall@10 / MRR | better / worse | Haystack recall@10 / MRR | better / worse | entries sent (mean) |
|---|---|---|---|---|---|---|---|
| today (k 60, top 30) | 0.900 / 0.900 | 0 / 0 | 0.945 / 0.900 | 0 / 0 | 0.945 / 0.897 | 0 / 0 | 30.0 |
| RERANK 40 | 0.900 / 0.900 | 0 / 0 | 0.982 / 0.924 | 2 / 0 | 0.945 / 0.897 | 0 / 0 | 40.0 |
| RERANK 50 | 1.000 / 1.000 | 1 / 0 | 1.000 / 0.926 | 3 / 0 | 0.945 / 0.897 | 0 / 0 | 50.0 |
| RRF_K 30 | 0.900 / 0.900 | 0 / 0 | 0.945 / 0.900 | 0 / 0 | 0.945 / 0.897 | 0 / 0 | 30.0 |
| RRF_K 10 | 1.000 / 1.000 | 1 / 0 | 0.945 / 0.900 | 0 / 0 | 0.945 / 0.897 | 0 / 0 | 30.0 |
| top 3 of each + fill to 30 | 1.000 / 1.000 | 1 / 0 | 0.945 / 0.900 | 0 / 0 | 0.945 / 0.897 | 0 / 0 | 30.0 |
| top 5 of each + fill to 30 | 1.000 / 1.000 | 1 / 0 | 0.945 / 0.900 | 0 / 0 | 0.945 / 0.897 | 0 / 0 | 30.0 |
| top 10 of each + fill to 30 | 1.000 / 1.000 | 1 / 0 | 0.945 / 0.900 | 0 / 0 | 0.927 / 0.888 | 0 / 1 | 30.0 |
| both lists whole (bound) | 1.000 / 1.000 | 1 / 0 | 1.000 / 0.926 | 3 / 0 | 0.945 / 0.897 | 0 / 0 | 60.4 |

"Top n of each": each list's top n always reach the reranker, the rest of the 30 in fused order. Rerank call through
the tunnel: 30 entries 0.73-0.75 s, 50 entries 0.84-0.97 s.

RRF k 10 (`search.RRF_K`, SPEC §5 M2a search step 3) was chosen: one constant, the same 30 entries reranked. It then
ran for real against k 60 in one pod session, both with chunker 2, without the latency step. M2a questions are
unchanged.

Full-mode misses by stage, k 60 → k 10 ("keyword only": queries whose expected strings only the keyword top 50 held):

| Document | parse | chunking | candidates | fusion | rerank | keyword only |
|---|---|---|---|---|---|---|
| Handbook | 0 → 0 | 0 → 0 | 0 → 0 | 3 → 3 | 0 → 0 | 0 → 0 |
| Ledger | 0 → 0 | 0 → 0 | 0 → 0 | 1 → 0 | 0 → 0 | 1 → 1 |
| Haystack | 0 → 0 | 0 → 0 | 3 → 3 | 0 → 0 | 0 → 0 | 3 → 3 |

Questions whose rank changed (full and fused mode):

| Document | Mode | Type | Question | k 60 | k 10 |
|---|---|---|---|---|---|
| Handbook | fused | paraphrase | What happens to things people leave behind in vans? | 6 | 4 |
| Handbook | fused | exact | 120 litres | 2 | 1 |
| Ledger | fused | paraphrase | Who bills the van maintenance work? | miss | 10 |
| Ledger | full | paraphrase | Who bills the van maintenance work? | miss | 1 |
| Haystack | fused | paraphrase | How long do customers have to send something back? | 10 | 6 |
| Haystack | fused | paraphrase | What happens to things people leave behind in vans? | 5 | 3 |
| Haystack | fused | paraphrase | How long is onboarding for new drivers? | 4 | 3 |
| Haystack | fused | paraphrase | deadline to book a weekend pickup | 8 | 4 |
| Haystack | fused | vocabulary | How frequently does the thermometer reading get saved for medication? | miss | 5 |
| Haystack | fused | paraphrase | How long is camera footage kept? | 7 | miss |

Notes: in full mode one question is better and none worse. Fused mode alone has 8 better and 1 worse. The handbook's
3 fusion misses are only in the vector list, at ranks 40-42, with reranker scores of 0.004-0.019. RERANK 50 would
reach them at 0.1-0.2 s more per search; that was left out. The haystack's 3 misses are in neither top 50
(candidates), so no fusion change reaches them; Phase 9 counts those.
