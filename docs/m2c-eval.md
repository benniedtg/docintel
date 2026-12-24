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
summary model, so sets made by chunker 1 count as missing and `lexer-studio reindex` rebuilds them.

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

## Phase 9: answers (2026-11-19)

`tools/eval_ask.py` runs every golden question, answerable or not, through `answer.run` (the ask route's code) on a
chunk set built as `eval_search.py` builds it. A right answer holds an acceptable `answer` string (each of them for
`needs_all`), normalized as quotes are, with a status other than `not_found`; a failed reply (`502 answer_failed`)
counts as wrong. All nine runs ran in one pod session: Qwen3.5-4B at its pinned revision (temperature 0, thinking
off) on an RTX PRO 4000 Blackwell (Secure Cloud, $0.57/h, 48 min with the start), called from the Mac through the SSH
tunnel; stored parse results; search timeout 30 s for the eval, as before.

### Runs

| Document | Context | Budget | Right | Accuracy | Grounded | Relevant quotes | Abstains | Wrong not_found | Failed | retrieval / context / generation / grounding | ask p50 | ask p95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Handbook | document | — | 48 of 55 | 0.873 | 0.959 | 0.946 | 1.000 | 0.109 | 0 | 0 / 0 / 7 / 2 | 1.94 s | 3.64 s |
| Handbook | search | 4,000 | 50 of 55 | 0.909 | 0.902 | 1.000 | 1.000 | 0.018 | 3 | 0 / 0 / 2 / 5 | 4.90 s | 7.03 s |
| Handbook | search | 8,000 | 50 of 55 | 0.909 | 0.902 | 0.952 | 1.000 | 0.036 | 2 | 1 / 0 / 2 / 5 | 4.85 s | 7.48 s |
| Handbook | search | 12,000 | 50 of 55 | 0.909 | 0.922 | 0.953 | 1.000 | 0.036 | 2 | 1 / 0 / 2 / 4 | 4.94 s | 6.92 s |
| Ledger | document | — | 8 of 10 | 0.800 | 1.000 | 1.000 | 0.000 | 0.200 | 0 | 0 / 0 / 2 / 0 | 2.11 s | 3.02 s |
| Ledger | search | 8,000 | 9 of 10 | 0.900 | 1.000 | 1.000 | 1.000 | 0.000 | 0 | 0 / 0 / 1 / 0 | 5.60 s | 6.85 s |
| Haystack | search | 4,000 | 48 of 55 | 0.873 | 0.898 | 1.000 | 1.000 | 0.073 | 2 | 1 / 0 / 4 / 5 | 4.81 s | 6.83 s |
| Haystack | search | 8,000 | 49 of 55 | 0.891 | 0.940 | 0.953 | 1.000 | 0.055 | 2 | 1 / 0 / 3 / 3 | 5.09 s | 7.39 s |
| Haystack | search | 12,000 | 48 of 55 | 0.873 | 0.898 | 0.952 | 1.000 | 0.073 | 2 | 1 / 0 / 4 / 5 | 5.17 s | 8.42 s |

"Grounded": answers whose citations all verify. "Relevant quotes": verified citations whose passage holds an `expect`
string. "Abstains": `not_found` on the unanswerable questions (7, 1 and 7). The last four counts attribute each
answerable question not answered right with verified citations; failed replies are counted apart. Ask times leave out
failed replies, and model calls include the tunnel's round trips.

### Calibration

Tuned on the handbook, reported on the ledger and the haystack (the haystack shares the handbook's questions, so it
shows how answers hold up in 200 pages; it isn't a holdout).

| Constant | Was | Now | Why |
|---|---|---|---|
| `WHOLE_DOC_CHARS` | 16,000 | 0 (off) | Search context answered better on both small fixtures, question by question: handbook 48 → 50 right (2 gained, none lost), wrong `not_found` 6 → 2; ledger 8 → 9 (1 gained, none lost), and its unanswerable question abstains instead of getting a verified wrong answer. The user chose always search (2026-11-19). The plan's token rule would have given 13,000: prompt tokens = 0.254 × characters + 362 (443 replies), table text up to 0.47 tokens per character, so 16,000 characters of table text (about 7,900 tokens) could pass the 7,000-token budget |
| `CONTEXT_CHARS` | 8,000 | 8,000 | Handbook: 4,000, 8,000 and 12,000 tie at 50 of 55, with no question gained or lost against 8,000; ask p95 7.0, 7.5 and 6.9 s. Haystack: 8,000 is best (49 against 48 and 48, one question lost at each other budget) |
| `MIN_SCORE` | 0 | 0.02 | Handbook best reranker scores: unanswerable 0.0001–0.0071 and one 0.0288; answerable lowest 0.0012 (a retrieval miss, `not_found` anyway), then 0.0235–0.0251 across runs (the same question). The highest value keeping wrong `not_found` at 5% or less is 0.0235; 0.02 leaves room for that run-to-run spread. At 0.02: handbook 6 of 7 unanswerable skip the model, no answerable lost; haystack 6 of 7, one answerable lost that was already a retrieval miss (wrong `not_found` stays 0.055); ledger unchanged (every best score at least 0.90). In search context the model itself abstained on every unanswerable question, so the threshold saves the generation call (about 2.7 s), not an answer |
| `QUOTE_MIN` | 90 | 90 | No quote in any run scored between 84 and 99, so no fuzzy match happened. The quotes that weren't exact were checked by hand: whole tables, exact but over 400 characters (score 100); a table's header row joined to one of its rows (73–83); a sentence from another passage than the one cited (37–55). None should pass for being close |
| `vlm_timeout_s` | 30 s | 30 s | Decode 58.6 tokens/s (generation seconds = 0.0171 × reply tokens + 0.90, 443 replies): a 1,024-token reply takes about 18.4 s, 19.4 s with the largest fixed part seen (1.94 s) |

With always search, the final numbers are the 8,000 search rows above (the threshold changes no right answer):

| Document | Accuracy | Abstains | Wrong not_found | Grounded |
|---|---|---|---|---|
| Handbook (tuned) | 0.909 | 1.000 | 0.036 | 0.902 |
| Ledger | 0.900 | 1.000 | 0.000 | 1.000 |
| Haystack | 0.891 | 1.000 | 0.055 | 0.940 |

Targets fixed from these (SPEC M2c Definition of Done): accuracy at least 0.85 on each document; at least 0.85 of
unanswerable questions `not_found`, at most 0.10 of answerable ones. All three documents meet them.

### Speed (D11)

Haystack, 200 pages, 1,500 entries, 60 answered questions:

| | p50 | p95 |
|---|---|---|
| search | 2.35 s | 3.04 s |
| generation | 2.70 s | 5.23 s |
| ask | 5.09 s | 7.39 s |

The target is fixed at ask p95 under 10 s for a 200-page document; measured 7.39 s. The GPU is not SPEC §6's A5000,
and search here is mostly tunnel round trips (its database share was 0.04 s in Phase 2). The two cut-off replies
(below) took about 18 s each before failing. Prompts reached 3,141 tokens on the haystack and 3,593 on the ledger's
table rows, well under the 7,000-token budget.

### Retrieval misses on the haystack

At every budget, one answerable question is lost to retrieval, at the `candidates` stage (vocabulary: "Which
location handles confidential correspondence for the state?"); none at `rerank`, and none cut by the budget. Wrong
answers come from generation (3: two vocabulary questions answered `not_found`, one multi-part answer missing a part),
grounding (3) and cut-off replies (2). Query rewriting is not the next step.

### Found, for later

- **Cut-off replies:** two vocabulary questions ("Which depot handles sofas and fridges?", "Which branch stockpiles
  supplies for tropical storms?") ran to 1,024 tokens in every search run and failed with `502 answer_failed`.
  Candidate: `maxItems: 3` on `citations` and `maxLength: 400` on `quote` in the answer schema, after a smoke test
  proves the server honours them (§0.7).
- **Table quotes:** 3 to 5 per run, on exact, scoped and table questions: the model quotes a whole table (over 400
  characters) or rebuilds a header row with one data row, and the citation fails. Candidate: ask for one sentence or
  one table row, and accept a quote whose cells all lie in one row.
- **Wrong passage number:** one handbook question per run quotes a sentence that is in another passage than the one
  it cites. Candidate: look for an unverified quote in the other passages.
- **Verified is not right:** in whole-document context the ledger's unanswerable question got an answer that quotes
  a real, unrelated row; it verified. Search context abstains on it.

## Answer fixes (2026-11-19)

Three of Phase 9's findings, fixed in `retrieval/answer.py`:
- **Instruction:** quote, exactly as written, only the words that answer: one sentence or one table row, never a
  whole table.
- **Schema limits:** `citations` takes at most 3 items (`maxItems`), and each `quote` at most 400 characters
  (`maxLength`): the numbers the check already used. A smoke test on the pod first showed that vLLM 0.32 enforces
  both, nested too: asked for eight items under `maxItems: 2`, the model gave 2; a forty-word sentence under
  `maxLength: 20` stopped at 20 characters; ten paragraph-long quotes under 3 and 30 gave 3 of at most 30.
- **Passage fallback:** a quote that doesn't match its cited passage (or cites one out of range) is looked for in the
  other passages, exact first, then fuzzy; the citation takes the number of the passage it matches.
- **Ellipsis:** the new instruction made the model shorten some quotes with "...". Such a quote is `exact` when its
  pieces, each of two words or more, are in the passage in order; its blocks are those holding a piece.

The raw replies of the old code (fixture text, kept outside the repo) showed the cause of the cut-off replies: on a
question it would answer `found: false`, the model still filled `citations` with whole tables, passage labels
included, until 1,024 tokens.

All runs in one pod session (another GPU type than Phase 9's, $0.89/h, 40 min with the start), search context,
8,000 budget, so each fix compares with Phase 9's code question by question. "Instruction only" has the new
instruction, the passage fallback and the ellipsis rule, without the schema limits. The handbook "instruction +
limits" run started before the ellipsis rule was added; its two shortened quotes are the same as in the
instruction-only run and verify with the rule, which makes it 50 right and verified, grounded 1.000.

| Document | Code | Right | Right and verified | Accuracy | Grounded | Abstains | Wrong not_found | Failed | generation p50 / p95 | reply tokens p50 / max |
|---|---|---|---|---|---|---|---|---|---|---|
| Handbook | Phase 9 | 50 of 55 | 45 | 0.909 | 0.902 | 1.000 | 0.055 | 1 | 2.33 / 3.92 s | 100 / 251 |
| Handbook | instruction only | 50 of 55 | 50 | 0.909 | 1.000 | 1.000 | 0.055 | 0 | 2.16 / 2.80 s | 84 / 158 |
| Handbook | instruction + limits | 50 of 55 | 48 | 0.909 | 0.962 | 1.000 | 0.055 | 0 | 2.13 / 2.56 s | 84 / 158 |
| Haystack | Phase 9 | 48 of 55 | 43 | 0.873 | 0.898 | 1.000 | 0.109 | 0 | 2.30 / 4.23 s | 101 / 442 |
| Haystack | instruction only | 47 of 55 | 47 | 0.855 | 1.000 | 1.000 | 0.109 | 0 | 2.14 / 2.64 s | 83 / 158 |
| Haystack | instruction + limits | 46 of 55 | 46 | 0.836 | 1.000 | 1.000 | 0.127 | 0 | 2.09 / 2.68 s | 83 / 158 |
| Ledger | Phase 9 | 9 of 10 | 9 | 0.900 | 1.000 | 1.000 | 0.000 | 0 | 3.33 / 3.79 s | 175 / 193 |
| Ledger | instruction only | 10 of 10 | 10 | 1.000 | 1.000 | 1.000 | 0.000 | 0 | 2.10 / 2.48 s | 80 / 104 |
| Ledger | instruction + limits | 9 of 10 | 9 | 0.900 | 1.000 | 1.000 | 0.000 | 0 | 2.15 / 2.49 s | 80 / 104 |

Question by question, Phase 9's code → instruction + limits, right and verified: handbook 6 gained, 1 lost (with the
ellipsis rule; 3 lost without it); haystack 6 gained, 3 lost; ledger unchanged. What changed:
- **Cut-off replies:** none (Phase 9's code: 1 on the handbook in this session, 2 in every search run before).
  Replies are at most 158 tokens, against 251–442.
- **Grounding misses:** 5 → 0 on the handbook and the haystack. Table rows are now quoted as rows; a few come back
  with their cells joined by semicolons and verify as fuzzy (scores 91–95), the first fuzzy matches seen.
- **Lost:** "How quickly must we respond to an unhappy customer?" and "How are hazardous parcels marked?" on the
  haystack: under the new instruction the model answers `found: false` although the passage holds the answer (the
  instruction-only run loses them too, so the instruction is the cause, not the limits). "diagram of the sorter at
  the Perth hub", on both: the answer names the figure by its title, not "Figure 1", so the check counts it wrong.
- **Between instruction only and instruction + limits** one answer differs for a real reason ("Which site sends
  vessels out to the coral cays?", haystack: `not_found` with the limits). The ledger's other difference is the
  check again ("do not include GST" against the expected "exclude"), and the handbook's is the ellipsis rule.
- Haystack ask p50 / p95, same session: 4.68 / 6.81 s → 4.59 / 5.73 s.

Shipped (user's choice, 2026-11-19): instruction + limits, since the limits make a runaway reply impossible. Against
the Definition of Done targets: accuracy is 0.909 on the handbook, 0.900 on the ledger and 0.836 on the haystack, one
question under 0.85 (Phase 9's code scored 0.873 there in this session, 0.891 in Phase 9's); abstention 1.000 on
all three; wrong `not_found` at most 0.127 on the haystack, over the 0.10 target. Still open: the two answers the
new instruction turns into `not_found`.

## On the host (2026-11-19)

The VPS (Contabo Cloud VPS 6, 6 vCPU, 12 GB) running `main` at `8f951d6` in Docker, against its own pod
(`docintel-models-vps`, EU-RO-1; RTX PRO 4000 Blackwell class, $0.57/h). Same tools and stored `manual.pdf` result
as on the Mac (`docs/vps-rag-plan.md`, Phase 4), database `docintel_eval` on the host.

**The host is not near the GPU.** The VPS is in Australia: 18–98 ms from the Mac, 262–295 ms (ping) from the pod.
A `/health` call to a model server through the supervisor's tunnel takes 0.27 s on a reused connection (one round
trip) and 0.84–0.97 s on a new one. The model clients keep idle connections for 2 s only
(`models.py:179`, `keepalive_expiry=2.0`), so a search after a pause pays the new-connection cost for each server.

Search, haystack, full mode (1,500 entries, 200 pages, 55 questions; latency over 62 queries):

| | recall@10 | MRR | search p50 | search p95 | models p50 | models p95 | database p50 | database p95 |
|---|---|---|---|---|---|---|---|---|
| Host | 0.945 | 0.897 | 1.547 s | 2.156 s | 1.436 s | 2.061 s | 0.090 s | 0.323 s |

Quality matches the Mac's after RRF k 10 (0.945 / 0.897). Search p95 2.16 s misses the 1 s target; the model calls
are 2.06 s of it, and round trips to the pod are most of those. From the Mac, through the tunnel, the haystack's
search p95 was 1.68 s (Phase 2) and 3.12 s (Phase 3): the host is no closer to the GPU than the Mac. Indexing the haystack: 1,500 entries embedded in 36.7 s.

Ask, haystack (62 questions, 304 s, no failed reply):

| Accuracy | Grounded | Relevant quotes | Abstains | Wrong not_found | retrieval / context / generation / grounding | search p50 / p95 | generation p50 / p95 | ask p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| 0.873 (48 of 55) | 1.000 | 1.000 | 1.000 | 0.091 | 3 / 0 / 4 / 0 | 2.54 / 3.58 s | 2.50 / 3.37 s | 5.14 / 6.13 s |

Against the Definition of Done: accuracy 0.873 (target 0.85), abstention 1.000, wrong `not_found` 0.091 (target at
most 0.10) on this run, with the code shipped after the answer fixes; ask p95 6.13 s against 10 s. The same code
scored 0.836 and 0.127 on the Mac's run of the fixes (another pod), so the haystack sits near both thresholds and
moves between runs. Reply speed p50 33.4 tokens/s (min 19.5). Three quotes matched fuzzily (91–95), all table rows.

Memory while both fixtures were parsed and indexed: worker peak 2.0 GB, whole stack 2.5 GB of 11.7 GB.

## On the host, Modal (2026-11-25)

The VPS running `main` at `ea515ba` in Docker, against `lexer-studio-models` on Modal (one A10, Sydney ingress, `ap`
compute; `docs/model-server.md`) instead of the RunPod pod. Same tools, stored `manual.pdf` result and
`docintel_eval` database as "On the host" above. The model server was started in managed mode, by a demand (what
Studio's warm button sends), and kept by the eval's own requests (`docs/modal-models-plan.md`, Phase 6).

Search, haystack, full mode (1,500 entries, 200 pages, 55 questions; latency over 62 queries):

| | recall@10 | MRR | search p50 | search p95 | models p50 | models p95 | database p50 | database p95 |
|---|---|---|---|---|---|---|---|---|
| Host, RunPod (2026-11-19) | 0.945 | 0.897 | 1.547 s | 2.156 s | 1.436 s | 2.061 s | 0.090 s | 0.323 s |
| Host, Modal | 0.945 | 0.897 | 0.618 s | 1.020 s | 0.522 s | 0.692 s | 0.088 s | 0.354 s |

Full-mode quality is unchanged, as are keyword (0.709 / 0.440) and fused (0.855 / 0.657); vector MRR is 0.698
against 0.707, another GPU's rounding, and full mode does not move. Search p95 is 1.02 s against the 1 s target
(p50 0.62 s): the model calls fell from 2.06 s to 0.69 s at p95. Indexing the haystack: 1,500 entries embedded in
14.2 s (36.7 s on RunPod).

Ask, haystack (62 questions, 122 s against 304 s, no failed reply):

| | Accuracy | Grounded | Relevant quotes | Abstains | Wrong not_found | retrieval / context / generation / grounding | search p50 / p95 | generation p50 / p95 | ask p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|
| Host, RunPod (2026-11-19) | 0.873 (48 of 55) | 1.000 | 1.000 | 1.000 | 0.091 | 3 / 0 / 4 / 0 | 2.54 / 3.58 s | 2.50 / 3.37 s | 5.14 / 6.13 s |
| Host, Modal | 0.873 (48 of 55) | 1.000 | 1.000 | 1.000 | 0.091 | 4 / 0 / 3 / 0 | 0.62 / 1.08 s | 1.41 / 1.93 s | 2.03 / 2.82 s |

Same accuracy, abstention and wrong `not_found` (targets 0.85, 1.000 and at most 0.10). One `multi` question moved
from a generation miss to a retrieval miss (fusion), so the attribution reads 4 / 0 / 3 / 0. Ask p50 / p95 is search
plus generation over the 54 questions that reached generation, computed the same way for both rows. Reply speed p50
58.6 tokens/s (min 46.4) against 33.4 (19.5). Three quotes matched fuzzily, as before.

Starts and idle, managed mode on the host:

| | Measured |
|---|---|
| First start after the models deploy | Ready 316 s after the supervisor started it: the container loaded the models and saved a GPU snapshot (asleep after 231 s). The index job queued since 2026-11-23 then ran: 771 entries embedded in 11 s |
| Second start (a demand) | Ready 220 s after the demand: another host, which saved its own snapshot (asleep after 153 s) |
| Third start (a demand) | Ready 176 s after the demand. The container restored a snapshot and was awake 25 s after its first log line, but that line came 142 s after the request (5–9 s for the first two starts). Whether Modal was waiting for a GPU or fetching the snapshot is not visible from here |
| Idle | Released 304–310 s after ready (300 s idle period, 5 s ticks); no container 38 s and 46 s after the release |

`parse_version` is the same on the Mac and the VPS worker (`07d76cf0…`), so identical-file reuse holds.

## Phase 7: table summaries (2026-12-01)

`retrieval.table_summaries` on: the index job asks the VLM (Qwen3.5-4B on `lexer-studio-models`, Modal) for one to three
sentences per table with cells, from its caption, column names and first 20 row records, and puts each summary into
the embed text of the chunks holding the table, after its caption (`indexing.summarize`, `chunking.table_texts`).
Measured with `eval_search.py --pages 0` and `--table-summaries`, on the same stored parse results, summaries off
then on; chunk size 1,000. Each fixture has 3 tables with cells (the ledger's are one table on three pages), summarized
in 1.4–1.7 s, 8 requests at a time.

| | keyword | vector | fused | full |
|---|---|---|---|---|
| Handbook, off | 0.855 / 0.580 | 0.873 / 0.758 | 0.909 / 0.718 | 0.945 / 0.900 |
| Handbook, on | 0.855 / 0.577 | 0.873 / 0.759 | 0.909 / 0.724 | 0.945 / 0.900 |
| Ledger, off | 1.000 / 0.723 | 0.900 / 0.850 | 0.900 / 0.850 | 1.000 / 1.000 |
| Ledger, on | 1.000 / 0.723 | 0.800 / 0.750 | 1.000 / 0.786 | 1.000 / 1.000 |

Question by question (recall@10 / MRR above; ranks below, off → on):
- **Full mode:** no question moved on either fixture. So answers, which read the reranked passages, get the same
  context.
- **Handbook:** keyword 2 worse ("What do guests wear around their neck at the depot?" 6 → 7, "Is a fire extinguisher
  part of the van check?" 3 → 5), none better; vector 1 better (the Darwin Port `multi` question 8 → 5); fused 1 worse
  ("Where are deliveries made by bicycle?" 4 → 5) and 2 better (10, 50: 4 → 2, 6 → 3). Vector and fused move by
  ±0.001 run to run anyway; these rank changes are larger than that.
- **Ledger:** vector loses "Do the costs in the ledger include GST?" (1 → not in the top 10), and fused ranks it
  9th; fused finds "Who bills the van maintenance work?" (not found → 4). The GST answer is in the "Notes" after the
  table's last four rows on page 3, in the same chunk: the summary put before those rows is longer than they are and
  pulls the chunk's vector towards the table.

An earlier prompt also gave the model the table's row count ("the first 20 of 24 rows"); one summary repeated it as
a fact, so it was dropped. Its numbers were the same in full mode.

**DoD "Table summaries keep search quality":** met in full mode (the search the API runs): recall@10 and MRR are the
same on both fixtures. Not met mode by mode: ledger vector 0.900 → 0.800. **No gain either**, so the default stays
off (D7). On these fixtures full mode leaves no table question to win: every handbook miss is a `vocabulary` or
`paraphrase` question lost at fusion, and the ledger is at 1.000. Real documents with many tables would show more.
