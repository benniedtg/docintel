# DocIntel resume summary {#docintel-resume}

DocIntel turns PDFs and scans into cited answers. Its VPS benchmark measured retrieval quality, answer correctness, and latency on a **200-page fixture** with **1,500 index entries**.[](source:host-search)[](source:host-ask)

@answer scope="Committed source and recorded November 2026 benchmarks" span=12
@meta locale=en repo_url=https://github.com/benniedtg/docintel.git repo_revision=e2f26cfd5cf03751bf2981ea120a6439b547ced8
@source fixture-counts title="Handbook, ledger, and haystack fixture counts" path=docs/m2c-eval.md lines=10:16
@source host-search title="VPS retrieval benchmark before and after migration" path=docs/m2c-eval.md lines=506:523
@source host-ask title="VPS answer accuracy, latency, and failure attribution" path=docs/m2c-eval.md lines=525:535
@source deployed title="Measured VPS deployment and idle release" path=docs/modal-models-plan.md lines=242:250
@source serving title="Three model roles on vLLM" path=docs/model-server.md lines=18:29
@source search-code title="Keyword and vector fusion with reranking" path=backend/docintel/retrieval/search.py lines=23:63
@source answer-code title="Evidence threshold, schema-constrained generation and citation checks" path=backend/docintel/retrieval/answer.py lines=97:124
@source job-orchestration title="Publish the parse and enqueue indexing when enabled" path=backend/docintel/jobs.py lines=224:251
@source search-eval title="Four retrieval modes and top-10 scoring" path=backend/tools/eval_search.py lines=14:34
@source ask-eval title="Answer scoring, attribution, and stage timing" path=backend/tools/eval_ask.py lines=14:27
@source tests title="Regression test for metadata-only answer logs" path=backend/tests/test_ask.py lines=310:329
@source job-logs title="Worker attempts, outcomes, and elapsed time" path=backend/docintel/worker.py lines=118:140
@source progress title="Studio parse stages and live ETA" path=web/lib/api.ts lines=42:57
@source ask-logs title="Answer outcomes, latency, and token logging" path=backend/docintel/api.py lines=357:377
@source readiness title="Model readiness checks and startup timing" path=backend/docintel/gpu/model_supervisor.py lines=94:137

## Resume bullets {#resume-bullets span=12}

- Built hybrid RAG for PDFs and scans with pgvector, orchestrating three Qwen models and reaching **94.5% Recall@10** on a 200-page benchmark.[](source:host-search)[](source:serving)[](source:search-code)
- Built deterministic scoring for **135 question–document cases** across three fixtures. On the 200-page fixture, answered **48 of 55** correctly and abstained on **all 7** unanswerable questions.[](source:fixture-counts)[](source:ask-eval)[](source:host-ask)
- Migrated vLLM serving from RunPod to Modal, cutting warm benchmark p95 answer latency **54%**, from **6.13 to 2.82 seconds**, at **87.3% accuracy** in both runs.[](source:deployed)[](source:host-ask)
- Exposed **five active parse stages** and live job ETAs in Studio, with job-ID-correlated worker logs and per-answer logging of latency, tokens, and outcomes.[](source:progress)[](source:job-logs)[](source:ask-logs)

## What the evals measured {#evaluation}

| Fixture | Answerable | Unanswerable |
| --- | --- | --- |
| Handbook | 55 | 7 |
| Ledger | 10 | 1 |
| 200-page haystack | 55 | 7 |
| **Total cases** | **120** | **15** |

The handbook and haystack use the same questions against different document contexts. The total is 120 + 15 = **135 question–document cases**.[](source:fixture-counts)

The retrieval harness compares keyword, vector, fused, and reranked search using Recall@10 and MRR. On the VPS, full retrieval found the expected evidence for **52 of 55** answerable questions.[](source:search-eval)[](source:host-search)

The answer harness measures correctness, citation grounding and abstention. In the Modal run, it attributed the seven incorrect or unanswered cases to **four retrieval misses** and **three generation misses**.[](source:ask-eval)[](source:host-ask)

## Model serving before and after {#serving-results}

```mermaid title="Warm p95 latency on the same VPS and 200-page fixture"
xychart-beta
  x-axis ["Search", "Answer"]
  y-axis "Seconds" 0 --> 7
  bar "RunPod" [2.16, 6.13]
  bar "Modal" [1.02, 2.82]
```

Search latency covers 62 queries. Answer latency covers the 54 questions that reached generation in each run. The answer improvement is **(6.13 − 2.82) ÷ 6.13 = 54%**.[](source:host-search)[](source:host-ask)

Embedding 1,500 entries took **14.2 seconds** on Modal versus **36.7 seconds** on RunPod. On the VPS, the supervisor released the model server after roughly **5 idle minutes**.[](source:host-search)[](source:deployed)

## Orchestration and observability {#orchestration}

The worker queues indexing after a parse completes when retrieval is enabled and the embedding endpoint is configured. RAG orchestrates embedding, rank fusion, reranking, bounded generation, and citation checks. Weak evidence can trigger abstention before generation.[](source:job-orchestration)[](source:serving)[](source:search-code)[](source:answer-code)

| Surface | Signals |
| --- | --- |
| Parse worker and Studio | Job ID, attempts and outcomes in logs, plus five active stages and live job ETAs.[](source:job-logs)[](source:progress) |
| Answer API | Document ID, answer status, context mode, passage count, prompt tokens, completion tokens, and latency.[](source:ask-logs) |
| Model supervisor | Readiness probes, startup timing, retry state, and idle release.[](source:readiness)[](source:deployed) |

An API regression test checks that answer logs record the document ID and contain request metadata only.[](source:tests)

@callout level=note title="Evidence scope"
| Project evidence covers deterministic model and job orchestration, log correlation, and timed eval stages. Agent-specific implementation and distributed trace spans remain unverified. |
