# M3 evaluation

Field extraction measured with `tools/eval_extract.py` against the golden set of `docs/m3-plan.md` (Phase 2): Tier A,
generated (89 documents in `backend/tests/fixtures/extract_golden/`), and Tier B, real (`~/datasets/field-eval`, dev
and holdout halves). Constants are tuned on Tier A and Tier B's dev half; the holdout half runs once, after they are
fixed. Numbers only: no value, quote or document text.

Model server: a dev copy of the models app, `lexer-studio-models-dev` (`LEXER_STUDIO_MODELS_APP`), never production. Same
image, models, pins and flags as `lexer-studio-models`, pinned to an A10 (`LEXER_STUDIO_MODELS_GPUS=A10`) so every run sees
the same card, with `--enable-prompt-tokens-details` added so replies report their cached prompt tokens. Sydney
ingress, Asia-Pacific compute, as production, until an A10 shortage in `ap` on 2026-12-05 (then any region; the
`ask` table says which runs); the Mac reaches it over the internet, as the VPS does.

Parse results: each document parsed once on the Mac (`eval_search.parse`, no VLM enhancement, as the other eval tools
parse) and cached by PDF hash and parse version, so every run reads the same blocks.

## Phase 6: measure on the model server (2026-12-05 to 2026-12-06)

Fixed in code from these measurements (each constant's comment points to its section):

| Constant | Value | Section |
|---|---|---|
| `TOKENS_PER_CHAR`, `TABLE_TOKENS_PER_CHAR` | removed 2026-12-23: the server counts the tokens | Replies cut off |
| `FRONT_TOKENS` | 1,000 | Tier B dev: the first page in every search context |
| `CONTEXT_TOKENS` (B) | 5,000 | B |
| `SEARCH_HITS` | 10 (not varied) | B |
| strategy | `document` when it fits B, else `search`; no `windows` | Strategy; Tier B dev: the first page |
| `GROUP_SIZE` (G) | 8 | G |
| `REPLY_TOKENS`, `TIMEOUT_S` | 2,048, 120 s | G |
| `CONCURRENCY`, `IN_FLIGHT_TOKENS` | cap 4, 8,192 tokens in flight | `ask` while an extraction runs |
| `INSTRUCTION` | `v1` | The instruction |
| `REPAIR` | off | The repair pass |
| thinking | off | Thinking |
| `TYPE_THRESHOLDS` | date 0.5, enum 0.9, number 0.9, string 0.95 | Confidence |

### The VLM's memory on an A10

From the dev server's start-up log (vLLM 0.32.0). The A10 offers 22.08 GiB; the three processes take 0.2, 0.2 and 0.5
of it.

| Process | Share | Weights | KV cache | KV cache in tokens | Requests of 8,192 tokens at once |
|---|---|---|---|---|---|
| Embedding (Qwen3-Embedding-0.6B) | 0.2 (4.42 GiB) | 1.12 GiB | 2.58 GiB | 24,176 | 2.95 |
| Reranker (Qwen3-Reranker-0.6B) | 0.2 (4.42 GiB) | 1.12 GiB | 2.58 GiB | 24,128 | 2.95 |
| VLM (Qwen3.5-4B) | 0.5 (11.04 GiB) | 8.56 GiB | 0.61 GiB | 13,777 | 1.68 |

The VLM's share also holds 1.7 GiB of peak activations. Its KV cache holds 13,777 tokens in all:

- **A longer context doesn't fit the half share** (D10): one 16,384-token request needs more KV cache than the VLM has,
  and 32,768 needs more than twice it.
- **Groups don't all run at once.** A group's prompt with a full context (B = 5,000) and its reply take about
  7,000–8,000 tokens, so at most one or two fit together, whatever C is. An `ask` arriving meanwhile waits for room.
- On an L40S, which production also accepts, the half share is 24 GiB and the KV cache is many times larger. Timings
  below are A10 timings.

Prefix caching is on by default for Qwen3.5 in this vLLM ("Mamba cache mode is set to 'align' … when prefix caching
is enabled"). The attention block is 528 tokens, so a shared prefix is reused in whole blocks of 528 tokens.

### Prefix caching (step 4)

`eval_extract.py --prefix-probe --tier A --group-size 4 --rounds 3` on ten documents (one per layout, three contracts),
each request with `max_tokens` 1, so its time is the round trip and the prefill. Per round: (1) a nonce line and group
1's prompt, (2) the same again, (3) the nonce and group 2's prompt, which shares the instruction and the document
with (1), (4) a fresh nonce and group 2's prompt.

| Step | Requests | Seconds p50 | Prompt tokens p50 | Cached tokens p50 |
|---|---|---|---|---|
| 1, cold | 30 | 0.307 | 712 | 0 |
| 2, the same prompt again | 30 | 0.218 | 712 | 528 |
| 3, the second group | 30 | 0.218 | 722 | 528 |
| 4, the second group, cold | 30 | 0.307 | 722 | 0 |

- The second group reuses the first's prefix: 70% of its prompt tokens came from the cache (median over 30 rounds),
  and it took 0.72 of the cold time. Qwen3.5's hybrid attention doesn't stop it.
- Only whole 528-token blocks are reused: the annual report cover's and the letter's shared prefixes are shorter than
  a block, and nothing of them was cached.
- The gain is small in seconds: about 0.09 s per call here, perhaps 0.6 s for a full 5,000-token context, against
  group calls of about 12 s that are mostly the reply being generated (Tier A baseline below). The prompt keeps the
  document before the fields, so the groups of a `document` extraction share it; nothing else to change.

### `ask` while an extraction runs (step 3, D10)

`tools/eval_ask.py` on the handbook (62 questions) alone, then started a minute into a Tier A extraction (C = 4, two
or three groups of about 700 prompt tokens in flight, 2.75 minutes of overlap). The extraction kept its pace (about
14 s per document) throughout.

| Run | Accuracy | Search p50 / p95 | Generation p50 / p95 | Reply tokens/s p50 |
|---|---|---|---|---|
| `ask` alone | 0.891 | 0.466 / 0.531 s | 2.288 / 3.549 s | 36.5 |
| `ask` during a Tier A extraction, C = 4 | 0.891 | 0.550 / 0.624 s | 2.362 / 3.629 s | 35.2 |
| `ask` during a Tier B dev extraction, C = 4 | 0.891 | 0.548 / 0.646 s | 3.002 / **9.318 s** | 32.5 (slowest 6.8) |
| `ask` during a Tier B dev extraction, C = 2 | 0.909 | 0.615 / 0.736 s | 2.614 / **12.019 s** | 33.0 (slowest 5.7) |
| `ask` during a Tier B dev extraction, C = 1 | 0.909 | 0.567 / 0.709 s | 2.455 / 3.837 s | 34.6 (slowest 22.9) |
| `ask` alone, on the redeployed app (compute region unrestricted) | 0.909 | 0.548 / 0.719 s | 2.249 / 3.500 s | 37.1 |

The C = 1 and C = 2 rows ran on the app redeployed without the compute-region limit (an A10 shortage in `ap`), so the
last row is their baseline: C = 1 costs `ask` 0.2 s at p50 and 0.34 s at p95.

Small prompts leave the VLM's KV cache room for both, so `ask` loses about 3% in generation and 0.08 s in search (the
embedding and reranker share the GPU). Long documents fill the cache: with Tier B's search contexts (prompts up to
7,355 tokens) two groups in flight hold most of it, `ask`'s requests wait for room, and its p95 generation time is
2.6 times longer at C = 4 and 3.4 times longer at C = 2. Only one long group at a time leaves `ask` its pace.

**C is sized by tokens.** `run.py` keeps C = 4 as the cap and lets an extraction's calls in flight hold at most
`IN_FLIGHT_TOKENS` = 8,192 prompt and reply tokens: C = min(4, 8,192 / (largest prompt estimate + 2,048 reply
tokens)), at least 1. A one-page document (prompts about 1,000 tokens) gets C = 2; a document whose prompts pass about
2,000 tokens, which every search context does, gets C = 1. No real prompt is short enough (682 tokens or fewer) for
C = 3, so the cap of 4 only matters to the eval's `--concurrency` knob. In the worst case that is one call of 8,192 tokens, which
leaves 5,585 of the 13,777 for `ask`, whose call is at most about 4,300 prompt tokens (8,000 characters of passages)
and 1,024 reply tokens. Reserving the whole reply is cautious: a
group's reply is about 600 tokens at p50, so the C = 4 Tier A row above held about 5,000 tokens.

### Tier A, the first runs (current constants: B 5,000, G 8, C 4, 2,048 reply tokens, repair off)

89 documents, 1,226 present fields, 245 absent. "Right": the value equals the label, whatever its status.
"Coverage": verified and right. Misses by their first failing stage.

| Run | Right | Coverage | Verified but wrong | Wrong-field | Misses: extraction / verification | Absent given a value | Copy errors | Evidence boxes |
|---|---|---|---|---|---|---|---|---|
| `a-base`, as Phase 5 left it | 0.949 | 0.639 | 27 | 21 | 62 / 381 | 23 / 245 = 9.4% | 4 / 638 = 0.6% | 783 / 783 |
| `a-fix`, two fixes below | 0.949 | **0.940** | 41 | 21 | 62 / 11 | 24 / 245 = 9.8% | 4 / 987 = 0.4% | 1,151 / 1,153 |

No miss was at the parse or context stage, no prompt passed 4,179 tokens (of 8,192), no reply was cut off, and no
contract check failed.

Two bugs the first run found, both fixed in Phase 5's code:
- **Labels in quotes.** On short lines the model copies the line's label into its quote: `Title: Fenwick …` for the
  line `[p1-b8] Title: Fenwick …`. The verifier matched quotes against the text after the label, so 370 right values
  stayed unverified. It now removes a copied `[id]` and `Label: ` first (`verify._unprefixed`); they are not the
  document's text, so a verified quote is still the document's own words.
- **No confidence at all.** vLLM lists the stop token (`<|im_end|>`) after the reply's tokens, so they never joined up
  to its text and every signal was null. `run._signals` now drops trailing special tokens.

What still misses, all at the extraction stage (the model's answer):
- `letter:recipient.name` (1 of 11 right): the addressee block has no label, and the model answers null.
- `contract:scope_of_services` (6 of 11), `letter:recipient.address` (6 of 11), `annual_report_cover:auditor_name`
  (8 of 11), a sender's name or address taken from the wrong block.
- Absent fields given a value (all 24 verified): `invoice:currency` 8 of 10 (AUD inferred from `$`, verified through
  the enum's `n/a` check), `contract:contract_number` 4 of 5 (the document's title), `contract:payment_frequency` 4 of
  5 (from "monthly service visits"), `registration_form:applicant.phone` 3 of 5 (the emergency phone),
  `contract:term_months` 2 of 2 (the renewal term).
- Right but unverified (7): five cite a line that doesn't hold the value, which is what N1 is for; two are an address
  printed over two blocks, each quote holding half.

Result-schema validity: 32 of 89 documents are `schema_valid: false`, 42 `missing_required_value` issues, nearly all
the 31 documents that leave a non-nullable enum absent by design (Phase 6 step 9).

### Tier B dev, the first run (`b-dev-fix`: both fixes, current constants)

12 documents (two of them scanned twins), 87 present fields, 36 absent. Every document is too long for the `document`
strategy at B = 5,000, so all ran with `search`, two calls each.

| Field | Fields | Right and verified | Misses: parse / context / extraction | Absent given a value |
|---|---|---|---|---|
| Legal | 26 | 26 (1.000) | 0 / 0 / 0 | 0 / 4 |
| Accounting | 24 | 16 (0.667) | 0 / 2 / 6 | 0 / 1 |
| arXiv | 37 | 17 (0.459) | 1 / 11 / 8 | 8 / 31 |
| All | 87 | 59 (0.678) | 1 / 13 / 14 | 8 / 36 |

No verification misses and no copy errors (0 of 67); evidence boxes on the label 52 of 59 (a value cited where it is
printed again, such as a running header). The arXiv absent fields given a value are the dataset, metric and headline
fields that the schema makes null when a paper singles none out (`docs/m3-plan.md`, Phase 2): they measure how well a
description is followed.

- **Context misses (13): search can't reach a page's furniture.** The arXiv id and year sit in the paper's margin
  stamp, which the parser types `Header`. The document view keeps it, but the chunk set leaves headers and footers
  out, so no search returns it (11 of the 13). Search also missed two titles and first authors on page 1.
- **Extraction misses in accounting:** one statement's revenue, expenses and net result came from a commentary table
  in $ billion rather than the statement itself (wrong-field picks), and its equity and cash from other tables.
- **Token estimates were low.** The document text of real papers, Acts and statements measured 0.32 tokens per
  character (0.26 on Tier A) against `TOKENS_PER_CHAR` 0.254, so a context sized at 5,000 tokens reached a 7,355-token
  prompt. With 2,048 tokens kept for the reply that is past 8,192; no reply needed them here (the longest was 1,747).
- Time: 17–49 s per document (two calls of 13 s p50, 35 s p95; replies to eight fields with long quotes run to 1,700
  tokens), plus 44 s in all to embed the twelve chunk sets once.

### Tier B dev: the first page in every search context

Two changes after the first run, both in `extract/context.py`:
- `FRONT_TOKENS` = 1,000: a search context starts with the document's first page, page furniture included, in reading
  order up to 1,000 tokens (it stops at the first line that would pass that, and never passes B); the search hits
  fill the rest of B as before.
- `TOKENS_PER_CHAR` 0.254 → 0.33 and `TABLE_TOKENS_PER_CHAR` → 0.47, from the first run's measured ratios, so a
  context sized at B is about B tokens.

| Run | Token ratio | First page | Right and verified | Misses: parse / context / extraction | Absent given a value | Largest prompt |
|---|---|---|---|---|---|---|
| `b-dev-fix` | 0.254 | off | 59 / 87 (0.678) | 1 / 13 / 14 | 8 / 36 | 7,355 |
| `b-dev-front0` | 0.33 | off | 59 / 87 (0.678) | 1 / 13 / 14 | 11 / 36 | 6,233 |
| `b-dev-front` | 0.33 | 1,000 tokens | **73 / 87 (0.839)** | 1 / 2 / 11 | 15 / 36 | 6,197 |

- The ratio alone changes no field's coverage and brings the largest prompt within the 6,144 tokens left beside a
  2,048-token reply (the largest still passed it by 53 tokens: real text runs 0.32–0.35 tokens per character, tables
  0.44–0.51; vLLM answered, and no reply came near the limit).
- The first page brings 14 fields: the arXiv id (0 → 6 of 7) and year (0 → 5 of 6) from the margin stamp, two titles
  and two first authors, one accounting total. Legal stays 26 of 26.
- Absent fields given a value rise from 11 to 15: all the arXiv `results.*` fields the schema makes null when a paper
  singles none out (main dataset 6 of 6, headline score 4 of 6, main metric 4 of 4), now with the abstract in every
  context. That is the description not being followed, measured again with the stricter prompt below.
- **The `windows` fallback is not built.** It would rerun fields still `not_found` after search over the whole
  document in page windows. After the first page, 4 of 87 present fields end `not_found` (1 parse, 1 context, 2
  extraction), so it could gain at most 3 fields (3.4%), while it would run on every absent field too (36 here) at
  about one call per 5,000 tokens of document (a 125-page Act: 20 or more calls against 2), with each extra call a
  chance to give an absent field a value.

### A lone long request loses its container

Found while setting up the thinking test, on a second dev copy (`lexer-studio-models-dev-think`, same app code). A
request that runs past about 90 s with no other request arriving meanwhile is cut off: the client gets 503 or 502,
and the container shuts down and restores from its snapshot. Measured with one synthetic request (no document text,
`ignore_eos`, so its length is fixed):

| Request | Other traffic | Result |
|---|---|---|
| 3,000 tokens | none | 200 after 60.5 s |
| 7,000 tokens | none | 502 after 97.2 s; the container shut down 11 s later |
| 7,000 tokens | a `/health` request every 15 s | 200 after 140.7 s |

The app's `scaledown_window` is 60 s and `exit_grace_period` is 0 (Modal's default): Modal counts a container that
has received no new request for 60 s as idle, whatever it is still serving, and stops it at once (Modal's servers
guide: a container being scaled down finishes in-flight requests only for `exit_grace_period`).

Production is not exposed: it runs managed (`compose.yaml`), and the supervisor sends `/health` every 30 s while the
server is wanted, that is while an index or enhancement job is queued or running and for 5 minutes after each
search or ask (docs/model-server.md). Phase 7 counts extract jobs in `model_server.busy` too, so an extraction's
lone 120 s call has the same keep-alive. What is exposed is an unmanaged server with nothing else calling it, as
these measurements were: the eval runs from here on send the same `/health` request every 15 s. The app is not
changed: a longer `scaledown_window` would keep every released container 2 minutes longer, for a case production
doesn't have.

### Strategy: `document` against `search` (step 2)

`a-search` forces the search strategy on all 89 Tier A documents, which all fit B (`a-front`: 88 `document`, 1
`search`). Every one of them is shorter than B, so the first page and the hits bring back the whole document: the
prompts are the same, token for token (164,839 prompt tokens in both runs), and so are the answers (1,155 against
1,156 fields right and verified; one field flips). Search only adds time: 1,858 s against 1,289 s for the 89
documents, about 6 s a document for the field queries. `document` stays for a document that fits B; it needs no
chunk set. The `windows` fallback is not built (Tier B section above).

### G: groups of 4, 8 and 16 fields (step 3)

Tier A, all 89 documents (1,226 present fields, 245 absent), C = 4, everything else as `a-front`:

| G | Calls | Prompt tokens | Covered | Right | Absent given a value | Seconds, 89 documents | Group call p50 / p95 | Largest reply |
|---|---|---|---|---|---|---|---|---|
| 4 (`a-g4`) | 420 | 271,969 | 1,157 | 1,159 | 30 | 869 | 6.44 / 10.82 s | 701 |
| **8** (`a-front`) | 232 | 164,839 | 1,156 | 1,166 | 23 | 1,289 | 11.91 / 16.87 s | 1,000 |
| 16 (`a-g16`) | 144 | 115,478 | 1,132 | 1,155 | 23 | 2,201 | 20.16 / 31.43 s | 1,704 |

On Tier B dev (26 documents) G = 4 covers 206 of 237 against 202 at G = 8, with 94 calls against 52 and the same
time (about 500 s).

G = 8 stays. G = 4 is as accurate (its 1 and 4 more fields covered are within the few fields that flip from run to
run), gives 7 more absent fields a value on Tier A, and costs 1.8 times the calls and 1.65 times the prompt tokens.
It is faster only because a one-page document's four groups run side by side, which the token-sized C (2 for such a
document) takes away. G = 16 covers 24 fewer fields (invoice buyers and annual report covers lose most), takes 1.7
times as long, and its replies reach 1,704 tokens.

**Reply tokens and the timeout.** At G = 8 no reply was cut off in any run; the longest was 1,000 tokens on Tier A
and 1,747 on Tier B dev, so `REPLY_TOKENS` stays 2,048. A full 2,048-token reply at the slowest rate measured with
C = 1 (22.9 tokens/s, `ask` table above) takes 89 s, so `TIMEOUT_S` stays 120 s. Group calls took 16.9 s at p95 on
Tier A and 22.9 s on Tier B dev.

### B: 2,500 against 5,000 tokens (step 1)

Tier B dev, 26 documents, with the first page in every search context:

| B | Covered of 237 | Missed by the context | Prompt tokens | Largest prompt | Seconds |
|---|---|---|---|---|---|
| 2,500 (`b-dev-b2500`) | 199 | 6 | 92,345 | 3,436 | 504 |
| **5,000** (`b-dev-front`) | 202 | 2 | 140,170 | 6,197 | about 500 |

Half the budget saves a third of the prompt tokens but no time (the reply is most of a call), and the context
misses 4 more fields (legal amendment dates, arXiv author email and dataset, an accounting entity name and
headcount); accounting gains 3 fields it read better from a shorter context. B stays 5,000, the most an 8,192-token
model length allows after the reply and the prompt's other parts. `SEARCH_HITS` (10 a field) was not varied: at
B = 5,000 the context misses 2 of 237 fields, so the hits are not what limits it.

### Thinking (step 7)

Letters cover least on Tier A (103 of 124 present fields). They ran on a second dev app with the reasoning parser
on, a 12,288-token model length, 8,000 reply tokens, a 400 s timeout and the health pings above, with and without
`enable_thinking`:

| Letters, 11 documents, 22 group calls | Calls cut off at 8,000 tokens | Covered | Group call p50 / p95 |
|---|---|---|---|
| thinking off | 0 | 102 of 124 | 8.84 / 12.52 s |
| thinking on | 20 | 9 of 124 | 175.86 / 198.94 s |

An earlier attempt at 4,096 reply tokens had all 49 of its calls cut off. Qwen3.5-4B reasons past 8,000 tokens on a
group of eight fields and rarely reaches the answer, at 20 times the time. Thinking stays off (`models.chat` sends
`enable_thinking` false); it can't run inside `MAX_MODEL_LEN` or `TIMEOUT_S`.

### The instruction

`v1` tells the model what a document line looks like (an id, then a label, then the text; quote the text only) and
to give a value only when the document states it, not one inferred from other text, symbols or common knowledge.

| Instruction | Tier A covered | Absent given a value | High and wrong | Tier B dev covered | Absent given a value | High and wrong |
|---|---|---|---|---|---|---|
| first (`a-front`, `b-dev-front`) | 1,156 of 1,226 | 23 of 245 | 22 | 202 of 237 | 23 of 79 | 20 |
| `v1` (`a-v1`, `b-dev-v1`) | 1,147 | 17 | 18 | 201 | 19 | 17 |

"High and wrong" counts present fields the rule calls `high` with a wrong value. With the draft per-type cuts of the
next section applied to both tiers together, the first instruction keeps 436 fields `high` with 4 wrong (absent
fields given a value counted as wrong) and `v1` keeps 466 with 3 wrong.

`v1` is the instruction. It gives fewer values to absent fields on both tiers (10 fewer together) and more fields
reach `high` with fewer wrong, for 10 fewer covered; the losses are mostly letters' recipient (address 7 to 3 of
11, name 2 to 0), where the model now leaves a value it isn't sure of empty. Its prompt is 51 tokens longer.

### The repair pass (step 5)

One extra call per unverified field, with a note saying which check failed and the cited line. Measured with `v1`
on both tiers (`a-final` against `a-v1`, `b-dev-final` against `b-dev-v1`; the final runs also carry the
token-sized C):

| | Fields repaired (now verified) | Right | Covered gained | Repair calls | Repair seconds, all documents |
|---|---|---|---|---|---|
| Tier A, 89 documents | 5 | 5 | 5 of 1,226 | 11 | 28 |
| Tier B dev, 26 documents | 5 present, 1 absent | 2 | 2 of 237 | 16 | 62 |

With the first instruction Tier A repaired 7, all right (`a-repair`, 12 calls, 33 s).

Repair stays off (`REPAIR = False`). On Tier A it gains a little: purchase-order buyers and annual-report trading
names, all right. On Tier B 3 of its 5 present fields come out wrong, and all three are invoice addresses printed
over two blocks: told that the quote does not hold the address, the model shortens the address to the one line it
quotes, and the shortened value verifies. That turns a right but unverified value into a wrong verified one, which
is the error verification is there to stop; it also gave a value to an arXiv `results.*` field the rules leave null.
Together the repaired fields are right 7 times in 11 (0.64), against 0.96 for first-pass verified values (1,349 of
1,405 present fields on both tiers). The addresses are better served by checking a value against two adjacent
blocks, which would verify them without asking the model again (a candidate after M3, not built).

### Confidence (step 6, D7)

Both signals separate right from wrong verified values, and their product does best on both tiers, so neither is
rejected and `extract_confidence` stays the product (AUROC over verified present fields, final runs):

| | Product | Block or row choice | Value tokens |
|---|---|---|---|
| Tier A (`a-final`, 1,191 fields) | 0.858 | 0.678 | 0.853 |
| Tier B dev (`b-dev-final`, 224 fields) | 0.816 | 0.714 | 0.808 |

Right/wrong by `extract_confidence` band and type, verified present fields of both final runs together:

| Type | < 0.5 | 0.5–0.8 | 0.8–0.9 | 0.9–0.95 | 0.95–0.99 | ≥ 0.99 |
|---|---|---|---|---|---|---|
| string | 11/6 | 92/22 | 61/5 | 59/4 | 168/2 | 264/3 |
| number | 8/3 | 23/3 | 6/1 | 14/0 | 81/0 | 103/1 |
| date | 1/1 | 20/2 | 4/0 | 10/0 | 42/0 | 111/1 |
| enum | 3/1 | 8/1 | 10/0 | 8/1 | 25/0 | 102/0 |
| integer | 0/0 | 1/0 | 0/0 | 2/0 | 4/0 | 58/0 |
| boolean | 1/0 | 13/1 | 4/1 | 5/0 | 13/0 | 21/0 |
| all | 24/11 | 157/29 | 85/7 | 98/5 | 333/2 | 659/5 |

The score is not a probability of being right: strings at 0.5–0.8 are right 81% of the time, at ≥ 0.99 99%, and
most bands hold too few wrong values to say more. Studio shows it as an extraction confidence score (D7).

**Per-type thresholds.** `TYPE_THRESHOLDS` takes, per type, the lowest cut (of 0.5, 0.7, 0.8, 0.9, 0.95, 0.98,
0.99) that leaves at most 2% of the fields the rules call `high` wrong, an absent field given a value counting as
wrong. Both final runs together:

| Type | Rule-`high` right/wrong, no cut | Cut | Kept `high` right/wrong |
|---|---|---|---|
| date | 80/2 | 0.5 | 79/1 |
| enum | 59/3 | 0.9 | 49/0 |
| number | 150/10 | 0.9 | 121/1 |
| string | 289/22 | 0.95 | 190/1 |
| integer | 34/0 | none | 34/0 |
| boolean | 1/0 | none | 1/0 |
| all | 613/37 (5.7% wrong) | | 474/3 (0.6% wrong) |

The cuts move 139 right and 34 wrong fields from `high` to `low`. They rest on few wrong fields (2 to 22 a type);
the holdout below checks them on documents they were not chosen on. Booleans rarely reach `high` at all: a yes/no
answered from prose has `value_check: "n/a"`, which the rules keep `low`.

### Result-schema validity (step 9)

Apart from accuracy: of Tier A's 89 final results, 53 are `schema_valid`, 18 are invalid only because a value the
labels call absent is required and non-nullable in its schema (by design), and 18 also miss a present required
value (letters' recipient name 9 times and address 7 times lead; the model leaves the recipient empty). Every issue
is `missing_required_value`; no result breaks a type or an enum. Tier B dev: 25 of 26 valid; the other misses an
arXiv id.

### Time per document by page count (step 8)

Seconds per document with the final constants (C sized by tokens, repair off), Tier B holdout and Tier A; the
search strategy's chunk set is built before the clock starts (11 holdout documents, 42 s in all, 10.5 s at most):

| Pages | Documents | p50 | p95 |
|---|---|---|---|
| 1 (Tier A, `a-final`, repair on: 0.3 s a document) | 88 | 15.1 s | 20.6 s |
| 1 (Tier B holdout) | 11 | 12.1 s | 17.9 s |
| 2–10 | 4 | 21.3 s | 31.2 s |
| 11–50 | 5 | 34.2 s | 37.4 s |
| 51–150 | 5 | 53.7 s | 63.2 s |
| more than 150 (Tier B dev, `b-dev-final`) | 1 | 61.7 s | |

Calls are about 11 s at p50 (most of it the reply), so a document's time is its groups' calls in turn: one page
reads in two calls at once, a search document's groups one at a time. One at a time is the price of `ask`'s
latency: at C = 4, `b-dev-v1` took 19.1 s at p50 for 11–50 pages and 29.1 s for 51–150 against 33.9 s and 38.3 s
in `b-dev-final`.

## Tier B holdout, once (2026-12-06)

`b-holdout`: 25 documents, 230 present fields, 76 absent, with every constant as fixed above (`v1`, G 8, B 5,000,
C sized by tokens, repair off, the per-type thresholds). Against Tier B dev with the same code (`b-dev-final`,
covered without the repaired fields):

| | Covered | Absent given a value | `high` right/wrong | `low` verified right/wrong | Schema-valid |
|---|---|---|---|---|---|
| Tier B dev | 201 of 237 (0.848) | 20 of 79 | not cut then | | 25 of 26 |
| Tier B holdout | 188 of 230 (0.817) | 25 of 76 | 61 / 0 | 127 / 12 | 20 of 25 |

By kind on the holdout: accounting 34 of 37, legal 16 of 17, arXiv 23 of 30, invoices 115 of 146.

- **`high` held.** No field the thresholds kept `high` was wrong, and no absent field given a value was `high`.
- **Most misses are the parser's.** 19 of the 42 misses never reached extraction: in four invoices of one issuer
  (two of them the same document, born-digital and scanned) the parse holds no text for the totals box (currency,
  subtotal, GST, total), 17 fields, which also makes four results schema-invalid. That is a parse fix (M2), not an
  extraction one; without the parse misses the holdout covers 188 of 211 (0.891).
- **Absent fields given a value: 25 of 76.** 13 are arXiv `results.*` and author fields the labelling rules leave
  null though the paper prints a value (accepted, as on dev), 6 invoice numbers the labels leave absent, 4 invoice
  addresses, a buyer name and a legal register id; 21 are verified, none `high`.
- The rest are extraction (18), verification (4) and context (1) misses, as on dev: long strings and scans cover least (0.67 and
  0.68).

## Backend trial: 13 invoice photos (Phase 8, 2026-12-07)

`eval_extract.py --try` on 13 phone photos of real supplier invoices (the user's own, kept outside the repository):
three issuers, 11 of them from one supplier, all one page, 675×1200 pixels (three 900×1200 or 1200×900). A 16-leaf
invoice schema; every constant as fixed in Phase 6, on the dev model server. The truth was labelled from the photos
alone, blind to every system's output; 2 fields a crease hides are left out, so 206 fields are scored (171 printed,
35 absent). Scoring: money to the cent, dates in any form, ABN and phone by digits, other strings by words. A hosted
extraction service (its agentic tier, its own parse, the same schema) ran on the same photos for comparison.

| | Right | Wrong | Missed | Absent given a value | Right rate |
|---|---|---|---|---|---|
| Lexer Studio, `result` (verified values only) | 124 | 44 | 37 | 1 | 0.60 |
| Lexer Studio, every value returned | 131 | 46 | 28 | 1 | 0.64 |
| hosted service | 190 | 11 | 3 | 2 | 0.92 |

Right by field (of 13 documents; of 12 for invoice date and number, which a crease hides on one):

| Field | Lexer Studio `result` | hosted |  | Field | Lexer Studio `result` | hosted |
|---|---|---|---|---|---|---|
| invoice number | 9 | 12 |  | seller phone | 7 | 9 |
| invoice date | 10 | 12 |  | buyer name | 5 | 13 |
| due date | 13 | 13 |  | buyer address | 1 | 13 |
| PO number | 13 | 12 |  | buyer customer number | 13 | 13 |
| payment terms | 11 | 13 |  | subtotal | 6 | 12 |
| seller name | 8 | 12 |  | GST | 3 | 12 |
| seller ABN | 5 | 10 |  | total | 10 | 13 |
| seller address | 2 | 8 |  | amount due | 8 | 13 |

Time per document: Lexer Studio 20.9 s mean (parse and extraction), the service 16.1 s (upload and extraction).

- **`high` did not hold on photos.** 15 fields came back `high`: 11 right, 4 wrong (three amounts due given the
  subtotal, one ABN with a misread digit). On the Tier B holdout it was 61 / 0. A wrong value is `verified` when
  its quote is on the page, and on these photos the wrong number usually is. Fixed: an image upload is never
  `high` ("`high` on image uploads" below).
- **Parse, 26 of the 37 misses.** Two photos parse to one empty figure covering the page: the layout model takes the
  photographed sheet for a picture, and the text OCR read inside it never reaches a block. Every field of both is
  lost. A fix (a figure region that is the page itself gives its text back) is on a branch and not measured here.
- **The totals box.** GST is right on 3 of 13, the subtotal on 6. The parse gives the box as separate one-line
  blocks, labels in one column and amounts in another about 35 blocks later in reading order, or as one Key Value
  block holding all the labels and then all the amounts. The model then takes a line item's GST or amount, which
  verifies because it is printed.
- **Reading small photos.** OCR misreads ABN digits and address words (seller ABN 5 of 13, seller address 2), splits
  the buyer's name at a dash and puts address lines out of order (buyer address 1 of 13).
- **Verification.** 7 right values are `unverified` (left out of `result`) because the quote runs across two blocks.

**Tried and reverted: same-row grouping.** Short blocks (80 characters or fewer) sharing a visual row were put next
to each other in the extraction context, left to right, on the same parses as the run above. Runs are deterministic
(a repeat matched field for field). Anchoring a row on its top box: 9 fields fixed, 5 broken, but rows came out of
order where smaller note lines sat between label and amount heights. Linking mutual nearest neighbours on a row: 9
fixed, 8 broken (invoice date, number and PO among them), net +1 of 206. Not worth the code; reverted.

What separates the two systems here is reading the image, not the extraction prompt: the parse of photos (the
page-sized figure, the totals box) and OCR quality on small photos. Testing on these photos is paused (2026-12-08);
the reference vendor was not run on them.

### `high` on image uploads (2026-12-08)

`high` fields whose evidence came from OCR, scored from the saved runs with the per-type thresholds applied (no new
model calls):

| | `high` right / wrong |
|---|---|
| Tier A scans (`a-final`) | 51 / 0 |
| Tier B dev scans (`b-dev-final`) | 12 / 0 |
| Tier B holdout scans | 6 / 0 |
| The 13 invoice photos | 11 / 4 |

Capping every OCR field at `low` would cost the scans' 69 right `high` fields for the photos' 4 wrong ones. The
parse does not tell the two apart: the wrong photo fields cite blocks of parse confidence 0.91 and up (median
0.98), above the right ones' median of 0.81, and the photos' page OCR scores (0.97 to 0.98) sit within the scans'
(0.93 and up).
Three of the four quote the printed number correctly and give it to the wrong field. What does separate them is the
upload: every golden input is a PDF, the photos are JPEGs. So a document uploaded as an image (PNG, JPEG or TIFF) is
never `high` (`verify_field(image=...)`, from the document's content type), its `weakest` is `parse`, and
`EXTRACTOR_VERSION` is 2. On the saved runs: the photos' 4 wrong `high` fields and their 11 right ones become `low`;
Tier A and Tier B do not change. A photo saved inside a PDF (a phone scanner app) is not caught, and a clean
screenshot loses `high` too.

### Through the API (2026-12-08)

curl against a local API, an all-kinds worker parsing on the Mac and a model-bound worker (`--kinds
index,extract`), as `compose.yaml` runs them, on a fresh database and the dev model server. Documents: Tier A
invoice, contract, letter, registration form and a scanned twin, each with its golden schema; a 130-page 10-K for the
long parse; a corrupt PDF.

| Check | Result |
|---|---|
| Happy path: `POST /v1/extract` 202, job, `GET /v1/extractions/{id}`, the document's list | Pass. The invoice: 18 s, 3 calls, 16 verified and 2 `not_found` (the 2 golden-absent fields); 14 of 16 values match the golden, the other 2 are address formatting. The response has every field SPEC names. |
| Invalid schema; array schema (root and nested) | Pass. 400 `invalid_schema` with a JSON pointer and 400 `unsupported_schema`, from validate-schema and from extract; no row or job. |
| Other bad requests | Pass. Malformed JSON or a duplicate key: 400. No schema, both ids, or instructions over 2,000 characters: 422. Unknown document: 404. No key: 401. |
| A preliminary result pinned | Pass. 409 `not_final` (the 10-K, during its `vlm` stage). |
| A failed parse | Pass. The extraction fails with `parse_failed` within 2 s of the parse failing. |
| Model server down | Pass. Retries at +0, +30 and +120 s, then `model_server_unavailable` on the job and the extraction. |
| A group cut off (`REPLY_TOKENS` 64) | Every group was cut off, and the extraction was `partial` with every field `error` / `truncated`. That only some groups fail while the others are kept is shown by the unit tests (`invalid_reply`, same path). |
| A request during the first parse | Pass. It runs 5 ms after the parse finishes, on the final result (also for the 10-K: 141 s). |
| An extraction during a long parse | Pass. The model-bound worker takes it (4.4 s) while the other parses the 10-K. |
| Reuse: done, queued, running; another schema; `force` | Pass. 200 with the same extraction and `reused: true`; 202 with a new one for another schema or `force`. |
| `stale` after a re-parse | Pass. Old extractions read `stale: true`; the same request makes a new one on the new result. |
| Deletion | Pass. 404 at once; after the janitor, the extraction rows and their stored files are gone. An empty document folder stays on disk. |
| Logs | Pass. No field value or property name in any log. |

Found and fixed: the last attempt against a model server that stays down logged "retrying in 120s" before the job
failed (`extract/job.py`). Left as they are: a retrying extraction reads `queued` with the last error and gives no
next-attempt time; the failure message names the model server's endpoint (`/v1/chat/completions: ConnectError`), as
the index and ask errors do.

## Replies cut off (2026-12-23)

A three-page equity research report came back `partial`: two of its three field groups failed with "The model's reply
was cut off at 2048 tokens", though each answer needs under 1,500. The prompts were sized by guess, 0.33 tokens per
character (0.47 in tables). Figures, dates and codes take more: the report was guessed at 4,941 tokens and holds 6,870,
so its prompts left the reply less than the 2,048 tokens it was promised. Over 445 prompts logged in earlier runs the
guess was off by -21% to +21% (p5, p95), at worst -46%.

- **Counted, not guessed.** The VLM's own server counts the tokens (`/tokenize`, `gpu/models.py`) and gives the
  longest prompt and reply it takes. No ratio and no model length is left in the code.
- **A group cut off is asked again** for half its fields at a time, down to one, with the same context. Only a field
  whose own answer is longer than a whole reply is an error.
- **A list cut off** keeps the items its reply holds whole, and the model is asked for the others with the same
  document before it. The list is then marked `truncated`, which Studio shows, as the model may end it early (below).
- The job's budget allows three calls per group, one and its two halves.
- A model's description of a figure no longer counts in the first page's share of a search context: on this report one
  took 712 of its 1,000 tokens and left the headline out.

Measured on a dev copy of the model server (A10):

| Check | Result |
|---|---|
| Counted against used, every call of the report | Equal in 10 of 10 prompts |
| The report again | No reply cut off, `succeeded`. The 74 values read before are unchanged; the 16 that had failed are answered, and the `guidance` list, unread before, has 5 items |
| Tier B dev, same parses, before and after | 207 and 205 of 237 right, 16 and 15 verified but wrong. 14 answers differ, 9 of them for fields the document doesn't give |
| Tier B dev, 8 documents with lists, before and after | Equal: 43 of 61 items matched, 57 of 100 cells right. No reply was cut off |
| The same 8 with list replies held to 400 tokens instead of 3,072 | 4 lists read from text: one whole, three short (9 of 11, 2 of 4 and 2 of 12 items). Before, a list cut off had none |
| Largest prompt and full reply | Before: 6,248 + 2,048 tokens, past the 8,192 limit. After: 5,795 + 2,048 |

Tried for lists and dropped: reading each half of the document's lines on its own. Away from the rest of the document,
the model filled a list of company guidance with rows of loss tables, each with a true quote, so marked verified.

## Quotes cut at their limit (2026-12-24)

The same report's `guidance` list had 5 items, all in one sentence, and 7 of its values came back `unverified`, so null
in the result. A quote holds at most 120 characters in a list read from text (200 for a field). The model quotes the
sentence from its start, so every quote ended before the second item's figures, and the check read only the quote.

A quote with no room left for its line's next word was cut by the limit, and is now read on to the end of that line
(`extract/verify.py`). A quote that ended by itself is still all the evidence there is. The length alone doesn't tell:
a reply often stops a few characters early, when no token fits the room left.

Every stored reply of the earlier Tier A and Tier B runs, checked again with the old and the new code (18,695 values):

| | Before | After |
|---|---|---|
| Right values `unverified` | 142 | 103 |
| Wrong values `unverified`, and values of absent fields | 86 and 77 | 86 and 77 |
| Wrong values `verified`, and values of absent fields | 643 and 414 | 643 and 414 |

The 39 that changed are all right: names, addresses and numbers of parties printed in one long line. On the report, the
7 values are `verified`. Its `valuation_rationale` is still `unverified`: the model summed it up in its own words.
