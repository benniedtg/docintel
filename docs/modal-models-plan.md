# Plan: the model server on Modal

Status: approved 2026-11-25 (G1–G10 as recommended); all phases done the same day (SPEC rev 3.8; the spike; the
service, with GPU snapshots, so Phase 5 too; the supervisor on Modal; the VPS on Modal; RunPod removed; numbers in
`docs/model-server.md` §3–4 and `docs/m2c-eval.md`, "On the host, Modal"). G5 and G6 are decided below. Left to
the user: deleting the RunPod volume and pods, revoking its API keys and SSH key, and removing `secrets/` and
`.env.before-modal` on the VPS.

All GPU-provider code is in `backend/lexer_studio/gpu/` since Phase 3: the two Modal apps (`parse_app.py`,
`models_app.py`), their clients (`remote.py`, `models.py`), the parse server (`parse_service.py`), the managed-mode
code (`model_server.py`, `model_supervisor.py`; `runpod.py` until Phase 7) and `contract.py`, which holds the app,
class and file names both sides of a call use. `tests/test_gpu_contract.py` checks that they agree.

**Why:** since 2026-11-23 the VPS parses on Modal (`backend/lexer_studio/gpu/parse_app.py`, app `lexer-studio-parse`), and the model
server (embedding, reranker, VLM) still runs on RunPod. The user wants one GPU vendor for both. This plan moves the
model server to Modal and then removes RunPod.

Each phase is self-contained: a fresh session can run it from this file alone.

## What is there today

- **Model server:** three vLLM 0.32.0 processes on one RunPod pod (RTX A5000, 24 GB). Embedding gets 0.2 of GPU
  memory, the reranker 0.2 and the VLM 0.5; they listen on `127.0.0.1:18001–18003`
  (`scripts/model_server.sh`). The environment and weights live on a network volume in EU-RO-1.
- **Reaching it:** over an SSH tunnel that the supervisor holds (`lexer_studio/gpu/model_supervisor.py`). The pod's host key
  is pinned, and requests carry vLLM's `--api-key`. `lexer_studio/gpu/models.py` sends `Authorization: Bearer
  <LEXER_STUDIO_MODEL_API_KEY>` to three URLs, one per model; each call has its own path (`/v1/embeddings`,
  `/v1/rerank`, `/v1/chat/completions`).
- **Managed mode** (`docs/model-server.md`, "RunPod, until 2026-11-25"):
  - `model_server.py` keeps the state (`down`, `starting`, `ready`, `stopping`, `failed`) and the demand.
  - The supervisor creates the pod on demand and deletes it after 5 idle minutes. The pod's watchdog deletes it
    when the supervisor's heartbeat stops.
  - While it starts, search and ask answer `503 model_server_starting`, and index jobs wait.
- **Measured** (`docs/model-server.md`, "Measured"):
  - a managed start takes 252–497 s;
  - on the VPS, search p95 is 2.16 s against the 1 s target, because the VPS is in Australia and the pod in
    Romania, about 270 ms apart (`docs/vps-rag-plan.md`, Phase 4);
  - ask p95 is 6.13 s.
- **On Modal already:** the parse service uses A10 then L40S GPUs, baked-in weights, GPU memory snapshots, and a
  one-minute idle window. The VPS worker holds a Modal token made for it alone.

## Facts gathered on 2026-11-25

From the installed SDK (`modal` 1.6.4, `backend/.venv`) and Modal's docs, fetched that day:

- **Servers:** `@app.server(...)` runs an HTTP server started in `@modal.enter()`, on one `port`. Its parameters
  include:
  - `gpu` (a list is a fallback order);
  - `scaledown_window`, `min_containers`, `startup_timeout`;
  - `unauthenticated` (False by default, so proxy auth is required);
  - `routing_region` (`us-east` by default) and `compute_region`;
  - `enable_memory_snapshot` and `experimental_options`.

  Modal's vLLM example uses it. It keeps weights and vLLM's compile cache on Volumes, and recommends GPU memory
  snapshots, or eager mode, for services that scale from zero.
- **With no container running,** the example says requests "will be rejected with a 503". The docs don't say
  whether such a request also starts a container: Phase 2 finds out.
- **Proxy auth:** a request carries `Modal-Key` and `Modal-Secret`, or one `Authorization: Bearer
  <TokenID>.<TokenSecret>` header. Without them it gets `401`. Tokens are made in the dashboard or with
  `modal workspace proxy-tokens`.
- **Autoscaler at run time:** `autoscaler.update(min_containers=…)` changes it until the next deploy, and
  `autoscaler.settings()` reads it. No API says whether a container is running.
- **Web requests** may run 150 s before a redirect.
- **URLs** are `https://<workspace>--<label>.modal.run`, made from the workspace, app and function names.
- **Regions:**
  - `compute_region` names include `us`, `eu`, `ap`, `ap-melbourne` and `au`. Pinning one multiplies the price
    by 1.15× (broad) to 1.75× (narrow), on every plan.
  - `routing_region`, the ingress: the region-selection page lists `us-east`, `us-west`, `eu-west` and `ap-south`
    (Mumbai), fixed at the first deploy, with inputs and outputs over 2 MiB going through `us-east` storage. The
    servers page also lists `ca-central` and `ap-southeast-2` (Sydney), and Phase 2 used Sydney.
- **CUDA:** Modal's hosts run driver 610.57.04 with CUDA 13.3, so vLLM 0.32.0's CUDA 13 wheel runs.
- **Prices:**

  | Resource | Per second | Per hour (computed) |
  |---|---|---|
  | T4 | $0.000164 | about $0.59 |
  | L4 | $0.000222 | about $0.80 |
  | A10 | $0.000306 | about $1.10 |
  | L40S | $0.000542 | about $1.95 |
  | CPU core | $0.0000131 | about $0.047 |
  | GiB of memory | $0.00000222 | about $0.008 |

  The Starter plan includes $30 of compute a month, shared with parsing.

## Decisions (for approval)

| # | Question | Recommendation |
|---|---|---|
| G1 | Which Modal app | A new app, `lexer-studio-models` (`backend/lexer_studio/gpu/models_app.py`), in the same workspace as `lexer-studio-parse`. Deploying one doesn't restart or re-snapshot the other, and their pins (Docling, PyTorch; vLLM) stay apart |
| G2 | Container shape | One `@app.server` container with one GPU, running the three vLLM processes as `model_server.sh start` does: the same version, model revisions, flags and memory shares. nginx on the server's port sends each path to its process, with its access log off. The three URL settings name the same Modal URL, and `models.py` doesn't change |
| G3 | GPU | `["A10", "L40S"]`, as parsing uses. The three models took 21,078 of 24,564 MiB on a 24 GB card (2026-11-17), so an A10's 24 GB should hold them; Phase 2 checks |
| G4 | Authentication | Modal proxy auth, which servers require by default. `LEXER_STUDIO_MODEL_API_KEY` holds a proxy token as `<id>.<secret>`; `models.py` already sends it as `Authorization: Bearer`. vLLM's `--api-key` goes: only Modal's proxy reaches the port. The VPS and the Mac each get a token of their own, so either can be revoked alone |
| G5 | Starting and stopping | The supervisor and managed mode stay as they are: states, demand, `wanted()`, `503 model_server_starting` with `eta_s`, index jobs waiting. What goes: RunPod, SSH, the tunnel, the pinned host key, `model_server.sh` and the pod watchdog. **If a request starts a container** (Phase 2 checks), the supervisor sends a keep-alive request every 30 s while the server is wanted, and Modal's `scaledown_window` (60 s) stops the container after the requests stop. A supervisor that dies stops sending, so nothing keeps billing and no watchdog is needed. **If it doesn't,** the supervisor sets `min_containers` to 1 and back to 0. A scheduled Modal function then acts as the watchdog: every 2 minutes it sets 0 when the supervisor's heartbeat, in a Modal Dict, is older than 7 minutes. **Decided (Phase 2):** keep-alive requests. A request starts a container (answered `503` until it's ready), and the container stopped by itself 67–73 s after the last request |
| G6 | Region | Decided by Phase 2's measurements from the VPS. Unpinned is the default (no multiplier). Pin `compute_region="au"` with `routing_region="ap-south"` only if it brings search p95 on the VPS clearly nearer 1 s, since the multiplier applies to the whole container. Modal has no ingress in Australia, so the gain isn't certain. **Decided (Phase 2):** `routing_region="ap-southeast-2"` (Sydney, listed on Modal's servers page) with `compute_region="ap"` (×1.15). From the VPS, embed + rerank p95 was 0.56–0.64 s, against 1.00–1.83 s through `us-east`. `au` had no A10 or L40S capacity |
| G7 | Start time | Weights and the Python environment are baked into the image, and Hugging Face is offline at run time, as in the parse image. vLLM's compile cache goes on a Modal Volume. GPU memory snapshots are tried after (Phase 5), and kept only if they start faster and give the same results. **Done in Phase 3:** kept. Restored starts are ready 19–29 s after the first request, and the eval numbers match a baseline without snapshots |
| G8 | Privacy | The rule doesn't change: open-weight models on a GPU we rent, and no hosted model API. TLS now ends at Modal's proxy instead of SSH ending inside the pod. Modal already receives every document for parsing. vLLM and nginx log no requests. Phase 2 reads Modal's security and retention pages on HTTP request bodies, for SPEC §3's deletion rule ("hosted model providers follow their documented retention") |
| G9 | RunPod | It keeps working until the VPS runs on Modal and passes Phase 6. Then one change removes it from code, compose, settings and docs. Deleting the RunPod network volume and revoking the RunPod API keys and SSH key are the user's steps |
| G10 | SPEC | Rev 3.8: §3 (the model server on Modal, managed mode without pods), §6 (deployment row), §9 (where the latency targets are measured) and §11 item 7 (the model server's host) |

## Costs (prices of 2026-11-25)

- **Per hour:** a Modal container with an A10, 4 cores and 32 GiB costs about $1.55/h, or $1.78–2.71/h with a
  pinned region: $1.78/h with the `ap` compute region chosen in Phase 2. RunPod's A5000 costs $0.27/h, plus $2.10 a month for the network volume.
- **Per use:** a session of use is a cold start, the 5 idle minutes, then the one-minute scale-down. On Modal that
  is about $0.18–0.23 unpinned, if a start takes 1–3 minutes. Phase 2 measured 4.5–9 minutes, which made it
  about $0.30–0.45 in `ap`. With snapshots (Phase 3), a restored start takes about 20–30 s, so a session costs
  about $0.19 in `ap`; the first start after a deploy, and on a host without a snapshot, takes 5–12 minutes. On
  RunPod it is about $0.04–0.06 (a 4–8 minute start).
- **Always on:** about $1,130 a month unpinned on Modal, against about $200 on RunPod.
- **Summary:** a Modal container costs 6–10× more per hour, but bills only while there's demand. Light use stays within a
  few dollars a month; heavy use is where the difference shows.
- **Later, if cost matters:** split the VLM into a container of its own. Search alone would then run on an L4.
  This isn't in this plan.

## Phase 1: SPEC rev 3.8 (approval gate)

Write G1–G10 into SPEC.md (G10 lists the sections). The region and the keep-alive method stay "decided in Phase
2". No code.

**Verification:** `grep -n "rev 3.8" SPEC.md` finds the rev note, and the user's approval is in its rev line.

## Phase 2: a spike on Modal

A throwaway app, `docintel-models-spike`, built from the same image recipe as Phase 3. No Lexer Studio code changes.

**What to measure:**
1. **Start:**
   - Does a request with no container running start one? What does it answer meanwhile (`503`, or does it wait)?
   - The time from the first request until `models-check` passes, cold, on an A10. Record each model's start.
2. **Fit:** GPU memory with the three models on the A10, and the image's size.
3. **Auth:** proxy auth with `Authorization: Bearer <id>.<secret>`; `401` without it.
4. **Correctness:** `lexer-studio models-check`, then `tools/eval_search.py` and `tools/eval_ask.py` on the handbook
   with all three URLs set to the spike's URL. Compare with the RunPod numbers in `docs/m2c-eval.md`.
5. **Latency from the VPS** (`docker compose exec api …`, numbers only), search p50 and p95 on the haystack index.
   Measure from the Mac too, with three apps, because `routing_region` is fixed at the first deploy:
   - unpinned;
   - `compute_region="au"` with `routing_region="ap-south"`;
   - `compute_region="us-west"` with `routing_region="us-west"`.
6. **Retention:** what Modal's security and privacy docs say about HTTP request bodies to servers, and their logs.

**Where it runs:** a script deploys each app, runs the checks, and stops it with `modal app stop`. It confirms
`modal app list` shows nothing running, and leaves nothing waiting on a question.

**Verification:** every item has a number or an answer in `docs/model-server.md` (a new "Modal" section). G5's
keep-alive method and G6's region are recorded as decided.

**Anti-pattern guards:**
- no `--enable-log-requests`;
- no document text in output;
- no new model or vLLM version.

## Phase 3: the service

**Done 2026-11-25,** with Phase 5's snapshots folded in (`docs/model-server.md` §4). `@modal.enter(snap=True)`
starts the processes, warms them up and puts them to sleep; `@modal.enter(snap=False)` wakes them and starts nginx.
`models-check` passed on every start, and nothing was running after the measurements.

**What to do:**
- `backend/lexer_studio/gpu/models_app.py`, app `lexer-studio-models`, as G2–G4, G6 and G7 say.
  - The image installs `vllm==0.32.0` and nginx.
  - It bakes the three models at their pinned revisions and the reranker's score template. Take these from
    `scripts/model_server.sh` until Phase 7 moves the pins into this file.
  - `@modal.enter()` starts the three processes and nginx, and returns once all three answer `/health`.
  - `@modal.exit()` stops them.
- `scaledown_window=60`, `max_containers=1` and `startup_timeout` of about 15 minutes. Proxy auth stays on.
- The docstring holds the deploy command, as `parse_app.py`'s does.

**Verification:**
- `modal deploy` succeeds.
- `lexer-studio models-check` against the URL prints three lines.
- The app is stopped afterwards, or left to scale down, and nothing is running 2 minutes later.

## Phase 4: the supervisor on Modal

**Done 2026-11-25** (`docs/model-server.md` §3, "Measured"). Keep-alive requests made two parts of the plan below
unneeded: the supervisor holds no Modal token and calls no Modal API, so there is no `models_service` setting;
managed mode is `LEXER_STUDIO_MODELS_MANAGED` alone. The phases are `starting_container` and `checking`.

**What to do:**
- `model_supervisor.py`: a Modal backend in place of RunPod, SSH and the tunnel, as G5 decided in Phase 2.
  - **Start:** demand starts it (a keep-alive request, or `min_containers=1`). The phase is `starting_container`.
    `models.check()` is polled until it passes, then the state is `ready`.
  - **While wanted:** keep-alive every 30 s, or the heartbeat in the Modal Dict.
  - **Idle or exit:** stop the keep-alive, or set `min_containers=0`. The state becomes `down`.
  - **Failures:** a start that runs past its time limit becomes `failed` with a reason, retried every minute while
    demand lasts, as today.
- `config.py`: `models_service` (the Modal app name; empty means unmanaged). Managed mode is that setting, or
  `models_managed`. The supervisor needs a Modal token; the API and worker don't.
- `FIRST_START_S` comes from Phase 3's measured starts: about 30 s restored, 5–12 minutes when a snapshot is
  saved (`docs/model-server.md` §4).
- Tests in `tests/test_model_supervisor.py` with a fake Modal backend:
  - demand starts it and idle stops it;
  - a failed start retries;
  - exit stops it;
  - the states and `eta_s` are as before.

**Verification:**
- `uv run pytest tests/test_model_supervisor.py tests/test_model_server.py tests/test_models.py` passes.
- On the Mac, with the supervisor, API and worker: a fixture upload with retrieval on starts the container, gets
  indexed, and answers a search and an ask. The container stops about `pod_idle_s` + 60 s after the last demand.
- `kill -9` on the supervisor leaves nothing billing after the scale-down window, or after the watchdog in G5's
  fallback.

## Phase 5: GPU memory snapshots (optional)

**Done in Phase 3 (2026-11-25):** kept. It follows Modal's own vLLM snapshot example, with vLLM's sleep mode, rather
than a plain snapshot first. Numbers in `docs/model-server.md` §4.

Turn on `enable_memory_snapshot` and `enable_gpu_snapshot` as `parse_app.py` does, and measure restored starts.

**Keep them only if:**
- restored starts are faster;
- `models-check` passes;
- the handbook's eval numbers are identical to Phase 3's.

vLLM's own sleep mode for snapshots is out of scope unless a plain snapshot fails. Record the numbers in
`docs/model-server.md`.

## Phase 6: the VPS on Modal

**Done 2026-11-25.** RunPod was already unusable on the VPS: creating its pod
failed with "network volume not found", and an index job had waited since 2026-11-23. So Phase 7 came before this
phase's checks, and the VPS is deployed once, from the commit that removes RunPod. The supervisor needs no Modal
token (Phase 4), so the VPS gets only the proxy token and the three URLs.

**What to do:**
- In the VPS `.env`: the three URLs set to the Modal URL and the VPS's proxy token as the model key. The models
  service needs no Modal token (Phase 4).
- The `models` service in `compose.yaml` loses the RunPod settings and the `secrets/` mounts.
- Deploy `models_app.py` and the VPS from one commit (`git archive HEAD`, as `vps-gpu-parse` notes).

**Verification:** `docs/vps-rag-plan.md` Phase 4's checks again, with numbers in `docs/m2c-eval.md` ("On the host,
Modal"):
- a cold start's time;
- search p95 and ask p95;
- haystack accuracy and wrong `not_found` against the RunPod run (0.873 and 0.091);
- the container gone after idle.

Existing chunk sets stay: the embedding model and revision are the same, so no reindex is needed. The eval confirms
the scores hold.

**Result (2026-11-25):** the user deployed `ea515ba` (both Modal apps, then the VPS).
- Parse versions match on the Mac and the VPS worker. The index job queued since 2026-11-23 started the server
  (ready 316 s, saving a snapshot) and ran.
- Starts: 316 s and 220 s on hosts that saved a snapshot, 176 s for a restored one (142 s of it before the
  container's first log line). The Mac's restores took 19–46 s, so restored starts on the VPS vary; the ETA uses
  the last start.
- Haystack: search p95 1.02 s (RunPod 2.16 s; target 1 s), ask p95 2.82 s (6.13 s); full-mode recall@10/MRR
  0.945/0.897, accuracy 0.873, wrong `not_found` 0.091, all as on RunPod.
- Idle: released 304–310 s after ready, no container 38–46 s later.

## Phase 7: remove RunPod

**Done 2026-11-25** (in code): `runpod.py`, its tests, `scripts/model_server.sh` and the RunPod settings are gone;
`docs/model-server.md` keeps the RunPod measurements as history. The user's steps below remain.

**What to do:**
- Delete `lexer_studio/gpu/runpod.py`, the SSH and tunnel code, `scripts/model_server.sh` (its pins move to
  `models_app.py`), and the RunPod settings and tests.
- Update `compose.yaml`, `docs/model-server.md` (keep the measurements as history), `docs/deploy.md` and README.
- **The user's steps:**
  - delete the RunPod network volume and any pod;
  - revoke the RunPod API keys and remove the SSH key from the account.

**Verification:**
- `grep -rni runpod backend scripts compose.yaml` finds nothing outside history notes.
- The full test suite passes (`uv run pytest -q`, in the background).

## Not in this plan

- Moving or changing the parse service.
- New models or a new vLLM version.
- Splitting the VLM into its own container (see Costs).
- Cross-document search.

## Rules that apply throughout

- No hosted model API sees document text; open-weight models only.
- Tools and logs print numbers and ids, never document text.
- Every Modal run started by a script ends by itself. Never leave a container waiting on a question.
- The reference vendor is never named in the repo.
- No commits or git commands unless the user asks.
