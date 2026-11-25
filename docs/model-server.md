# Model server (M2a search, M2c answers)

docintel embeds chunks, reranks search candidates and answers questions on its own model server: three
open-weight models served by vLLM on one rented GPU, on Modal since SPEC rev 3.8 (2026-11-25). It ran on a RunPod pod
before; that setup and its measurements are kept at the end ("RunPod, until 2026-11-25"). No hosted model API sees
document text.

| | Pinned |
|---|---|
| vLLM | 0.32.0 (released 2026-10-18; its wheel needs a CUDA 13 driver) |
| Embedding | `Qwen/Qwen3-Embedding-0.6B` @ `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, 1,024 dimensions |
| Reranker | `Qwen/Qwen3-Reranker-0.6B` @ `e61197ed45024b0ed8a2d74b80b4d909f1255473`, with vLLM's `qwen3_reranker.jinja` score template |
| VLM | `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (Apache-2.0, reads images), thinking off, one image per prompt, 8,192-token context, 16 sequences at once |

`backend/docintel/gpu/models_app.py` holds these pins; `DOCINTEL_EMBEDDING_REVISION` defaults to the same embedding
commit and is recorded on every chunk set, and `DOCINTEL_VLM_REVISION` to the same VLM commit. Change them together.

## How text travels

- One Modal container (app `docintel-models`, `backend/docintel/gpu/models_app.py`) runs the three vLLM processes
  on `127.0.0.1:18001` (embedding), `:18002` (reranker) and `:18003` (VLM), with the same flags and memory shares
  as on the pod: 0.2, 0.2 and 0.5 of an A10's 24 GB (an L40S when no A10 is free). nginx on port 8000 sends
  `/v1/embeddings`, `/v1/rerank` and `/v1/chat/completions` to them and answers `/health` itself; any other path is a
  404. So the three URL settings all name the server's one URL.
- docintel reaches it over HTTPS through Modal's proxy in Sydney (`ap-southeast-2`); the GPU runs in Asia-Pacific
  (`ap`), the nearest compute to a host in Australia. TLS ends at Modal's proxy.
- Every request needs a Modal proxy token, sent as `Authorization: Bearer <Modal-Key>.<Modal-Secret>`
  (`DOCINTEL_MODEL_API_KEY`); without one the proxy answers 401. Each machine has a token of its own, so either can
  be revoked alone (Modal → Settings → Proxy Auth Tokens).
- vLLM 0.32 logs no requests (`enable_log_requests` is off), nginx's access log is off, usage stats and Hugging Face
  telemetry are off, and the models load offline from the image. Modal doesn't store a server's request and response
  bodies; container logs are kept a day (§4, retention).

## 1. Deploy (from this Mac)

```bash
cd backend && .venv/bin/modal deploy -m docintel.gpu.models_app
```

The image holds vLLM and the three models at their pins. After a deploy, the first start saves a GPU memory snapshot
(5–12 minutes); later starts restore it in 20–30 s (§4). The URL:

```bash
.venv/bin/python -c 'import modal; print(modal.Server.from_name("docintel-models", "Models").get_url())'
```

## 2. Connect docintel

Make a proxy token for the machine once, into a file only you can read (it is never printed):

```bash
(umask 077; .venv/bin/modal workspace proxy-tokens create --name docintel-models-mac --json > ~/.config/docintel/modal-proxy-mac.json)
```

Then put the settings in `~/.config/docintel/models.env` (`chmod 600`): the three URLs are the URL from step 1, and
the key is the file's `Authorization` value without `Bearer `:

```bash
python3 -c 'import json, sys; print("DOCINTEL_MODEL_API_KEY=" + json.load(open(sys.argv[1]))["Authorization"].removeprefix("Bearer "))' ~/.config/docintel/modal-proxy-mac.json >> ~/.config/docintel/models.env
```

```bash
DOCINTEL_EMBEDDING_URL=<url>
DOCINTEL_RERANKER_URL=<url>
DOCINTEL_VLM_URL=<url>
DOCINTEL_MODELS_MANAGED=true
```

Run the API and worker with them (`set -a; . ~/.config/docintel/models.env; set +a`), and check:

```bash
uv run docintel models-check
```

It prints three lines: the embedding model ranks the answer above another passage, the reranker scores it above
another, and the VLM reads a word off an image. A request starts the container when none runs, and Modal answers 503
until it is ready, so a first `models-check` may report the server unavailable: run it again a minute later. Search
indexes nothing by itself: documents parsed before need `uv run docintel reindex`.

## 3. Managed mode: the server on demand

With `DOCINTEL_MODELS_MANAGED=true`, the supervisor keeps the server while retrieval needs it, and the API and worker
wait for it. Run it beside them, with the same settings:

```bash
uv run docintel models-supervisor
```

### What happens

- **Start.** The supervisor starts the server when there is demand:
  - an index job queued or running;
  - a parse queued or running for a document with retrieval on;
  - a search, an ask, or retrieval turned on in Studio, within the last 5 minutes (`DOCINTEL_POD_IDLE_S`, 300).

  It sends `GET /health` every 5 s (phase `starting_container`); the first request makes Modal start a container.
  When the container answers, it runs the `models-check` tests (phase `checking`), and the state is `ready`. A start
  has 20 minutes.
- **While it starts.** Studio shows "Starting the search server (about N min)", and searches run again on their
  own. Index jobs stay queued without using up their attempts. `GET /v1/model-server` shows the state, the phase
  and the estimate, which is the last start's duration (12 minutes before any).
- **While wanted.** A `/health` request every 30 s keeps the container; Modal stops it a minute after the last
  request (`scaledown_window`). If one fails, the container is gone: the state goes back to `starting`, and that
  request has already asked Modal for a new one.
- **Idle.** After 5 minutes without demand, counted from the last demand or from ready, the supervisor stops
  sending, and the state is `down`. Modal stops the container about a minute later.
- **Exit, or the supervisor dies.** Ctrl+C, SIGTERM, `kill -9`, the laptop sleeping or the network dropping all
  end the requests the same way, so the container stops about a minute later. Nothing needs deleting and there is
  no watchdog. The supervisor holds no Modal token: only the proxy token, like the API and worker.
- **Failures.** A start that runs out of time, models that answer wrongly, or a refused token (401) make the state
  `failed` with the reason, shown in Studio and in search's `503`; the start is tried again every minute while the
  demand lasts.

The supervisor logs states, phases and timings, never document text.

### Measured

On 2026-11-25, on the Mac (Australia), supervisor, API and worker in managed mode on a scratch database, with
`handbook.pdf` (6 pages, synthetic) uploaded with retrieval on and `DOCINTEL_POD_IDLE_S=120` to shorten the check:

| | Measured |
|---|---|
| Upload to `starting_container` | 5 s (the supervisor's next tick) |
| Start | Ready 436 s after the upload: this host had no snapshot yet, so the container loaded the models (327 s) and saved one. A restored start was ready 46 s after a `POST /v1/model-server/warm` |
| Indexed and searchable | 457 s after the upload |
| Search | 0.58–0.65 s (5 searches) |
| Ask | HTTP 200 in 0.75 s; `not_found`, as it should be: the question was about another fixture |
| Idle | Released 126 s after the last demand; container gone 162 s after it |
| `kill -9` on the supervisor | Container gone 70 s later |
| Afterwards | No container; the scratch database dropped |

## 4. Modal measurements (rev 3.8)

The move to Modal (`docs/modal-models-plan.md`): the Phase 2 spike, Phase 3's GPU snapshots, and the hosts on
Modal. The spike apps were `docintel-models-spike*`, and the Mac's proxy token is in
`~/.config/docintel/modal-proxy-mac.json` (mode 600).

### Spike, 2026-11-25

Unpinned app (routing `us-east`, compute anywhere), synthetic text and generated fixtures only:

| | Measured |
|---|---|
| No proxy token | HTTP 401 from Modal's proxy |
| While no container is ready | HTTP 503, with or without `target_concurrency`. A request starts a container: run 1's started 15 s after the first request, minutes before `min_containers` was set. `Server._experimental_list_containers()` lists a container only once it serves, so it can't tell "starting" from "down" |
| Cold start, run 1 | Models ready 367 s after the container started: embedding 93 s, reranker 86 s, VLM 188 s (engine setup 129 s, compilation 24 s). Ready to the client 382 s after the first request |
| Cold start, run 2 (another host, A10G) | 527 s: embedding 208 s, reranker 125 s, VLM 193 s. Compilation 57–64 s per model: vLLM's compile cache on the volume did not hit (it holds 6 cache keys after 2 starts), so caching on a volume doesn't carry across hosts |
| GPU memory (A10G) | 18,902 of 23,028 MiB with the three models |
| `models-check` | Three lines: cosine 0.523 > 0.314, reranker 0.993 > 0.000, VLM read the word (92 prompt tokens) |
| Search quality, handbook (`eval_search.py`) | Identical to RunPod in every mode: keyword 0.855/0.580, vector 0.873/0.767, fused 0.909/0.720, full 0.945/0.900 (recall@10/MRR, 55 questions) |
| Search latency from the Mac (Australia), 200-page index | p50 0.651 s, p95 0.808 s, of which models 0.599/0.766 s (RunPod through the tunnel: 1.613/2.062 s) |
| Answers, handbook (`eval_ask.py`) | 49 of 55 right (0.891; RunPod's last run 50, 0.909), grounded 1.000 (0.962), abstains 1.000, wrong `not_found` 0.073 (0.055). Generation p50/p95 2.36/3.38 s, 35 reply tokens/s. The difference is one question, within GPU-type variance |
| Round trip from the Mac to the container's nginx | 0.28–0.34 s on a kept connection, 0.80–0.88 s on a new one |
| From the VPS (Australia), synthetic embed + rerank of 30 passages | Kept connection p50/p95 0.80/1.00 s; new connection 1.64/1.83 s. `/health`: 0.37 s kept, 0.78 s new. RunPod gave search p95 2.16 s on the host |
| Compute in Australia (`compute_region="au"`) | Never scheduled: Modal logged that it was waiting for A10G or L40S capacity, "Relaxing requirements (region=au) may lead to faster scheduling" |

Regional apps, each started by requests alone (no `min_containers`), measured from the VPS with the same synthetic
embed + rerank of 30 passages, then left with no requests:

| Routing / compute | Ready after the first request | VPS embed + rerank, kept p50 / p95 | New connection p50 / p95 | VPS `/health` kept / new | Stopped by itself |
|---|---|---|---|---|---|
| `us-east` / anywhere (above) | 382 s, 527 s | 0.80 / 1.00 s | 1.64 / 1.83 s | 0.37 / 0.78 s | yes (run 1 stopped by hand) |
| `us-west` / `us-west` (×1.75) | 271 s | 0.56 / 0.65 s | 1.30 / 1.38 s | 0.24 / 0.74 s | 67 s after the last request |
| `ap-southeast-2` (Sydney) / `ap` (×1.15) | 338 s | 0.38 / 0.64 s | 0.48 / 0.56 s | 0.15 / 0.28 s | 73 s after the last request |

- **Keep-alive works as a dead man's switch:** a container starts on a request and stops about 60–75 s after the
  last one, with nothing else to clean up.
- **Retention (Modal's security page, 2026-11-25):**
  - Servers' request and response bodies are not stored; they are proxied to the container and never written to
    disk.
  - Container logs are kept 1 day on the Starter plan (30 on Team), so nothing may log payloads.
  - Function inputs and outputs, which the parse service uses, are kept up to 7 days.
  - HIPAA (a BAA) is Enterprise-only.

### GPU snapshots (Phase 3), 2026-11-25

`docintel-models` (Sydney ingress, `ap` compute, A10): the first start on a host loads the three models, answers one
request of each kind (embedding, rerank, schema-constrained VLM reply, VLM reply to an image, the VLM's with
logprobs as `models.py` asks), puts the three vLLM processes to sleep (`--enable-sleep-mode`, level 1: weights to CPU
memory, caches dropped) and saves a GPU memory snapshot. Later starts restore it and wake the processes. Each round
below started a container with requests alone and stopped it by hand; synthetic text and generated fixtures only.

| | Measured |
|---|---|
| Restored start, ready after the first request | 19.2–28.7 s (5 restores; waking the three processes took 1–2 s) |
| Start that saves a snapshot | 290–723 s after the first request: loading 228–667 s (host to host), then about a minute to save. It happens on the first start after a deploy and on a host that has no snapshot yet (1 of 5 starts on the first deploy) |
| VLM's first request after a restore (`models-check`) | 0.43–0.47 s. 0.96–1.01 s before the warm-up asked for logprobs: each restore compiled a Triton kernel (`_topk_log_softmax_kernel`) on the first real request |
| `models-check` | Three lines on every start, the same numbers: cosine 0.522 > 0.316, reranker 0.993 > 0.000, VLM read the word |
| Search quality, handbook (`eval_search.py --pages 0`), 2 runs per container | Full 0.945/0.900 and keyword 0.855/0.580 on every run. Vector MRR 0.758 or 0.757, fused 0.718 or 0.717, alternating run to run within one container. A baseline app with no snapshot and no sleep mode in the same region (`docintel-models-nosnap`, stopped since) gave the same two values, so the snapshot changes nothing. The spike's 0.767/0.720 (unpinned `us-east`) is host-to-host variance |
| Errors | One `EngineDeadError` per stop: vLLM's shutdown after Modal's stop kills its engine processes. Nothing during serving |

**Kept:** restored starts are 8–35× faster than loading (19–29 s against 228–667 s), `models-check` passes, and
the eval numbers match the no-snapshot baseline.

## RunPod, until 2026-11-25

Before rev 3.8 the model server ran on a RunPod pod: the same three processes, started by `scripts/model_server.sh`
from a network volume in EU-RO-1, reached over an SSH tunnel, and created and deleted on demand by the supervisor.
The steps and measurements below are kept as history.

### How text travelled

- The three vLLM processes listen on `127.0.0.1` inside the pod, on ports 18001 (embedding), 18002 (reranker)
  and 18003 (VLM). RunPod templates run an nginx
  that forwards some local ports to public ones (`:8001` to `:8000`, and 3000, 7860, 8080, 9090), so the servers
  stay off those. The pod exposes only SSH (TCP 22).
- docintel reaches them through an SSH tunnel: `localhost:8001`, `:8002` and `:8003` on your machine forward to the
  pod's `127.0.0.1:18001`, `:18002` and `:18003`. Text is encrypted from docintel to the pod.
- Requests also need the API key (`--api-key`), in case another process on the pod tries the ports.
- vLLM 0.32 does not log requests unless asked (`enable_log_requests` is off), the access log is off, usage stats
  and Hugging Face telemetry are off, and the models load offline. The volume holds the Python environment, the
  model weights and the server logs, no document text.

### 1. Create the pod (RunPod web console)

Once, in **Settings → SSH Public Keys**: paste the public key (`runpod_ed25519.pub`).

Then **Pods → Deploy**:

- **Secure Cloud** (not Community Cloud).
- GPU: **RTX A5000**, count 1 (24 GB or more: the embedding model and the reranker get 0.2 of its memory each, the
  VLM 0.5).
- **CUDA version filter: 13.0** (the vLLM wheel uses CUDA 13; an older host driver fails at start).
- Template: the official **RunPod PyTorch** template, which runs an SSH server with your key. The script installs
  its own Python environment, so the template's PyTorch version does not matter.
- Container disk: 20 GB. **Volume disk: 50 GB**, mounted at `/workspace` (the environment and models live there and
  survive stopping the pod).
- Expose **TCP port 22** only. Remove any HTTP ports the template adds (8888 Jupyter and so on).
- No environment variables are needed.

When it is running, **Connect → SSH over exposed TCP** shows the address: `root@<IP> -p <PORT>`.

### 2. Install and start the servers

On your machine, make an API key once and keep it (you need it for every start):

```bash
openssl rand -hex 32
```

Copy the script to the pod and connect (`<IP>` and `<PORT>` from step 1):

```bash
scp -P <PORT> -i ~/.ssh/runpod_ed25519 scripts/model_server.sh root@<IP>:/workspace/
```

```bash
ssh -p <PORT> -i ~/.ssh/runpod_ed25519 root@<IP>
```

On the pod: set up once per volume (about 10 minutes: Python, vLLM, about 12 GB of weights), then start. On a
volume set up before M2c, run `setup` again: it keeps the environment and downloads only the VLM.

The volume keeps the Python environment as one file, `docintel-models/venv.tar`, and `start` unpacks it to the
container disk (`/opt/docintel-venv`): Python imports from the network volume are slow (Measured, 2026-11-18). A
volume set up before 2026-11-18 still starts from its old `venv` directory, slowly; run `setup` once to replace it
with the file.

```bash
MODEL_API_KEY=<key> bash /workspace/model_server.sh setup
```

```bash
MODEL_API_KEY=<key> bash /workspace/model_server.sh start
```

`start` returns when all three servers answer `/health`. `status` and `stop` do what they say; logs are in
`/workspace/docintel-models/logs/`.

Two VLM settings keep it inside half of a 24 GB GPU and off a compiler:
- `--max-num-seqs 16`. At vLLM's default of 256, memory profiling copies the model's linear-attention state for a
  256-sequence batch and runs out of memory. 16 covers the handwriting pass's 8 concurrent requests.
- `VLLM_USE_FLASHINFER_SAMPLER=0`. FlashInfer's sampler compiles its kernel at warmup, and the pod has no `ninja`
  or `nvcc` on `PATH`; vLLM's own sampler needs neither.

### 3. Tunnel and connect docintel

On your machine, keep this running while you use search:

```bash
ssh -N -L 8001:127.0.0.1:18001 -L 8002:127.0.0.1:18002 -L 8003:127.0.0.1:18003 -p <PORT> -i ~/.ssh/runpod_ed25519 root@<IP>
```

Start the API and worker with:

```bash
export DOCINTEL_EMBEDDING_URL=http://127.0.0.1:8001 DOCINTEL_RERANKER_URL=http://127.0.0.1:8002 DOCINTEL_VLM_URL=http://127.0.0.1:8003 DOCINTEL_MODEL_API_KEY=<key>
```

Check the models before indexing:

```bash
uv run docintel models-check
```

It embeds a query, its answer and an unrelated text (the query must be nearer its answer), reranks the two texts
(the answer must score higher), asks the VLM to read a word off a generated image (when `DOCINTEL_VLM_URL` is set),
and prints the scores and timings: three lines, or two without the VLM.

Documents parsed while the server was off, or before retrieval was turned on, are indexed with:

```bash
uv run docintel reindex
```

To measure search quality and speed, with the same exports (`scripts/dev_db.sh` creates its database):

```bash
uv run python tools/eval_search.py
```

It indexes the handbook fixture into the `docintel_eval` database, prints recall@10 and MRR for each search mode,
then search p50/p95 over a 200-page index. Through the tunnel, the model calls include the round trip to the pod;
`uv run python tools/bench.py --index` adds chunking and embedding seconds per page to the parse benchmark.

### 4. Stop when idle

The pod costs about $0.27 per hour while running, billed per second. In managed mode (section 5) this happens on
its own. Otherwise, stop it from the console when you are done;
the volume (environment and models) is kept and billed at the storage rate. After a restart the IP and port may
change: run `start` again (no setup), then reopen the tunnel with the new address.

### 5. Managed mode: the pod on demand

With a RunPod API key, docintel creates the pod when indexing or search needs it and deletes it when idle. Only
the network volume bills between uses. Steps 1 to 4 are then needed once, to prepare the volume.

#### Once

1. **A network volume.** The pod from step 1 must use a network volume (Storage → Network Volumes), mounted at
   `/workspace`, in one data center: every managed pod is created there, with that volume. Run `setup` (step 2)
   on it.
2. **The pinned host key.** Copy the current script to the pod (step 2's `scp`), then on the pod:

   ```bash
   bash /workspace/model_server.sh hostkey
   ```

   It makes an SSH host key on the volume and prints one line, `docintel-model-pod ssh-ed25519 AAAA…`. Every
   managed pod installs that key before its SSH server starts. On your machine, put the line in
   `~/.config/docintel/pod_known_hosts`. The supervisor then accepts a pod at any address with that key and
   refuses any other. The line reached you over the SSH connection you already trust.
3. **A RunPod API key** that can create and delete pods (Settings → API Keys). Add it to
   `~/.config/docintel/models.env` (`chmod 600`), with the volume and the image:

   ```bash
   DOCINTEL_RUNPOD_API_KEY=<key>
   DOCINTEL_RUNPOD_NETWORK_VOLUME_ID=<the volume's id>
   DOCINTEL_RUNPOD_IMAGE=<the image your step 1 pod runs: its imageName>
   ```

   Keep the three model settings from step 3 in the same file. Other settings and their defaults:
   - `DOCINTEL_RUNPOD_DATA_CENTER`: `EU-RO-1` (the volume's; not every data center supports network volumes);
   - `DOCINTEL_RUNPOD_GPU_TYPES`, tried in order: RTX A5000, RTX PRO 4000 Blackwell, L4, A40, then RTX 4090
     (`["NVIDIA RTX A5000", …]`, as JSON). All have 24 GB or more; the RTX A4500 (20 GB) left the list with the VLM;
   - `DOCINTEL_POD_SSH_KEY`: `~/.ssh/runpod_ed25519`;
   - `DOCINTEL_POD_IDLE_S`: `300`.
4. **Delete the step 1 pod** in the console. Managed pods are named `docintel-models` (`DOCINTEL_RUNPOD_POD_NAME`;
   the VPS uses `docintel-models-vps`); the supervisor deletes any left under its name when it starts, and never
   touches other pods. Each machine that runs a supervisor on the same account needs its own name.

#### Each session

Run the supervisor beside the API and worker, all three with the same settings:

```bash
set -a; . ~/.config/docintel/models.env; set +a
```

```bash
uv run docintel models-supervisor
```

The RunPod key also switches the API and worker to managed mode: index jobs wait for the server, and search
reports that it is starting.

#### What happens

- **Start.** The supervisor starts the pod when there is demand:
  - an index job queued or running;
  - a parse queued or running for a document with retrieval on;
  - a search, or retrieval turned on in Studio, within the last 5 minutes.

  It creates the pod, waits for its address and for SSH, copies `model_server.sh` to the volume, runs
  `start --watchdog` (the model API key goes on stdin), opens the tunnel and runs the `models-check` tests.
  Each step has a time limit: 10 minutes for the address, 3 for SSH, 30 for the models.
- **While it starts.** Studio shows "Starting the search server (about N min)", and searches run again on their
  own. Index jobs stay queued without using up their attempts. `GET /v1/model-server` shows the state, the phase
  and the estimate, which is the last start's duration.
- **Idle.** After 5 minutes without demand, counted from the last demand or from ready, the supervisor closes
  the tunnel and deletes the pod.
- **Exit.** Ctrl+C or SIGTERM deletes the pod. If the supervisor dies without that (`kill -9`, the laptop
  sleeps, the network drops), its heartbeat stops. The watchdog on the pod then stops the models after
  7 minutes and deletes the pod through RunPod's REST API with the pod's own key, trying again every 30 s if
  that fails. If it still fails, the GPU keeps billing until the supervisor's next start deletes the pod, or
  until you delete `docintel-models` in the console.
- **Failures.** A start that fails deletes its pod. The state becomes `failed` with the reason, shown in Studio
  and in search's `503`, and the start is tried again every minute while the demand lasts. A pod with a
  different host key is refused at once.

The supervisor logs states, phases and timings, never document text. RunPod's API sees pod settings only.

#### Measured

On 2026-11-06, in EU-RO-1, from a machine in Australia:

| | Measured |
|---|---|
| `setup` on the empty volume (once) | About 10 minutes; 17 GB of the 30 GB volume |
| Pod created, until SSH answers | 30–37 s |
| Models started, the first time on a GPU type | 17–18 minutes. About 10 of them are Python importing vLLM and torch from the network volume (many small files); compiling takes about a minute per model and is then cached on the volume, per GPU type |
| Search through the tunnel | 0.7–1.7 s |
| Idle | Pod deleted 300 s after the last search |
| Ctrl+C on the supervisor | Pod deleted within 5 s |
| Pod with a different host key | Refused when SSH answered, 38 s after create; pod deleted |
| `kill -9` on the supervisor | The watchdog stopped the models 7 minutes after the last heartbeat. Removing the pod with its own key does not work yet: `runpodctl` first lacked its config file, and after that fix the pod was still there 2 minutes later (cause found and fixed on 2026-11-17, below). The pod was deleted through the API |
| Cost | RTX A4500 $0.25/h, RTX PRO 4000 Blackwell $0.57/h, billed per second: a cold start plus the 5 idle minutes costs $0.10–0.22. The volume costs about $2.10 a month |

On 2026-11-17, with the VLM, on an RTX 4090 (24 GB, $0.89/h) in EU-RO-1 (M2c Phase 5 smoke test, numbers only):

| | Measured |
|---|---|
| `setup` again with everything present | 10 s |
| Three models started | 13 minutes (788 s), with kernels already compiled for this GPU type, one model after another. Most of each start comes before the weights load: on the same GPU type the reranker took about 5 minutes, 3.7 of them before loading its weights (17 s), which is Python reading vLLM and torch from the network volume. Ready 16 minutes after the pod was created |
| GPU memory | 21,078 of 24,564 MiB: embedding 5,088, reranker 5,152, VLM 10,818 (8.56 GiB of weights; a 1.32 GiB cache of 30,161 tokens, 3.7 full 8,192-token requests) |
| `models-check` | Three lines in 3.8 s; the word image is 92 prompt tokens |
| Constrained replies | `choice`, `regex` and `json`, with and without an image: all obey, with logprobs; 0.36–0.67 s (the first request 2.1 s) |
| Answer schema (`found`, `citations`, `answer`) | Parses in field order every time; about 770 prompt tokens, 0.74–1.19 s |
| About 16,000 characters of passages | 4,384 prompt tokens, 0.85–1.37 s, finished normally |
| Prompt over 8,192 tokens | HTTP 400 |
| Images | A 1,600 × 1,600 page is 2,518 prompt tokens. Setting the image size per request in `mm_processor_kwargs` returns HTTP 400: settled on 2026-11-18, below |
| Watchdog removal | The cause of the failure above: `runpodctl config --apiKey` with the pod's own key exits with "Unauthorized" while it syncs SSH keys, and under `set -e` that ended the watchdog before `runpodctl remove pod` (`runpodctl get pod` with that key also answers "Unauthorized"). The key may read its own pod (200) and delete pods (404 for an unknown id) through the REST API, but not list pods (403). The watchdog now sends that DELETE itself: with the heartbeat stale, the pod was gone 43 s after the watchdog started (test threshold 40 s) |

On 2026-11-18, the VLM alone on a Colab A100 (40 GB; driver 580.82, CUDA 13.0) with the same vLLM, model commit and
flags, synthetic images and prompts only. Colab has no network volume, so its start times are a local-disk best case,
not RunPod's:

| | Measured |
|---|---|
| Image size per request | Off by default in vLLM 0.32.0: every form answers HTTP 400 "Per-request mm_processor_kwargs are disabled by default…", and `--trust-request-mm-kwargs` turns them on. The error body doesn't repeat the prompt |
| Image size server-wide | `--mm-processor-kwargs` with `{"images_kwargs": {"size": {"longest_edge": 262144, "shortest_edge": 4096}}}`, `{"size": …}` or `{"max_pixels": 262144}` all work: the 1,600 × 1,600 page fell from 2,536 to 286 prompt tokens and was still read |
| Prompt tokens for an image | (width / 32) × (height / 32), plus the text. A small image is first enlarged to the default minimum: a 200 × 64 crop is 75 image tokens, 6 with `shortest_edge` 4,096 |
| Images over the limit | Uncapped, an A4 page at 300 DPI (8,616 tokens) and a 4,000 × 3,000 photo (11,786) answer HTTP 400 for length. Scaled down first to 2, 1 or 0.5 million pixels (sides multiples of 32), each of the four test pages was answered and its repeated word read, down to 576 × 832 for A4 |
| Start on local disk | `import vllm` 13 s, then 5 s; the VLM ready in 254 s without the kernel cache, 70 s with it |
| Cost | 14 minutes of A100, 0.93 compute units |

On 2026-11-18, where a start spends its time, on an RTX PRO 4000 Blackwell ($0.57/h) in EU-RO-1: one pod with the
watchdog only, models started by a test script, no documents. 27 minutes, about $0.26:

| | Measured |
|---|---|
| The volume | MooseFS over FUSE (`fuseblk`). Sequential reads are fast: the VLM's 9.3 GB of weights load in 18 s. Many small files are slow: the venv is 9 GB in 64,741 files |
| `import vllm` | 42 s, then 34 s from the volume (its cache barely helps); 4.8 s from a copy on the container disk |
| Embedding model from the volume (first start on the pod) | Ready in 432 s: 258 s before the engine starts (Python importing, in the API server and again in the engine process), weights 19 s, CUDA graph capture 99 s |
| Embedding model from the copy | Ready in 43 s: the engine starts at 22 s, graph capture 6 s. Part of the gain may be kernel caches the first start warmed, which this test does not separate |
| Copying the venv to the container disk | 608 s (`cp -a`): too slow to do on every start |
| Three models from the copy (`model_server.sh start` with `VENV` changed) | 403 s, against 788 s from the volume on 2026-11-17 (RTX 4090): embedding about 32 s, reranker about 42 s, VLM about 317 s. The VLM's engine setup took 256 s, of it 42 s compiling (the first VLM start on this GPU type) and 137 s capturing CUDA graphs |
| API key in vLLM's logs | Not there: the key is not logged |

The same day, the environment kept as `venv.tar` (two pods, RTX PRO 4000 Blackwell, about $0.16):

| | Measured |
|---|---|
| `setup` replacing the old `venv` directory | 179 s: a fresh environment from PyPI, models already present, then the tar written (about 60 s). The old directory took 15.5 GB of the volume, `venv.tar` takes 8.0 GB |
| Managed start (supervisor, a new pod) | Ready 497 s after the pod was created, against 960 s on 2026-11-17 (RTX 4090): SSH at 26 s, environment unpacked in 24 s, embedding about 153 s, reranker about 40 s, VLM about 240 s, check 9 s |
| What is left | Each model's engine starts about 35 s after launch (258 s from the volume). The first model of each kind on a new pod spends long capturing CUDA graphs: the embedding model 92 s, the VLM 127 s; the reranker, started after the embedding model, 3 s. The 4090 captured them in 2–5 s on 2026-11-17, so this looks like this GPU's (Blackwell) kernels being prepared on every new pod, not the volume |
| Kernel caches on the volume (`cuda-cache`, `triton-cache`) | The first pod filled them (CUDA's 110 MB, Triton's 183 MB) and still took 94 s and 144 s to capture graphs. The next new pod on the same GPU type captured them in 3–4 s per model and was ready 309 s after it was created: SSH at 41 s, environment unpacked in 36 s, embedding about 68 s, reranker about 44 s, VLM about 103 s, check 9 s |
| Bytecode in `venv.tar` (`compileall` in `setup`) | The tar grows from 8.4 to 8.9 GB. The next new pod was ready in 252 s: embedding about 47 s (68 s without), reranker about 43 s, VLM about 97 s (103 s), unpacking 40 s (36 s). About 20 s of the 57 s gained is the bytecode; most of the rest is SSH answering at 12 s instead of 41 s |
| Volume quota | The 30 GB volume holds one `venv.tar`, not two (`df` shows the storage cluster, not the quota). Writing a second one failed with "Disk quota exceeded", and the full volume then failed every start: the supervisor could not write `model_server.sh` ("The pod's volume is not as expected"). `setup` now deletes the old tar before writing the new one, and stops if writing fails |
| Two pods on one volume (VPS plan V3, 2026-11-19) | Yes. With the VPS's pod running (`docintel-models-vps`), a second pod created from the Mac (`docintel-models-v3test`, same volume, EU-RO-1) answered SSH 18 s after creation with `/workspace/docintel-models` mounted; deleted at once. Both pods start their own servers, so local evals and the host can run at the same time, each on its own pod and bill |
| Managed start on the VPS (2026-11-19) | Ready 482 s after the pod was created (`creating_pod` 03:26:45 → `ready` 03:34:49, host clock); the Mac's Docker rehearsal the same day took 460 s. Removed 5 min after the last demand, as configured |
| Container memory | The container is capped at 31 GB (the host has 128 GB). During a start its memory reached the cap and stayed there until ready; the count includes the file cache (the unpacked environment, the weights read), and the start finished. A start that fails without a model error, with SSH closed by the pod, may be worth checking against it. The one such failure seen came a minute before RunPod refused new pods for a low balance (HTTP 402) |

## Troubleshooting

- `start` prints a CUDA or driver error: the host's driver is older than CUDA 13. Redeploy with the CUDA 13.0
  filter.
- `models-check` says the model server is unavailable: the tunnel is down, the pod stopped, or the key differs
  between `MODEL_API_KEY` and `DOCINTEL_MODEL_API_KEY` (a 401).
- Search returns `409 retrieval_disabled`: retrieval is off for that document. Turn it on when starting the parse.
- Managed mode: "No GPU pod could be created": no listed GPU is free in the volume's data center. The supervisor
  keeps trying; the volume ties the pod to that data center.
- Managed mode: "SSH host key is not the pinned one": the volume's host key and `pod_known_hosts` differ. On a pod
  you create by hand with the volume, `hostkey` prints the volume's key (it keeps an existing one): pin that line.
