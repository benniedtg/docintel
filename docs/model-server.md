# Model server (M2a search, M2c answers)

docintel embeds chunks, reranks search candidates and answers questions on its own model server: three
open-weight models served by vLLM on one rented GPU. No hosted model API sees document text.

| | Pinned |
|---|---|
| vLLM | 0.32.0 (released 2026-10-18; its wheel needs a CUDA 13 driver) |
| Embedding | `Qwen/Qwen3-Embedding-0.6B` @ `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, 1,024 dimensions |
| Reranker | `Qwen/Qwen3-Reranker-0.6B` @ `e61197ed45024b0ed8a2d74b80b4d909f1255473`, with vLLM's `qwen3_reranker.jinja` score template |
| VLM | `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (Apache-2.0, reads images), thinking off, one image per prompt, 8,192-token context, 16 sequences at once |

`scripts/model_server.sh` holds these pins; `DOCINTEL_EMBEDDING_REVISION` defaults to the same embedding commit and
is recorded on every chunk set, and `DOCINTEL_VLM_REVISION` to the same VLM commit. Change them together.

## How text travels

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

## 1. Create the pod (RunPod web console)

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

## 2. Install and start the servers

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

## 3. Tunnel and connect docintel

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

## 4. Stop when idle

The pod costs about $0.27 per hour while running, billed per second. In managed mode (section 5) this happens on
its own. Otherwise, stop it from the console when you are done;
the volume (environment and models) is kept and billed at the storage rate. After a restart the IP and port may
change: run `start` again (no setup), then reopen the tunnel with the new address.

## 5. Managed mode: the pod on demand

With a RunPod API key, docintel creates the pod when indexing or search needs it and deletes it when idle. Only
the network volume bills between uses. Steps 1 to 4 are then needed once, to prepare the volume.

### Once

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

### Each session

Run the supervisor beside the API and worker, all three with the same settings:

```bash
set -a; . ~/.config/docintel/models.env; set +a
```

```bash
uv run docintel models-supervisor
```

The RunPod key also switches the API and worker to managed mode: index jobs wait for the server, and search
reports that it is starting.

### What happens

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

### Measured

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
