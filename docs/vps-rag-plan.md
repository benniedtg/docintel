# VPS plan: the RAG pipeline on the host

Status: approved 2026-11-19 (V1–V7 as recommended). Phase 0's code is done the same day; committing and merging
it is the user's step. Phase 1 passed on the Mac the same day, with one fix to Phase 0 (below), the host was prepared (Phase 2), and
`main` (`8f951d6`) was deployed (Phase 3) and verified (Phase 4). Search p95 on the host was 2.16 s against 1 s,
because the VPS is in Australia and the GPU in Romania (Phase 4); with the model server on Modal in Asia-Pacific
since 2026-11-25 it is 1.02 s (`docs/m2c-eval.md`, "On the host, Modal").

The VPS (`docs/deploy.md`: Contabo Cloud VPS 6, 6 vCPU, 12 GB) runs the M1 stack: Postgres, API, worker, janitor and
Studio in Docker Compose, measured on 2026-11-11. This plan puts M2a and M2c on it: indexing, hybrid search, the
ask route and Studio's Explore tab, with the model server on demand (managed mode, `docs/model-server.md` §3).
Each phase is self-contained: a fresh session can run it from this file alone.

## What the host lacks today

Found by reading `compose.yaml`, the Dockerfiles and the supervisor:

1. **No model settings.** The compose file sets no `LEXER_STUDIO_EMBEDDING_URL`, `_RERANKER_URL`, `_VLM_URL` or
   `_MODEL_API_KEY`, so retrieval and ask answer `503` on the host.
2. **No supervisor service.** Nothing runs `lexer-studio models-supervisor`.
3. **The tunnel binds to 127.0.0.1** (`model_supervisor.py:70`). In its own container the supervisor's tunnel is
   unreachable from the API and worker containers.
4. **No SSH client in the backend image.** The supervisor runs `ssh` for the pod and the tunnel; `backend/Dockerfile`
   installs only `tesseract-ocr` and `procps`.
5. **Managed mode is the RunPod key.** `model_server.managed()` is `bool(settings.runpod_api_key)`, so the API and
   worker would need the key, which can create pods and spend money, only to learn that the server is managed.
6. **One pod name for every machine.** `runpod.POD_NAME` is `lexer-studio-models`, and a supervisor deletes every pod of
   that name when it starts. A supervisor on the host and one on the Mac would delete each other's pods.
7. **Studio's image won't build.** Next.js 16.4.3 has two moderate advisories (GHSA-mfr8-8qww-v76h,
   GHSA-vc7v-qv4w-wrv8, fixed in 16.4.5). `pnpm build` exits 1 on its first run with a security error, and every
   Docker build is a first run. Studio uses neither affected feature (`'use cache'`, `unstable_cache`).
8. **No ask settings.** `LEXER_STUDIO_VLM_URL` is missing from the Mac's `models.env` too: the host's `.env` is the
   first place it is set.

What needs no change: the Postgres image already has pgvector; `init_db()` adds missing tables, columns and indexes
when any process starts (`db.py:72`); and a stopping worker finishes its job (`stop_grace_period: 1h`).

## Decisions (for approval)

| # | Question | Recommendation |
|---|---|---|
| V1 | Where the supervisor runs | Its own compose service, `models`, from the backend image. The tunnel's bind address becomes a setting, `LEXER_STUDIO_TUNNEL_BIND` (default `127.0.0.1`; compose sets `0.0.0.0`), and the model URLs name the service: `http://models:8001` to `:8003`. The ports stay on the compose network, never published on the host, and every model call still needs the model API key |
| V2 | How the API and worker know the server is managed | A setting, `LEXER_STUDIO_MODELS_MANAGED`, read alongside the key: `managed()` is true when either is set. Only the `models` service holds the RunPod key |
| V3 | Pods of the host and of the Mac | A setting, `LEXER_STUDIO_RUNPOD_POD_NAME` (default `lexer-studio-models`); the host uses `docintel-models-vps`. Each supervisor finds, deletes and counts only its own. Whether two pods can mount the network volume at once is checked in Phase 4 |
| V4 | The pod SSH key on the host | A new key made on the host, its public half added to the RunPod account, so the Mac's key never leaves the Mac. The pinned host key line (`pod_known_hosts`) is public and is copied as is |
| V5 | The RunPod API key on the host | A key of its own, made for the host, so it can be revoked without touching the Mac's |
| V6 | Who reaches Studio | Unchanged: an SSH tunnel only, as Studio has no login (SPEC §11.2) |
| V7 | Documents already on the host | Index only those with retrieval on (`lexer-studio reindex`). Phase 3 counts them first |

## Phase 0: the code to deploy

**What to do:**
- Commit the M2c work on `m2c-ask-and-model-server`, open the PR and merge it. Deploy from `main`.
- Apply V1–V3 in `config.py`, `model_supervisor.py`, `model_server.py` and `runpod.py`, each with a test:
  - the tunnel binds to `LEXER_STUDIO_TUNNEL_BIND`;
  - `managed()` is true with `LEXER_STUDIO_MODELS_MANAGED` alone;
  - `find_pods()` and `create_pod()` use `LEXER_STUDIO_RUNPOD_POD_NAME`. The pod's watchdog deletes by its own id, so
    it needs no change.
- `backend/Dockerfile`: add `openssh-client` to the apt line.
- Studio: `pnpm up next@16.4.5` (and `eslint-config-next` to match), then `pnpm lint` and `pnpm build`. `pnpm audit
  --prod` shows no advisory.
- `compose.yaml`:
  - in `x-backend`'s environment: the three model URLs (`http://models:800N`), `LEXER_STUDIO_MODEL_API_KEY`,
    `LEXER_STUDIO_MODELS_MANAGED: "true"`, and `LEXER_STUDIO_RUNPOD_POD_NAME`;
  - a `models` service: `<<: *backend`, `command: ["lexer-studio", "models-supervisor"]`, plus `LEXER_STUDIO_RUNPOD_API_KEY`,
    `_NETWORK_VOLUME_ID`, `_IMAGE`, `LEXER_STUDIO_TUNNEL_BIND: 0.0.0.0`, `LEXER_STUDIO_POD_SSH_KEY` and
    `LEXER_STUDIO_POD_KNOWN_HOSTS`. The key and the known-hosts line are bind-mounted read-only from `./secrets/`;
    `stop_grace_period: 2m`, so a stop has time to delete the pod;
- `.env.example`: the new variables, each with what it is for. Secrets stay in `.env` (already ignored) and
  `./secrets/`: add `/secrets/` to `.gitignore`, which also keeps `scripts/push_host.sh` from copying it.
- `docs/deploy.md`: a section "Retrieval and answers" with Phases 2–5's steps.

**Verification:** `uv run pytest -q` and `pnpm build` pass; `docker compose config` is valid with a filled `.env`;
`git ls-files --others --exclude-standard` lists nothing from `secrets/`. Commit the result, merge it, and deploy
from `main`.

**Anti-pattern guards:**
- No RunPod key in the API, worker, janitor or web environment.
- No model port published on the host (`ports:` only on `api` and `web`, bound to 127.0.0.1, as today).
- No document text in any new log line.

## Phase 1: a rehearsal on the Mac (Docker)

**What to do:** the whole stack in Docker on the Mac before the host, with the Mac's own RunPod key and SSH key in a
local `.env` and `./secrets/`, and the pod name `docintel-models-docker` (no other supervisor may run meanwhile).
1. `docker compose build`, then `docker compose up -d`. If Docker Desktop hangs, the fix is in `~/.claude/CLAUDE.md`
   (Docker VMM).
2. Create an org (`docker compose run --rm api lexer-studio create-org Studio`), put its key in `.env`, restart `web`.
3. Through Studio (http://localhost:3000): upload `handbook.pdf` and `ledger.pdf` with retrieval on. The `models`
   service starts a pod; the index jobs wait for it, then run.
4. Explore tab: one search and one question on each fixture (the Phase 8 questions of `docs/m2c-plan.md`).
5. `docker compose stop models`: the pod is deleted within the grace period; `find_pods()` returns 0.
6. `docker compose down` (volumes kept for the next rehearsal, or `-v` to clear them).

**Verification:** both fixtures indexed, a verified answer with its block highlighted, `GET /v1/model-server` went
`starting` → `ready` → `down`, and no pod is left. Screenshots of fixtures only.

**Result (2026-11-19, Docker Desktop 29.9.1, linux/aarch64, 8 GB for the VM):** passed.
- Built: backend 2.5 GB (the aarch64 torch wheel installed; the build's bench parse passed), web 285 MB. The
  `models` container (uid 10001) reads the bind-mounted key: Docker Desktop maps the owner.
- **Found, fixed:** the supervisor copies `scripts/model_server.sh` to the pod on every start
  (`model_supervisor.py:27`, resolved to `/scripts/model_server.sh` in the image), and the image has no `scripts/`.
  Every tick failed at `booting` with `FileNotFoundError`. `compose.yaml` now mounts the script read-only into
  `models`; `scripts/push_host.sh` already copies `scripts/` to the host.
- Model server: `starting` (`creating_pod`, `booting`, `starting_models`, `checking`) → `ready` in 7 min 40 s →
  `down` 1 s after `docker compose stop models` (the stop took 6 s); `find_pods()` 0 for all three names.
- Explore: handbook search "return a parcel" ranked the return-policy chunk first (0.93), and the question gave a
  verified answer with an exact quote and its page 1 block highlighted. Ledger search "NW-214 clutch" ranked the
  page 2 table row first (0.99), and the question gave a verified answer with only that row highlighted.
- The first attempt failed on the Mac's disk, not the stack: free space dropped from 12 GB to 0 in two minutes
  during the first parse (macOS background downloads and 6 GB of swap besides Docker's disk), Docker's disk went
  read-only, and the database container died. Its jobs came back as a `timeout` parse and an index job that failed
  on a result written while the disk was full; re-parsing both fixed them. Keep 20 GB free for a rehearsal.
- The ledger's index job logged "lost its lease" 2 s after it started, yet it succeeded and its rows were
  searchable. Likely the heartbeat's renewal ran after `indexing.process` had finished the job and before
  `Heartbeat.__exit__` stopped it (`worker.py:38-56`). Not investigated further.

## Phase 2: prepare the host

**What to do (the user runs the console steps; the rest over `ssh docintel-vps`):**
1. **Snapshot** the VPS in Contabo's panel, and dump the database:
   `docker compose exec db pg_dump -U docintel docintel | gzip > ~/backup-$(date +%F).sql.gz`.
   Tag the running images: `docker tag lexer-studio-backend docintel-backend:m1` (and `lexer-studio-web`).
2. **Pod SSH key (V4):** on the host, `ssh-keygen -t ed25519 -N '' -f ~/docintel/secrets/runpod_ed25519`, then
   `chown 10001:10001` and `chmod 600` it (the container user is uid 10001, and ssh refuses a key others can read).
   The user adds the `.pub` line to RunPod (Settings → SSH Public Keys).
3. **Known host:** copy the line from the Mac's `~/.config/docintel/pod_known_hosts` to
   `~/docintel/secrets/pod_known_hosts` (readable by uid 10001).
4. **RunPod key (V5):** the user makes a key for the host (Settings → API Keys) that can create and delete pods.
5. **`.env`:** add `LEXER_STUDIO_MODEL_API_KEY` (the same as the Mac's: the pod's server checks it), the RunPod key,
   `LEXER_STUDIO_RUNPOD_NETWORK_VOLUME_ID`, `LEXER_STUDIO_RUNPOD_IMAGE`, and `LEXER_STUDIO_RUNPOD_POD_NAME=docintel-models-vps`.
   `chmod 600 .env`.
6. **Check the state:** `docker compose ps`, and counts only (no names): documents, those with retrieval on, and
   jobs queued or running. Deploy when no job is running, or accept that the worker finishes its job first.

**Result (2026-11-19):** done.
- Snapshot `Docintel-v1` (Contabo, 11:54; auto-deleted 2026-12-19). Dump `/root/backup-2026-11-19.sql.gz` (mode
  600, 9 tables); `docintel-backend:m1` and `docintel-web:m1` tagged.
- `secrets/runpod_ed25519` made on the host (comment `docintel-vps-pods`, its `.pub` added to RunPod) and the
  known-hosts line copied, both uid 10001, mode 600.
- `.env` was mode 644, now 600, backed up to `/root/env-before-phase2`; it gained the model API key, the volume, the
  image, `LEXER_STUDIO_RUNPOD_POD_NAME=docintel-models-vps`, and the host's own RunPod key (the user typed it on the
  host; scope: REST API read/write). The key lists pods (HTTP 200).
- State: five M1 services up; 23 GB of 193 GB disk used (171 GB free); 5 of 11 GB RAM used. 5 documents, none
  with retrieval on, no job queued or running. The database already has the chunk tables, so the reindex finds
  nothing to do.
- The account also holds two pods from M2a, `EXITED`, named `docintel-models-m2a` and
  `docintel-models-m2a-migration` (2026-11-03/04). No supervisor touches other names; they are the user's to keep or
  delete.

## Phase 3: deploy

**What to do:**
1. From the Mac: `scripts/push_host.sh docintel-vps`.
2. On the host: `docker compose build`, then `docker compose up -d`. The API and worker run `init_db()` on start,
   which adds the chunk tables and the M2c columns.
3. `docker compose logs models`: the supervisor starts in `down` (no demand), with no error.
4. `curl -s localhost:8000/v1/model-server` with the Studio key: `down`.
5. **Reindex (V7):** `docker compose run --rm api lexer-studio reindex`. Documents with retrieval on get index jobs; the
   supervisor starts a pod; the jobs run; 5 minutes after the last one, the pod is deleted.

**Verification:** `docker compose ps` shows six services up; the reindex ends with every queued job succeeded; the
`models` log shows the pod created, ready and deleted (ids and timings only).

**Rollback:** `docker compose down`, retag the `:m1` images as `latest`, restore the dump if a migration went
wrong, and `docker compose up -d`. The new columns and tables are additions: the M1 code ignores them.

**Result (2026-11-19):** done, from `main` at `8f951d6`.
- Pushed 92 changed files, none untracked. `docker compose build` on the host: `exit=0`; the image's bench parse
  ran at 7.42 s/page (`digital.pdf`, 2 pages). No job was queued or running at the restart.
- `docker compose up -d`: six services up. The worker loaded its models in 55 s; no error in any log. The
  supervisor started in `down` with no demand, and reads the key and `/scripts/model_server.sh`.
- Guards: the RunPod key is set in `models` only (`api`, `worker`, `janitor`, `web`: not set); published ports are
  only `127.0.0.1:8000` (api) and `127.0.0.1:3000` (web). `GET /v1/model-server`: `down`.
- Memory just after the start: worker 0.9 GB, every other service under 0.1 GB.
- `lexer-studio reindex`: 0 index jobs (no document has retrieval on), so no pod was created. The host key's create
  and delete are first exercised in Phase 4.

## Phase 4: verify on the host

**What to do:**
1. **Studio** over the SSH tunnel (`docs/deploy.md` §7): upload the two fixtures with retrieval on, then search and
   ask in Explore. A verified answer highlights its block, a ledger answer its row, and an unanswerable question
   says "Not found".
2. **Speed next to the GPU's region.** The open M2a item (search p95 under 1 s for 200 pages, measured end to end
   against the model server) and M2c's ask p95 (under 10 s), from the host, not through a tunnel from Australia:
   - `docker compose exec db createdb -U docintel docintel_eval`;
   - copy the stored parse result of `manual.pdf` from the Mac (fixture text), so the host doesn't parse 200 pages;
   - `docker compose run --rm -v ./backend/tests/fixtures:/backend/tests/fixtures:ro -v <result dir>:/results:ro
     api python tools/eval_search.py --haystack --result /results/manual.result.json --database-url
     postgresql+psycopg://docintel:<password>@db:5432/docintel_eval`, then the same with `tools/eval_ask.py`. The
     mount point is `/backend/tests/fixtures` because the tools find the golden files two levels above
     `tools/`, which is `/` in the image;
   - numbers only into `docs/m2c-eval.md`, under "On the host".
3. **Memory:** `docker stats --no-stream` while an index job runs. The worker held 5.8 GB idle and the stack had
   3.7 GB to spare at its worst on 2026-11-11; the `models` service adds about 150 MB.
4. **Two supervisors (V3):** with the host's pod running, start one on the Mac (its own pod name). Whether RunPod
   lets both pods mount the volume decides whether local evals and the host can run at once; record it in
   `docs/model-server.md`.

**Verification:** each check above has a result in `docs/m2c-eval.md` or `docs/model-server.md`; no pod left at the
end (`find_pods()` for both names).

**Result (2026-11-19):** done; one premise was wrong.
- Uploads with retrieval on started the host's first pod with its own RunPod key (create works), ready 482 s after
  creation; both fixtures parsed and indexed (50 and 52 entries). The pod was removed 5 min after the last demand
  (delete works); `find_pods()` 0 for every docintel name at the end.
- Studio over the tunnel: handbook search ranked the return-policy chunk first (0.93), its question was verified with
  the page 1 block highlighted, and an unanswerable question showed "Not found in this document" with the passages;
  the ledger question was verified with only the NW-214 row highlighted.
- Speed (`docs/m2c-eval.md`, "On the host"): search p95 2.16 s (target 1 s), ask p95 6.13 s (target 10 s); haystack
  accuracy 0.873, wrong `not_found` 0.091.
- **The premise "next to the GPU's region" is wrong:** the VPS is in Australia (18–98 ms from the Mac) and the pod
  262–295 ms away. Search time is mostly round trips, and the model clients drop idle connections after 2 s, so a
  new search pays about three round trips per model server. The 1 s target needs the GPU and the host on one
  continent, or fewer round trips per search.
- Memory: worker peak 2.0 GB, stack 2.5 GB of 11.7 GB while indexing.
- Two pods on one volume (V3): yes (`docs/model-server.md`, "Measured").
- Left on the host: the fixtures in the Studio org (two documents with retrieval on), the `docintel_eval` database,
  and `~/phase4-results` (fixture results and eval output).

## Costs and risks

- **Money:** a pod bills only while there is demand plus 5 idle minutes: about $0.10–0.25 per cold start at
  $0.57–0.89/h, and the volume about $2.10 a month. Only the user reaches Studio, so only the user creates demand.
  A low RunPod balance makes creates fail with HTTP 402 (seen 2026-11-18): set a balance alert.
- **The host holds new secrets:** a RunPod key that can spend money, the model API key and a pod SSH key. All are
  for the host alone (V4, V5), live in `.env` and `./secrets/` with mode 600, and reach only the `models` service
  (V2), except the model API key, which the API and worker need for their model calls.
- **A supervisor killed without SIGTERM** (`kill -9`, the host down): the pod's watchdog stops the models after
  7 minutes and deletes the pod (`docs/model-server.md`, measured 2026-11-17).
- **No GPU free in EU-RO-1:** the start fails and is retried every minute while there is demand; Studio shows the
  reason.

## Not in this plan

- A public domain, TLS and Studio login (SPEC §11.2): Studio stays behind the SSH tunnel.
- Table summaries (M2c Phase 7, paused), and the two haystack answers lost to `not_found` (`docs/m2c-eval.md`,
  "Answer fixes").
- More than one worker.
