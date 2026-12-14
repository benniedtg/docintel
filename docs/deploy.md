# Deploying on one VPS (Docker Compose)

The stack in `compose.yaml`: Postgres (pgvector), API, worker, janitor, the model supervisor (`models`) and Studio,
each in its own container.
Every port binds to 127.0.0.1: Studio has no login yet (SPEC §11.2), so it is reached over an SSH tunnel.
A public reverse proxy (Caddy, TLS) is added once there is a domain and Studio login.

Images: `backend/Dockerfile` (CPU-only torch, models fetched at build time, the page orientation model among them; Tesseract for
the pages it sees turned) and
`web/Dockerfile` (Next.js standalone).

Volumes: `pgdata`, `storage`, `ledger` and `writer-locks`. The worker and janitor share `writer-locks`: each
converter process holds a lock there while it may write, so when a worker container is killed mid-parse (out of
memory, `docker compose kill`, a redeploy past the 1 h grace), the janitor can still prove its converter gone
before a deletion purges anything (SPEC §3). Keep it a local volume on this host, never a network filesystem.
`docker compose up --scale worker=N` is safe: each converter has its own lock.

Documents expire: one uploaded while `DOCINTEL_DOCUMENT_RETENTION_HOURS` is set (48 by default; 0 turns it off) is
permanently deleted that many hours after its first parse finished, whatever its outcome; re-parses and extractions
don't extend it, and each document keeps the value it was uploaded with, so documents uploaded before the setting
existed, or while it was 0, never expire. The janitor sets `expires_at` (shown on the document) and deletes the due
ones each minute, as a user's `DELETE` would (the deletion's actor is `retention`), so the janitor must be running.

## 1. The host

Contabo **Cloud VPS 6**: 6 vCPU (AMD EPYC, shared), 12 GB RAM, 100 GB NVMe (SPEC §11.4). 12 GB holds one
worker plus the rest of the stack. When ordering:

- **Storage:** the NVMe option, not the larger SSD one.
- **Region:** near your users and the GPUs (Modal's `ap` region serves Australia). Regions outside the EU can
  cost more; the checkout shows the total.
- **Image:** Ubuntu 24.04.
- **Login:** add your SSH public key (`cat ~/.ssh/id_ed25519.pub`) if the order form offers it. Otherwise Contabo
  emails a root password: run `ssh-copy-id root@<the VPS IP>` from this Mac once, typing that password yourself,
  so every later login uses the key.

On this Mac, add to `~/.ssh/config`, then check `ssh docintel-vps true` works:

```
Host docintel-vps
  HostName <the VPS IP>
  User root
  IdentityFile ~/.ssh/id_ed25519
```

## 2. Harden SSH (on the host)

In `/etc/ssh/sshd_config`, set `PasswordAuthentication no`, then `systemctl restart ssh`. Keep the current session
open until a new `ssh docintel-vps` works.

## 3. Docker

Follow Docker's apt instructions for Ubuntu (docs.docker.com/engine/install/ubuntu), then `docker compose version`.

## 4. Push the code (from this Mac)

```bash
scripts/push_host.sh docintel-vps
```

## 5. Configure and start (on the host, in ~/docintel)

```bash
cp .env.example .env    # set POSTGRES_PASSWORD (openssl rand -hex 24), DOCINTEL_WORKER_THREADS=6,
                        # and the model settings (section 8 first)
docker compose build    # first build ~10-15 min: torch, Docling, model download, a test parse
docker compose up -d db api
docker compose run --rm api docintel create-org Studio   # prints the key once
# paste the key into .env as DOCINTEL_API_KEY, then:
docker compose up -d
docker compose ps
```

## 6. Measure (M1: memory and speed on the intended worker)

```bash
python3 scripts/measure_host.py
```

It takes about 15-30 minutes and writes `reports/host-<time>/summary.md`. The vCPUs are shared, and Contabo's vary
with the neighbours, so run it two or three times at different hours and compare the CPU steal line; a run with
high steal does not count. Copy the reports back to this Mac:

```bash
scp -r 'docintel-vps:docintel/reports/host-*' reports/
```

## 7. Studio

```bash
ssh -N -L 3000:127.0.0.1:3000 docintel-vps
```

Then open http://localhost:3000.

## 8. Retrieval and answers

Indexing, search and ask need the model server, `docintel-models` on Modal (`docs/model-server.md`). The `models`
service keeps it running while there is demand: a request every 30 s, none after 5 idle minutes, and Modal stops
the container about a minute later (§3 there). In `.env`:

- `DOCINTEL_EMBEDDING_URL`, `DOCINTEL_RERANKER_URL` and `DOCINTEL_VLM_URL`: all three the server's URL
  (`docs/model-server.md` §1).
- `DOCINTEL_MODEL_API_KEY`: a Modal proxy token made for this host alone (`docintel-models-vps`), as
  `<Modal-Key>.<Modal-Secret>`, so it can be revoked on its own (`docs/model-server.md` §2).

Then `docker compose up -d`, and `docker compose logs models` shows the supervisor waiting in `down`. Documents
parsed before retrieval came get their index with `docker compose run --rm api docintel reindex` (those with
retrieval on); the first job starts the server. The `models` service holds no Modal token and no storage: the proxy
token is the only key, as for the API and worker.

## 9. Parsing on a GPU

The worker sends each document to the GPU parse service on Modal (`backend/docintel/gpu/parse_app.py`, docs/parse-plan.md) and
parses it on this host only when no GPU comes within `DOCINTEL_REMOTE_WAIT_S` or the call fails. In `.env`:

- `DOCINTEL_PARSE_SERVICE=docintel-parse`, the deployed app's name.
- `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`: a token made for this host alone (modal.com → Settings → API Tokens),
  so it can be revoked on its own. Only the worker gets it.

Then `docker compose up -d worker`. Each published parse logs where it ran: `docker compose logs worker | grep
succeeded` shows `GPU (NVIDIA A10)`, `CPU (<why>)` or `copied from <result>` (an identical file, docs/worker.md).

### Vision parsing (M4)

A document is parsed `fast` (the default: the parse service above) or `vision` (its `parsing` setting, chosen in
Studio or on the API). Vision runs in this host's worker, which sends each page to the document VLM's own GPU app on
Modal (OvisOCR3, `backend/docintel/gpu/vlmparse_app.py`); a page the model can't read falls back to the parser on this
host's CPU. Vision never goes to the parse service, so a vision page bills only the VLM's GPU.

Deploy the app from this Mac under its production name (the default name is the dev app):

```bash
cd backend && DOCINTEL_VLMPARSE_APP=docintel-vlmparse .venv/bin/modal deploy -m docintel.gpu.vlmparse_app
```

Its GPU runs in Modal's `ap` region unless `DOCINTEL_MODELS_COMPUTE_REGION` is set (empty: any region) at deploy time.
`ap` had no free A10 for hours on 2026-12-13; page round trips matter little next to about 4.5 s of model time a
page, so any region works for speed, but page images then leave the region. In `.env`:

- `DOCINTEL_VLM_PARSER_URL`: the `ovisocr3` server URL the deploy prints.
- `DOCINTEL_MODEL_API_KEY`: already set for the model server; the VLM app checks the same key.

Without `DOCINTEL_VLM_PARSER_URL`, a vision request is refused (`422 vision_unavailable`). Queuing a vision job wakes
the app (a cold start took about 4.5 minutes); the worker waits for it up to `DOCINTEL_VLM_PARSER_WAIT_S` (900 s), then
parses the remaining pages fast. The vision parse version is
`docker compose exec worker python -c "from docintel.parse import version; print(version.parse_version('vision'))"`;
it changes with `docintel/vlmparse`, the app file or the model's revision, so deploy the VLM app from the same commit.

## Updating

```bash
scripts/push_host.sh docintel-vps                                   # from this Mac
docker compose build && docker compose up -d                        # on the host
```

`push_host.sh` copies the working tree, uncommitted files included. To ship exactly a commit instead:
`git archive HEAD | ssh docintel-vps 'tar -x --no-same-owner -C docintel'`.

Deploy the parse service from the same commit (`cd backend && .venv/bin/modal deploy -m docintel.gpu.parse_app`, from this
Mac), and the model server too when `backend/docintel/gpu/models_app.py` changed (`-m docintel.gpu.models_app`). The
parse version must equal the worker's (`docker compose exec worker python -c "from docintel.parse import version;
print(version.parse_version())"`): results the service makes carry its version, and an identical file's result is
reused only when it matches the worker's (docs/worker.md).

A stopping worker finishes its current job first (`stop_grace_period: 1h`).
