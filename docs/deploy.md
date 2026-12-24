# Deploying on one VPS (Docker Compose)

The stack in `compose.yaml`: Postgres (pgvector), API, the two workers, janitor, the model supervisor (`models`) and Studio,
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

Documents expire: one uploaded while `LEXER_STUDIO_DOCUMENT_RETENTION_HOURS` is set (48 by default; 0 turns it off) is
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
cp .env.example .env    # set POSTGRES_PASSWORD (openssl rand -hex 24), LEXER_STUDIO_WORKER_THREADS=6,
                        # and the model settings (section 8 first)
docker compose build    # first build ~10-15 min: torch, Docling, model download, a test parse
docker compose up -d db api
docker compose run --rm api lexer-studio create-org Studio   # prints the key once
# paste the key into .env as LEXER_STUDIO_API_KEY, then:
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

Indexing, search and ask need the model server, `lexer-studio-models` on Modal (`docs/model-server.md`). The `models`
service keeps it running while there is demand: a request every 30 s, none after 5 idle minutes, and Modal stops
the container about a minute later (§3 there). In `.env`:

- `LEXER_STUDIO_EMBEDDING_URL`, `LEXER_STUDIO_RERANKER_URL` and `LEXER_STUDIO_VLM_URL`: all three the server's URL
  (`docs/model-server.md` §1).
- `LEXER_STUDIO_MODEL_API_KEY`: a Modal proxy token made for this host alone (`docintel-models-vps`), as
  `<Modal-Key>.<Modal-Secret>`, so it can be revoked on its own (`docs/model-server.md` §2).

Then `docker compose up -d`, and `docker compose logs models` shows the supervisor waiting in `down`. Documents
parsed before retrieval came get their index with `docker compose run --rm api lexer-studio reindex` (those with
retrieval on); the first job starts the server. The `models` service holds no Modal token and no storage: the proxy
token is the only key, as for the API and worker.

## 9. Parsing on a GPU

The worker sends each document to the GPU parse service on Modal (`backend/lexer_studio/gpu/parse_app.py`, docs/parse-plan.md) and
parses it on this host only when no GPU comes within `LEXER_STUDIO_REMOTE_WAIT_S` or the call fails. In `.env`:

- `LEXER_STUDIO_PARSE_SERVICE=lexer-studio-parse`, the deployed app's name.
- `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`: a token made for this host alone (modal.com → Settings → API Tokens),
  so it can be revoked on its own. Only the worker gets it.

Then `docker compose up -d worker`. Each published parse logs where it ran: `docker compose logs worker | grep
succeeded` shows `GPU (NVIDIA A10)`, `CPU (<why>)` or `copied from <result>` (an identical file, docs/worker.md).

### Vision parsing (M4)

A document is parsed `fast` (the default: the parse service above) or `vision` (its `parsing` setting, chosen in
Studio or on the API). Vision runs in this host's worker, which sends each page to the document VLM's own GPU app on
Modal (OvisOCR3, `backend/lexer_studio/gpu/vlmparse_app.py`); a page the model can't read falls back to the parser on this
host's CPU. Vision never goes to the parse service, so a vision page bills only the VLM's GPU.

Deploy the app from this Mac under its production name (the default name is the dev app):

```bash
cd backend && LEXER_STUDIO_VLMPARSE_APP=lexer-studio-vlmparse .venv/bin/modal deploy -m lexer_studio.gpu.vlmparse_app
```

Its GPU runs in Modal's `ap` region unless `LEXER_STUDIO_MODELS_COMPUTE_REGION` is set (empty: any region) at deploy time.
`ap` had no free A10 for hours on 2026-12-13, so the app falls back to an L40S (about 1.5x the price per hour) when no
A10 is free. Page round trips matter little next to about 4.5 s of model time a page, so any region works for speed,
but page images then leave the region. In `.env`:

- `LEXER_STUDIO_VLM_PARSER_URL`: the `ovisocr3` server URL the deploy prints.
- `LEXER_STUDIO_MODEL_API_KEY`: already set for the model server; the VLM app checks the same key.

Without `LEXER_STUDIO_VLM_PARSER_URL`, a vision request is refused (`422 vision_unavailable`). Queuing a vision job wakes
the app (a cold start took about 4.5 minutes); the worker waits for it up to `LEXER_STUDIO_VLM_PARSER_WAIT_S` (900 s), then
parses the remaining pages fast. The vision parse version is
`docker compose exec worker python -c "from lexer_studio.parse import version; print(version.parse_version('vision'))"`;
it changes with `lexer_studio/vlmparse`, the app file or the model's revision, so deploy the VLM app from the same commit.

## 10. Connect the existing VPS to GitHub Actions

### Record the live M4 baseline

Do this once, from the existing VPS admin account. Confirm the install directory, Compose project, loopback ports
and healthy services. The examples use `/root/docintel`, project `docintel`, user `root`, and the existing ports
3000 and 8000. Use the same Docker daemon and Compose project for manual commands. The release script expects
Ubuntu's Bash, Python 3, curl, gzip, GNU coreutils, flock and the Docker Compose plugin (v2 or later).

Obtain the code fingerprint from a trusted checkout on your workstation:

```bash
git rev-parse ffb35402529a57bc4ce80ea4d2f4757dde845d0c:backend/docintel/gpu
```

On the VPS, set `gpu` to the printed fingerprint. Check that the six app services and the recorded database belong
to the expected project and that each service has its usual replica count. In this example there is one replica per
service. Compare these observations with the existing M4 deployment before recording the baseline.

```bash
set -euo pipefail
umask 077
cd /root/docintel
project=docintel
baseline=ffb35402529a57bc4ce80ea4d2f4757dde845d0c
gpu='paste-40-character-git-tree-fingerprint'
[[ $gpu =~ ^[0-9a-f]{40}$ ]]
dc=(docker compose --project-name "$project" --env-file .env -f compose.yaml)

"${dc[@]}" ps
"${dc[@]}" config --volumes
database=$("${dc[@]}" ps -q db)
[[ $database =~ ^[0-9a-f]{64}$ ]]
for service in db api worker worker-models janitor models web; do
  id=$("${dc[@]}" ps -q "$service")
  [[ $id =~ ^[0-9a-f]{64}$ ]]
  docker inspect --format '{{.Name}} {{.State.Status}} {{.RestartCount}} {{range .Mounts}}{{.Name}} {{end}}' "$id"
done
parse=$("${dc[@]}" exec -T worker python -c \
  'from docintel.parse.version import parse_version; print(parse_version())')
[[ $parse =~ ^[0-9a-f]{32}$ ]]
backend_id=$(docker inspect --format '{{.Image}}' "$("${dc[@]}" ps -q worker)")
for service in api worker-models janitor models; do
  [[ $(docker inspect --format '{{.Image}}' "$("${dc[@]}" ps -q "$service")") == "$backend_id" ]]
done
web_id=$(docker inspect --format '{{.Image}}' "$("${dc[@]}" ps -q web)")

# Capture the running image IDs and the exact Compose file before editing it.
test ! -e .deploy/state
install -d -m 700 .deploy/releases/baseline /root/backups
cp compose.yaml .deploy/releases/baseline/live-compose.yaml
docker image tag "$backend_id" "docintel-backend:$baseline"
docker image tag "$web_id" "docintel-web:$baseline"
sed -E 's/(image: )docintel-backend$/\1${DOCINTEL_BACKEND_IMAGE:-docintel-backend}/;
        s/(image: )docintel-web$/\1${DOCINTEL_WEB_IMAGE:-docintel-web}/' \
  .deploy/releases/baseline/live-compose.yaml > .deploy/releases/baseline/compose.yaml
DOCINTEL_BACKEND_IMAGE="docintel-backend:$baseline" DOCINTEL_WEB_IMAGE="docintel-web:$baseline" \
  docker compose --project-name "$project" --project-directory "$PWD" --env-file .env \
    -f .deploy/releases/baseline/compose.yaml config --images
printf '%s %s %s docintel-backend:%s docintel-web:%s\n' "$baseline" "$parse" "$gpu" "$baseline" "$baseline" \
  > .deploy/releases/baseline/manifest
printf 'baseline - - %s\n' "$database" > .deploy/state
```

Confirm that the image check lists the baseline tags plus the existing database image. It assumes the live file
uses the original `image: docintel-backend` and `image: docintel-web` defaults. If the live file has different
image lines, adapt those lines in the saved copy so the baseline tags resolve. Record the database ID and mount
names printed above for the first-release verification. Leave the live files in place until the first rollout.

### Install the forced command and configure the production environment

Install `scripts/deploy_vps.sh` from the reviewed deployment change in an absolute admin-owned path. As root
on the VPS, from the directory containing that trusted copy:

```bash
install -d -m 755 /etc/docintel
install -o root -g root -m 755 scripts/deploy_vps.sh /usr/local/sbin/docintel-deploy
install -o root -g root -m 644 compose.yaml /etc/docintel/approved-compose.yaml
cat > /etc/docintel/deploy.conf <<'CONF'
INSTALL_DIR=/root/docintel
COMPOSE_PROJECT_NAME=docintel
BACKUP_DIR=/root/backups
CONF
chmod 600 /etc/docintel/deploy.conf
/usr/local/sbin/docintel-deploy status
```

Generate a dedicated key for GitHub Actions. Put its public key in the VPS deploy user's `authorized_keys` with
these options on the same line:

```text
restrict,command="/usr/local/sbin/docintel-deploy" ssh-ed25519 <public-key-data>
```

The key can deploy images from the two Lexer Studio packages with the administrator-approved Compose file.
Restrict its private half to the `production` environment on GitHub and treat it as a production credential. In that environment allow deployments
from `main`, set `VPS_HOST` (IPv4 address or DNS name on SSH port 22) and `VPS_USER` as variables, then set
`VPS_SSH_PRIVATE_KEY` and `VPS_KNOWN_HOSTS` as secrets. Obtain the pinned OpenSSH known-hosts line from the
trusted VPS admin session or verify its fingerprint out of band. Test the dedicated key with strict host-key
checking. `status` prints the current commit, parse version, GPU tree fingerprint and pending commit (or `-`).

Use private GHCR packages `ghcr.io/benniedtg/lexer-studio-backend` and `ghcr.io/benniedtg/lexer-studio-web`. Link
both to the repository and give this repository Actions access if the package settings require it. The publish job
gets package write access. The deploy job's short-lived read token is used only to pull the two digests, via its
own temporary Docker config. The backend build cache stays in the private backend package under the
`buildcache` tag. The VPS stores app credentials in its existing private `.env`.

## Updating

### Deploy from GitHub Actions

1. Merge M4 into `main` in a way that keeps commit `ffb3540` in its ancestry. A squash or rebase that
   rewrites M4's commit IDs fails the deployment check. The selected commit also has to descend from the
   VPS's last healthy release.
2. Open **Actions → Deploy Lexer Studio → Run workflow**, select **main**, and run it with the default settings.
   GitHub runs both PR checks, publishes the two images, and passes their immutable digests to the VPS.
3. If the guard detects a different parse version or GPU tree, deploy the matching Modal apps from the exact
   **release SHA**. From `backend/` in that checkout, use `uv run --locked modal deploy -m lexer_studio.gpu.parse_app`.
   Also deploy `lexer_studio.gpu.models_app` when it changed, and the vision app when it changed, under its production
   name: `LEXER_STUDIO_VLMPARSE_APP=lexer-studio-vlmparse uv run --locked modal deploy -m lexer_studio.gpu.vlmparse_app`
   (without the name it deploys the dev app; §9, "Vision parsing").
   Rerun the manual workflow with **modal_deployed** checked. This checkbox records the operator's confirmation.
4. Allow the worker up to an hour to finish its current job. The workflow has up to 90 minutes for the VPS
   deployment job. The script applies the candidate schema, atomically installs the pins and Compose file, and
   replaces the six app services while keeping Postgres. It records the release as healthy after checking
   Studio, the API, all six services and the running worker's parse version.

Verify through the Studio tunnel that an existing document is accessible. On the VPS, use
`/usr/local/sbin/docintel-deploy status`, `docker compose config --images` and `docker compose ps`; use the
recorded project name if it differs from Compose's default. Confirm the expected image digests, that
the backup path printed in the workflow exists (typically `~/backups/pre-<full-release-sha>.sql.gz`), and that the
database container and named volumes match the baseline. Attempts for the same SHA retain the first snapshot and
save later backups with distinct filenames. Keep both the current and previous release images available locally. Before pruning old releases'
images, check that no rollback target or pending deployment references them. Avoid broad image or volume pruning.

A release must use the exact Compose file approved by the VPS administrator. When a release changes Compose,
review the change from a trusted checkout of the release SHA, transfer that exact file through the admin session,
and install it at `/etc/docintel/approved-compose.yaml` using the command above. The deploy script rejects
unapproved files before Docker reads them. Rollback uses the previously saved Compose file.

The approved file must keep the same database service, named volumes, service volume mounts and port
bindings. Changes to these settings need a separate maintenance procedure. Set the image pins only through the
deploy script. Treat manual edits to Compose and deploy state as maintenance and coordinate them with the deploy lock.

### Move a running host to the Lexer Studio names (once)

The release that renames the code changes the settings (`DOCINTEL_*` to `LEXER_STUDIO_*`), the images and the Modal apps.
The database, the Compose project with its volumes, and the server's folders keep the earlier name, so no data moves.
Old and new Modal apps run side by side: the live release keeps the old ones until the switch, and a rollback needs them.

1. From a clean checkout of the release SHA, in `backend/`, deploy the three apps under their new names:

   ```bash
   uv run --locked modal deploy -m lexer_studio.gpu.parse_app
   uv run --locked modal deploy -m lexer_studio.gpu.models_app
   LEXER_STUDIO_VLMPARSE_APP=lexer-studio-vlmparse uv run --locked modal deploy -m lexer_studio.gpu.vlmparse_app
   ```

   Then start the model server once, before the switch: its first start takes 5–12 minutes. With the settings of
   [model-server.md](model-server.md) §2 pointing at the new URL, run `uv run lexer-studio models-check`.

2. On the VPS, in `/root/docintel`, add a copy of every setting under its new name. The old lines stay, for a rollback:

   ```bash
   cp -p .env .env.before-rename
   sed -nE '/^DOCINTEL_(BACKEND|WEB)_IMAGE=/d; /^DOCINTEL_/{s//LEXER_STUDIO_/; /^LEXER_STUDIO_([A-Z_]*URL|PARSE_SERVICE)=/s/docintel-/lexer-studio-/g; p;}' .env.before-rename >> .env
   ```

   It also points the new lines at the new Modal apps: `LEXER_STUDIO_PARSE_SERVICE`, the three model URLs and
   `LEXER_STUDIO_VLM_PARSER_URL`. Check them against the URLs step 1 printed. The model key works for both.
3. Install `scripts/deploy_vps.sh` and `compose.yaml` of the release SHA with the two `install -o root` commands of §10.
   The new script runs releases from before and after the rename. `docintel-deploy status` must still print the live release.
4. Run the workflow with **modal_deployed** checked. Its first build has no cache under the new image names, so it takes longer.
5. Parse one document in each mode and ask it a question. `docker compose logs worker` must show the GPU, not the CPU.

To go back, run `/usr/local/sbin/docintel-deploy rollback --modal-ready`: the old apps still run. Once no such rollback is
wanted, delete the `DOCINTEL_*` lines from `.env`, stop the three old Modal apps and delete the two old GHCR packages.

### Roll back a release

If a rollout fails after recording a pending release, `status` still reports the last healthy commit and shows
the pending SHA separately. A failed smoke check leaves the candidate containers in place and blocks new deploys.
Inspect the services on the VPS, then check compatibility before rolling back.

- Confirm that the target code works with the current schema. `init-db` can change or drop constraints. A code
  rollback leaves the database schema and data at their current state.
- Confirm that Modal matches the target version. If the target's parse version or GPU code differs, deploy the
  matching Modal apps from the target commit before proceeding. Run the local command with `--modal-ready` to
  confirm that step.
- If the old code needs the old database, plan database recovery separately. Restoring the pre-release dump
  would discard database writes after the snapshot. Account for document files on the storage volume and the
  shared deletion ledger when planning recovery.

From the VPS admin session:

```bash
/usr/local/sbin/docintel-deploy status
/usr/local/sbin/docintel-deploy rollback
# After restoring matching Modal apps when required:
# /usr/local/sbin/docintel-deploy rollback --modal-ready
docker compose config --images
docker compose ps
```

#### Roll back past notebooks

Releases up to `f4abbb7` know nothing of notebooks. They recreate the index `uq_chunk_sets_identity` when they start,
which fails while a document has an index entry set with file context beside one without, and the API won't start.
Before rolling back to one of them, look for such documents:

```bash
docker compose exec -T db psql -U docintel -d docintel -Atc "select count(*) from (select 1 from chunk_sets group by parse_result_id, mode, chunk_size, embedding_model, chunker, summary_model having count(*) > 1) d"
```

At 0 nothing more is needed. Otherwise take a backup, stop `api`, `worker`, `worker-models` and `janitor`, and remove
the sets that have file context. These are the search indexes of notebook files: the files and their parse results
stay, and after the next upgrade `lexer-studio reindex` builds the sets again.

```bash
docker compose exec -T db psql -U docintel -d docintel -1 -c "delete from chunks where chunk_set_id in (select id from chunk_sets where file_context is not null)" -c "delete from chunk_sets where file_context is not null"
```

The old release also lists notebook files as ordinary documents.

#### Roll back past page summaries

Releases up to `2157daf` know nothing of page summaries. They recreate the index `uq_chunk_sets_identity_fc` when they
start, which fails while a notebook file has an entry set with page summaries beside its older one, and the API won't
start. Where they do start, a search that meets a page's entry fails. Before rolling back to one of them, take a backup,
stop `api`, `worker`, `worker-models` and `janitor`, and remove the sets with page summaries. Files and parse results stay:

```bash
docker compose exec -T db psql -U docintel -d docintel -1 -c "delete from chunks where chunk_set_id in (select id from chunk_sets where page_model is not null)" -c "delete from chunk_sets where page_model is not null"
```

Then run `lexer-studio reindex` on the old release, for the files added since, which have no other set.

#### After a rollback

With a pending release, rollback reapplies the last healthy release. After a healthy release, rollback uses its
recorded predecessor. It reapplies the saved Compose file and image pins, then runs the same smoke checks to
confirm recovery. Practice with a Studio-only release first. After rollback, check that the visible change is
reverted, an existing document is reachable, and the image references and database identity are as expected.
