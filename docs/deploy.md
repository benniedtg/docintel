# Deploying on one VPS (Docker Compose)

The stack in `compose.yaml`: Postgres (pgvector), API, worker, janitor and Studio, each in its own container.
Every port binds to 127.0.0.1: Studio has no login yet (SPEC §11.2), so it is reached over an SSH tunnel.
A public reverse proxy (Caddy, TLS) is added once there is a domain and Studio login.

Images: `backend/Dockerfile` (CPU-only torch, models fetched at build time, Tesseract for page orientation) and
`web/Dockerfile` (Next.js standalone).

Volumes: `pgdata`, `storage`, `ledger` and `writer-locks`. The worker and janitor share `writer-locks`: each
converter process holds a lock there while it may write, so when a worker container is killed mid-parse (out of
memory, `docker compose kill`, a redeploy past the 1 h grace), the janitor can still prove its converter gone
before a deletion purges anything (SPEC §3). Keep it a local volume on this host, never a network filesystem.
`docker compose up --scale worker=N` is safe: each converter has its own lock.

## 1. The host

Contabo **Cloud VPS 6**: 6 vCPU (AMD EPYC, shared), 12 GB RAM, 100 GB NVMe (SPEC §11.4). 12 GB holds one
worker plus the rest of the stack. When ordering:

- **Storage:** the NVMe option, not the larger SSD one.
- **Region:** near your users and the model server (RunPod EU-RO-1). Regions outside the EU can cost more; the
  checkout shows the total.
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
cp .env.example .env    # set POSTGRES_PASSWORD (openssl rand -hex 24), DOCINTEL_WORKER_THREADS=6, DOCINTEL_PER_PAGE_BUDGET_S=12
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

## Updating

```bash
scripts/push_host.sh docintel-vps                                   # from this Mac
docker compose build && docker compose up -d                        # on the host
```

A stopping worker finishes its current job first (`stop_grace_period: 1h`).
