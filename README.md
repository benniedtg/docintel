# docintel

Turns PDFs and scanned images into structured, cited data: layout blocks, text and tables with bounding boxes
(M1), then chunking and hybrid search inside a document (M2a). The design is in `SPEC.md`.

This page runs it on a laptop (macOS with Apple silicon; Linux works the same with its own package manager;
Windows through WSL2, see [Windows](#windows-wsl2)). For one server with Docker Compose, see `docs/deploy.md`.

```
Studio (Next.js, :3000) → API (FastAPI, :8000) → Postgres (:5433) ← worker (parse and index jobs)
                                     ↘ storage/ (files, results)  ↙
Optional, for search and answers: model server (vLLM on a GPU, on Modal, over HTTPS)
```

## 1. Prerequisites

| Tool | Why | Install (macOS) |
|---|---|---|
| Python 3.12 + uv | backend | `curl -LsSf https://astral.sh/uv/install.sh \| sh` (uv fetches Python 3.12 itself) |
| PostgreSQL 18 + pgvector | metadata, job queue, search index | `brew install postgresql@18 pgvector` |
| Tesseract | page orientation of scanned pages (skipped with a warning if missing) | `brew install tesseract` |
| Node.js 22 + pnpm | Studio | `brew install node pnpm` (or nvm + `corepack enable`) |

Put Postgres 18's tools first on your `PATH`, so `scripts/dev_db.sh` finds `initdb` and `pg_ctl`:

```bash
echo 'export PATH="/opt/homebrew/opt/postgresql@18/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc
```

Check: `pg_ctl --version` prints 18.x.

## 2. Database

```bash
scripts/dev_db.sh
```

It creates a cluster in `.pgdata/` on port 5433 (first run only), starts it, and creates the `docintel`,
`docintel_test` and `docintel_eval` databases. The backend's default `DOCINTEL_DATABASE_URL` already points at it
(`postgresql+psycopg://postgres@localhost:5433/docintel`). Stop it with `scripts/dev_db.sh stop`.

## 3. Backend

```bash
cd backend
uv sync                                   # installs the backend and its dev tools into backend/.venv
uv run docintel init-db                   # creates the tables (and the pgvector extension)
uv run docintel create-org "Local"        # prints an org id and an API key, once: copy the key
```

The key starts with `dik_`. To allow deleting documents from Studio, give it that permission:

```bash
uv run docintel grant-scope <first 12 characters of the key> documents:delete
```

Run each of these in its own terminal, from `backend/`:

```bash
uv run docintel api          # HTTP API on http://127.0.0.1:8000 (docs at /docs)
```

```bash
uv run docintel worker       # parses uploads; loads the models once, about 10 s
```

```bash
uv run docintel janitor      # optional: finishes document deletions
```

The first parse downloads the layout and table models from Hugging Face.
On Apple silicon the layout model runs on the GPU (MPS); set `DOCINTEL_DEVICE=cpu` to measure CPU-only speed.

The backend reads settings from `DOCINTEL_*` environment variables only (it does not load `.env`). The defaults
suit a laptop; the full list is in `backend/docintel/config.py`. Files and results go to `storage/`.

## 4. Studio (web)

```bash
cd web
pnpm install
cat > .env.local <<'EOF'
DOCINTEL_API_URL=http://127.0.0.1:8000
DOCINTEL_API_KEY=<the dik_... key from step 3>
EOF
pnpm dev
```

Open http://localhost:3000, upload a PDF, PNG, JPEG or TIFF, and watch it parse. Studio calls the API through its
own server (`web/app/api/[...path]/route.ts`), so the key never reaches the browser.

## 5. Search Retrieval

Parsing works without it. Chunking, indexing, search and ask need the embedding model, the reranker and the VLM,
which run on a GPU model server (vLLM on Modal), not on the laptop. Set it up with `docs/model-server.md` (deploy,
then a proxy token and `~/.config/docintel/models.env`), then start the API and worker with:

```bash
set -a; . ~/.config/docintel/models.env; set +a
uv run docintel models-check      # the three models answer as search and answers need
uv run python -m docintel.parse.figure_classifier   # once: installs the model that labels figures for the VLM
```

Then turn retrieval on for a document in Studio's Configuration panel (it is off by default), or index documents
parsed earlier with `uv run docintel reindex`. With `DOCINTEL_MODELS_MANAGED=true`, run `uv run docintel
models-supervisor` beside them: it keeps the server running while retrieval needs it (managed mode, same doc).

## 6. Tests and tools

From `backend/`, with the database from step 2 running:

```bash
uv run pytest                      # uses the docintel_test database
uv run python tools/bench.py       # speed and memory per fixture type
uv run python tools/eval_search.py # search quality; needs the model server (step 5)
```

## Windows (WSL2)

docintel does not run on Windows itself: the API, worker and janitor import Unix-only modules (`fcntl` for the
writer locks deletion relies on, `resource` for memory stats) and call `ps`, and `scripts/dev_db.sh` is a bash
script. It runs in WSL2, which is Linux.

1. In PowerShell as administrator, install Ubuntu, restart when asked, then open the Ubuntu terminal:

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

2. Clone the repo inside the Linux home folder (`~/docintel`), not under `/mnt/c/...`: file locks are unreliable
   on the Windows drive, and file access there is slow.

3. Install the tools (Ubuntu 24.04 ships Postgres 16, so Postgres 18 comes from the PostgreSQL apt repository):

   ```bash
   sudo apt update && sudo apt install -y curl git tesseract-ocr postgresql-common
   sudo /usr/share/postgresql-common/pgdg/apt.postgresql.org.sh
   sudo apt install -y postgresql-18 postgresql-18-pgvector
   sudo locale-gen en_US.UTF-8     # dev_db.sh starts Postgres with this locale
   echo 'export PATH="/usr/lib/postgresql/18/bin:$PATH"' >> ~/.bashrc
   curl -LsSf https://astral.sh/uv/install.sh | sh
   curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash
   source ~/.bashrc
   nvm install 22 && corepack enable   # Node 22 and pnpm
   ```

   The Postgres package also starts its own server on port 5432; docintel's runs separately on 5433.

4. Follow steps 2–6 above unchanged, in the Ubuntu terminal. Open Studio at http://localhost:3000 in a Windows
   browser (WSL2 forwards localhost).

Everything runs on the CPU: on Linux the backend installs CPU-only torch, so parsing is slower than on Apple
silicon.

**Alternative: Docker Desktop** (with its WSL2 backend) runs the whole stack from `compose.yaml`; follow
`docs/deploy.md` from step 5, in the repo folder.

## Troubleshooting

- **`initdb: command not found` or the wrong version:** Postgres 18's `bin` is not first on `PATH` (step 1).
- **`extension "vector" is not available`:** `brew install pgvector`, then `uv run docintel init-db` again.
- **Postgres won't start:** read `.pgdata/server.log`. Another server on port 5433? Set `DOCINTEL_PG_PORT` for
  `dev_db.sh` and `DOCINTEL_DATABASE_URL` to match.
- **Studio says "DOCINTEL_API_KEY is not set for Studio":** create `web/.env.local` (step 4) and restart `pnpm dev`.
- **Uploads stay queued:** the worker isn't running, or points at another database.
- **Search returns `503 model_server_unavailable`:** the tunnel is down or the `DOCINTEL_*_URL` variables are not
  set in the API's terminal (step 5).
