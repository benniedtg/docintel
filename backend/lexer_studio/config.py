import os
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]

# A setting under its earlier name would be ignored, and a process could then use another database than the one it names.
if old := sorted(k for k in os.environ if k.startswith("DOCINTEL_") and "LEXER_STUDIO_" + k[9:] not in os.environ):
    raise RuntimeError(f"Settings now start with LEXER_STUDIO_. Rename: {', '.join(old)}")


class Settings(BaseSettings):
    """Runtime configuration, read from LEXER_STUDIO_* environment variables."""

    model_config = SettingsConfigDict(env_prefix="LEXER_STUDIO_", extra="ignore")

    database_url: str = "postgresql+psycopg://postgres@localhost:5433/docintel"
    storage_dir: Path = REPO_ROOT / "storage"

    max_upload_mb: int = 50
    max_pages: int = 500
    # Current files a notebook may hold (notebooks.py).
    notebook_max_files: int = 200

    # Pages are converted in chunks of at most chunk_pages (engine.convert). A chunk may take guard_s_per_page seconds
    # for each page, at least guard_min_s, before it counts as stuck: Docling then stops it, and its unfinished pages
    # are converted again in halves, down to single pages. Only a page that can't finish on its own fails. A job's
    # cap, all its attempts included, is max_timeout_s; it only stops a runaway (lexer_studio/parse/budget.py).
    chunk_pages: int = 16
    guard_s_per_page: float = 30
    guard_min_s: float = 180
    max_timeout_s: float = 14400
    # Job ownership, separate from the processing budget: a worker holds a lease of lease_s and a
    # heartbeat renews it every lease_s / 3. When a lease expires (worker crashed or hung), another
    # worker re-claims the job.
    lease_s: float = 60
    max_attempts: int = 3
    poll_interval_s: float = 1.0

    # Deletion. Backups of the database and storage keep deleted content until they expire, so a deletion
    # completes only once they have: "unknown" (the default: nothing declared, so no deletion is reported
    # complete), "none", or the retention window in days.
    backup_retention: str = "unknown"
    # Append-only record of accepted deletions, kept apart from the database and storage so that restoring
    # a backup of those cannot bring a deleted document back (deletion.apply_ledger runs at startup).
    deletion_ledger: Path = REPO_ROOT / "ledger" / "deletions.jsonl"
    janitor_poll_s: float = 2.0
    # Documents uploaded while this is set are permanently deleted this many hours after their first parse finished,
    # whatever its outcome and whatever happened since (deletion.expire_due); 0 keeps them until deleted by hand. Each
    # document keeps the value it was uploaded with.
    document_retention_hours: float = 48
    # Each converter process holds a lock on a file here while it may write (procs.hold_writer_lock), so the
    # janitor can prove it gone from another container. The worker and janitor must share it on one host's local
    # disk: on a network filesystem a lock is a lease, which proves nothing. Not backed up or restored.
    writer_locks: Path = REPO_ROOT / "writer-locks"

    # Model server (M2a+): vLLM, OpenAI-compatible, one process (and so one URL) per model (docs/model-server.md).
    # Indexing runs only when embedding_url is set; search needs both URLs. embedding_revision is the Hugging Face
    # commit the server runs (lexer_studio/gpu/models_app.py pins the same); it is recorded on every chunk set.
    embedding_url: str = ""
    reranker_url: str = ""
    model_api_key: str = ""
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embedding_revision: str = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    reranker_model: str = "Qwen/Qwen3-Reranker-0.6B"
    search_timeout_s: float = 5.0
    index_timeout_s: float = 60.0
    # The VLM (answers, M2c), on the same server: its own process and path. vlm_revision is the commit
    # lexer_studio/gpu/models_app.py pins.
    vlm_url: str = ""
    vlm_model: str = "Qwen/Qwen3.5-4B"
    vlm_revision: str = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    vlm_timeout_s: float = 30.0
    vlm_wait_s: float = 900.0
    vlm_per_page_budget_s: float = 5.0  # provisional until the public benchmark is complete

    # Managed model server (docs/model-server.md): with models_managed set, `lexer-studio models-supervisor` keeps the
    # model server's container on Modal while retrieval needs it and releases it after pod_idle_s without demand; the
    # API and worker wait for it. Without it, the model server is run by hand.
    models_managed: bool = False
    pod_idle_s: float = 300

    # Inference: "auto" picks MPS/CUDA when present; production VPS workers run "cpu".
    device: str = "auto"
    # The GPU parse service (lexer_studio/gpu/parse_app.py): its Modal app's name; empty parses here only. The worker then
    # needs a Modal token in its environment (MODAL_TOKEN_ID, MODAL_TOKEN_SECRET).
    parse_service: str = ""
    # How long a document waits for the service to take it (a GPU, a container) before it is parsed here instead.
    remote_wait_s: float = 600
    worker_threads: int = 4
    # Scanned pages oriented and straightened at a time; 0: worker_threads. The GPU service sets all its CPUs: its
    # converter processes (worker_threads each) are idle while a document is prepared.
    prep_threads: int = 0
    # Pages whose table structure is recognized at the same time: TableFormer reads one table at a time and keeps
    # only part of the CPU busy. 1: one page at a time.
    table_threads: int = 2
    render_scale: float = 2.0

    # The document VLM that reads the pages of a document parsed in vision mode (schema.ParseConfig; lexer_studio/vlmparse),
    # on our own model server. A page it cannot read is parsed by Docling. vlm_parser_model: "ovisocr3" (vision mode;
    # "paddleocr-vl" stays for evals). Vision needs vlm_parser_url. The server is unavailable when it does not answer
    # within vlm_parser_wait_s of the first refusal.
    vlm_parser_model: Literal["ovisocr3", "paddleocr-vl"] = "ovisocr3"
    vlm_parser_url: str = ""
    vlm_parser_page_timeout_s: float = 120.0
    vlm_parser_pages_in_flight: int = 4
    vlm_parser_wait_s: float = 900.0

    # Absolute links put into parse results.
    public_api_url: str = "http://localhost:8000"
    studio_url: str = "http://localhost:3000"


settings = Settings()
