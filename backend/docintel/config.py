from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration, read from DOCINTEL_* environment variables."""

    model_config = SettingsConfigDict(env_prefix="DOCINTEL_", extra="ignore")

    database_url: str = "postgresql+psycopg://postgres@localhost:5433/docintel"
    storage_dir: Path = REPO_ROOT / "storage"

    max_upload_mb: int = 50
    max_pages: int = 500

    # Processing time for n pages: min(max_timeout_s, startup_budget_s + per_page_budget_s * n). A job gets
    # this for all its pages, covering every stage; each conversion pass gets it for the pages it converts,
    # capped by what is left of the job's budget (docintel/parse/budget.py).
    startup_budget_s: float = 120
    per_page_budget_s: float = 5
    max_timeout_s: float = 3600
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

    # Model server (M2a+): vLLM, OpenAI-compatible, one process (and so one URL) per model (docs/model-server.md).
    # Indexing runs only when embedding_url is set; search needs both URLs. embedding_revision is the Hugging Face
    # commit the server runs (scripts/model_server.sh pins the same); it is recorded on every chunk set.
    embedding_url: str = ""
    reranker_url: str = ""
    model_api_key: str = ""
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embedding_revision: str = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    reranker_model: str = "Qwen/Qwen3-Reranker-0.6B"
    search_timeout_s: float = 5.0
    index_timeout_s: float = 60.0

    # Managed model server (docs/model-server.md): with runpod_api_key set, `docintel models-supervisor` creates a
    # RunPod pod on the model volume when retrieval needs one, and deletes it after pod_idle_s without demand.
    # Without it, the model server is run by hand. List settings take JSON in the environment.
    runpod_api_key: str = ""
    runpod_network_volume_id: str = ""
    runpod_data_center: str = "EU-RO-1"  # the volume's: a pod can only mount a volume in its own data center
    # Tried in this order: the cheapest first, the RTX 4090 ($0.89/h) only when nothing else is free.
    runpod_gpu_types: list[str] = [
        "NVIDIA RTX A4500", "NVIDIA RTX A5000", "NVIDIA RTX PRO 4000 Blackwell", "NVIDIA L4", "NVIDIA A40",
        "NVIDIA GeForce RTX 4090",
    ]
    # Hosts' CUDA versions to accept; empty: any. RunPod's list ends at 13.0, so it cannot name newer drivers, and
    # filtering on it found no host. model_server.sh start refuses a driver older than CUDA 13 instead.
    runpod_cuda_versions: list[str] = []
    runpod_image: str = ""  # the RunPod PyTorch template's image: it runs sshd with the account's keys
    pod_ssh_key: Path = Path.home() / ".ssh" / "runpod_ed25519"
    pod_known_hosts: Path = Path.home() / ".config" / "docintel" / "pod_known_hosts"
    pod_idle_s: float = 300
    pod_heartbeat_s: float = 60

    # Inference: "auto" picks MPS/CUDA when present; production VPS workers run "cpu".
    device: str = "auto"
    worker_threads: int = 4
    render_scale: float = 2.0

    # Absolute links put into parse results.
    public_api_url: str = "http://localhost:8000"
    studio_url: str = "http://localhost:3000"


settings = Settings()
