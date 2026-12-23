import json
import uuid
from collections.abc import Iterator
from datetime import datetime

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import (
    DDL, JSON, BigInteger, Computed, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint,
    create_engine, event, func, text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from docintel.config import settings
from docintel.schema import EnhanceConfig, ParseConfig, RetrievalConfig

engine = create_engine(settings.database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(engine, expire_on_commit=False)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def get_session() -> Iterator[Session]:
    with SessionLocal() as session:
        yield session


# json.dumps writes ": " (a bare ":1000" would read as a bind parameter in text()).
_DEFAULT_RETRIEVAL = json.dumps(RetrievalConfig().model_dump())
_DEFAULT_ENHANCE = json.dumps(EnhanceConfig().model_dump())
_DEFAULT_PARSING = json.dumps(ParseConfig().model_dump())

# Columns added to tables that already existed: (table, column, definition). create_all only creates missing
# tables; Alembic replaces this before the first customer deploy (SPEC.md).
_ADDED_COLUMNS = [
    ("documents", "latest_parse_result_id",
     "VARCHAR(40) CONSTRAINT fk_documents_latest_parse_result REFERENCES parse_results(id)"),
    ("jobs", "budget_s", "DOUBLE PRECISION"),
    ("jobs", "deadline_at", "TIMESTAMP WITH TIME ZONE"),
    ("jobs", "writer_host", "VARCHAR(255)"),
    ("jobs", "writer_pid", "INTEGER"),
    ("jobs", "writer_started", "DOUBLE PRECISION"),
    ("jobs", "writer_stopped_at", "TIMESTAMP WITH TIME ZONE"),
    ("jobs", "writer_lock", "VARCHAR(64)"),
    ("jobs", "stage", "VARCHAR(20)"),
    ("jobs", "eta_at", "TIMESTAMP WITH TIME ZONE"),
    ("documents", "lifecycle", "VARCHAR(20) NOT NULL DEFAULT 'active'"),
    ("documents", "deletion_requested_at", "TIMESTAMP WITH TIME ZONE"),
    ("documents", "providers_used", "JSONB NOT NULL DEFAULT '[]'::jsonb"),
    ("api_keys", "scopes", "JSONB NOT NULL DEFAULT '[]'::jsonb"),
    ("parse_results", "phase", "VARCHAR(20) NOT NULL DEFAULT 'final'"),
    ("documents", "retrieval", f"JSONB NOT NULL DEFAULT '{_DEFAULT_RETRIEVAL}'::jsonb"),
    ("documents", "enhance", f"JSONB NOT NULL DEFAULT '{_DEFAULT_ENHANCE}'::jsonb"),
    ("documents", "parsing", f"JSONB NOT NULL DEFAULT '{_DEFAULT_PARSING}'::jsonb"),
    ("chunk_sets", "chunker", "INTEGER NOT NULL DEFAULT 1"),
    ("chunk_sets", "summary_model", "VARCHAR(200)"),
    ("parse_results", "parse_version", "VARCHAR(64)"),
    ("parse_results", "enhance_identity", "JSONB"),
    ("documents", "upload_key", "VARCHAR(200)"),
    ("documents", "upload_fingerprint", "VARCHAR(64)"),
    ("jobs", "mode", "VARCHAR(10)"),
    ("documents", "retention_hours", "DOUBLE PRECISION"),
    ("documents", "expires_at", "TIMESTAMP WITH TIME ZONE"),
    ("documents", "notebook_id", "VARCHAR(40) CONSTRAINT fk_documents_notebook REFERENCES notebooks(id)"),
    ("documents", "notebook_path", "VARCHAR(500)"),
    ("documents", "notebook_config_version", "INTEGER"),
    ("documents", "replaces_id", "VARCHAR(40) CONSTRAINT fk_documents_replaces REFERENCES documents(id) ON DELETE SET NULL"),
    ("documents", "title", "VARCHAR(300)"),
    ("documents", "tags", "JSONB NOT NULL DEFAULT '{}'::jsonb"),
    ("chunk_sets", "file_context", "TEXT"),
    ("chunk_sets", "page_model", "VARCHAR(200)"),
    ("chunk_sets", "guide", "TEXT"),
]
# Fills a column for the rows that existed before it was added, run once in the same change: (table, column) -> SQL.
# Every parse before parse modes was fast; a vision parse made since names its mode in its stats.
_BACKFILLS = {
    ("jobs", "mode"): "UPDATE jobs SET mode = COALESCE(stats->'processing'->>'mode', 'fast') WHERE kind = 'parse'",
}
# Constraints dropped since their table was created: (table, name). An attempt now publishes a preliminary and
# a final result, which share the attempt's job and storage prefix. A chunk set's identity now includes its chunker
# and summary model, then its file context and page summary model (uq_chunk_sets_identity_pages, which replaced
# uq_chunk_sets_identity_fc).
_DROPPED_CONSTRAINTS = [
    ("parse_results", "parse_results_job_id_key"),
    ("parse_results", "parse_results_storage_prefix_key"),
    ("chunk_sets", "uq_chunk_sets_setting"),
]
# Indexes dropped since their table was created. init_db drops one when it exists; the new one is in _ADDED_INDEXES.
_DROPPED_INDEXES = ["uq_chunk_sets_identity", "uq_chunk_sets_identity_fc"]
# Indexes added to tables that already existed: (name, definition).
_ADDED_INDEXES = [
    ("uq_parse_results_job_phase", "CREATE UNIQUE INDEX uq_parse_results_job_phase ON parse_results (job_id, phase)"),
    ("uq_chunk_sets_identity_pages", "CREATE UNIQUE INDEX uq_chunk_sets_identity_pages ON chunk_sets "
     "(parse_result_id, mode, chunk_size, embedding_model, chunker, summary_model, page_model, md5(file_context)) "
     "NULLS NOT DISTINCT"),
    ("ix_documents_org_sha256", "CREATE INDEX ix_documents_org_sha256 ON documents (org_id, sha256)"),
    ("uq_documents_upload_key",
     "CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_upload_key ON documents (org_id, upload_key)"),
    ("ix_documents_expiry",
     "CREATE INDEX IF NOT EXISTS ix_documents_expiry ON documents (expires_at) WHERE retention_hours IS NOT NULL"),
    ("ix_documents_notebook", "CREATE INDEX IF NOT EXISTS ix_documents_notebook ON documents (notebook_id)"),
    ("uq_documents_notebook_path",
     "CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_notebook_path ON documents (notebook_id, notebook_path) "
     "WHERE lifecycle = 'active' AND notebook_id IS NOT NULL AND replaces_id IS NULL"),
    ("uq_documents_notebook_pending_path",
     "CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_notebook_pending_path ON documents (notebook_id, notebook_path) "
     "WHERE lifecycle = 'active' AND notebook_id IS NOT NULL AND replaces_id IS NOT NULL"),
]


def init_db() -> None:
    with engine.begin() as conn:
        # The API and workers can start together during deployment. Only one may create or migrate the schema.
        conn.execute(text("SELECT pg_advisory_xact_lock(hashtextextended('docintel:schema:' || current_schema(), 0))"))
        Base.metadata.create_all(conn)
        # ALTER TABLE takes an exclusive lock even when the column exists. Only alter what is missing.
        present = {(table, column) for table, column in conn.execute(text(
            "SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = current_schema()"
        ))}
        constraints = {(table, name) for table, name in conn.execute(text(
            "SELECT conrelid::regclass::text, conname FROM pg_constraint "
            "WHERE connamespace = current_schema()::regnamespace"
        ))}
        indexes = {name for (name,) in conn.execute(text(
            "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema()"
        ))}
        changes = [
            *(f"ALTER TABLE {t} ADD COLUMN IF NOT EXISTS {c} {d}"
              for t, c, d in _ADDED_COLUMNS if (t, c) not in present),
            *(sql for column, sql in _BACKFILLS.items() if column not in present),
            *(f"ALTER TABLE {t} DROP CONSTRAINT {name}" for t, name in _DROPPED_CONSTRAINTS if (t, name) in constraints),
            *(f"DROP INDEX {name}" for name in _DROPPED_INDEXES if name in indexes),
            *(definition for name, definition in _ADDED_INDEXES if name not in indexes),
        ]
        for change in changes:
            conn.execute(text(change))


class Base(DeclarativeBase):
    pass


# pgvector (chunk embeddings). Created with the tables, so the test schema gets it too.
event.listen(Base.metadata, "before_create", DDL("CREATE EXTENSION IF NOT EXISTS vector"))


class Organization(Base):
    __tablename__ = "organizations"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    org_id: Mapped[str] = mapped_column(ForeignKey("organizations.id"), index=True)
    prefix: Mapped[str] = mapped_column(String(16))
    hash: Mapped[str] = mapped_column(String(64), unique=True)
    # Extra permissions beyond reading and processing the org's documents, e.g. "documents:delete".
    scopes: Mapped[list[str]] = mapped_column(JSONB, default=list, server_default=text("'[]'::jsonb"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        Index("ix_documents_org_sha256", "org_id", "sha256"),  # identical files (worker: reuse)
        Index("uq_documents_upload_key", "org_id", "upload_key", unique=True),
        Index("ix_documents_expiry", "expires_at", postgresql_where=text("retention_hours IS NOT NULL")),
        Index("ix_documents_notebook", "notebook_id"),
        # One current file and at most one pending replacement per path in a notebook.
        Index(
            "uq_documents_notebook_path", "notebook_id", "notebook_path", unique=True,
            postgresql_where=text("lifecycle = 'active' AND notebook_id IS NOT NULL AND replaces_id IS NULL"),
        ),
        Index(
            "uq_documents_notebook_pending_path", "notebook_id", "notebook_path", unique=True,
            postgresql_where=text("lifecycle = 'active' AND notebook_id IS NOT NULL AND replaces_id IS NOT NULL"),
        ),
    )

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    org_id: Mapped[str] = mapped_column(ForeignKey("organizations.id"), index=True)
    filename: Mapped[str] = mapped_column(String(500))
    content_type: Mapped[str] = mapped_column(String(100))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(String(64))
    upload_key: Mapped[str | None] = mapped_column(String(200))
    upload_fingerprint: Mapped[str | None] = mapped_column(String(64))
    page_count: Mapped[int | None] = mapped_column(Integer)
    # The newest published parse result. Results themselves never change; only this pointer moves.
    latest_parse_result_id: Mapped[str | None] = mapped_column(
        ForeignKey("parse_results.id", use_alter=True, name="fk_documents_latest_parse_result")
    )
    # active | deleting. A deleting document is invisible to every normal route and gets no new work.
    lifecycle: Mapped[str] = mapped_column(String(20), default="active", server_default="active")
    deletion_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Hosted model providers that received this document's content; their retention applies on deletion.
    providers_used: Mapped[list[str]] = mapped_column(JSONB, default=list, server_default=text("'[]'::jsonb"))
    # Indexing and search settings (schema.RetrievalConfig): which chunk set the index job builds and search uses.
    retrieval: Mapped[dict] = mapped_column(
        JSONB, default=lambda: RetrievalConfig().model_dump(),
        server_default=text(f"'{_DEFAULT_RETRIEVAL}'::jsonb"),
    )
    enhance: Mapped[dict] = mapped_column(
        JSONB, default=lambda: EnhanceConfig().model_dump(),
        server_default=text(f"'{_DEFAULT_ENHANCE}'::jsonb"),
    )
    parsing: Mapped[dict] = mapped_column(  # schema.ParseConfig: fast (Docling) or vision (a document VLM)
        JSONB, default=lambda: ParseConfig().model_dump(),
        server_default=text(f"'{_DEFAULT_PARSING}'::jsonb"),
    )
    # Hours after its first parse finished that the document is deleted (config.document_retention_hours when it was
    # uploaded; None: kept until deleted by hand), and the time that makes once that parse has finished.
    retention_hours: Mapped[float | None] = mapped_column(Float)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # Notebook membership (notebooks.py): the folder, the relative path inside it, and the notebook config version the
    # document's result was made with. replaces_id: the file this one will replace once indexed (N2).
    notebook_id: Mapped[str | None] = mapped_column(ForeignKey("notebooks.id", name="fk_documents_notebook"))
    notebook_path: Mapped[str | None] = mapped_column(String(500))
    notebook_config_version: Mapped[int | None] = mapped_column(Integer)
    replaces_id: Mapped[str | None] = mapped_column(ForeignKey("documents.id", name="fk_documents_replaces", ondelete="SET NULL"))
    # Written by the index job (retrieval.indexing.document_title). Tags are the user's key/value pairs, never embedded.
    title: Mapped[str | None] = mapped_column(String(300))
    tags: Mapped[dict] = mapped_column(JSONB, default=dict, server_default=text("'{}'::jsonb"))


class Notebook(Base):
    """A folder of files kept parsed and indexed as one (notebooks.py). Its config is copied into each file's document."""

    __tablename__ = "notebooks"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    org_id: Mapped[str] = mapped_column(ForeignKey("organizations.id"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    config: Mapped[dict] = mapped_column(JSONB)
    config_version: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    # active | deleting. A deleting notebook is invisible to every route; the janitor removes its row once no files remain.
    lifecycle: Mapped[str] = mapped_column(String(20), default="active", server_default="active")
    deletion_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class Conversation(Base):
    """A chat over a notebook (chat.py). Its messages are content: deleted with it, never logged."""

    __tablename__ = "conversations"
    __table_args__ = (Index("ix_conversations_notebook", "notebook_id"),)

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    org_id: Mapped[str] = mapped_column(ForeignKey("organizations.id"), index=True)
    notebook_id: Mapped[str] = mapped_column(ForeignKey("notebooks.id"))
    title: Mapped[str | None] = mapped_column(String(200))  # the first message, cut; None until there is one
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (UniqueConstraint("conversation_id", "position", name="uq_messages_position"),)

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    org_id: Mapped[str] = mapped_column(ForeignKey("organizations.id"), index=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    position: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String(10))  # user | assistant
    content: Mapped[str | None] = mapped_column(Text)  # an assistant's answer is None when not_found
    # What a user message was asked over (null: all the files); an assistant message's are null.
    document_ids: Mapped[list | None] = mapped_column(JSONB)
    filters: Mapped[list | None] = mapped_column(JSONB)
    citations: Mapped[list | None] = mapped_column(JSONB)
    status: Mapped[str | None] = mapped_column(String(20))  # assistant: verified | unverified | not_found
    confidence: Mapped[str | None] = mapped_column(String(10))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Process(Base):
    """The immutable settings and current document for one sequential batch."""

    __tablename__ = "processes"
    __table_args__ = (UniqueConstraint("org_id", "submission_key", name="uq_processes_submission"),)

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    org_id: Mapped[str] = mapped_column(ForeignKey("organizations.id"), index=True)
    kind: Mapped[str] = mapped_column(String(20))
    # Preserve the schema's field order, as on Extraction.
    settings: Mapped[dict] = mapped_column(JSON)
    submission_key: Mapped[str | None] = mapped_column(String(200))
    fingerprint: Mapped[str] = mapped_column(String(64))
    active_item_id: Mapped[str | None] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ProcessItem(Base):
    __tablename__ = "process_items"
    __table_args__ = (
        UniqueConstraint("process_id", "position", name="uq_process_items_position"),
        Index("ix_process_items_queue", "process_id", "status", "queue_position"),
    )

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    process_id: Mapped[str] = mapped_column(ForeignKey("processes.id", ondelete="CASCADE"))
    position: Mapped[int] = mapped_column(Integer)
    queue_position: Mapped[int] = mapped_column(Integer)
    document_id: Mapped[str | None] = mapped_column(ForeignKey("documents.id", ondelete="SET NULL"), index=True)
    status: Mapped[str] = mapped_column(String(20))
    # Only the current attempts are referenced. Retrying preserves the previous job/result histories.
    parse_job_id: Mapped[str | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"), index=True)
    extract_job_id: Mapped[str | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"), index=True)
    retried_job_ids: Mapped[list[str]] = mapped_column(JSONB, default=list, server_default=text("'[]'::jsonb"))


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_status_created", "status", "created_at"),)

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    org_id: Mapped[str] = mapped_column(ForeignKey("organizations.id"), index=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    kind: Mapped[str] = mapped_column(String(20))
    # queued | running | succeeded | partial | failed | canceled
    status: Mapped[str] = mapped_column(String(20), default="queued")
    mode: Mapped[str | None] = mapped_column(String(10))  # parse jobs: fast | vision, as queued; None for other kinds
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_code: Mapped[str | None] = mapped_column(String(40))
    error_message: Mapped[str | None] = mapped_column(Text)
    stats: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    # When processing first started; kept across attempts, so queue time is never counted.
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Processing budget, set once the page count is known; recovery attempts get what is left of it.
    budget_s: Mapped[float | None] = mapped_column(Float)
    deadline_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # The process that writes the current attempt's artifacts, and when it was confirmed stopped. Deletion
    # purges only after every writer stopped: an expired lease does not prove a process stopped writing.
    writer_host: Mapped[str | None] = mapped_column(String(255))
    writer_pid: Mapped[int | None] = mapped_column(Integer)
    writer_started: Mapped[float | None] = mapped_column(Float)  # process start time (epoch s): pids get reused
    writer_stopped_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    writer_lock: Mapped[str | None] = mapped_column(String(64))  # its writer lock (procs.hold_writer_lock)
    # While it runs: what it is doing (preparing, reading, tables, ocr, finishing) and when it should be done (eta.py).
    stage: Mapped[str | None] = mapped_column(String(20))
    eta_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ParseResult(Base):
    """One published parse: an immutable artifact under storage_prefix, written by the attempt that owned
    the job. Citations name it by id; a re-parse adds a new row and moves Document.latest_parse_result_id.

    An attempt may publish a base "preliminary" result before its "final" one. Both use the same prefix when
    published by the same attempt, with a separate JSON file for each phase.
    """

    __tablename__ = "parse_results"
    __table_args__ = (UniqueConstraint("job_id", "phase", name="uq_parse_results_job_phase"),)

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    org_id: Mapped[str] = mapped_column(ForeignKey("organizations.id"), index=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id"))
    attempt: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20))  # succeeded | partial
    phase: Mapped[str] = mapped_column(String(20), default="final", server_default="final")  # preliminary | final
    storage_prefix: Mapped[str] = mapped_column(String(300))
    # The parse version that made it (parse/version.py); a copy keeps its source's. A succeeded result of the current
    # version is reused for an identical file (worker.reusable). None: made before versions were recorded.
    parse_version: Mapped[str | None] = mapped_column(String(64))
    enhance_identity: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    @property
    def result_key(self) -> str:
        return f"{self.storage_prefix}/{RESULT_FILES[self.phase]}"


RESULT_FILES = {"preliminary": "preliminary.json", "final": "result.json"}


EMBEDDING_DIMENSIONS = 1024


class ChunkSet(Base):
    """The index of one final parse result for one chunking setting and embedding model. Immutable, like the
    result it comes from; a document's other settings or a re-parse get sets of their own."""

    __tablename__ = "chunk_sets"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    org_id: Mapped[str] = mapped_column(ForeignKey("organizations.id"), index=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    parse_result_id: Mapped[str] = mapped_column(ForeignKey("parse_results.id"))
    mode: Mapped[str] = mapped_column(String(20))
    chunk_size: Mapped[int] = mapped_column(Integer)
    embedding_model: Mapped[str] = mapped_column(String(200))  # model id, with "@revision" when pinned
    # The chunker that wrote its entries (chunking.VERSION; 1 for sets made before M2c) and the model that wrote its
    # table summaries (M2c Phase 7; None: none). A set made by another version or model counts as missing.
    chunker: Mapped[int] = mapped_column(Integer, server_default="1")
    summary_model: Mapped[str | None] = mapped_column(String(200))
    # The model that wrote its page summaries and guide (a notebook file's; indexing.page_model), or None.
    page_model: Mapped[str | None] = mapped_column(String(200))
    # One line that says what the file is and whose, for the answer prompt ("" when the model wrote none), or None.
    guide: Mapped[str | None] = mapped_column(Text)
    # The "{guide or title} — {path}" every entry's embed text starts with (a notebook file's), or None. Part of the
    # identity: a set made without it doesn't match a document that wants it, and the other way round.
    file_context: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    chunks: Mapped[list["ChunkRow"]] = relationship(lazy="raise")  # for inserting a new set; read with queries


# md5, not the text: a prefix can be long (a title and a path), and an index entry has a size limit.
Index(
    "uq_chunk_sets_identity_pages", ChunkSet.parse_result_id, ChunkSet.mode, ChunkSet.chunk_size,
    ChunkSet.embedding_model, ChunkSet.chunker, ChunkSet.summary_model, ChunkSet.page_model,
    func.md5(ChunkSet.file_context), unique=True, postgresql_nulls_not_distinct=True,
)


class ChunkRow(Base):
    """One index entry: a chunk, a table row or a figure (schema.ChunkOut), or a page's summary. Exact vector distance
    within one chunk set, so no approximate index until search spans documents."""

    __tablename__ = "chunks"
    __table_args__ = (Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),)

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    org_id: Mapped[str] = mapped_column(ForeignKey("organizations.id"))
    chunk_set_id: Mapped[str] = mapped_column(ForeignKey("chunk_sets.id"), index=True)
    ordinal: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(20))  # chunk | table_row | figure | page (a page's summary)
    content: Mapped[str] = mapped_column(Text)
    embed: Mapped[str] = mapped_column(Text)
    block_ids: Mapped[list[str]] = mapped_column(ARRAY(Text))
    pages: Mapped[list[int]] = mapped_column(ARRAY(Integer))
    cites: Mapped[list[dict]] = mapped_column(JSONB)  # ids and boxes to highlight; never text
    tsv = mapped_column(TSVECTOR, Computed("to_tsvector('english', embed)", persisted=True))
    embedding = mapped_column(HALFVEC(EMBEDDING_DIMENSIONS))


class ModelServer(Base):
    """The managed model server (docs/model-server.md), one row: the supervisor writes its state, the API records
    demand, workers claim index jobs only while it is ready. No document content."""

    __tablename__ = "model_servers"

    id: Mapped[str] = mapped_column(String(20), primary_key=True)
    # down | starting | ready | stopping | failed
    state: Mapped[str] = mapped_column(String(20), default="down")
    # While starting: starting_container | checking
    phase: Mapped[str | None] = mapped_column(String(30))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ready_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_start_s: Mapped[float | None] = mapped_column(Float)  # how long the last start took: the next one's ETA
    # The last request that wanted the server: a search, retrieval turned on in Studio, a parse with retrieval on.
    demand_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error: Mapped[str | None] = mapped_column(Text)


class Deletion(Base):
    """A document deletion. It outlives the document, so it holds no content: ids, states, timestamps and
    counts. No foreign keys, so removing the document's rows can never remove it."""

    __tablename__ = "deletions"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    org_id: Mapped[str] = mapped_column(String(40), index=True)
    document_id: Mapped[str] = mapped_column(String(40), unique=True)
    actor_key_id: Mapped[str | None] = mapped_column(String(40))
    # pending | running | awaiting_retention | completed | failed
    status: Mapped[str] = mapped_column(String(30))
    # access_revoked | stopping_writers | purging_objects | purging_database | waiting_for_retention | finished
    stage: Mapped[str] = mapped_column(String(30))
    requested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    purged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))  # retention windows run from here
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    next_check_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    retained_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error_code: Mapped[str | None] = mapped_column(String(40))
    providers: Mapped[list[str]] = mapped_column(JSONB, default=list)  # copied from the document before it goes
    objects_deleted: Mapped[int] = mapped_column(Integer, default=0)
    content_rows_deleted: Mapped[int] = mapped_column(Integer, default=0)


class Extraction(Base):
    """One field extraction over a parse result. Values and evidence live in result.json under storage_prefix,
    never in a column. The schema and instructions are stored because they can describe private matters: they are
    deleted with the document. parse_result_id is empty until the job resolves the document's first final result."""

    __tablename__ = "extractions"
    __table_args__ = (Index("ix_extractions_org_document_created", "org_id", "document_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    org_id: Mapped[str] = mapped_column(ForeignKey("organizations.id"), index=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    parse_result_id: Mapped[str | None] = mapped_column(ForeignKey("parse_results.id"))
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id"))
    status: Mapped[str] = mapped_column(String(20))  # queued | running | succeeded | partial | failed
    identity: Mapped[str] = mapped_column(String(64), index=True)  # the reuse hash
    # JSON, not JSONB: JSONB reorders keys, and a schema's property order is its fields' order and part of its hash.
    schema: Mapped[dict] = mapped_column(JSON)
    schema_hash: Mapped[str] = mapped_column(String(80))
    normalized_schema: Mapped[dict] = mapped_column(JSON)
    schema_compiler_version: Mapped[int] = mapped_column(Integer)
    schema_size: Mapped[dict] = mapped_column(JSONB)
    instructions: Mapped[str | None] = mapped_column(Text)
    instructions_hash: Mapped[str | None] = mapped_column(String(80))
    model: Mapped[str] = mapped_column(String(200))
    extractor_version: Mapped[int] = mapped_column(Integer)
    # Fields by status, usage and processing; never values.
    counts: Mapped[dict | None] = mapped_column(JSONB)
    error: Mapped[dict | None] = mapped_column(JSONB)  # {code, message}
    storage_prefix: Mapped[str | None] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
