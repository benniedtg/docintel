"""Permanent document deletion.

Accepting a deletion revokes access at once (the document's lifecycle becomes `deleting`, its jobs are
canceled) and records it in the database and in the ledger. A janitor then works through the stages, each
idempotent and resumable:

1. stopping_writers: wait until every process that wrote the document's artifacts is confirmed stopped.
2. purging_objects: fence the document's storage, then delete every file found under it (any layout).
3. purging_database: delete the document's rows and everything that holds its content.
4. waiting_for_retention: complete only once retained copies (backups, model providers) have expired.

The record and the ledger keep ids, states, timestamps and counts only.
"""

import json
import logging
import os
import signal
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from sqlalchemy import and_, delete, func, literal_column, or_, select, update
from sqlalchemy.orm import Session

from lexer_studio.auth import Caller
from lexer_studio.config import settings
from lexer_studio.db import Conversation, Deletion, Document, Job, Notebook, ParseResult, SessionLocal, init_db, new_id
from lexer_studio.extract.job import purge_extractions
from lexer_studio.procs import writer_alive
from lexer_studio.retrieval.indexing import purge_index
from lexer_studio.storage import doc_key, storage, trash_key

log = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0.0"
LEASE_S = 300  # a janitor's hold on a deletion; every stage is short and safe to repeat
WRITER_RECHECK = timedelta(seconds=2)
UNKNOWN_RETENTION_RECHECK = timedelta(days=1)
ERROR_MESSAGES = {
    "cleanup_failed": "Cleanup stopped on an error. The document stays inaccessible; retry to resume.",
}

# Retention of hosted model providers that received document content, in days (None: not known).
PROVIDER_RETENTION_DAYS: dict[str, float | None] = {}

# Deleters for content rows beyond parse results (M2a chunk sets, M3 extractions; later splits, review items,
# per-document schema snapshots): (session, org_id, document_id) -> rows deleted. They run before the parse results
# and jobs go, since their rows may reference them. Shared org-wide schemas are not touched.
PURGERS: list[Callable[[Session, str, str], int]] = [purge_index, purge_extractions]


class NotFound(Exception):
    """No such document or deletion for this organization (deliberately indistinguishable)."""


# --- accepting -------------------------------------------------------------------------------------------


def request(session: Session, caller: Caller, document_id: str, *, commit: bool = True) -> Deletion | None:
    """Accept a deletion and revoke access at once. Returns the in-flight record (the same one on repeats; a
    failed one is queued again), or None if the document was already completely deleted. With `commit` false the
    caller commits, so the deletion is atomic with its other writes (a notebook's swap of a replacement); the
    janitor then writes the ledger entry, as it does for one that could not be appended."""
    done = session.commit if commit else session.flush
    rec = session.scalar(
        select(Deletion).where(Deletion.document_id == document_id, Deletion.org_id == caller.org_id).with_for_update()
    )
    if rec is not None:
        if rec.status == "completed":
            return None
        if rec.status == "failed":
            rec.status, rec.error_code, rec.locked_until, rec.next_check_at = "pending", None, None, None
            done()
        return rec

    doc = session.scalar(
        select(Document)
        .where(Document.id == document_id, Document.org_id == caller.org_id, Document.lifecycle == "active")
        .with_for_update()
    )
    if doc is None:
        raise NotFound(document_id)
    doc.lifecycle = "deleting"
    doc.deletion_requested_at = func.now()
    rec = Deletion(
        id=new_id("del"), org_id=caller.org_id, document_id=doc.id, actor_key_id=caller.key_id,
        status="pending", stage="access_revoked", providers=list(doc.providers_used),
    )
    session.add(rec)
    _cancel_jobs(session, doc.id)
    done()
    if not commit:
        return rec
    try:
        _ledger_append(rec)
    except OSError as e:  # accepted all the same; the janitor writes the entry before purging
        log.warning("deletion %s: ledger append failed: %s", rec.id, type(e).__name__)
    return rec


def _cancel_jobs(session: Session, document_id: str) -> None:
    """Queued jobs never start; running attempts lose ownership (their heartbeat sees it and stops the
    conversion), so nothing for this document is claimed or published again."""
    session.execute(
        update(Job)
        .where(Job.document_id == document_id, Job.status.in_(("queued", "running")))
        .values(status="canceled", locked_until=None, finished_at=func.now())
    )


def get(session: Session, org_id: str, deletion_id: str) -> Deletion:
    rec = session.scalar(select(Deletion).where(Deletion.id == deletion_id, Deletion.org_id == org_id))
    if rec is None:
        raise NotFound(deletion_id)
    return rec


def _iso(dt: datetime | None) -> str | None:
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z") if dt else None


def receipt(rec: Deletion) -> dict:
    """The deletion receipt. Ids, states, timestamps and counts only: never content or filenames."""
    out = {
        "schema_version": SCHEMA_VERSION,
        "operation": "document_deletion",
        "deletion_id": rec.id,
        "document_id": rec.document_id,
        "status": rec.status,
        "stage": rec.stage,
        "requested_at": _iso(rec.requested_at),
        "completed_at": _iso(rec.completed_at),
        "retained_until": _iso(rec.retained_until),
    }
    if rec.purged_at is not None:
        out["summary"] = {"objects_deleted": rec.objects_deleted, "content_rows_deleted": rec.content_rows_deleted}
    code = rec.error_code
    out["error"] = {"code": code, "message": ERROR_MESSAGES.get(code, "Cleanup failed.")} if code else None
    return out


# --- ledger ----------------------------------------------------------------------------------------------


def ledger_item(kind: str, org_id: str, item_id: str) -> None:
    """A ledger line for a notebook or a conversation (`kind`), which have no deletion record."""
    _ledger_append(kind=kind, org_id=org_id, **{f"{kind}_id": item_id})


def _ledger_append(rec: Deletion | None = None, *, kind: str = "document", **entry) -> None:
    """One line, flushed to disk. `kind` is `document` (built from its record; lines written before kinds existed
    have none), `notebook` or `conversation` (the entry holds `org_id` and `notebook_id` or `conversation_id`)."""
    path = settings.deletion_ledger
    path.parent.mkdir(parents=True, exist_ok=True)
    if rec is not None:
        entry = {"deletion_id": rec.id, "org_id": rec.org_id, "document_id": rec.document_id,
                 "requested_at": _iso(rec.requested_at)}
    line = json.dumps({"kind": kind, **entry, "requested_at": entry.get("requested_at") or _iso(datetime.now(UTC))})
    with path.open("a") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def _ledger(kind: str = "document") -> list[dict]:
    path = settings.deletion_ledger
    if not path.exists():
        return []
    entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [e for e in entries if e.get("kind", "document") == kind]


def apply_ledger() -> int:
    """Delete again whatever a backup restore brought back. Runs at startup of the API, the worker and the
    janitor, before anything is served or processed. Returns the number of documents reopened (notebooks and
    conversations deleted again are logged by count)."""
    reopened = 0
    with SessionLocal() as session:
        notebooks_back = conversations_back = 0
        for entry in _ledger("notebook"):  # a restored notebook is deleted again: the janitor sweeps its files and row
            notebook = session.get(Notebook, entry["notebook_id"])
            if notebook is not None and notebook.lifecycle == "active":
                notebook.lifecycle, notebook.deletion_requested_at = "deleting", func.now()
                notebooks_back += 1
        for entry in _ledger("conversation"):  # its messages go with it
            conversations_back += session.execute(
                delete(Conversation).where(Conversation.id == entry["conversation_id"])
            ).rowcount
        for entry in _ledger():
            rec = session.get(Deletion, entry["deletion_id"])
            doc = session.get(Document, entry["document_id"])
            files_back = storage.path(doc_key(entry["org_id"], entry["document_id"])).is_dir()
            restored = (
                rec is None
                or (doc is not None and doc.lifecycle == "active")
                or (rec.status == "completed" and (doc is not None or files_back))
            )
            if not restored:
                continue
            if doc is not None:
                doc.lifecycle = "deleting"
                _cancel_jobs(session, doc.id)
            if rec is None:
                rec = Deletion(
                    id=entry["deletion_id"], org_id=entry["org_id"], document_id=entry["document_id"],
                    requested_at=datetime.fromisoformat(entry["requested_at"].replace("Z", "+00:00")),
                    providers=list(doc.providers_used) if doc is not None else [],
                )
                session.add(rec)
            rec.status, rec.stage, rec.error_code = "pending", "stopping_writers", None
            rec.completed_at = rec.locked_until = rec.next_check_at = None
            reopened += 1
            log.warning("deletion %s: restored data found; deleting it again", entry["deletion_id"])
        session.commit()
    if notebooks_back or conversations_back:
        log.warning("restored data found: %d notebook(s) and %d conversation(s) deleted again", notebooks_back, conversations_back)
    return reopened


# --- janitor ---------------------------------------------------------------------------------------------


def claim(session: Session) -> Deletion | None:
    """Claim the next deletion with work to do."""
    now = func.now()
    due = or_(Deletion.next_check_at.is_(None), Deletion.next_check_at <= now)
    runnable = or_(
        and_(Deletion.status == "pending", due),
        and_(Deletion.status == "running", Deletion.locked_until < now),
        and_(Deletion.status == "awaiting_retention", due),
    )
    next_id = select(Deletion.id).where(runnable).order_by(Deletion.requested_at).limit(1)
    rec = session.scalar(
        update(Deletion)
        .where(Deletion.id == next_id.with_for_update(skip_locked=True).scalar_subquery())
        .values(status="running", locked_until=now + timedelta(seconds=LEASE_S), attempts=Deletion.attempts + 1)
        .returning(Deletion)
    )
    session.commit()
    return rec


def process_one() -> bool:
    """Advance one deletion as far as it can go now. False if there was nothing to do."""
    with SessionLocal() as session:
        rec = claim(session)
        if rec is None:
            return False
        try:
            _advance(session, rec)
        except Exception as e:
            session.rollback()
            log.warning("deletion %s failed at %s: %s", rec.id, rec.stage, type(e).__name__)
            session.execute(
                update(Deletion)
                .where(Deletion.id == rec.id, Deletion.attempts == rec.attempts)
                .values(status="failed", error_code="cleanup_failed", locked_until=None)
            )
            session.commit()
        return True


def _save(session: Session, rec: Deletion, **values) -> None:
    for name, value in values.items():
        setattr(rec, name, value)
    session.commit()


def _advance(session: Session, rec: Deletion) -> None:
    if rec.stage == "access_revoked":
        if rec.id not in {e["deletion_id"] for e in _ledger()}:
            _ledger_append(rec)
        _save(session, rec, stage="stopping_writers")

    if rec.stage == "stopping_writers":
        if not _writers_stopped(session, rec.document_id):
            _save(session, rec, status="pending", locked_until=None, next_check_at=func.now() + WRITER_RECHECK)
            return
        _save(session, rec, stage="purging_objects")

    if rec.stage == "purging_objects":
        prefix, trash = doc_key(rec.org_id, rec.document_id), trash_key(rec.id)
        storage.fence(prefix, trash)
        deleted = 0
        try:
            for key in storage.list_files(trash):  # everything found, whatever layout wrote it
                deleted += storage.delete_file(key)
            storage.remove_dirs(trash)
        finally:  # count what went even if a later file fails, so the receipt adds up across retries
            _save(session, rec, objects_deleted=rec.objects_deleted + deleted)
        # Final sweep: the fence holds and nothing is left, whatever wrote it.
        if not storage.is_fenced(prefix) or storage.list_files(trash):
            raise RuntimeError("storage not empty after purge")
        _save(session, rec, stage="purging_database")

    if rec.stage == "purging_database":
        rows = _purge_rows(session, rec)
        _save(session, rec, content_rows_deleted=rec.content_rows_deleted + rows, purged_at=func.now(),
              stage="waiting_for_retention")
        session.refresh(rec)

    if rec.stage == "waiting_for_retention":
        _check_retention(session, rec)


def _writers_stopped(session: Session, document_id: str) -> bool:
    """Every process that wrote this document's artifacts confirmed it stopped, or is verifiably gone (its writer
    lock is free, or its pid is gone on this host). An expired lease is not enough: a stalled process may still
    write."""
    for job in session.scalars(select(Job).where(Job.document_id == document_id, Job.writer_pid.is_not(None))):
        if job.writer_stopped_at is None and writer_alive(
            job.writer_host, job.writer_pid, job.writer_started, job.writer_lock
        ):
            return False
    return True


def _purge_rows(session: Session, rec: Deletion) -> int:
    """Delete every row holding the document's content, in one transaction."""
    doc_id = rec.document_id
    session.execute(update(Document).where(Document.id == doc_id).values(latest_parse_result_id=None))
    rows = sum(purge(session, rec.org_id, doc_id) for purge in PURGERS)
    rows += session.execute(delete(ParseResult).where(ParseResult.document_id == doc_id)).rowcount
    rows += session.execute(delete(Job).where(Job.document_id == doc_id)).rowcount
    rows += session.execute(delete(Document).where(Document.id == doc_id)).rowcount
    return rows


def _retention_deadline(rec: Deletion) -> tuple[bool, datetime | None]:
    """(known, deadline): when the last retained copy expires. (True, None) means nothing is retained;
    (False, None) means retention is not known, so the deletion cannot be reported complete."""
    windows: list[float] = []
    backup = settings.backup_retention.strip().lower()
    if backup == "unknown":
        return False, None
    if backup != "none":
        windows.append(float(backup))
    for provider in rec.providers:
        days = PROVIDER_RETENTION_DAYS.get(provider)
        if days is None:
            return False, None
        windows.append(days)
    return True, (rec.purged_at + timedelta(days=max(windows))) if windows else None


def _check_retention(session: Session, rec: Deletion) -> None:
    known, deadline = _retention_deadline(rec)
    now = datetime.now(UTC)
    if known and (deadline is None or deadline <= now):
        _save(session, rec, status="completed", stage="finished", completed_at=func.now(), locked_until=None,
              next_check_at=None)
    elif known:
        _save(session, rec, status="awaiting_retention", retained_until=deadline, next_check_at=deadline,
              locked_until=None)
    else:
        _save(session, rec, status="awaiting_retention", retained_until=None,
              next_check_at=func.now() + UNKNOWN_RETENTION_RECHECK, locked_until=None)


EXPIRY_ACTOR = "retention"  # Deletion.actor_key_id of a document deleted because it expired
EXPIRY_SWEEP_S = 60.0
EXPIRY_BATCH = 100
_FINISHED = ("succeeded", "partial", "failed")


def expire_due(session: Session) -> int:
    """Documents expire (config.document_retention_hours): start the clock of each one whose first parse has
    finished, then request deletion of up to EXPIRY_BATCH that are past their expires_at, as a user's DELETE does.
    Re-parses and extractions never move the clock. Returns how many deletions were requested."""
    finished = and_(Job.document_id == Document.id, Job.kind == "parse", Job.status.in_(_FINISHED),
                    Job.finished_at.is_not(None))
    first = select(func.min(Job.finished_at)).where(finished).scalar_subquery()
    session.execute(
        update(Document)
        .where(Document.retention_hours.is_not(None), Document.expires_at.is_(None), Document.lifecycle == "active",
               select(Job.id).where(finished).exists())
        .values(expires_at=first + Document.retention_hours * literal_column("interval '1 hour'"))
        .execution_options(synchronize_session=False)
    )
    session.commit()
    due = session.execute(
        select(Document.id, Document.org_id)
        .where(Document.retention_hours.is_not(None), Document.lifecycle == "active", Document.expires_at <= func.now())
        .order_by(Document.expires_at)
        .limit(EXPIRY_BATCH)
    ).all()
    for doc_id, org_id in due:
        try:
            request(session, Caller(org_id=org_id, key_id=EXPIRY_ACTOR, scopes=frozenset()), doc_id)
        except NotFound:  # deleted by hand meanwhile
            session.rollback()
    return len(due)


def _expire() -> int:
    with SessionLocal() as session:
        try:
            count = expire_due(session)
        except Exception as e:  # noqa: BLE001 (deletions go on; the next sweep tries again)
            session.rollback()
            log.warning("expiry sweep failed: %s", type(e).__name__)
            return 0
    if count:
        log.info("expired %d document(s)", count)
    return count


def _sweep_notebooks() -> None:
    from lexer_studio import notebooks  # here, not at the top: notebooks imports this module

    with SessionLocal() as session:
        try:
            notebooks.remove_deleted(session)
            notebooks.finish_missed_swaps(session)
        except Exception as e:  # noqa: BLE001 (the next sweep tries again)
            session.rollback()
            log.warning("notebook sweep failed: %s", type(e).__name__)


def run() -> None:
    """The janitor: advance deletions, and revisit the ones waiting for retention, until stopped."""
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    init_db()
    apply_ledger()
    log.info("janitor ready; backup retention: %s", settings.backup_retention)
    next_expiry = 0.0
    while not stopping:
        if time.monotonic() >= next_expiry:  # a full batch: more may be due, sweep again at once
            next_expiry = time.monotonic() + (0 if _expire() == EXPIRY_BATCH else EXPIRY_SWEEP_S)
            _sweep_notebooks()
        if not process_one():
            time.sleep(settings.janitor_poll_s)
