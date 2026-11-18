"""Postgres-backed job queue: SKIP LOCKED claims, leases, and fenced completion."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import and_, extract, func, or_, select, update
from sqlalchemy.orm import Session

from docintel import model_server
from docintel.config import settings
from docintel.db import Document, Job, ParseResult, new_id
from docintel.errors import ErrorCode
from docintel.schema import RetrievalConfig


@dataclass(frozen=True)
class ClaimedJob:
    id: str
    org_id: str
    document_id: str
    kind: str
    attempt: int
    elapsed_s: float = 0.0  # processing time already spent by earlier attempts (since the first start)
    budget_s: float | None = None  # the job's processing budget, once an earlier attempt established it


def enqueue(session: Session, org_id: str, document_id: str, kind: str = "parse") -> Job:
    """Add a job to the session; the caller commits, so enqueue is atomic with its document."""
    job = Job(id=new_id("job"), org_id=org_id, document_id=document_id, kind=kind, status="queued", attempts=0)
    session.add(job)
    return job


def _document_active():
    """The job's document is not being deleted. Claims, renewals and publishing all require it."""
    return (
        select(Document.id).where(Document.id == Job.document_id, Document.lifecycle == "active").exists()
    )


def claim(session: Session, lease_s: float, max_attempts: int) -> ClaimedJob | None:
    """Claim the oldest runnable job: queued (and not waiting to retry), or running with an expired lease and
    attempts left."""
    now = func.now()
    expired = and_(Job.status == "running", Job.locked_until < now)
    ready = and_(Job.status == "queued", or_(Job.locked_until.is_(None), Job.locked_until <= now))

    session.execute(
        update(Job)
        .where(expired, Job.attempts >= max_attempts)
        .values(
            status="failed",
            error_code=ErrorCode.WORKER_LOST,
            error_message=f"The worker stopped responding on all {max_attempts} attempts.",
            locked_until=None,
            finished_at=now,
        )
    )

    runnable = or_(ready, and_(expired, Job.attempts < max_attempts))
    if model_server.managed():  # an index job waits, attempts unspent, until the supervisor has the server ready
        runnable = and_(runnable, or_(Job.kind != "index", model_server.ready_clause()))
    next_id = (
        select(Job.id)
        .where(runnable, _document_active())
        .order_by(Job.created_at)
        .limit(1)
        .with_for_update(skip_locked=True)
        .scalar_subquery()
    )
    row = session.execute(
        update(Job)
        .where(Job.id == next_id)
        .values(
            status="running",
            attempts=Job.attempts + 1,
            locked_until=now + timedelta(seconds=lease_s),
            started_at=func.coalesce(Job.started_at, now),  # the first attempt's start: queue time never counts
        )
        .returning(
            Job.id, Job.org_id, Job.document_id, Job.kind, Job.attempts, Job.budget_s,
            extract("epoch", now - Job.started_at).label("elapsed_s"),
        )
    ).first()
    session.commit()
    if row is None:
        return None
    return ClaimedJob(
        id=row.id, org_id=row.org_id, document_id=row.document_id, kind=row.kind, attempt=row.attempts,
        elapsed_s=float(row.elapsed_s), budget_s=row.budget_s,
    )


def _owned(job: ClaimedJob):
    """This attempt still holds the job: nobody re-claimed or canceled it, its lease has not run out, and its
    document is not being deleted."""
    return and_(
        Job.id == job.id, Job.attempts == job.attempt, Job.status == "running", Job.locked_until > func.now(),
        _document_active(),
    )


def record_writer(session: Session, job: ClaimedJob, host: str, pid: int, started: float, lock: str) -> bool:
    """Name the process about to write this attempt's artifacts, and its writer lock. False (start nothing) if
    the attempt no longer owns the job."""
    row = session.execute(
        update(Job)
        .where(_owned(job))
        .values(writer_host=host, writer_pid=pid, writer_started=started, writer_lock=lock, writer_stopped_at=None)
        .returning(Job.id)
    ).first()
    session.commit()
    return row is not None


def writer_stopped(session: Session, job: ClaimedJob) -> None:
    """Confirm this attempt's writer has stopped for good (it finished, or was killed and reaped).
    Not fenced on ownership: a canceled attempt must still be able to confirm it stopped."""
    session.execute(
        update(Job).where(Job.id == job.id, Job.attempts == job.attempt).values(writer_stopped_at=func.now())
    )
    session.commit()


def progress(session: Session, job: ClaimedJob, stage: str, seconds_left: float) -> None:
    """Record what the attempt is doing and when it should be done: never past the job's deadline, where it stops.
    Only the attempt that owns the job records it."""
    eta_at = func.least(func.now() + timedelta(seconds=seconds_left), Job.deadline_at)  # least() skips a null
    session.execute(update(Job).where(_owned(job)).values(stage=stage, eta_at=eta_at))
    session.commit()


def renew(session: Session, job: ClaimedJob, lease_s: float) -> bool:
    """Move the lease to now + lease_s. Returns False if this attempt no longer owns the job."""
    row = session.execute(
        update(Job).where(_owned(job)).values(locked_until=func.now() + timedelta(seconds=lease_s)).returning(Job.id)
    ).first()
    session.commit()
    return row is not None


def set_budget(session: Session, job: ClaimedJob, budget_s: float) -> bool:
    """Persist the job's processing budget and deadline (from its first start). Only the first call sets them."""
    row = session.execute(
        update(Job)
        .where(_owned(job), Job.budget_s.is_(None))
        .values(budget_s=budget_s, deadline_at=Job.started_at + timedelta(seconds=budget_s))
        .returning(Job.id)
    ).first()
    session.commit()
    return row is not None


def finish(
    session: Session,
    job: ClaimedJob,
    status: str,
    *,
    stats: dict | None = None,
    error_code: ErrorCode | None = None,
    error_message: str | None = None,
    rows: Sequence[object] = (),
) -> bool:
    """Record an outcome without a parse result: a failure, or an index job's chunk set (`rows`, added in the same
    transaction). Returns False, and writes nothing, if this attempt no longer owns the job (re-claimed, or its
    lease expired): a stale worker records nothing, and an expired job stays re-claimable."""
    row = session.execute(
        update(Job)
        .where(_owned(job))
        .values(
            status=status,
            stats=stats,
            error_code=error_code,
            error_message=error_message,
            locked_until=None,
            finished_at=func.now(),
        )
        .returning(Job.id)
    ).first()
    if row is None:
        session.rollback()
        return False
    session.add_all(rows)
    session.commit()
    return True


def retry_later(
    session: Session, job: ClaimedJob, delay_s: float, max_attempts: int, *, error_code: ErrorCode, error_message: str
) -> bool:
    """A transient failure (the model server is unreachable): queue the job again after delay_s, or fail it once
    its attempts are spent. The error stays visible while it waits. Fenced like finish()."""
    retry = job.attempt < max_attempts
    row = session.execute(
        update(Job)
        .where(_owned(job))
        .values(
            status="queued" if retry else "failed",
            locked_until=func.now() + timedelta(seconds=delay_s) if retry else None,
            error_code=error_code,
            error_message=error_message,
            finished_at=None if retry else func.now(),
        )
        .returning(Job.id)
    ).first()
    if row is None:
        session.rollback()
        return False
    session.commit()
    return True


def publish_preliminary(session: Session, job: ClaimedJob, result: ParseResult, *, page_count: int) -> bool:
    """Publish an attempt's preliminary artifact (text before tables) while the attempt keeps running, fenced
    on ownership like publish(). It becomes the document's latest result only if the document has none yet:
    during a re-parse the previous complete result stays the latest until the final one replaces it.

    Returns False, and writes nothing, if this attempt no longer owns the job.
    """
    if session.execute(select(Job.id).where(_owned(job)).with_for_update()).first() is None:
        session.rollback()
        return False
    session.add(result)
    session.flush()
    session.execute(
        update(Document)
        .where(Document.id == job.document_id, Document.latest_parse_result_id.is_(None))
        .values(latest_parse_result_id=result.id, page_count=page_count)
    )
    session.commit()
    return True


def publish(session: Session, job: ClaimedJob, result: ParseResult, *, page_count: int, stats: dict) -> bool:
    """Publish an attempt's already-written artifact: finish the job, record the immutable result and move
    the document's latest-result pointer, in one transaction fenced on ownership. When the document has retrieval
    on and a model server is configured, the same transaction queues the result's indexing.

    Returns False, and writes nothing, if this attempt no longer owns the job. Its artifact stays in
    storage, unreferenced, for cleanup.
    """
    row = session.execute(
        update(Job)
        .where(_owned(job))
        .values(status=result.status, stats=stats, locked_until=None, finished_at=func.now())
        .returning(Job.id)
    ).first()
    if row is None:
        session.rollback()
        return False
    session.add(result)
    session.flush()
    session.execute(
        update(Document)
        .where(Document.id == job.document_id)
        .values(latest_parse_result_id=result.id, page_count=page_count)
    )
    retrieval = session.scalar(select(Document.retrieval).where(Document.id == job.document_id))
    if settings.embedding_url and RetrievalConfig.model_validate(retrieval).enabled:
        enqueue(session, job.org_id, job.document_id, kind="index")
    session.commit()
    return True
