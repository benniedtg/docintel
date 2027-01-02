"""Postgres-backed job queue: SKIP LOCKED claims, leases, and fenced completion."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import and_, extract, func, or_, select, update
from sqlalchemy.orm import Session, aliased

from lexer_studio.config import settings
from lexer_studio.db import Document, Extraction, Job, ParseResult, ProcessItem, new_id
from lexer_studio.errors import ErrorCode
from lexer_studio.gpu import model_server
from lexer_studio.history.page_counts import PageCounts
from lexer_studio.procs import writer_alive
from lexer_studio.schema import EnhanceConfig, ParseConfig, RetrievalConfig
from lexer_studio.sheets.source import SheetFile
from lexer_studio.vlmparse import warm


MODEL_RETRY_DELAYS_S = (30, 120)
MODEL_BOUND_KINDS = ("index", "extract")  # jobs that call the model server: they wait for it in managed mode
READS_A_PARSE = ("extract", "split")  # jobs that wait for the document's final parse result


@dataclass(frozen=True)
class ClaimedJob:
    id: str
    org_id: str
    document_id: str
    kind: str
    attempt: int
    elapsed_s: float = 0.0  # processing time already spent by earlier attempts (since the first start)
    budget_s: float | None = None  # the job's processing budget, once an earlier attempt established it


def enqueue(
    session: Session, org_id: str, document_id: str, kind: str = "parse", mode: str | None = None,
    feature: str | None = None,
) -> Job:
    """Add a job to the session; the caller commits, so enqueue is atomic with its document. `feature`: what the user
    started, when it is not the job's own kind."""
    job = Job(id=new_id("job"), org_id=org_id, document_id=document_id, kind=kind, status="queued", attempts=0,
              mode=mode, feature=feature or (None if kind == "index" else kind))
    session.add(job)
    return job


def enqueue_parse(
    session: Session, doc: Document, *, enhance: EnhanceConfig | None = None, retrieval: RetrievalConfig | None = None,
    parsing: ParseConfig | None = None, batch: str | None = None,
) -> Job:
    """Queue a parse with the document's settings, changed where given. `batch`: the kind of the batch it is part of."""
    if retrieval is not None:
        doc.retrieval = retrieval.model_dump()
    if enhance is not None:
        doc.enhance = enhance.model_dump()
    if parsing is not None:
        doc.parsing = parsing.model_dump()
    mode = ParseConfig.model_validate(doc.parsing).mode
    if mode == "agentic" and doc.content_type not in SheetFile.TYPES:
        warm.start()  # a cold model server takes minutes: start it while the job waits
    # The job keeps the mode it was queued with (the document's setting can change later), for monitoring. The
    # worker reads the document's, which cannot change while the job is queued or running (409 already_running).
    return enqueue(session, doc.org_id, doc.id, mode=mode, feature=_parsed_for(session, doc, batch))


def _parsed_for(session: Session, doc: Document, batch: str | None) -> str:
    """The feature a parse belongs to: its notebook, its batch's kind, the extraction or split that waits for the
    document's first parse, or else Parse itself."""
    if doc.notebook_id is not None:
        return "notebook"
    if batch is not None:
        return batch
    if doc.latest_parse_result_id is not None:
        return "parse"
    return session.scalar(
        select(Job.kind).where(Job.document_id == doc.id, Job.kind.in_(READS_A_PARSE), Job.status == "queued")
        .order_by(Job.created_at).limit(1)
    ) or "parse"


def writer_may_be_running(job: Job) -> bool:
    return job.writer_stopped_at is None and job.writer_pid is not None and writer_alive(
        job.writer_host, job.writer_pid, job.writer_started, job.writer_lock
    )


def _recoverable_parse_writers(session: Session, expired, max_attempts: int):
    # Do not overwrite a batch parse's writer identity until the old writer has stopped. In particular, an
    # expired lease only stops publication; it does not prove the converter stopped writing to its own prefix.
    pending = select(ProcessItem.id).where(
        ProcessItem.parse_job_id == Job.id, ProcessItem.status == "processing"
    ).exists()
    needs_check = and_(
        Job.kind == "parse", pending, Job.writer_pid.is_not(None), Job.writer_stopped_at.is_(None),
    )
    candidates = session.scalars(
        select(Job).where(expired, Job.attempts < max_attempts, needs_check).with_for_update(skip_locked=True)
    )
    stopped = [job.id for job in candidates if not writer_may_be_running(job)]
    return or_(~needs_check, Job.id.in_(stopped))


def _document_active():
    """The job's document is not being deleted. Claims, renewals and publishing all require it."""
    return (
        select(Document.id).where(Document.id == Job.document_id, Document.lifecycle == "active").exists()
    )


def _parse_failed():
    """The document's parse failed for good: one failed, none queued or running. A job that reads the parse is then
    runnable so it can fail with parse_failed instead of waiting forever."""
    parse = aliased(Job)
    mine = and_(parse.kind == "parse", parse.document_id == Job.document_id)
    failed = select(parse.id).where(mine, parse.status == "failed").exists()
    pending = select(parse.id).where(mine, parse.status.in_(("queued", "running"))).exists()
    return and_(failed, ~pending)


def _parse_ready():
    """The job's document has a final parse result, or its extraction pins one."""
    final = select(ParseResult.id).where(
        ParseResult.document_id == Job.document_id, ParseResult.phase == "final"
    ).exists()
    pinned = select(Extraction.id).where(Extraction.job_id == Job.id, Extraction.parse_result_id.is_not(None)).exists()
    return or_(final, pinned)


def claim(
    session: Session, lease_s: float, max_attempts: int, *, kinds: Sequence[str] | None = None
) -> ClaimedJob | None:
    """Claim the oldest runnable job: queued (and not waiting to retry), or running with an expired lease and
    attempts left. With `kinds`, only jobs of those kinds (a worker that loads no parse models claims no parse job).

    An extract or split job runs only once its document has a final parse result, or its parse failed (the runner then
    fails it with parse_failed); until then it stays queued with no attempt spent. Spent-attempt failures below cover every
    kind: it is bookkeeping any claimer can do."""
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

    recovering = and_(expired, Job.attempts < max_attempts)
    if kinds is None or "parse" in kinds:
        recovering = and_(recovering, _recoverable_parse_writers(session, expired, max_attempts))
    runnable = or_(ready, recovering)
    if kinds is not None:
        runnable = and_(runnable, Job.kind.in_(kinds))
    parse_failed = _parse_failed()
    runnable = and_(runnable, or_(Job.kind.not_in(READS_A_PARSE), _parse_ready(), parse_failed))
    if model_server.managed():  # a model-bound job waits, attempts unspent, until the supervisor has the server ready
        # An extract job to fail with parse_failed needs no model, so it does not wait.
        runnable = and_(
            runnable,
            or_(Job.kind.not_in(MODEL_BOUND_KINDS), model_server.ready_clause(),
                and_(Job.kind == "extract", parse_failed)),
        )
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


def finished_by(session: Session, job: ClaimedJob) -> bool:
    """This attempt recorded the job's outcome itself (finish or publish), which also ends its lease. Not a job
    re-claimed, canceled for a deletion, or failed by a claim because its worker stopped responding."""
    finished = select(Job.id).where(
        Job.id == job.id, Job.attempts == job.attempt, Job.status.in_(("succeeded", "partial", "failed")),
        Job.error_code.is_distinct_from(ErrorCode.WORKER_LOST),
    )
    return session.scalar(finished) is not None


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
    if job.kind == "extract" and status in ("succeeded", "partial"):
        pages = session.scalar(select(Document.page_count).where(Document.id == job.document_id))
        PageCounts(session, job.org_id).add("extract", pages or 0)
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


def _lock_publication_document(session: Session, job: ClaimedJob) -> bool:
    # Deletion takes the document's lock before canceling its jobs. Publish in the same lock order.
    doc = session.scalar(
        select(Document.id).where(Document.id == job.document_id, Document.lifecycle == "active").with_for_update()
    )
    if doc is None:
        session.rollback()
    return doc is not None


def publish_preliminary(session: Session, job: ClaimedJob, result: ParseResult, *, page_count: int) -> bool:
    """Publish one immutable base result per job under the live attempt's lease."""
    if not _lock_publication_document(session, job):
        return False
    if session.scalar(select(Job.id).where(_owned(job)).with_for_update()) is None:
        session.rollback()
        return False
    existing = session.scalar(
        select(ParseResult.id).where(ParseResult.job_id == job.id, ParseResult.phase == "preliminary")
    )
    if existing is None:
        session.add(result)
        session.flush()
        final_exists = select(ParseResult.id).where(
            ParseResult.id == Document.latest_parse_result_id, ParseResult.phase == "final",
        ).exists()
        session.execute(
            update(Document).where(Document.id == job.document_id, ~final_exists)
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
    if not _lock_publication_document(session, job):
        return False
    row = session.execute(
        update(Job)
        .where(_owned(job))
        .values(status=result.status, stats=stats, locked_until=None, finished_at=func.now(),
                error_code=None, error_message=None)
        .returning(Job.feature)
    ).first()
    if row is None:
        session.rollback()
        return False
    if row.feature == "parse":
        PageCounts(session, job.org_id).add("parse", page_count - len(stats.get("failed_pages") or ()))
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
