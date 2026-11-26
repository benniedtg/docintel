import logging
import time
from datetime import timedelta

from sqlalchemy import func, update

from docintel import jobs
from docintel.config import settings
from docintel.db import Document, Job
from docintel.errors import ErrorCode
from docintel.parse.budget import Deadline
from docintel.worker import Heartbeat
from tests.conftest import add_document

LEASE = 60
MAX = 3


def _enqueue(session, org_id):
    doc = add_document(session, org_id)
    job = jobs.enqueue(session, org_id, doc.id)
    session.commit()
    return job


def _expire_leases(session):
    session.execute(update(Job).values(locked_until=func.now() - timedelta(seconds=1)))
    session.commit()


def test_claim_takes_oldest_queued_job_once(session, org):
    first = _enqueue(session, org[0])
    second = _enqueue(session, org[0])

    a = jobs.claim(session, LEASE, MAX)
    b = jobs.claim(session, LEASE, MAX)

    assert (a.id, a.attempt) == (first.id, 1)
    assert (b.id, b.attempt) == (second.id, 1)
    assert jobs.claim(session, LEASE, MAX) is None


def test_expired_lease_is_reclaimed_with_next_attempt(session, org):
    job = _enqueue(session, org[0])
    jobs.claim(session, LEASE, MAX)
    assert jobs.claim(session, LEASE, MAX) is None  # lease still held

    _expire_leases(session)
    again = jobs.claim(session, LEASE, MAX)

    assert (again.id, again.attempt) == (job.id, 2)


def test_stale_attempt_cannot_finish_reclaimed_job(session, org):
    _enqueue(session, org[0])
    stale = jobs.claim(session, LEASE, MAX)
    _expire_leases(session)
    current = jobs.claim(session, LEASE, MAX)

    assert jobs.finish(session, stale, "succeeded") is False
    assert jobs.finish(session, current, "succeeded") is True
    assert session.get(Job, current.id, populate_existing=True).status == "succeeded"


def test_only_the_current_attempt_can_renew_its_lease(session, org):
    job = _enqueue(session, org[0])
    stale = jobs.claim(session, LEASE, MAX)
    _expire_leases(session)
    current = jobs.claim(session, LEASE, MAX)

    assert jobs.renew(session, stale, 3600) is False
    assert jobs.renew(session, current, 3600) is True
    row = session.get(Job, job.id, populate_existing=True)
    assert row.locked_until - row.started_at > timedelta(seconds=3500)


def test_expired_lease_can_be_neither_renewed_nor_finished_and_stays_reclaimable(session, org):
    job = _enqueue(session, org[0])
    claimed = jobs.claim(session, LEASE, MAX)
    _expire_leases(session)  # the worker stalled; nobody has re-claimed the job yet

    assert jobs.renew(session, claimed, LEASE) is False
    assert jobs.finish(session, claimed, "succeeded") is False
    again = jobs.claim(session, LEASE, MAX)
    assert (again.id, again.attempt) == (job.id, 2)


def test_stale_attempt_publishes_nothing(session, org):
    job = _enqueue(session, org[0])
    stale = jobs.claim(session, LEASE, MAX)
    _expire_leases(session)
    jobs.claim(session, LEASE, MAX)

    doc = session.get(Document, job.document_id)
    doc.page_count = 99  # what a worker sets alongside its result
    assert jobs.finish(session, stale, "succeeded", stats={"pages": 99}) is False
    assert session.get(Document, job.document_id, populate_existing=True).page_count is None
    assert session.get(Job, job.id, populate_existing=True).stats is None


def test_heartbeat_renews_the_lease_until_another_attempt_takes_over(session, org, monkeypatch):
    monkeypatch.setattr(settings, "lease_s", 0.6)  # beats every 0.2 s
    job = _enqueue(session, org[0])
    claimed = jobs.claim(session, settings.lease_s, MAX)

    with Heartbeat(claimed) as heartbeat:
        time.sleep(1.5)  # more than two leases: only renewal keeps the job
        assert jobs.claim(session, LEASE, MAX) is None
        assert not heartbeat.lost.is_set()
        _expire_leases(session)
        assert jobs.claim(session, LEASE, MAX).attempt == 2
        assert heartbeat.lost.wait(2)
    assert jobs.finish(session, claimed, "succeeded") is False
    assert session.get(Job, job.id, populate_existing=True).attempts == 2


def test_a_heartbeat_ends_without_a_warning_when_its_own_attempt_finishes_the_job(session, org, monkeypatch, caplog):
    monkeypatch.setattr(settings, "lease_s", 0.6)  # beats every 0.2 s
    _enqueue(session, org[0])
    claimed = jobs.claim(session, settings.lease_s, MAX)

    with caplog.at_level(logging.WARNING, logger="docintel.worker"), Heartbeat(claimed) as heartbeat:
        assert jobs.finish(session, claimed, "succeeded")  # a renewal after this sees the job no longer running
        assert heartbeat.lost.wait(2)
    assert "lost its lease" not in caplog.text

    second = _enqueue(session, org[0])
    claimed = jobs.claim(session, settings.lease_s, MAX)
    with caplog.at_level(logging.WARNING, logger="docintel.worker"), Heartbeat(claimed) as heartbeat:
        _expire_leases(session)
        assert jobs.claim(session, LEASE, MAX).id == second.id  # another attempt took it: that is a loss
        assert heartbeat.lost.wait(2)
    assert "lost its lease" in caplog.text


def test_finished_by_is_true_only_for_an_outcome_the_attempt_recorded(session, org):
    _enqueue(session, org[0])
    done = jobs.claim(session, LEASE, MAX)
    assert not jobs.finished_by(session, done)  # still running
    jobs.finish(session, done, "failed", error_code=ErrorCode.INTERNAL, error_message="x")
    assert jobs.finished_by(session, done)

    _enqueue(session, org[0])
    stale = jobs.claim(session, LEASE, MAX)
    _expire_leases(session)
    current = jobs.claim(session, LEASE, MAX)
    jobs.finish(session, current, "succeeded")
    assert not jobs.finished_by(session, stale) and jobs.finished_by(session, current)

    _enqueue(session, org[0])
    lost = jobs.claim(session, LEASE, 1)
    _expire_leases(session)
    assert jobs.claim(session, LEASE, 1) is None  # the claim fails it: worker_lost on its only attempt
    assert not jobs.finished_by(session, lost)


def test_queue_wait_does_not_count_against_the_budget(session, org):
    _enqueue(session, org[0])
    session.execute(update(Job).values(created_at=func.now() - timedelta(hours=1)))
    session.commit()

    claimed = jobs.claim(session, LEASE, MAX)

    assert claimed.elapsed_s < 1 and claimed.budget_s is None


def test_recovery_attempt_inherits_the_budget_and_the_time_spent(session, org):
    job = _enqueue(session, org[0])
    first = jobs.claim(session, LEASE, MAX)
    assert jobs.set_budget(session, first, 100)
    shift = timedelta(seconds=70)  # the first attempt worked for 70 s, then its worker died
    session.execute(update(Job).values(started_at=Job.started_at - shift, deadline_at=Job.deadline_at - shift))
    session.commit()
    _expire_leases(session)

    second = jobs.claim(session, LEASE, MAX)

    assert (second.attempt, second.budget_s) == (2, 100)
    assert 70 <= second.elapsed_s < 72
    row = session.get(Job, job.id, populate_existing=True)
    assert row.deadline_at == row.started_at + timedelta(seconds=100)
    assert jobs.set_budget(session, second, 999) is False  # set once, by the first attempt
    remaining = Deadline(10, started=time.monotonic() - second.elapsed_s, budget_s=second.budget_s).remaining()
    assert 28 < remaining <= 30


def test_job_fails_as_worker_lost_after_max_attempts(session, org):
    job = _enqueue(session, org[0])
    for _ in range(MAX):
        assert jobs.claim(session, LEASE, MAX) is not None
        _expire_leases(session)

    assert jobs.claim(session, LEASE, MAX) is None
    row = session.get(Job, job.id, populate_existing=True)
    assert (row.status, row.error_code, row.attempts) == ("failed", "worker_lost", MAX)
