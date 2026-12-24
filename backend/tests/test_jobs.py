import logging
import time
from datetime import timedelta

from sqlalchemy import func, update

from lexer_studio import jobs
from lexer_studio.config import settings
from lexer_studio.db import Document, Job, ParseResult, new_id
from lexer_studio.errors import ErrorCode
from lexer_studio.parse.budget import Deadline
from lexer_studio.worker import Heartbeat
from tests.conftest import add_document, add_parse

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

    with caplog.at_level(logging.WARNING, logger="lexer_studio.worker"), Heartbeat(claimed) as heartbeat:
        assert jobs.finish(session, claimed, "succeeded")  # a renewal after this sees the job no longer running
        assert heartbeat.lost.wait(2)
    assert "lost its lease" not in caplog.text

    second = _enqueue(session, org[0])
    claimed = jobs.claim(session, settings.lease_s, MAX)
    with caplog.at_level(logging.WARNING, logger="lexer_studio.worker"), Heartbeat(claimed) as heartbeat:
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


def _claim_kinds(session, kinds=None):
    return jobs.claim(session, LEASE, MAX, kinds=kinds)


def test_claim_with_kinds_takes_only_those_kinds(session, org):
    doc = add_document(session, org[0])
    parse = jobs.enqueue(session, org[0], doc.id)
    index = jobs.enqueue(session, org[0], doc.id, kind="index")
    session.commit()

    assert _claim_kinds(session, ["index", "extract"]).id == index.id
    assert _claim_kinds(session, ["index", "extract"]) is None  # a light worker never claims a parse job
    assert _claim_kinds(session).id == parse.id


def test_kinds_also_limit_reclaiming_an_expired_lease(session, org):
    doc = add_document(session, org[0])
    jobs.enqueue(session, org[0], doc.id)
    session.commit()
    jobs.claim(session, LEASE, MAX)
    _expire_leases(session)

    assert _claim_kinds(session, ["index"]) is None
    assert _claim_kinds(session, ["parse"]).attempt == 2


def _extract(session, org_id, doc_id):
    job = jobs.enqueue(session, org_id, doc_id, kind="extract")
    session.commit()
    return job


def test_extract_waits_for_the_first_final_parse_result(session, org):
    doc = add_document(session, org[0])
    job = _extract(session, org[0], doc.id)
    assert _claim_kinds(session) is None  # no parse job at all yet: nothing to run on

    parse = add_parse(session, org[0], doc.id, "running", phase="preliminary")
    assert _claim_kinds(session) is None
    session.refresh(job)
    assert (job.status, job.attempts) == ("queued", 0)

    session.add(ParseResult(id=new_id("pr"), org_id=org[0], document_id=doc.id, job_id=parse.id, attempt=2,
                            status="succeeded", phase="final", storage_prefix="x"))
    session.commit()
    assert _claim_kinds(session).id == job.id


def test_extract_is_claimable_once_the_parse_failed(session, org):
    doc = add_document(session, org[0])
    job = _extract(session, org[0], doc.id)
    add_parse(session, org[0], doc.id, "failed")
    queued = add_parse(session, org[0], doc.id, "queued")  # a re-parse is coming: keep waiting
    assert _claim_kinds(session, ["extract"]) is None

    session.execute(update(Job).where(Job.id == queued.id).values(status="failed"))
    session.commit()
    assert _claim_kinds(session, ["extract"]).id == job.id


def test_extract_follows_its_own_documents_parse(session, org):
    waiting = add_document(session, org[0])
    ready = add_document(session, org[0])
    _extract(session, org[0], waiting.id)
    add_parse(session, org[0], waiting.id, "running")
    other = _extract(session, org[0], ready.id)
    add_parse(session, org[0], ready.id, "succeeded", phase="final")

    assert _claim_kinds(session).id == other.id
    assert _claim_kinds(session) is None
