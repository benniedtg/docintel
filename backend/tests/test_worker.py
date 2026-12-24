"""Worker: publishing (timestamps and the lease check use the time of the write) and the job deadline across attempts."""

import signal
import time
from datetime import timedelta

from sqlalchemy import func, select, update

from lexer_studio import conversion, jobs, worker
from lexer_studio.config import settings
from lexer_studio.db import Document, Job, ParseResult
from lexer_studio.schema import Chunk, FullResult, ParseResponse, Processing, Usage
from tests.conftest import add_document, auth, inline_converter, upload, work_one

PARSE_S = 1.5


def _response(document_id: str, job_id: str) -> ParseResponse:
    return ParseResponse(
        job_id=job_id,
        duration=PARSE_S,
        result=FullResult(chunks=[Chunk(content="", embed="", blocks=[])]),
        usage=Usage(num_pages=1),
        document_id=document_id,
        status="succeeded",
        pages=[],
        processing=Processing(budget_s=125, page_count=1, elapsed_s=PARSE_S, preparation_s=0, passes=[], timeout_stage=None),
    )


def _claim(session, org_id: str, monkeypatch, parse):
    doc = add_document(session, org_id)
    jobs.enqueue(session, org_id, doc.id)
    session.commit()
    monkeypatch.setattr(conversion.storage, "read_bytes", lambda key: b"")
    monkeypatch.setattr(conversion, "parse_document", parse)
    return jobs.claim(session, 60, 3)


def test_finished_job_records_when_it_finished(session, org, monkeypatch):
    def parse(data, content_type, workdir, *, document_id, job_id, **_):
        time.sleep(PARSE_S)
        return _response(document_id, job_id)

    job = _claim(session, org[0], monkeypatch, parse)
    worker.process(job, inline_converter())

    row = session.get(Job, job.id, populate_existing=True)
    assert row.status == "succeeded"
    assert (row.finished_at - row.started_at).total_seconds() >= PARSE_S


def test_lease_that_expired_during_the_parse_blocks_publishing(session, org, monkeypatch):
    def parse(data, content_type, workdir, *, document_id, job_id, **_):
        time.sleep(PARSE_S)  # the worker stalled past its lease; nobody re-claimed the job yet
        session.execute(update(Job).values(locked_until=func.now() - func.make_interval(0, 0, 0, 0, 0, 0, 0.1)))
        session.commit()
        return _response(document_id, job_id)

    job = _claim(session, org[0], monkeypatch, parse)
    worker.process(job, inline_converter())

    assert session.get(Job, job.id, populate_existing=True).status == "running"  # still re-claimable
    doc = session.get(Document, job.document_id, populate_existing=True)
    assert (doc.page_count, doc.latest_parse_result_id) == (None, None)
    assert session.scalar(select(func.count()).select_from(ParseResult)) == 0


def test_recovery_attempt_with_no_budget_left_fails_with_timeout(client, orgs, session):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    first = jobs.claim(session, 60, 3)
    jobs.set_budget(session, first, 30)
    session.execute(
        update(Job).values(started_at=func.now() - timedelta(seconds=31), locked_until=func.now() - timedelta(seconds=1))
    )
    session.commit()
    second = jobs.claim(session, 60, 3)

    worker.process(second, inline_converter())

    job = client.get(f"/v1/documents/{doc_id}", headers=auth(key)).json()["job"]
    assert (job["status"], job["attempts"], job["error"]["code"]) == ("failed", 2, "timeout")
    assert "30 s limit" in job["error"]["message"] and "while starting" in job["error"]["message"]


def test_explicit_reparse_is_a_new_job_with_a_new_budget(client, orgs, session):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    first = work_one()
    client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key))
    second = work_one()

    a, b = (session.get(Job, j.id, populate_existing=True) for j in (first, second))
    assert a.id != b.id and b.attempts == 1
    assert b.started_at > a.finished_at
    assert a.budget_s == b.budget_s == settings.max_timeout_s
    assert b.deadline_at == b.started_at + timedelta(seconds=b.budget_s)


def test_a_light_worker_starts_no_converter_and_runs_index_jobs(session, org, monkeypatch):
    class NoConverter:
        def __init__(self, *_, **__):
            raise AssertionError("a worker without parse must not create a converter")

    seen = []
    polls = iter([True, False])

    def claim(s, lease_s, max_attempts, *, kinds=None):
        seen.append(kinds)
        if next(polls):
            return jobs.ClaimedJob(id="job_x", org_id=org[0], document_id="doc_x", kind="index", attempt=1)
        worker_stop()
        return None

    def worker_stop():
        signal.raise_signal(signal.SIGTERM)

    processed = []
    monkeypatch.setattr(worker, "Converter", NoConverter)
    monkeypatch.setattr(jobs, "claim", claim)
    monkeypatch.setattr(worker, "process", lambda job, converter: processed.append((job.kind, converter)))
    monkeypatch.setattr(worker.time, "sleep", lambda s: None)
    monkeypatch.setattr(worker, "init_db", lambda: None)
    monkeypatch.setattr(worker.deletion, "apply_ledger", lambda: None)
    old = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
    try:
        worker.run(kinds=["index", "extract"])
    finally:
        signal.signal(signal.SIGTERM, old[0])
        signal.signal(signal.SIGINT, old[1])

    assert seen == [["index", "extract"]] * 2
    assert processed == [("index", None)]


def test_the_log_says_a_vision_job_was_read_by_the_document_vlm():
    def vlm(first, last):
        return {"stage": "vlm_parse", "pages": [first, last], "model": "ovisocr3@abc"}

    def docling(first, last):
        return {"stage": "primary", "pages": [first, last], "model": None}

    def stats(pages, passes, mode="vision"):
        return {"pages": pages, "processing": {"mode": mode, "passes": passes}}

    assert worker.ran_on(stats(2, [vlm(1, 2)])) == "document VLM (ovisocr3@abc, 2 of 2 pages)"
    assert worker.ran_on(stats(3, [vlm(1, 1), docling(2, 2), vlm(3, 3)])) == \
           "document VLM (ovisocr3@abc, 2 of 3 pages; the rest on the CPU)"
    assert worker.ran_on(stats(1, [docling(1, 1)])) == "CPU (vision: the document VLM read no page)"
    assert worker.ran_on(stats(1, [docling(1, 1)], mode="fast")) == "CPU (no parse service set)"  # as before
