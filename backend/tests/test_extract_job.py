"""The extract job (M3 plan, Phase 7): resolving the parse result, the document and search strategies, the fenced
finish, retries and failures, and the logs holding no document text."""

import json
import logging
import threading
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import func, select, update

from lexer_studio import jobs, worker
from lexer_studio.config import settings
from lexer_studio.db import ChunkSet, Extraction, Job, ParseResult, new_id
from lexer_studio.errors import ErrorCode
from lexer_studio.extract import identity, job as extract_job, run, verify
from lexer_studio.extract.schema import compile_schema
from lexer_studio.gpu import models
from lexer_studio.retrieval import indexing
from lexer_studio.storage import attempt_key, doc_key, storage
from tests.conftest import add_document, add_parse
from tests.test_extract_context import haystack, pages
from tests.test_extract_run import DOC, GOOD, reply_for
from tests.test_chunking import response


SIMPLE = compile_schema({"type": "object", "properties": {
    "total": {"type": "number", "description": "The amount due."},
    "buyer_name": {"type": "string", "description": "Who is billed."},
    "invoice_number": {"type": "string", "description": "The invoice identifier."},
}})
NEEDLES = compile_schema({"type": "object", "properties": {
    "marmoset": {"type": "string", "description": "the marmoset identifier"},
    "pangolin": {"type": "string", "description": "the pangolin identifier"},
}})


def store_result(session, org_id, doc_id, r, *, phase="final", age_s=0) -> ParseResult:
    job = Job(id=new_id("job"), org_id=org_id, document_id=doc_id, kind="parse", status="succeeded", attempts=1)
    session.add(job)
    session.flush()
    result = ParseResult(
        id=new_id("pr"), org_id=org_id, document_id=doc_id, job_id=job.id, attempt=1, status="succeeded", phase=phase,
        storage_prefix=attempt_key(org_id, doc_id, job.id, 1),
        created_at=datetime.now(timezone.utc) - timedelta(seconds=age_s),
    )
    storage.write_bytes(result.result_key, r.model_dump_json().encode())
    session.add(result)
    session.commit()
    return result


def add_extraction(session, org_id, doc_id, compiled=SIMPLE, *, parse_result_id=None, instructions=None):
    """An extraction row as the API would create it, with its queued job."""
    job = jobs.enqueue(session, org_id, doc_id, kind="extract")
    session.flush()
    row = Extraction(
        id=new_id("ext"), org_id=org_id, document_id=doc_id, parse_result_id=parse_result_id, job_id=job.id,
        status="queued", schema=compiled.submitted, schema_hash=compiled.schema_hash,
        normalized_schema=compiled.normalized, schema_compiler_version=compiled.compiler_version,
        schema_size={}, instructions=instructions, instructions_hash=identity.instructions_hash(instructions),
        model=identity.model_id(), extractor_version=identity.EXTRACTOR_VERSION,
        identity=identity.identity(parse_result_id, doc_id, compiled.schema_hash, compiled.compiler_version,
                                   instructions, identity.model_id(), identity.EXTRACTOR_VERSION),
    )
    session.add(row)
    session.commit()
    return row, job


def claim(session):
    session.expire_all()
    claimed = jobs.claim(session, settings.lease_s, settings.max_attempts)
    assert claimed is not None
    return claimed


def row_of(session, row) -> Extraction:
    session.expire_all()
    return session.get(Extraction, row.id)


def job_of(session, job) -> Job:
    session.expire_all()
    return session.get(Job, job.id)


@pytest.fixture
def setup(session, org, model_server):
    model_server.reply = lambda body: reply_for(body, GOOD)
    doc = add_document(session, org[0])
    result = store_result(session, org[0], doc.id, DOC)
    return doc, result


def test_a_list_extraction_counts_its_lists_and_items_and_budgets_two_calls_each(session, org, model_server):
    compiled = compile_schema({"type": "object", "properties": {
        "total": {"type": "number", "description": "The amount due.", "x-lexer-studio-sum": "lines[].amount"},
        "lines": {"type": "array", "items": {"type": "object", "properties": {"label": {"type": "string"},
                                                                              "amount": {"type": "number"}}}},
    }})

    def reply(body):
        if "items" in body["structured_outputs"]["json"]["properties"]:
            item = {"evidence": [{"block": "p1-b2", "quote": "Total: 1,234.50"}]}
            return json.dumps({"items": [
                {"label": {**item, "value": "Total"}, "amount": {**item, "value": 1234.5}},
                {"label": {"evidence": [], "value": None}, "amount": {"evidence": [], "value": None}},  # left out
            ]})
        return reply_for(body, GOOD)

    model_server.reply = reply
    doc = add_document(session, org[0])
    result = store_result(session, org[0], doc.id, DOC)
    row, job = add_extraction(session, org[0], doc.id, compiled, parse_result_id=result.id)
    extract_job.process(claim(session), threading.Event())

    done = row_of(session, row)
    assert done.status == "succeeded"
    assert done.counts["lists"] == {"total": 1, "items": 1}
    assert done.counts["fields"]["total"] == 3 and done.counts["processing"]["lists"] == {"table": 0, "text": 1}
    assert job_of(session, job).budget_s == extract_job.budget_s(3, False)  # one group and a list's two calls
    stored = json.loads(storage.read_bytes(f"{done.storage_prefix}/result.json"))
    assert stored["result"]["lines"] == [{"label": "Total", "amount": 1234.5}]
    assert stored["lists"]["lines"]["checks"][0]["status"] == "passed"


def test_a_document_extraction_runs_end_to_end(session, org, setup, caplog):
    doc, result = setup
    row, job = add_extraction(session, org[0], doc.id, parse_result_id=result.id, instructions="Dates are Australian.")
    caplog.set_level(logging.DEBUG)
    extract_job.process(claim(session), threading.Event())

    done, finished = row_of(session, row), job_of(session, job)
    assert (done.status, finished.status) == ("succeeded", "succeeded")
    assert done.error is None and done.finished_at is not None and finished.finished_at is not None
    prefix = doc_key(org[0], doc.id, f"extractions/{row.id}")
    assert done.storage_prefix == prefix
    fields = done.counts["fields"]
    assert (fields["total"], fields["status"]) == (3, {"verified": 3}) and sum(fields["confidence"].values()) == 3
    assert done.counts["schema_valid"] is True and done.counts["processing"]["strategy"] == "document"
    assert finished.stats == done.counts
    assert (finished.budget_s, finished.stage) == (3 * run.TIMEOUT_S, "extract")  # one group, no chunk set

    stored = json.loads(storage.read_bytes(f"{prefix}/result.json"))
    assert stored["status"] == "succeeded"
    assert stored["result"] == {"invoice_number": "INV-001", "total": 1234.5, "buyer_name": "Acme Pty Ltd"}
    evidence = stored["fields"]["invoice_number"]["evidence"]
    assert evidence and evidence[0]["block_id"] == "p1-b1"
    assert set(stored) == {"status", "result", "fields", "schema_valid", "schema_issues", "usage", "processing", "lists"}
    assert stored["lists"] == {} and done.counts["lists"] == {"total": 0, "items": 0}

    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "INV-001" not in logged and "Acme" not in logged and "Australian" not in logged
    assert f"extraction {row.id}" in logged


def test_a_row_without_a_parse_result_takes_the_newest_final_and_rewrites_identity(session, org, setup):
    doc, old = setup
    new = store_result(session, org[0], doc.id, DOC, age_s=-5)
    store_result(session, org[0], doc.id, DOC, phase="preliminary", age_s=-10)  # newer, but not final
    row, job = add_extraction(session, org[0], doc.id)
    pending = row.identity
    assert pending == identity.identity(None, doc.id, row.schema_hash, row.schema_compiler_version, None,
                                        row.model, row.extractor_version)
    extract_job.process(claim(session), threading.Event())

    done = row_of(session, row)
    assert done.status == "succeeded" and done.parse_result_id == new.id != old.id
    assert done.identity != pending and done.identity == identity.identity(
        new.id, doc.id, row.schema_hash, row.schema_compiler_version, None, row.model, row.extractor_version)


def test_a_failed_parse_fails_the_extraction(session, org):
    doc = add_document(session, org[0])
    add_parse(session, org[0], doc.id, "failed")
    row, job = add_extraction(session, org[0], doc.id)
    extract_job.process(claim(session), threading.Event())

    message = "The document's parse failed: nothing to extract from."
    done, finished = row_of(session, row), job_of(session, job)
    assert (done.status, finished.status) == ("failed", "failed")
    assert done.error == {"code": "parse_failed", "message": message} and done.finished_at is not None
    assert (finished.error_code, finished.error_message) == (ErrorCode.PARSE_FAILED, message)


def test_model_server_unavailable_requeues_then_fails_on_the_last_attempt(session, org, setup, monkeypatch):
    doc, result = setup
    monkeypatch.setattr(settings, "max_attempts", 2)

    def down(*a, **kw):
        raise models.ModelServerUnavailable("down")

    monkeypatch.setattr(models, "chat", down)
    row, job = add_extraction(session, org[0], doc.id, parse_result_id=result.id)
    extract_job.process(claim(session), threading.Event())

    done, queued = row_of(session, row), job_of(session, job)
    assert (queued.status, done.status) == ("queued", "queued")
    assert done.error["code"] == "model_server_unavailable" and done.finished_at is None
    assert queued.error_code == ErrorCode.MODEL_SERVER_UNAVAILABLE
    assert queued.locked_until > datetime.now(timezone.utc) + timedelta(seconds=jobs.MODEL_RETRY_DELAYS_S[0] - 5)

    session.execute(update(Job).where(Job.id == job.id).values(locked_until=func.now() - timedelta(seconds=1)))
    session.commit()
    extract_job.process(claim(session), threading.Event())
    done, failed = row_of(session, row), job_of(session, job)
    assert (failed.status, done.status) == ("failed", "failed") and failed.attempts == 2
    assert done.error["code"] == "model_server_unavailable" and done.finished_at is not None
    assert failed.error_code == ErrorCode.MODEL_SERVER_UNAVAILABLE


def test_any_other_exception_fails_with_internal_and_logs_only_its_type(session, org, setup, monkeypatch, caplog):
    doc, result = setup

    def boom(*a, **kw):
        raise RuntimeError("secret document text")

    monkeypatch.setattr(run, "extract", boom)
    row, job = add_extraction(session, org[0], doc.id, parse_result_id=result.id)
    caplog.set_level(logging.DEBUG)
    extract_job.process(claim(session), threading.Event())

    done, failed = row_of(session, row), job_of(session, job)
    assert (done.status, failed.status) == ("failed", "failed")
    assert done.error == {"code": "internal", "message": "Extraction failed."}
    assert failed.error_code == ErrorCode.INTERNAL and failed.error_message == "Extraction failed."
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "RuntimeError" in logged and "secret" not in logged


def test_a_lost_lease_records_nothing(session, org, setup, monkeypatch):
    doc, result = setup
    row, job = add_extraction(session, org[0], doc.id, parse_result_id=result.id)
    lost = threading.Event()
    real = models.chat

    def chat(*a, **kw):
        lost.set()  # the heartbeat lost the lease while the model was working
        return real(*a, **kw)

    monkeypatch.setattr(models, "chat", chat)
    extract_job.process(claim(session), lost)

    done, running = row_of(session, row), job_of(session, job)
    assert done.status == "running" and done.storage_prefix is None and done.counts is None
    assert running.status == "running"
    assert not storage.path(doc_key(org[0], doc.id, f"extractions/{row.id}/result.json")).exists()


def test_a_stale_attempt_finishes_nothing(session, org, setup):
    doc, result = setup
    row, job = add_extraction(session, org[0], doc.id, parse_result_id=result.id)
    stale = claim(session)
    session.execute(update(Job).where(Job.id == job.id).values(locked_until=func.now() - timedelta(seconds=1)))
    session.commit()
    claim(session)  # a second attempt now holds the job
    extract_job.process(stale, threading.Event())

    done, running = row_of(session, row), job_of(session, job)
    assert (running.status, running.attempts) == ("running", 2)
    assert done.status == "running" and done.storage_prefix is None and done.counts is None


def test_the_stored_schema_keeps_its_property_order(session, org, setup):
    doc, result = setup
    original = compile_schema({"type": "object", "properties": {
        "invoice_number": {"type": "string"}, "total": {"type": "number"}, "buyer_name": {"type": "string"}}})
    row, _ = add_extraction(session, org[0], doc.id, original, parse_result_id=result.id)
    assert compile_schema(row_of(session, row).schema).schema_hash == original.schema_hash


def test_a_compiler_change_since_the_request_fails_with_internal(session, org, setup):
    doc, result = setup
    row, job = add_extraction(session, org[0], doc.id, parse_result_id=result.id)
    session.execute(update(Extraction).where(Extraction.id == row.id).values(schema_hash="sha256:old"))
    session.commit()
    extract_job.process(claim(session), threading.Event())

    done, failed = row_of(session, row), job_of(session, job)
    assert (done.status, failed.status) == ("failed", "failed")
    assert done.error["code"] == "internal" and "run it again" in done.error["message"]
    assert failed.error_code == ErrorCode.INTERNAL


# --- the search strategy --------------------------------------------------------------------------------------------


@pytest.fixture
def big(session, org, model_server):
    model_server.reply = lambda body: reply_for(body, {})
    r = pages(response(haystack()), 60)
    doc = add_document(session, org[0])
    return doc, store_result(session, org[0], doc.id, r)


def sets(session, doc):
    session.expire_all()
    return session.scalars(select(ChunkSet).where(ChunkSet.document_id == doc.id)).all()


def test_search_builds_and_saves_the_default_set_then_reuses_it(session, org, big):
    doc, result = big
    assert doc.retrieval.get("enabled") in (None, False) and not sets(session, doc)
    row, job = add_extraction(session, org[0], doc.id, NEEDLES, parse_result_id=result.id)
    extract_job.process(claim(session), threading.Event())

    built = sets(session, doc)
    default = indexing.RetrievalConfig()
    assert [(s.parse_result_id, s.mode, s.chunk_size, s.summary_model) for s in built] == [
        (result.id, default.chunking.mode, default.chunking.size, None)
    ]
    done, finished = row_of(session, row), job_of(session, job)
    assert (done.status, finished.status) == ("succeeded", "succeeded")
    assert done.counts["processing"]["strategy"] == "search"
    assert finished.budget_s == extract_job.budget_s(1, True) == extract_job.SET_ALLOWANCE_S + 3 * run.TIMEOUT_S

    again, second = add_extraction(session, org[0], doc.id, NEEDLES, parse_result_id=result.id)
    extract_job.process(claim(session), threading.Event())
    assert [s.id for s in sets(session, doc)] == [built[0].id]
    assert row_of(session, again).status == "succeeded" and job_of(session, second).status == "succeeded"


def test_a_set_stored_by_a_concurrent_index_job_is_used(session, org, big, monkeypatch):
    doc, result = big
    first = indexing.build_set(org[0], doc.id, result, indexing.RetrievalConfig())
    session.add(first.chunk_set)
    session.commit()
    real, calls = indexing.find_set, []

    def find_set(*a, **kw):
        calls.append(1)
        return None if len(calls) == 1 else real(*a, **kw)  # the set does not exist yet when the job looks

    monkeypatch.setattr(indexing, "find_set", find_set)
    row, job = add_extraction(session, org[0], doc.id, NEEDLES, parse_result_id=result.id)
    extract_job.process(claim(session), threading.Event())

    assert [s.id for s in sets(session, doc)] == [first.chunk_set.id]
    assert row_of(session, row).status == "succeeded" and len(calls) == 2


def test_a_lost_lease_saves_no_chunk_set(session, org, big):
    doc, result = big
    row, job = add_extraction(session, org[0], doc.id, NEEDLES, parse_result_id=result.id)
    stale = claim(session)
    session.execute(update(Job).where(Job.id == job.id).values(locked_until=func.now() - timedelta(seconds=1)))
    session.commit()
    extract_job.process(stale, threading.Event())

    assert sets(session, doc) == [] and row_of(session, row).status == "running"


# --- the worker -----------------------------------------------------------------------------------------------------


def test_the_worker_dispatches_extract_jobs_without_a_converter(session, org, setup):
    doc, result = setup
    row, job = add_extraction(session, org[0], doc.id, parse_result_id=result.id)
    worker.process(claim(session), None)
    assert row_of(session, row).status == "succeeded" and job_of(session, job).status == "succeeded"


@pytest.mark.parametrize(
    ("content_type", "high"), [("application/pdf", True), ("image/jpeg", False), ("image/png", False)]
)
def test_only_a_pdf_can_have_high_fields(session, org, setup, monkeypatch, content_type, high):
    monkeypatch.setattr(verify, "TYPE_THRESHOLDS", {})  # the stub model gives no logprobs
    doc, result = setup
    doc.content_type = content_type
    session.commit()
    row, _ = add_extraction(session, org[0], doc.id, parse_result_id=result.id)
    extract_job.process(claim(session), threading.Event())
    confidence = row_of(session, row).counts["fields"]["confidence"]
    assert (confidence.get("high", 0) > 0) is high
