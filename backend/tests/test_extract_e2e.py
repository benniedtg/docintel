"""Extraction end to end (M3 plan, Phase 7, step 9): the API, the claim rules and the worker's process() with a
stubbed model server, from the request to deletion. Unit detail lives in test_extract_api.py and test_extract_job.py."""

import logging
from datetime import timedelta

import pytest
from sqlalchemy import func, select, update

from lexer_studio import deletion, jobs, worker
from lexer_studio.config import settings
from lexer_studio.db import Extraction, Job, ModelServer
from lexer_studio.gpu import model_server
from lexer_studio.storage import doc_key, storage
from tests.conftest import add_document, add_parse, auth
from tests.test_extract_job import store_result
from tests.test_extract_run import DOC, GOOD, reply_for

SCHEMA = {"type": "object", "properties": {
    "total": {"type": "number", "description": "The amount due."},
    "buyer_name": {"type": "string", "description": "Who is billed."},
    "invoice_number": {"type": "string", "description": "The invoice identifier."},
}}
LIGHT = ["index", "extract"]  # the light worker's kinds


@pytest.fixture(autouse=True)
def _no_backups(monkeypatch):
    monkeypatch.setattr(settings, "backup_retention", "none")


@pytest.fixture
def world(client, session, orgs, model_server):
    """Org A's key and id, org B's key, and the stub model server answering every field."""
    model_server.reply = lambda body: reply_for(body, GOOD)
    key, other = orgs
    org_id = client.get("/v1/me", headers=auth(key)).json()["org_id"]
    return key, org_id, other


def post(client, key, **body):
    return client.post("/v1/extract", headers=auth(key), json=body)


def get(client, key, extraction_id, suffix=""):
    return client.get(f"/v1/extractions/{extraction_id}{suffix}", headers=auth(key))


def listed(client, key, doc_id):
    return client.get(f"/v1/documents/{doc_id}/extractions", headers=auth(key))


def work(session, kinds=LIGHT):
    """Claim the next job of these kinds and process it, as the worker loop does; None if nothing is claimable."""
    session.expire_all()
    job = jobs.claim(session, settings.lease_s, settings.max_attempts, kinds=kinds)
    if job is not None:
        worker.process(job, None)
        session.expire_all()
    return job


def calls(model_server) -> int:
    return sum(r.url.path == "/v1/chat/completions" for r in model_server.requests)


def set_state(session, state: str) -> None:
    model_server.get(session)
    session.execute(update(ModelServer).values(state=state))
    session.commit()


def test_a_request_during_the_first_parse_waits_then_runs_on_the_published_result(client, session, world):
    key, org_id, _ = world
    doc = add_document(session, org_id)
    parse = add_parse(session, org_id, doc.id, "running")
    first = post(client, key, document_id=doc.id, schema=SCHEMA)
    assert first.status_code == 202 and first.json()["extraction"]["parse_result_id"] is None
    ext_id = first.json()["extraction"]["extraction_id"]

    assert work(session) is None  # no final result yet: nothing is claimed and no attempt is spent
    assert session.scalar(select(Job.attempts).where(Job.id == first.json()["job"]["id"])) == 0
    assert get(client, key, ext_id).json()["status"] == "queued"

    result = store_result(session, org_id, doc.id, DOC)  # the parse publishes its final result
    session.execute(update(Job).where(Job.id == parse.id).values(status="succeeded"))
    session.commit()
    assert work(session).id == first.json()["job"]["id"]

    done = get(client, key, ext_id).json()
    assert (done["status"], done["parse_result_id"], done["stale"]) == ("succeeded", result.id, False)
    assert done["result"] == {"invoice_number": "INV-001", "total": 1234.5, "buyer_name": "Acme Pty Ltd"}
    assert done["job"]["status"] == "succeeded"


def test_a_failed_parse_fails_the_extraction_with_parse_failed(client, session, world, model_server):
    key, org_id, _ = world
    doc = add_document(session, org_id)
    add_parse(session, org_id, doc.id, "failed")
    posted = post(client, key, document_id=doc.id, schema=SCHEMA).json()

    assert work(session).id == posted["job"]["id"]
    got = get(client, key, posted["extraction"]["extraction_id"]).json()
    assert (got["status"], got["error"]["code"], got["result"]) == ("failed", "parse_failed", None)
    assert got["job"]["status"] == "failed" and got["job"]["error"]["code"] == "parse_failed"
    assert calls(model_server) == 0


def test_an_identical_request_while_the_job_runs_reuses_it_and_calls_the_model_once(
    client, session, world, model_server
):
    key, org_id, _ = world
    doc = add_document(session, org_id)
    store_result(session, org_id, doc.id, DOC)
    first = post(client, key, document_id=doc.id, schema=SCHEMA).json()
    session.expire_all()
    claimed = jobs.claim(session, settings.lease_s, settings.max_attempts, kinds=LIGHT)  # running, not yet processed
    assert claimed.id == first["job"]["id"]
    session.execute(
        update(Extraction).where(Extraction.id == first["extraction"]["extraction_id"]).values(status="running")
    )
    session.commit()

    again = post(client, key, document_id=doc.id, schema=SCHEMA)
    assert again.status_code == 200 and again.json()["reused"] is True
    assert again.json()["extraction"]["extraction_id"] == first["extraction"]["extraction_id"]
    assert again.json()["job"]["id"] == first["job"]["id"]
    assert session.scalar(select(func.count()).select_from(Job).where(Job.kind == "extract")) == 1
    assert calls(model_server) == 0

    worker.process(claimed, None)
    assert calls(model_server) == 1  # one group, one call, for both requests
    assert get(client, key, first["extraction"]["extraction_id"]).json()["status"] == "succeeded"


def test_a_newer_final_result_makes_the_extraction_stale(client, session, world):
    key, org_id, _ = world
    doc = add_document(session, org_id)
    store_result(session, org_id, doc.id, DOC)
    ext_id = post(client, key, document_id=doc.id, schema=SCHEMA).json()["extraction"]["extraction_id"]
    work(session)
    assert get(client, key, ext_id).json()["stale"] is False
    assert listed(client, key, doc.id).json()["extractions"][0]["stale"] is False

    store_result(session, org_id, doc.id, DOC, age_s=-10)
    assert get(client, key, ext_id).json()["stale"] is True
    assert listed(client, key, doc.id).json()["extractions"][0]["stale"] is True


def test_the_light_worker_takes_the_extract_job_ahead_of_a_queued_parse(client, session, world):
    key, org_id, _ = world
    doc = add_document(session, org_id)
    parse = add_parse(session, org_id, doc.id, "queued")  # older than the extract job
    store_result(session, org_id, doc.id, DOC)
    posted = post(client, key, document_id=doc.id, schema=SCHEMA).json()

    assert work(session).id == posted["job"]["id"]
    assert work(session) is None  # the parse is not a light worker's job
    session.expire_all()
    assert session.get(Job, parse.id).status == "queued"
    assert jobs.claim(session, settings.lease_s, settings.max_attempts).id == parse.id  # the main worker takes it


def test_an_extraction_does_not_wait_behind_a_running_parse(client, session, world):
    key, org_id, _ = world
    doc = add_document(session, org_id)
    store_result(session, org_id, doc.id, DOC)
    parse = add_parse(session, org_id, doc.id, "running")  # a re-parse, its lease held
    session.execute(update(Job).where(Job.id == parse.id).values(locked_until=func.now() + timedelta(minutes=5)))
    session.commit()
    posted = post(client, key, document_id=doc.id, schema=SCHEMA).json()

    assert work(session).id == posted["job"]["id"]
    assert get(client, key, posted["extraction"]["extraction_id"]).json()["status"] == "succeeded"
    session.expire_all()
    assert session.get(Job, parse.id).status == "running"


def test_an_unreachable_model_server_requeues_then_fails_with_model_server_unavailable(
    client, session, world, model_server, monkeypatch
):
    key, org_id, _ = world
    monkeypatch.setattr(settings, "max_attempts", 2)
    doc = add_document(session, org_id)
    store_result(session, org_id, doc.id, DOC)
    posted = post(client, key, document_id=doc.id, schema=SCHEMA).json()
    ext_id = posted["extraction"]["extraction_id"]
    model_server.down = True

    assert work(session).id == posted["job"]["id"]
    waiting = get(client, key, ext_id).json()
    assert waiting["status"] == "queued" and waiting["error"]["code"] == "model_server_unavailable"
    assert work(session) is None  # delayed: not claimable until the retry time

    session.execute(
        update(Job).where(Job.id == posted["job"]["id"]).values(locked_until=func.now() - timedelta(seconds=1))
    )
    session.commit()
    assert work(session).id == posted["job"]["id"]
    failed = get(client, key, ext_id).json()
    assert (failed["status"], failed["error"]["code"]) == ("failed", "model_server_unavailable")
    assert failed["job"]["status"] == "failed" and failed["job"]["error"]["code"] == "model_server_unavailable"


def test_a_managed_model_server_that_is_not_ready_holds_the_job_unspent(client, session, world, monkeypatch):
    key, org_id, _ = world
    monkeypatch.setattr(settings, "models_managed", True)
    doc = add_document(session, org_id)
    store_result(session, org_id, doc.id, DOC)
    posted = post(client, key, document_id=doc.id, schema=SCHEMA).json()

    for state in ("down", "starting", "failed"):
        set_state(session, state)
        assert work(session) is None
    session.expire_all()
    job = session.get(Job, posted["job"]["id"])
    assert (job.status, job.attempts) == ("queued", 0)
    assert get(client, key, posted["extraction"]["extraction_id"]).json()["status"] == "queued"

    set_state(session, "ready")
    assert work(session).id == job.id
    assert get(client, key, posted["extraction"]["extraction_id"]).json()["status"] == "succeeded"


def _delete_to_the_end(client, key, doc_id) -> dict:
    accepted = client.delete(f"/v1/documents/{doc_id}", headers=auth(key))
    assert accepted.status_code == 202
    for _ in range(50):
        if not deletion.process_one():
            break
    return client.get(f"/v1/deletions/{accepted.json()['deletion_id']}", headers=auth(key)).json()


def test_deleting_the_document_removes_its_extractions_and_their_files(client, session, world):
    key, org_id, _ = world
    doc = add_document(session, org_id)
    doc_id = doc.id
    store_result(session, org_id, doc_id, DOC)
    ext_id = post(client, key, document_id=doc_id, schema=SCHEMA).json()["extraction"]["extraction_id"]
    work(session)
    prefix = doc_key(org_id, doc_id)
    assert any(k.endswith(f"extractions/{ext_id}/result.json") for k in storage.list_files(prefix))
    rows = {
        "documents": 1,
        "jobs": session.scalar(select(func.count()).select_from(Job).where(Job.document_id == doc_id)),
        "results": 1,
        "extractions": session.scalar(select(func.count()).select_from(Extraction)),
    }
    assert rows["extractions"] == 1

    accepted = client.delete(f"/v1/documents/{doc_id}", headers=auth(key)).json()
    assert get(client, key, ext_id).status_code == 404  # revoked at once, before any cleanup
    assert listed(client, key, doc_id).status_code == 404
    for _ in range(50):
        if not deletion.process_one():
            break
    receipt = client.get(f"/v1/deletions/{accepted['deletion_id']}", headers=auth(key)).json()

    assert (receipt["status"], receipt["stage"]) == ("completed", "finished")
    assert receipt["summary"]["content_rows_deleted"] == sum(rows.values())
    session.expire_all()
    assert session.scalar(select(func.count()).select_from(Extraction).where(Extraction.document_id == doc_id)) == 0
    assert storage.list_files(prefix) == []
    assert get(client, key, ext_id).status_code == 404


def test_a_deletion_request_cancels_queued_and_running_extract_jobs(client, session, world):
    key, org_id, _ = world
    running_doc, queued_doc = add_document(session, org_id), add_document(session, org_id)
    store_result(session, org_id, running_doc.id, DOC)
    store_result(session, org_id, queued_doc.id, DOC)
    running = post(client, key, document_id=running_doc.id, schema=SCHEMA).json()["job"]["id"]
    session.expire_all()
    assert jobs.claim(session, settings.lease_s, settings.max_attempts, kinds=LIGHT).id == running
    queued = post(client, key, document_id=queued_doc.id, schema=SCHEMA).json()["job"]["id"]

    for doc in (running_doc, queued_doc):
        assert client.delete(f"/v1/documents/{doc.id}", headers=auth(key)).status_code == 202
    session.expire_all()
    assert [session.get(Job, i).status for i in (running, queued)] == ["canceled", "canceled"]
    assert work(session) is None


def test_another_organization_sees_and_changes_nothing(client, session, world):
    key, org_id, other = world
    doc = add_document(session, org_id)
    result = store_result(session, org_id, doc.id, DOC)
    ext_id = post(client, key, document_id=doc.id, schema=SCHEMA).json()["extraction"]["extraction_id"]
    work(session)
    extractions = lambda: session.scalar(select(func.count()).select_from(Extraction))  # noqa: E731
    session.expire_all()
    before = extractions()

    assert get(client, other, ext_id).status_code == 404
    assert get(client, other, ext_id, "?expand=context").status_code == 404
    assert listed(client, other, doc.id).status_code == 404
    assert post(client, other, document_id=doc.id, schema=SCHEMA).status_code == 404
    assert post(client, other, parse_result_id=result.id, schema=SCHEMA).status_code == 404
    session.expire_all()
    assert extractions() == before
    assert work(session) is None
    assert get(client, key, ext_id).json()["status"] == "succeeded"


# D8: logs hold ids, counts and timings only.
QUOKKA = "zebra_quokka_number"
DESCRIPTION = "Marmalade provenance of the quokka ledger."
INSTRUCTIONS = "Prefer the xyzzy plugh convention when dates clash."


def test_nothing_from_the_document_the_schema_or_the_instructions_reaches_the_logs(client, session, world, caplog):
    key, org_id, _ = world

    caplog.set_level(logging.DEBUG)
    doc = add_document(session, org_id)
    store_result(session, org_id, doc.id, DOC)
    schema = {"type": "object", "properties": {QUOKKA: {"type": "string", "description": DESCRIPTION}}}

    assert client.post("/v1/extract/validate-schema", headers=auth(key), json={"schema": schema}).status_code == 200
    posted = post(client, key, document_id=doc.id, schema=schema, instructions=INSTRUCTIONS).json()
    ext_id = posted["extraction"]["extraction_id"]
    work(session)
    done = get(client, key, ext_id, "?expand=context")
    assert done.status_code == 200 and done.json()["status"] in ("succeeded", "partial")
    assert listed(client, key, doc.id).status_code == 200
    assert post(client, key, document_id=doc.id, schema=schema, instructions=INSTRUCTIONS).json()["reused"] is True
    _delete_to_the_end(client, key, doc.id)

    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert ext_id in logged  # the capture works
    for secret in (QUOKKA, "Marmalade", "quokka ledger", "xyzzy", "plugh", "INV-001", "Invoice No", "Acme", "1,234.50"):
        assert secret not in logged, secret
