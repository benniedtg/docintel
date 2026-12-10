"""The batch API and durable queue, including races between independent workers."""

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier

from sqlalchemy import func, select, update

from docintel import deletion, jobs, processes, worker
from docintel.config import settings
from docintel.db import Extraction, Job, ParseResult, SessionLocal, new_id
from docintel.errors import ErrorCode
from docintel.storage import attempt_key, storage
from tests.conftest import auth, inline_converter
from tests.fixtures.make_fixtures import OUT
from tests.test_extract_e2e import SCHEMA, set_state
from tests.test_extract_job import store_result
from tests.test_extract_run import DOC, GOOD, prompt_of, reply_for


def stage(client, key, name, upload_key=None):
    headers = auth(key)
    if upload_key is not None:
        headers["Idempotency-Key"] = upload_key
    return client.post(
        "/v1/documents?parse=false", headers=headers, files={"file": (name, (OUT / name).read_bytes())},
    )


def documents(client, key, *names):
    return [stage(client, key, name).json()["document"]["id"] for name in names]


def start(client, key, ids, *, kind="parse", submission_key="batch"):
    body = {"kind": kind, "document_ids": ids, "enhance": {"summarize_figures": False}}
    if kind == "extract":
        body.update(schema=SCHEMA, instructions="Use the amount due.")
    return client.post("/v1/processes", headers={**auth(key), "Idempotency-Key": submission_key}, json=body)


def status(client, key, process, query=""):
    return client.get(f"/v1/processes/{process['id']}{query}", headers=auth(key)).json()


def retry(client, key, process, item):
    return client.post(
        f"/v1/processes/{process['id']}/items/{item['id']}/retry",
        headers=auth(key), json={"failed_job_id": item["failed_job_id"]},
    )


def claim(kinds):
    with SessionLocal() as session:
        return jobs.claim(session, settings.lease_s, settings.max_attempts, kinds=kinds)


def publish(job, parse_status="succeeded", invoice_number="INV-001"):
    """The normal fenced publication without running OCR for extraction scheduling tests."""
    result = ParseResult(
        id=new_id("pr"), org_id=job.org_id, document_id=job.document_id, job_id=job.id,
        attempt=job.attempt, status=parse_status, phase="final",
        storage_prefix=attempt_key(job.org_id, job.document_id, job.id, job.attempt),
    )
    response = DOC.model_copy(update={
        "document_id": job.document_id, "parse_result_id": result.id, "job_id": job.id, "status": parse_status,
    })
    storage.write_bytes(result.result_key, response.model_dump_json().replace("INV-001", invoice_number).encode())
    with SessionLocal() as session:
        assert jobs.publish(session, job, result, page_count=1, stats={})
    return result


def race(operation):
    barrier = Barrier(2)

    def run():
        barrier.wait(timeout=10)
        return operation()

    with ThreadPoolExecutor(max_workers=2) as executor:
        return [result.result(timeout=20) for result in (executor.submit(run), executor.submit(run))]


def test_staged_upload_and_process_start_replay_and_parse_in_input_order(client, session, orgs):
    key, other = orgs
    rejected = client.post(
        "/v1/documents?parse=false", headers=auth(key), files={"file": ("oops.txt", b"not a document")},
    )
    assert rejected.status_code == 415
    first, repeated = race(lambda: stage(client, key, "digital.pdf", "stable-upload"))
    assert first.status_code == repeated.status_code == 202
    pdf = first.json()["document"]["id"]
    assert repeated.json()["document"]["id"] == pdf
    assert first.json()["job"] is None
    assert stage(client, key, "scanned.png", "stable-upload").status_code == 409
    assert stage(client, other, "digital.pdf", "stable-upload").json()["document"]["id"] != pdf

    image, = documents(client, key, "scanned.png")
    assert start(client, other, [pdf, image]).status_code == 404
    first, repeated = race(lambda: start(client, key, [pdf, image]))
    assert first.status_code == repeated.status_code == 202
    process = first.json()
    assert process["id"] == repeated.json()["id"]
    assert start(client, key, [image, pdf]).status_code == 409
    assert (process["counts"]["processing"], process["counts"]["queued"]) == (1, 1)

    first_job = claim(["parse"])
    assert first_job.document_id == pdf
    assert claim(["parse"]) is None
    worker.process(first_job, inline_converter())
    # The publisher can exit immediately after committing. Concurrent dispatchers resume the next item once.
    assert status(client, key, process)["items"][1]["parse_job_id"] is None
    race(processes.reconcile)
    page = status(client, key, process, "?offset=1&limit=1")
    assert page["total"] == 2 and page["counts"]["succeeded"] == 1
    assert page["items"][0]["document_id"] == image
    second_job = claim(["parse"])
    assert second_job.document_id == image
    worker.process(second_job, inline_converter())
    processes.reconcile()
    assert session.scalar(select(func.count()).select_from(Job)) == 2

    exported = client.get(f"/v1/processes/{process['id']}/export", headers=auth(key)).json()["items"]
    assert [item["document_id"] for item in exported] == [pdf, image]
    assert all(item["status"] == "succeeded" for item in exported)
    assert [item["result"]["job_id"] for item in exported] == [first_job.id, second_job.id]
    assert all("process_id" not in item["result"] for item in exported)


def test_extract_stays_active_through_model_readiness_and_backoff(
    client, session, orgs, model_server, monkeypatch,
):
    key, _ = orgs
    monkeypatch.setattr(settings, "models_managed", True)
    model_server.reply = lambda body: reply_for(body, GOOD)
    a, b = documents(client, key, "digital.pdf", "scanned.png")
    process = start(client, key, [a, b], kind="extract").json()
    a_parse = claim(["parse"])
    assert a_parse.document_id == a
    assert claim(["extract"]) is None
    a_result = publish(a_parse)
    race(processes.reconcile)
    active, waiting = status(client, key, process)["items"]
    assert active["stage"] == "extract" and active["parse_result_id"] == a_result.id
    assert waiting["status"] == "queued" and waiting["parse_job_id"] is None
    assert session.scalar(select(func.count()).select_from(Extraction)) == 1
    assert claim(["extract"]) is None and claim(["parse"]) is None
    assert client.post(f"/v1/documents/{a}/parse", headers=auth(key)).status_code == 409
    reused = client.post("/v1/extract", headers=auth(key), json={
        "parse_result_id": a_result.id, "schema": SCHEMA, "instructions": "Use the amount due.",
    })
    assert reused.status_code == 200 and reused.json()["job"]["id"] == active["extract_job_id"]
    prior = store_result(session, a_result.org_id, b, DOC)
    rejected = client.post("/v1/extract", headers=auth(key), json={"parse_result_id": prior.id, "schema": SCHEMA})
    assert rejected.status_code == 409

    set_state(session, "ready")
    model_server.down = True
    a_extract = claim(["extract"])
    assert a_extract.id == active["extract_job_id"]
    worker.process(a_extract, None)
    processes.reconcile()
    assert status(client, key, process)["items"][0]["status"] == "processing"
    assert claim(["extract"]) is None and claim(["parse"]) is None
    session.execute(update(Job).where(Job.id == a_extract.id).values(locked_until=func.now() - timedelta(seconds=1)))
    session.commit()
    model_server.down = False
    same = claim(["extract"])
    assert (same.document_id, same.id, same.attempt) == (a, a_extract.id, 2)
    worker.process(same, None)
    race(processes.reconcile)
    assert status(client, key, process)["items"][0]["status"] == "succeeded"
    assert claim(["parse"]).document_id == b

    first = client.get(f"/v1/processes/{process['id']}/export", headers=auth(key)).json()["items"][0]
    record = first["result"]
    assert record["parse_result_id"] == a_result.id
    assert record["result"]["invoice_number"] == "INV-001"
    assert record["fields"]["invoice_number"]["evidence"]
    assert record["fields"]["invoice_number"]["confidence"] is not None


def test_failed_stages_retry_in_fifo_order_and_pin_the_existing_parse(client, session, orgs, model_server):
    key, _ = orgs
    model_server.reply = lambda body: reply_for(body, GOOD)
    a, b, c = documents(client, key, "digital.pdf", "tables.pdf", "scanned.png")
    process = start(client, key, [a, b, c], kind="extract").json()
    a_failed = claim(["parse"])
    assert a_failed.document_id == a
    assert jobs.finish(session, a_failed, "failed", error_code=ErrorCode.CORRUPT, error_message="Unreadable PDF.")
    processes.reconcile()
    a_item = status(client, key, process)["items"][0]
    assert (a_item["failed_stage"], a_item["failed_job_id"]) == ("parse", a_failed.id)
    first, replay = race(lambda: retry(client, key, process, a_item))
    assert first.status_code == replay.status_code == 202
    assert first.json()["items"][0]["status"] == "queued"

    b_parse = claim(["parse"])
    assert b_parse.document_id == b
    b_pinned = publish(b_parse)
    processes.reconcile()
    b_failed = claim(["extract"])
    assert b_failed.document_id == b
    assert jobs.finish(session, b_failed, "failed", error_code=ErrorCode.INTERNAL, error_message="Model failed.")
    processes.reconcile()
    b_item = status(client, key, process)["items"][1]
    assert (b_item["failed_stage"], b_item["failed_job_id"]) == ("extract", b_failed.id)
    store_result(session, b_parse.org_id, b, DOC, age_s=-10)
    assert retry(client, key, process, b_item).status_code == 202

    for document_id in (c, a):
        parsed = claim(["parse"])
        assert parsed.document_id == document_id
        publish(parsed, parse_status="partial" if document_id == c else "succeeded")
        processes.reconcile()
        extracted = claim(["extract"])
        assert extracted.document_id == document_id
        worker.process(extracted, None)
        processes.reconcile()

    assert claim(["parse"]) is None
    b_retried = claim(["extract"])
    assert b_retried.document_id == b and b_retried.id != b_failed.id
    assert session.scalar(select(Extraction.parse_result_id).where(Extraction.job_id == b_retried.id)) == b_pinned.id
    worker.process(b_retried, None)
    processes.reconcile()
    assert retry(client, key, process, a_item).status_code == 202
    finished = status(client, key, process)["items"]
    assert [(item["document_id"], item["status"]) for item in finished] == [
        (a, "succeeded"), (b, "succeeded"), (c, "partial"),
    ]
    assert finished[1]["parse_result_id"] == b_pinned.id
    assert session.get(Job, a_failed.id).status == session.get(Job, b_failed.id).status == "failed"


def test_lost_or_deleted_writer_must_stop_before_advancing(client, session, orgs, monkeypatch):
    key, other = orgs
    gone, waiting = documents(client, key, "digital.pdf", "scanned.png")
    process = start(client, key, [gone, waiting]).json()
    job = claim(["parse"])
    assert jobs.record_writer(session, job, "writer-host", 98765, 42, "writer-lock")
    monkeypatch.setattr(jobs, "writer_alive", lambda *_: True)
    session.execute(update(Job).where(Job.id == job.id).values(locked_until=func.now() - timedelta(seconds=1)))
    session.commit()
    assert claim(["parse"]) is None
    processes.reconcile()
    assert status(client, key, process)["items"][1]["parse_job_id"] is None

    assert client.delete(f"/v1/documents/{gone}", headers=auth(key)).status_code == 202
    processes.reconcile()
    assert claim(["parse"]) is None
    assert status(client, key, process)["items"][0]["status"] == "unavailable"
    jobs.writer_stopped(session, job)
    assert deletion.process_one()
    race(processes.reconcile)
    assert claim(["parse"]).document_id == waiting

    url = f"/v1/processes/{process['id']}"
    assert client.get(url, headers=auth(other)).status_code == 404
    assert client.get(f"{url}/export", headers=auth(other)).status_code == 404
    item_id = process["items"][0]["id"]
    for unauthorized in (key, other):
        assert client.post(
            f"{url}/items/{item_id}/retry", json={"failed_job_id": job.id}, headers=auth(unauthorized),
        ).status_code == 404
    exported = client.get(f"{url}/export", headers=auth(key)).json()["items"]
    assert exported[0]["status"] == "unavailable"
    assert all(exported[0][field] is None for field in ("document_id", "filename", "result", "parse_job_id"))


def test_twenty_extract_records_keep_one_schema_and_separate_evidence(client, orgs, model_server, monkeypatch):
    from docintel import api

    key, _ = orgs
    compiled = 0
    compile_schema = api.compile_schema

    def compile_request(schema):
        nonlocal compiled
        compiled += 1
        return compile_schema(schema)

    def invoice_reply(body):
        number = re.search(r"Invoice No: (INV-\d{3})", prompt_of(body))[1]
        return reply_for(body, {**GOOD, "invoice_number": ("p1-b1", f"Invoice No: {number}", number)})

    monkeypatch.setattr(api, "compile_schema", compile_request)
    model_server.reply = invoice_reply
    ids = documents(client, key, *["extract/invoice_classic_s1.pdf"] * 20)
    created = start(client, key, ids, kind="extract")
    assert created.status_code == 202
    process = created.json()
    assert start(client, key, ids, kind="extract").json()["id"] == process["id"]
    assert compiled == 1

    for sequence, document_id in enumerate(ids, 1):
        parse = claim(["parse"])
        assert parse.document_id == document_id
        publish(parse, invoice_number=f"INV-{sequence:03d}")
        processes.reconcile()
        extract = claim(["extract"])
        assert extract.document_id == document_id
        worker.process(extract, None)
        processes.reconcile()

    assert claim(["parse", "extract"]) is None
    export = client.get(f"/v1/processes/{process['id']}/export", headers=auth(key)).json()["items"]
    assert [row["document_id"] for row in export] == ids
    assert len({row["extraction_id"] for row in export}) == 20
    for sequence, row in enumerate(export, 1):
        field = row["result"]["fields"]["invoice_number"]
        assert row["result"]["result"]["invoice_number"] == f"INV-{sequence:03d}"
        assert row["status"] == "succeeded"
        assert field["evidence"][0]["block_id"] == "p1-b1"
