"""The extract routes (M3 plan, Phase 7): schema validation, queuing and reuse, the stored result, staleness, the
list, and org isolation. The job itself runs in tests/test_extract_job.py; here one test runs it to read a result."""

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import func, select

from lexer_studio import jobs
from lexer_studio.auth import create_org
from lexer_studio.config import settings
from lexer_studio.db import Extraction, Job
from lexer_studio.extract import identity, job as extract_job
from tests.conftest import add_document, auth
from tests.test_extract_job import add_extraction, store_result
from tests.test_extract_run import DOC, GOOD, reply_for

# Properties are deliberately not in alphabetical order: it is the field order.
SCHEMA = {"type": "object", "properties": {
    "total": {"type": "number", "description": "The amount due."},
    "buyer_name": {"type": "string", "description": "Who is billed."},
    "invoice_number": {"type": "string", "description": "The invoice identifier."},
}}


@pytest.fixture
def setup(session, org, model_server, client):
    """(key, doc, final result) for one org, with a model server configured."""
    org_id, key = org
    model_server.reply = lambda body: reply_for(body, GOOD)
    doc = add_document(session, org_id)
    return key, doc, store_result(session, org_id, doc.id, DOC)


@pytest.fixture
def other_key(session, setup):
    return create_org(session, "Org B")[1]


def counts(session) -> tuple[int, int]:
    session.expire_all()
    return (session.scalar(select(func.count()).select_from(Extraction)),
            session.scalar(select(func.count()).select_from(Job).where(Job.kind == "extract")))


def run(client, key, **body):
    return client.post("/v1/extract", headers=auth(key), json=body)


def validate(client, key, schema):
    return client.post("/v1/extract/validate-schema", headers=auth(key), json={"schema": schema})


def finish(session):
    """Run the next extract job with the stubbed model server."""
    session.expire_all()
    claimed = jobs.claim(session, settings.lease_s, settings.max_attempts)
    assert claimed is not None
    extract_job.process(claimed, threading.Event())
    session.expire_all()


# --- validate-schema --------------------------------------------------------------------------------------------------


def test_validate_schema_returns_the_compiled_contract_and_writes_nothing(client, session, setup):
    key = setup[0]
    schema = {"type": "object", "properties": {
        "total": {"type": "number", "default": 5},
        "status": {"enum": ["paid", "open"], "type": "string"},
        "buyer": {"type": "object", "properties": {"name": {"type": ["string", "null"]}}, "required": []},
    }}
    r = validate(client, key, schema)

    assert r.status_code == 200
    body = r.json()
    assert [f["path"] for f in body["fields"]] == ["total", "status", "buyer.name"]
    assert body["fields"][1] == {"path": "status", "type": "string", "format": None, "enum": ["paid", "open"],
                                 "required": True, "nullable": False}
    assert body["fields"][2]["nullable"] is True and body["fields"][2]["required"] is False
    assert (body["size"]["leaf_fields"], body["size"]["properties"], body["size"]["object_depth"]) == (3, 4, 2)
    assert body["size"]["raw_schema_bytes"] > 0 and body["size"]["string_characters"] > 0
    assert body["normalized_schema"]["additionalProperties"] is False
    assert body["schema_hash"].startswith("sha256:") and body["compiler_version"] >= 1
    assert [w["code"] for w in body["warnings"]] == ["default_not_applied"]
    assert body["warnings"][0]["path"] == "/properties/total/default"
    assert counts(session) == (0, 0)


def test_validate_schema_failures_list_pointer_paths(client, session, setup):
    key = setup[0]
    bad = {"type": "object", "properties": {
        "a": {"type": "string", "pattern": "x"}, "b": {"type": "colour"},
    }}
    r = validate(client, key, bad)
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_schema"
    issues = r.json()["error"]["issues"]
    assert {i["path"] for i in issues} >= {"/properties/a", "/properties/b"}
    assert all(set(i) == {"path", "keyword", "code", "message"} and i["path"].startswith("/") for i in issues)

    for bad_array in ({"type": "array"}, {"type": "array", "items": [{"type": "string"}]}):
        r = validate(client, key, {"type": "object", "properties": {"items": bad_array}})
        assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_schema")
        assert r.json()["error"]["issues"][0]["path"] == "/properties/items"
    r = validate(client, key, {"type": "array", "items": {"type": "string"}})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "unsupported_schema")

    long = {"type": "object", "properties": {"a": {"type": "string", "description": "x" * 1001}}}
    r = validate(client, key, long)
    assert r.status_code == 400 and r.json()["error"]["issues"]

    oversize = {"type": "object", "properties": {f"f{i}": {"type": "string"} for i in range(101)}}
    r = validate(client, key, oversize)
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_schema"
    assert counts(session) == (0, 0)


def test_a_duplicate_key_anywhere_in_the_body_is_rejected(client, session, setup):
    key = setup[0]
    head = {**auth(key), "Content-Type": "application/json"}
    in_schema = b'{"schema": {"type": "object", "properties": {"a": {"type": "string"}, "a": {"type": "number"}}}}'
    in_body = b'{"schema": {"type": "object", "properties": {"a": {"type": "string"}}}, "schema": {}}'
    for raw in (in_schema, in_body):
        r = client.post("/v1/extract/validate-schema", headers=head, content=raw)
        assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_schema"), raw
        assert r.json()["error"]["issues"][0]["code"] == "invalid_schema"
    twice = b'{"document_id": "doc_1", "document_id": "doc_2", "schema": {"type": "object", "properties": {}}}'
    r = client.post("/v1/extract", headers=head, content=twice)
    assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_schema")
    r = client.post("/v1/extract/validate-schema", headers=head, content=b'{"schema": ')
    assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_schema")
    assert counts(session) == (0, 0)


def test_validate_schema_request_errors_are_422(client, setup):
    key = setup[0]
    head = {**auth(key), "Content-Type": "application/json"}
    assert client.post("/v1/extract/validate-schema", headers=head, content=b"[1]").status_code == 422
    for body in ({}, {"schema": SCHEMA, "extra": 1}):
        r = client.post("/v1/extract/validate-schema", headers=auth(key), json=body)
        assert (r.status_code, r.json()["error"]["code"]) == (422, "invalid_request"), body
    assert validate(client, key, "not an object").status_code == 400
    assert client.post("/v1/extract/validate-schema", json={"schema": SCHEMA}).status_code == 401


# --- POST /v1/extract -------------------------------------------------------------------------------------------------


def test_extract_queues_a_row_and_job_and_keeps_the_schema_order(client, session, setup, caplog):
    key, doc, result = setup
    caplog.set_level(logging.DEBUG)
    r = run(client, key, document_id=doc.id, schema=SCHEMA, instructions="Dates are Australian.")

    assert r.status_code == 202
    body = r.json()
    assert body["reused"] is False and body["warnings"] == []
    ext, job = body["extraction"], body["job"]
    assert (ext["status"], ext["parse_result_id"], ext["document_id"], ext["stale"]) == (
        "queued", result.id, doc.id, False)
    assert (job["id"], job["kind"], job["status"]) == (ext["job_id"], "extract", "queued")
    assert ext["instructions_hash"] == identity.instructions_hash("Dates are Australian.")
    assert set(ext) >= {"extraction_id", "schema_hash", "model", "extractor_version", "counts", "created_at"}
    assert "schema" not in ext and "instructions" not in ext

    session.expire_all()
    row = session.get(Extraction, ext["extraction_id"])
    assert list(row.schema["properties"]) == ["total", "buyer_name", "invoice_number"]
    assert row.instructions == "Dates are Australian."
    assert (row.schema_size["leaf_fields"], row.model, row.extractor_version) == (3, identity.model_id(), identity.EXTRACTOR_VERSION)
    assert row.identity == identity.identity(result.id, doc.id, row.schema_hash, row.schema_compiler_version,
                                             "Dates are Australian.", row.model, row.extractor_version)
    assert counts(session) == (1, 1)
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert ext["extraction_id"] in logged and "Australian" not in logged and "buyer_name" not in logged


def test_a_pinned_final_result_is_accepted(client, setup):
    key, doc, result = setup
    r = run(client, key, parse_result_id=result.id, schema=SCHEMA)
    assert (r.status_code, r.json()["extraction"]["parse_result_id"]) == (202, result.id)
    assert r.json()["extraction"]["document_id"] == doc.id


def test_an_identical_request_returns_the_same_extraction(client, session, setup):
    key, doc, result = setup
    first = run(client, key, document_id=doc.id, schema=SCHEMA).json()
    same = run(client, key, document_id=doc.id, schema=SCHEMA)
    pinned = run(client, key, parse_result_id=result.id, schema=SCHEMA)

    for r in (same, pinned):
        assert r.status_code == 200 and r.json()["reused"] is True
        assert r.json()["extraction"]["extraction_id"] == first["extraction"]["extraction_id"]
        assert r.json()["job"]["id"] == first["job"]["id"]
    assert counts(session) == (1, 1)


def test_concurrent_identical_requests_create_one_extraction(client, session, setup):
    """Two threads race through the document lock (a real race; the lock makes the outcome deterministic)."""
    key, doc, _ = setup
    with ThreadPoolExecutor(2) as pool:
        replies = list(pool.map(lambda _: run(client, key, document_id=doc.id, schema=SCHEMA), range(2)))

    assert sorted(r.status_code for r in replies) == [200, 202]
    assert len({r.json()["extraction"]["extraction_id"] for r in replies}) == 1
    assert counts(session) == (1, 1)


def test_force_instructions_and_schema_make_a_new_extraction(client, session, setup):
    key, doc, _ = setup
    first = run(client, key, document_id=doc.id, schema=SCHEMA).json()["extraction"]["extraction_id"]
    forced = run(client, key, document_id=doc.id, schema=SCHEMA, force=True)
    worded = run(client, key, document_id=doc.id, schema=SCHEMA, instructions="Read carefully.")
    one_field = {**SCHEMA, "properties": {"total": SCHEMA["properties"]["total"]}}
    other = run(client, key, document_id=doc.id, schema=one_field)

    ids = {r.json()["extraction"]["extraction_id"] for r in (forced, worded, other)}
    assert all(r.status_code == 202 and r.json()["reused"] is False for r in (forced, worded, other))
    assert len(ids) == 3 and first not in ids
    assert counts(session) == (4, 4)


def test_a_partial_or_failed_extraction_is_not_reused_but_a_succeeded_one_is(client, session, setup):
    key, doc, _ = setup
    first = run(client, key, document_id=doc.id, schema=SCHEMA).json()["extraction"]["extraction_id"]
    for status, reused in (("partial", False), ("failed", False), ("succeeded", True), ("running", True)):
        session.expire_all()
        session.get(Extraction, first).status = status
        session.commit()
        r = run(client, key, document_id=doc.id, schema=SCHEMA)
        assert r.json()["reused"] is reused, status
        assert (r.json()["extraction"]["extraction_id"] == first) is reused, status
        if not reused:
            session.expire_all()
            session.get(Extraction, r.json()["extraction"]["extraction_id"]).status = "failed"  # out of the way
            session.commit()


def test_a_preliminary_result_cannot_be_pinned(client, session, setup):
    key, doc, _ = setup
    preliminary = store_result(session, setup[1].org_id, doc.id, DOC, phase="preliminary")
    r = run(client, key, parse_result_id=preliminary.id, schema=SCHEMA)
    assert (r.status_code, r.json()["error"]["code"]) == (409, "not_final")
    assert counts(session) == (0, 0)


LONG = "x" * 2001
BAD_REQUESTS = [
    {"schema": SCHEMA},
    {"document_id": "doc_a", "parse_result_id": "pr_a", "schema": SCHEMA},
    {"document_id": "doc_a"},
    {"document_id": 7, "schema": SCHEMA},
    {"parse_result_id": ["pr_a"], "schema": SCHEMA},
    {"document_id": "doc_a", "schema": SCHEMA, "instructions": LONG},
    {"document_id": "doc_a", "schema": SCHEMA, "instructions": 5},
    {"document_id": "doc_a", "schema": SCHEMA, "force": "yes"},
    {"document_id": "doc_a", "schema": SCHEMA, "colour": "red"},
]


@pytest.mark.parametrize("body", BAD_REQUESTS)
def test_malformed_extract_requests_are_422(client, session, setup, body):
    r = run(client, setup[0], **body)
    assert (r.status_code, r.json()["error"]["code"]) == (422, "invalid_request")
    assert LONG not in r.text
    assert counts(session) == (0, 0)


def test_instructions_of_2000_characters_are_accepted(client, setup):
    assert run(client, setup[0], document_id=setup[1].id, schema=SCHEMA, instructions="x" * 2000).status_code == 202


def test_an_invalid_schema_queues_nothing(client, session, setup):
    key, doc, _ = setup
    r = run(client, key, document_id=doc.id, schema={"type": "object", "properties": {"a": {"type": "colour"}}})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_schema") and r.json()["error"]["issues"]
    r = run(client, key, document_id=doc.id, schema={"type": "object", "properties": {"a": {"type": "array"}}})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_schema")
    assert counts(session) == (0, 0)


LISTS = {"type": "object", "properties": {
    "total": {"type": "number"},
    "line_items": {"type": ["array", "null"], "items": {"type": "object", "properties": {
        "description": {"type": "string"}, "amount": {"type": "number"}}, "required": ["amount"]}},
    "tags": {"type": "array", "items": {"type": "string"}},
    "buyer": {"type": "object", "properties": {"name": {"type": "string"}}},
}}


def test_validate_schema_lists_the_item_paths_in_order(client, setup):
    r = validate(client, setup[0], LISTS)
    assert r.status_code == 200
    got = [(f["path"], f["type"], f["required"], f["nullable"]) for f in r.json()["fields"]]
    assert got == [
        ("total", "number", True, False),
        ("line_items", "array", True, True),
        ("line_items[].description", "string", False, False),
        ("line_items[].amount", "number", True, False),
        ("tags", "array", True, False),
        ("tags[]", "string", True, False),
        ("buyer.name", "string", True, False),
    ]
    array = r.json()["fields"][1]
    assert array["format"] is None and array["enum"] is None


NESTED = {"type": "object", "properties": {
    "title": {"type": "string"},
    "providers": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string"},
        "specialties": {"type": "array", "items": {"type": "string"}},
        "city": {"type": ["string", "null"]},
    }, "required": ["name"]}},
    "notes": {"type": "array", "items": {"type": "string"}},
}}


def test_validate_schema_lists_each_inner_list_after_its_outer_items(client, setup):
    r = validate(client, setup[0], NESTED)
    assert r.status_code == 200
    got = [(f["path"], f["type"], f["required"]) for f in r.json()["fields"]]
    assert got == [
        ("title", "string", True),
        ("providers", "array", True),
        ("providers[].name", "string", True),
        ("providers[].city", "string", False),
        ("providers[].specialties", "array", False),
        ("providers[].specialties[]", "string", True),
        ("notes", "array", True),
        ("notes[]", "string", True),
    ]


def test_extract_accepts_lists_inside_list_items_and_records_each_list(client, session, setup, model_server):
    key, doc, _ = setup
    model_server.reply = lambda body: (
        json.dumps({"items": []}) if "items" in body["structured_outputs"]["json"]["properties"]
        else reply_for(body, {})
    )
    r = run(client, key, document_id=doc.id, schema=NESTED)
    assert r.status_code == 202 and counts(session) == (1, 1)
    url = f"/v1/extractions/{r.json()['extraction']['extraction_id']}"

    finish(session)
    done = client.get(url, headers=auth(key)).json()
    assert done["status"] == "succeeded"
    assert done["result"]["providers"] == [] and done["result"]["notes"] == []
    assert list(done["lists"]) == ["providers", "providers[].specialties", "notes"]
    assert done["lists"]["providers[].specialties"]["items"] == 0
    assert done["processing"]["lists"] == {"table": 0, "text": 3}


def test_extract_accepts_lists_and_get_returns_their_records(client, session, setup, model_server):
    key, doc, _ = setup
    model_server.reply = lambda body: (
        json.dumps({"items": []}) if "items" in body["structured_outputs"]["json"]["properties"]
        else reply_for(body, GOOD)
    )
    r = run(client, key, document_id=doc.id, schema=LISTS)
    assert r.status_code == 202 and r.json()["extraction"]["status"] == "queued"
    assert counts(session) == (1, 1)
    url = f"/v1/extractions/{r.json()['extraction']['extraction_id']}"
    assert client.get(url, headers=auth(key)).json()["lists"] is None

    finish(session)
    done = client.get(url, headers=auth(key)).json()
    assert done["status"] == "succeeded"
    assert done["result"]["line_items"] == [] and done["result"]["tags"] == []
    assert list(done["lists"]) == ["line_items", "tags"]
    assert done["lists"]["tags"] == {
        "route": "text", "tables": [], "columns": {}, "items": 0, "truncated": False, "error": None, "checks": [], "removed": [],
    }
    assert done["processing"]["lists"] == {"table": 0, "text": 2}
    listed = client.get(f"/v1/documents/{doc.id}/extractions", headers=auth(key)).json()["extractions"]
    assert listed[0]["counts"]["lists"] == {"total": 2, "items": 0}


def test_without_a_model_server_nothing_is_created(client, session, setup, monkeypatch):
    monkeypatch.setattr(settings, "vlm_url", "")
    r = run(client, setup[0], document_id=setup[1].id, schema=SCHEMA)
    assert (r.status_code, r.json()["error"]["code"]) == (503, "model_server_unavailable")
    assert r.json()["error"]["message"] == "Extraction is unavailable: no model server is configured."
    assert counts(session) == (0, 0)


def test_a_request_before_the_first_final_result_waits_then_is_reused(client, session, org, model_server):
    org_id, key = org
    doc = add_document(session, org_id)
    first = run(client, key, document_id=doc.id, schema=SCHEMA)
    assert first.status_code == 202 and first.json()["extraction"]["parse_result_id"] is None
    assert run(client, key, document_id=doc.id, schema=SCHEMA).json()["reused"] is True  # still pending

    result = store_result(session, org_id, doc.id, DOC)
    again = run(client, key, document_id=doc.id, schema=SCHEMA)
    pinned = run(client, key, parse_result_id=result.id, schema=SCHEMA)  # a pin is not the job's choice
    assert (again.status_code, again.json()["reused"]) == (200, True)
    assert again.json()["extraction"]["extraction_id"] == first.json()["extraction"]["extraction_id"]
    assert again.json()["job"]["id"] == first.json()["job"]["id"]
    assert (pinned.status_code, pinned.json()["reused"]) == (202, False)
    assert counts(session) == (2, 2)


# --- GET /v1/extractions/{id} -----------------------------------------------------------------------------------------


def test_get_before_and_after_the_job_finishes(client, session, setup):
    key, doc, result = setup
    ext = run(client, key, document_id=doc.id, schema=SCHEMA).json()["extraction"]
    url = f"/v1/extractions/{ext['extraction_id']}"

    waiting = client.get(url, headers=auth(key)).json()
    assert (waiting["status"], waiting["error"], waiting["stale"]) == ("queued", None, False)
    assert (waiting["extraction_id"], waiting["document_id"], waiting["parse_result_id"]) == (
        ext["extraction_id"], doc.id, result.id)
    assert waiting["job"]["id"] == ext["job_id"]
    for name in ("result", "fields", "lists", "usage", "processing", "schema_valid", "schema_issues"):
        assert waiting[name] is None, name

    finish(session)
    done = client.get(url, headers=auth(key)).json()
    assert done["status"] == "succeeded" and done["job"]["status"] == "succeeded"
    assert done["result"] == {"invoice_number": "INV-001", "total": 1234.5, "buyer_name": "Acme Pty Ltd"}
    assert list(done["fields"]) == ["total", "buyer_name", "invoice_number"]
    assert done["fields"]["total"]["status"] == "verified" and done["fields"]["total"]["evidence"]
    assert all("context_blocks" not in f for f in done["fields"].values())
    assert (done["schema_valid"], done["schema_issues"]) == (True, [])
    assert done["usage"]["calls"] == 1 and done["processing"]["strategy"] == "document"
    assert (done["schema_hash"], done["model"], done["extractor_version"]) == (
        ext["schema_hash"], ext["model"], ext["extractor_version"])

    expanded = client.get(f"{url}?expand=context", headers=auth(key)).json()
    assert expanded["fields"]["total"]["context_blocks"]
    assert expanded["result"] == done["result"]
    assert client.get(f"{url}?expand=everything", headers=auth(key)).status_code == 422


def test_expand_schema_returns_the_submitted_schema_and_instructions(client, session, setup):
    key, doc, _ = setup
    ext = run(client, key, document_id=doc.id, schema=SCHEMA, instructions="Dates are Australian.").json()["extraction"]
    url = f"/v1/extractions/{ext['extraction_id']}"
    finish(session)

    plain = client.get(url, headers=auth(key)).json()
    assert "schema" not in plain and "instructions" not in plain
    assert "schema" not in client.get(f"{url}?expand=context", headers=auth(key)).json()

    r = client.get(f"{url}?expand=schema", headers=auth(key)).json()
    assert r["schema"] == SCHEMA and list(r["schema"]["properties"]) == ["total", "buyer_name", "invoice_number"]
    assert r["instructions"] == "Dates are Australian."
    assert "context_blocks" not in r["fields"]["total"]
    assert r["result"] == plain["result"]

    both = client.get(f"{url}?expand=context,schema", headers=auth(key)).json()
    assert both["fields"]["total"]["context_blocks"] and both["schema"] == SCHEMA
    assert client.get(f"{url}?expand=schema,context", headers=auth(key)).json()["fields"]["total"]["context_blocks"]
    assert client.get(f"{url}?expand=schema,bogus", headers=auth(key)).status_code == 422
    assert client.get(f"{url}?expand=bogus", headers=auth(key)).status_code == 422


def test_expand_schema_gives_null_instructions_when_none_were_sent(client, setup):
    key, doc, _ = setup
    ext = run(client, key, document_id=doc.id, schema=SCHEMA).json()["extraction"]
    r = client.get(f"/v1/extractions/{ext['extraction_id']}?expand=schema", headers=auth(key)).json()
    assert r["schema"] == SCHEMA and r["instructions"] is None


def test_a_failed_extraction_reports_its_error(client, session, org, model_server):
    org_id, key = org
    doc = add_document(session, org_id)
    ext = run(client, key, document_id=doc.id, schema=SCHEMA).json()["extraction"]
    row = session.get(Extraction, ext["extraction_id"])
    row.status, row.error = "failed", {"code": "parse_failed", "message": "The document's parse failed."}
    session.commit()

    got = client.get(f"/v1/extractions/{ext['extraction_id']}", headers=auth(key)).json()
    assert got["status"] == "failed" and got["error"]["code"] == "parse_failed"
    assert got["result"] is None and got["parse_result_id"] is None


def test_an_extraction_is_stale_once_a_newer_final_result_exists(client, session, setup):
    key, doc, _ = setup
    ext = run(client, key, document_id=doc.id, schema=SCHEMA).json()["extraction"]
    url = f"/v1/extractions/{ext['extraction_id']}"
    store_result(session, doc.org_id, doc.id, DOC, phase="preliminary", age_s=-5)
    assert client.get(url, headers=auth(key)).json()["stale"] is False

    newer = store_result(session, doc.org_id, doc.id, DOC, age_s=-10)
    assert client.get(url, headers=auth(key)).json()["stale"] is True
    listed = client.get(f"/v1/documents/{doc.id}/extractions", headers=auth(key)).json()["extractions"]
    assert listed[0]["stale"] is True

    fresh = run(client, key, document_id=doc.id, schema=SCHEMA)  # a new request reads the newer result
    assert fresh.status_code == 202 and fresh.json()["extraction"]["parse_result_id"] == newer.id
    assert fresh.json()["extraction"]["stale"] is False


# --- GET /v1/documents/{id}/extractions -------------------------------------------------------------------------------


def test_the_list_is_newest_first_paginated_and_holds_no_values(client, session, setup):
    key, doc, _ = setup
    ids = [run(client, key, document_id=doc.id, schema=SCHEMA, force=True).json()["extraction"]["extraction_id"]
           for _ in range(3)]
    finish(session)
    url = f"/v1/documents/{doc.id}/extractions"

    full = client.get(url, headers=auth(key)).json()
    assert [e["extraction_id"] for e in full["extractions"]] == ids[::-1] and full["next_cursor"] is None
    done = next(e for e in full["extractions"] if e["status"] == "succeeded")
    assert done["counts"]["fields"]["total"] == 3 and done["finished_at"] is not None
    assert set(done) == {
        "extraction_id", "job_id", "document_id", "parse_result_id", "status", "error", "stale", "schema_hash",
        "instructions_hash", "model", "extractor_version", "counts", "created_at", "finished_at",
    }
    assert "INV-001" not in str(full) and "Acme" not in str(full)

    page = client.get(f"{url}?limit=2", headers=auth(key)).json()
    assert [e["extraction_id"] for e in page["extractions"]] == ids[::-1][:2] and page["next_cursor"] == ids[1]
    rest = client.get(f"{url}?limit=2&cursor={page['next_cursor']}", headers=auth(key)).json()
    assert [e["extraction_id"] for e in rest["extractions"]] == [ids[0]] and rest["next_cursor"] is None
    assert client.get(f"{url}?limit=0", headers=auth(key)).status_code == 422
    assert client.get(f"{url}?cursor=ex_missing", headers=auth(key)).status_code == 404


# --- org isolation ----------------------------------------------------------------------------------------------------


def test_another_orgs_ids_are_not_found(client, session, setup, other_key):
    key, doc, result = setup
    ext = run(client, key, document_id=doc.id, schema=SCHEMA).json()["extraction"]
    before = counts(session)

    assert run(client, other_key, document_id=doc.id, schema=SCHEMA).status_code == 404
    assert run(client, other_key, parse_result_id=result.id, schema=SCHEMA).status_code == 404
    assert client.get(f"/v1/extractions/{ext['extraction_id']}", headers=auth(other_key)).status_code == 404
    assert client.get(f"/v1/documents/{doc.id}/extractions", headers=auth(other_key)).status_code == 404
    assert counts(session) == before
    assert validate(client, other_key, SCHEMA).status_code == 200  # the schema route has no scoped ids
    for r in (run(client, key, document_id="doc_missing", schema=SCHEMA),
              client.get("/v1/extractions/ex_missing", headers=auth(key))):
        assert (r.status_code, r.json()["error"]["code"]) == (404, "not_found")


def test_add_extraction_helper_rows_are_listed(client, session, setup):
    """Rows made outside the API (as the job tests do) list and read like any other."""
    key, doc, result = setup
    row, _ = add_extraction(session, doc.org_id, doc.id, parse_result_id=result.id)
    got = client.get(f"/v1/extractions/{row.id}", headers=auth(key)).json()
    assert got["status"] == "queued" and got["extraction_id"] == row.id
    assert client.get(f"/v1/documents/{doc.id}/extractions", headers=auth(key)).json()["extractions"][0][
        "extraction_id"] == row.id
