import json

import pytest

from lexer_studio.config import settings
from tests.conftest import auth, upload, work_one
from tests.fixtures.make_fixtures import OUT


def test_upload_queues_a_parse_job_and_keeps_the_original(client, orgs):
    key, _ = orgs
    r = upload(client, key, "digital.pdf")

    assert r.status_code == 202
    body = r.json()
    assert body["document"]["content_type"] == "application/pdf"
    assert body["job"]["status"] == "queued"
    original = client.get(f"/v1/documents/{body['document']['id']}/file", headers=auth(key))
    assert original.status_code == 200
    assert original.content[:5] == b"%PDF-"


@pytest.mark.parametrize("name", ["digital.pdf", "scanned.png", "scanned.jpg", "scanned.tiff"])
def test_each_supported_type_parses_end_to_end(client, orgs, name):
    key, _ = orgs
    doc_id = upload(client, key, name).json()["document"]["id"]
    assert client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()["error"]["code"] == "not_ready"

    work_one()

    doc = client.get(f"/v1/documents/{doc_id}", headers=auth(key)).json()
    assert doc["job"]["status"] == "succeeded"
    assert doc["page_count"] == doc["job"]["stats"]["pages"] >= 1
    parsed = client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()
    assert parsed["status"] == "succeeded"
    assert parsed["result"]["type"] == "full"
    assert parsed["result"]["chunks"][0]["blocks"]
    assert parsed["parse_result_id"].startswith("pr_")
    assert parsed["pdf_url"] == f"{settings.public_api_url}/v1/parse_results/{parsed['parse_result_id']}/pdf"
    assert parsed["studio_link"] == f"{settings.studio_url}/documents/{doc_id}"
    image = client.get(f"/v1/documents/{doc_id}/pages/1/image", headers=auth(key))
    assert (image.status_code, image.headers["content-type"]) == (200, "image/webp")
    pdf = client.get(f"/v1/documents/{doc_id}/pdf", headers=auth(key))
    assert (pdf.status_code, pdf.content[:5]) == (200, b"%PDF-")


def test_upload_only_then_start_parse(client, orgs):
    key, other = orgs
    data = (OUT / "digital.pdf").read_bytes()
    body = client.post("/v1/documents?parse=false", headers=auth(key), files={"file": ("d.pdf", data)}).json()
    doc_id = body["document"]["id"]

    assert body["job"] is None and body["document"]["job"] is None
    assert client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()["error"]["code"] == "not_ready"
    assert client.post(f"/v1/documents/{doc_id}/parse", headers=auth(other)).status_code == 404

    started = client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key))
    assert (started.status_code, started.json()["status"]) == (202, "queued")
    again = client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key))
    assert (again.status_code, again.json()["error"]["code"]) == (409, "already_running")

    work_one()
    assert client.get(f"/v1/documents/{doc_id}", headers=auth(key)).json()["job"]["status"] == "succeeded"
    assert client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key)).status_code == 202  # re-parse


def test_retrieval_settings_are_saved_and_kept_on_reparse(client, orgs):
    key, _ = orgs
    data = (OUT / "digital.pdf").read_bytes()
    form = {"retrieval": '{"enabled": true, "chunking": {"mode": "variable", "size": 600}}'}
    body = client.post("/v1/documents?parse=false", headers=auth(key), files={"file": ("d.pdf", data)}, data=form)
    doc_id = body.json()["document"]["id"]
    assert body.json()["document"]["retrieval"] == {"enabled": True, "chunking": {"mode": "variable", "size": 600},
                                                    "table_summaries": False, "file_context": False}

    retrieval = {"enabled": True, "chunking": {"size": 1500}, "table_summaries": True}
    started = client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"retrieval": retrieval})
    assert started.status_code == 202
    work_one()
    assert client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key)).status_code == 202  # no body: kept
    doc = client.get(f"/v1/documents/{doc_id}", headers=auth(key)).json()
    assert doc["retrieval"] == {"enabled": True, "chunking": {"mode": "variable", "size": 1500}, "table_summaries": True,
                              "file_context": False}
    default = upload(client, key, "digital.pdf").json()["document"]["retrieval"]
    assert default == {"enabled": False, "chunking": {"mode": "variable", "size": 1000}, "table_summaries": False,
                       "file_context": False}


@pytest.mark.parametrize("chunking", [{"size": 199}, {"size": 8001}, {"mode": "page"}])
def test_invalid_retrieval_settings_are_rejected(client, orgs, chunking):
    key, _ = orgs
    data = (OUT / "digital.pdf").read_bytes()
    upload_only = client.post("/v1/documents?parse=false", headers=auth(key), files={"file": ("d.pdf", data)})
    doc_id = upload_only.json()["document"]["id"]

    started = client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"retrieval": {"chunking": chunking}})
    assert started.status_code == 422
    form = {"retrieval": json.dumps({"chunking": chunking})}
    uploaded = client.post("/v1/documents", headers=auth(key), files={"file": ("d.pdf", data)}, data=form)
    assert (uploaded.status_code, uploaded.json()["error"]["code"]) == (422, "invalid_request")
    assert client.get(f"/v1/documents/{doc_id}", headers=auth(key)).json()["retrieval"]["chunking"]["size"] == 1000


def test_list_is_newest_first_paginated_and_scoped_to_the_org(client, orgs):
    key_a, key_b = orgs
    ids = [upload(client, key_a, "digital.pdf").json()["document"]["id"] for _ in range(3)]
    upload(client, key_b, "digital.pdf")

    first = client.get("/v1/documents?limit=2", headers=auth(key_a)).json()
    second = client.get(f"/v1/documents?limit=2&cursor={first['next_cursor']}", headers=auth(key_a)).json()

    assert [d["id"] for d in first["documents"] + second["documents"]] == ids[::-1]
    assert second["next_cursor"] is None
    assert len(client.get("/v1/documents", headers=auth(key_b)).json()["documents"]) == 1


def test_other_orgs_get_404_on_every_document_route(client, orgs):
    key_a, key_b = orgs
    body = upload(client, key_a, "digital.pdf").json()
    doc_id, job_id = body["document"]["id"], body["job"]["id"]
    work_one()
    result_id = client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key_a)).json()["parse_result_id"]

    routes = [
        f"/v1/parse_results/{result_id}",
        f"/v1/parse_results/{result_id}/pages/1/image",
        f"/v1/parse_results/{result_id}/pdf",
        f"/v1/documents/{doc_id}",
        f"/v1/documents/{doc_id}/parse",
        f"/v1/documents/{doc_id}/pages/1/image",
        f"/v1/documents/{doc_id}/file",
        f"/v1/documents/{doc_id}/pdf",
        f"/v1/jobs/{job_id}",
        f"/v1/documents?cursor={doc_id}",
    ]
    for route in routes:
        assert client.get(route, headers=auth(key_a)).status_code == 200, route
        r = client.get(route, headers=auth(key_b))
        assert (r.status_code, r.json()["error"]["code"]) == (404, "not_found"), route


def test_requests_need_a_valid_api_key(client, orgs):
    for headers in ({}, auth("dik_not-a-real-key")):
        r = client.get("/v1/documents", headers=headers)
        assert (r.status_code, r.json()["error"]["code"]) == (401, "unauthorized")


def test_unsupported_type_is_rejected_without_creating_a_document(client, orgs):
    key, _ = orgs
    r = upload(client, key, "notpdf.pdf")

    assert (r.status_code, r.json()["error"]["code"]) == (415, "unsupported_type")
    assert client.get("/v1/documents", headers=auth(key)).json()["documents"] == []


def test_oversize_file_is_rejected(client, orgs, monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 1)
    key, _ = orgs
    r = upload(client, key, "scanned.tiff")  # ~11 MB

    assert (r.status_code, r.json()["error"]["code"]) == (413, "file_too_large")
