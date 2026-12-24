"""Parse results are immutable artifacts: a re-parse adds a result and moves the latest pointer; nothing is
overwritten, and a citation (parse_result_id, block id) keeps resolving to what was cited."""

from datetime import timedelta

import pytest
from sqlalchemy import func, select, update

from lexer_studio import conversion, jobs, worker
from lexer_studio.config import settings
from lexer_studio.db import Job, ParseResult
from lexer_studio.parse.pipeline import parse_document
from lexer_studio.storage import storage
from tests.conftest import auth, inline_converter, upload, work_one


def _latest(client, key, doc_id) -> dict:
    return client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()


def _blocks(response: dict) -> dict[str, dict]:
    return {b["id"]: b for b in response["result"]["chunks"][0]["blocks"]}


def test_second_parse_preserves_the_first(client, orgs):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    work_one()
    first = _latest(client, key, doc_id)
    first_image = client.get(f"/v1/parse_results/{first['parse_result_id']}/pages/1/image", headers=auth(key)).content

    client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key))
    work_one()
    second = _latest(client, key, doc_id)

    assert (second["parse_result_id"], second["job_id"]) != (first["parse_result_id"], first["job_id"])
    assert client.get(f"/v1/parse_results/{first['parse_result_id']}", headers=auth(key)).json() == first
    image = client.get(f"/v1/parse_results/{first['parse_result_id']}/pages/1/image", headers=auth(key))
    assert image.content == first_image


def test_old_citations_resolve_to_their_original_parse(client, orgs, monkeypatch):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    work_one()
    first = _latest(client, key, doc_id)
    cited = list(_blocks(first).values())[1]
    citation = (first["parse_result_id"], cited["id"])

    def reads_differently(*args, **kwargs):
        response = parse_document(*args, **kwargs)
        for b in response.result.chunks[0].blocks:
            b.content = f"revised: {b.content}"
        return response

    monkeypatch.setattr(conversion, "parse_document", reads_differently)
    client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key))
    work_one()

    assert _blocks(_latest(client, key, doc_id))[cited["id"]]["content"] == f"revised: {cited['content']}"
    result_id, block_id = citation
    assert _blocks(client.get(f"/v1/parse_results/{result_id}", headers=auth(key)).json())[block_id] == cited


def test_stale_attempt_cannot_overwrite_the_published_result(client, orgs, session):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    stale = jobs.claim(session, settings.lease_s, settings.max_attempts)
    session.execute(update(Job).values(locked_until=func.now() - timedelta(seconds=1)))
    session.commit()
    current = jobs.claim(session, settings.lease_s, settings.max_attempts)
    worker.process(current, inline_converter())
    published = _latest(client, key, doc_id)
    result = session.get(ParseResult, published["parse_result_id"])
    artifact = storage.read_bytes(f"{result.storage_prefix}/result.json")

    worker.process(stale, inline_converter())  # attempt 1 finishes after attempt 2 published

    assert _latest(client, key, doc_id) == published
    assert storage.read_bytes(f"{result.storage_prefix}/result.json") == artifact
    assert session.scalar(select(func.count()).select_from(ParseResult)) == 1
    row = session.get(Job, current.id, populate_existing=True)
    assert (row.status, row.attempts) == ("succeeded", 2)


def test_artifact_keys_are_written_once():
    storage.write_new("tests/once.json", b"first")
    with pytest.raises(FileExistsError):
        storage.write_new("tests/once.json", b"second")
    assert storage.read_bytes("tests/once.json") == b"first"
