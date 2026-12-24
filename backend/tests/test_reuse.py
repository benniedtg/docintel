"""An identical file's published result is copied instead of parsing again (worker.reusable, conversion._copied):
only within the organization, of the current parse version, succeeded, for a document's first parse; and each copy
lives and is deleted with its own document."""

import pytest
from sqlalchemy import select

from lexer_studio import conversion, deletion, worker
from lexer_studio.config import settings
from lexer_studio.db import Job, ParseResult
from lexer_studio.parse import version
from lexer_studio.schema import Chunk, FullResult, ParseResponse, Processing, Usage
from lexer_studio.storage import doc_key, storage
from tests.conftest import auth, upload, work_one

IMAGE = b"page one, as an image"


class _Parses(list):
    """The documents parsed, in order; status: what the next parse returns."""

    status = "succeeded"


@pytest.fixture
def parses(monkeypatch):
    """Parsing without models: each call writes a page image and the normalized PDF, and is recorded."""
    calls = _Parses()

    def parse(data, content_type, workdir, *, document_id, job_id, **_):
        calls.append(document_id)
        (workdir / "pages").mkdir(parents=True)
        (workdir / "pages" / "1.webp").write_bytes(IMAGE)
        (workdir / "normalized.pdf").write_bytes(data)
        return ParseResponse(
            job_id=job_id, duration=2.0, result=FullResult(chunks=[Chunk(content="Revenue", embed="", blocks=[])]),
            usage=Usage(num_pages=1), document_id=document_id, status=calls.status, pages=[],
            processing=Processing(budget_s=60, page_count=1, elapsed_s=2.0, preparation_s=0.1, passes=[],
                                  timeout_stage=None),
        )

    monkeypatch.setattr(settings, "parse_service", "")
    monkeypatch.setattr(conversion, "parse_document", parse)
    return calls


def _parsed(client, key, name="digital.pdf") -> tuple[str, Job]:
    doc_id = upload(client, key, name).json()["document"]["id"]
    return doc_id, work_one()


def _result(client, key, doc_id) -> dict:
    return client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()


def _stats(session, job) -> dict:
    return session.get(Job, job.id, populate_existing=True).stats


def test_an_identical_file_gets_a_copy_of_the_first_ones_result(client, orgs, session, parses):
    key, _ = orgs
    first, _ = _parsed(client, key)
    second, job = _parsed(client, key)

    assert parses == [first]  # parsed once
    a, b = _result(client, key, first), _result(client, key, second)
    assert (b["document_id"], b["job_id"]) == (second, job.id)
    assert b["parse_result_id"] != a["parse_result_id"]
    same = lambda r: {k: v for k, v in r.items() if k not in ("document_id", "job_id", "parse_result_id", "pdf_url",
                                                                "studio_link")}
    assert same(b) == same(a)
    assert _stats(session, job)["reused_from"] == a["parse_result_id"]
    assert "processing" not in _stats(session, job)  # a copy's seconds don't count towards estimates
    copy = session.get(ParseResult, b["parse_result_id"])
    assert copy.storage_prefix.startswith(doc_key(copy.org_id, second) + "/")
    assert copy.parse_version == session.get(ParseResult, a["parse_result_id"]).parse_version == version.parse_version()
    assert client.get(f"/v1/documents/{second}/pages/1/image", headers=auth(key)).content == IMAGE
    assert client.get(f"/v1/documents/{second}/pdf", headers=auth(key)).status_code == 200


def test_other_organizations_files_are_parsed_again(client, orgs, parses):
    key_a, key_b = orgs
    first, _ = _parsed(client, key_a)
    other, _ = _parsed(client, key_b)
    assert parses == [first, other]


def test_a_result_of_another_parse_version_is_not_reused(client, orgs, parses, monkeypatch):
    key, _ = orgs
    first, _ = _parsed(client, key)
    monkeypatch.setattr(version, "parse_version", lambda mode="fast": "changed")
    second, _ = _parsed(client, key)
    assert parses == [first, second]


def test_a_partial_result_is_not_reused(client, orgs, parses):
    key, _ = orgs
    parses.status = "partial"
    first, _ = _parsed(client, key)
    parses.status = "succeeded"
    second, _ = _parsed(client, key)
    assert parses == [first, second]


def test_a_reparse_parses_again(client, orgs, parses):
    key, _ = orgs
    first, _ = _parsed(client, key)
    second, _ = _parsed(client, key)  # a copy
    client.post(f"/v1/documents/{second}/parse", headers=auth(key))
    work_one()
    assert parses == [first, second]


def test_a_source_gone_while_copying_means_parsing(client, orgs, session, parses, monkeypatch):
    key, _ = orgs
    first, _ = _parsed(client, key)
    found = worker.reusable

    def fenced(session, doc):  # the source's deletion fences its files between the lookup and the copy
        source = found(session, doc)
        storage.fence(source["prefix"], "trash/test")
        return source

    monkeypatch.setattr(worker, "reusable", fenced)
    second, job = _parsed(client, key)

    assert parses == [first, second]
    assert "reused_from" not in _stats(session, job)
    assert _result(client, key, second)["status"] == "succeeded"


def test_deleting_one_copy_leaves_the_other_whole(client, orgs, session, parses, monkeypatch):
    monkeypatch.setattr(settings, "backup_retention", "none")
    key, _ = orgs
    first, _ = _parsed(client, key)
    second, _ = _parsed(client, key)
    org_id = client.get("/v1/me", headers=auth(key)).json()["org_id"]

    assert client.delete(f"/v1/documents/{first}", headers=auth(key)).status_code == 202
    while deletion.process_one():
        pass

    assert storage.list_files(doc_key(org_id, first)) == []
    assert _result(client, key, second)["status"] == "succeeded"
    assert client.get(f"/v1/documents/{second}/pages/1/image", headers=auth(key)).content == IMAGE
    # The copy is a source itself now: a third upload copies it.
    third, job = _parsed(client, key)
    assert parses == [first]
    assert _stats(session, job)["reused_from"] == _result(client, key, second)["parse_result_id"]

    for doc_id in (second, third):
        assert client.delete(f"/v1/documents/{doc_id}", headers=auth(key)).status_code == 202
    while deletion.process_one():
        pass
    assert all(storage.list_files(doc_key(org_id, d)) == [] for d in (first, second, third))
    assert session.scalars(select(ParseResult.id)).all() == []
