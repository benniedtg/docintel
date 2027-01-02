"""Notebooks (SPEC.md §5, phase N1): a folder of files with one configuration, tags, and a status per file."""

import json
from types import SimpleNamespace

import pytest
from sqlalchemy import event, func, select, update

from lexer_studio import deletion, jobs
from lexer_studio.auth import hash_key
from lexer_studio.config import settings
from lexer_studio.db import ApiKey, ChunkSet, Deletion, Document, Job, Notebook, engine, new_id
from lexer_studio.gpu import models  # noqa: F401  (the model_server fixture patches it)
from lexer_studio.notebooks.removal import NotebookRemoval
from lexer_studio.retrieval import indexing
from tests.conftest import add_document, auth, work_one
from tests.fixtures.make_fixtures import OUT, ground_truth


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(settings, "backup_retention", "none")
    monkeypatch.setattr(settings, "embedding_url", "http://embedding.test")  # a notebook's files are indexed


def _same(actual, expected):
    """Equal as JSON: Python's `1 == True` must not hide a number returned as a boolean."""
    assert json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def _plain_key(session, org_id: str) -> str:
    """A second key of the organization, without the documents:delete scope."""
    key = "dik_plain" + new_id("k")
    session.add(ApiKey(id=new_id("key"), org_id=org_id, prefix=key[:12], hash=hash_key(key), scopes=[]))
    session.commit()
    return key


def _org_id(session) -> str:
    return session.scalar(select(Notebook.org_id).limit(1)) or session.scalar(select(Document.org_id).limit(1))


def _create(client, key, name="Reports", config=None):
    body = {"name": name, **({} if config is None else {"config": config})}
    return client.post("/v1/notebooks", headers=auth(key), json=body)


def _add(client, key, notebook_id, path="a/digital.pdf", name="digital.pdf", tags=None):
    ground_truth()
    data = {"path": path, **({} if tags is None else {"tags": tags if isinstance(tags, str) else json.dumps(tags)})}
    return client.post(
        f"/v1/notebooks/{notebook_id}/files", headers=auth(key), files={"file": (name, (OUT / name).read_bytes())},
        data=data,
    )


def _notebook(client, key, **kwargs) -> str:
    return _create(client, key, **kwargs).json()["id"]


def _file(client, key, notebook_id, path="a/digital.pdf", **kwargs) -> dict:
    return _add(client, key, notebook_id, path, **kwargs).json()["file"]


def _files(client, key, notebook_id) -> list[dict]:
    return client.get(f"/v1/notebooks/{notebook_id}/files", headers=auth(key)).json()["files"]


def _jobs(session) -> int:
    return session.scalar(select(func.count()).select_from(Job))


def _janitor():
    for _ in range(50):
        if not deletion.process_one():
            return
    raise AssertionError("janitor did not settle")


# --- notebooks ----------------------------------------------------------------------------------------------


def test_a_notebook_is_created_read_listed_and_renamed(client, orgs):
    key, _ = orgs
    made = _create(client, key, "  Reports ")
    assert made.status_code == 201
    body = made.json()
    assert body["name"] == "Reports" and body["config_version"] == 1
    assert body["config"] == {
        "parsing": {"mode": "standard"},
        "enhance": {"summarize_figures": True, "correct": []},
        "retrieval": {"chunking": {"mode": "variable", "size": 1000}, "table_summaries": False},
    }
    assert body["file_counts"] == {"queued": 0, "parsing": 0, "indexing": 0, "ready": 0, "updating": 0, "failed": 0}

    assert client.get(f"/v1/notebooks/{body['id']}", headers=auth(key)).json()["id"] == body["id"]
    renamed = client.patch(f"/v1/notebooks/{body['id']}", headers=auth(key), json={"name": "Handbooks"})
    assert (renamed.status_code, renamed.json()["name"]) == (200, "Handbooks")
    assert client.get("/v1/notebooks", headers=auth(key)).json()["notebooks"][0]["name"] == "Handbooks"


def test_notebooks_are_listed_newest_first_with_a_cursor(client, orgs):
    key, _ = orgs
    ids = [_notebook(client, key, name=f"N{i}") for i in range(3)]
    first = client.get("/v1/notebooks?limit=2", headers=auth(key)).json()
    assert [n["id"] for n in first["notebooks"]] == ids[::-1][:2]
    rest = client.get(f"/v1/notebooks?limit=2&cursor={first['next_cursor']}", headers=auth(key)).json()
    assert ([n["id"] for n in rest["notebooks"]], rest["next_cursor"]) == (ids[:1], None)


def test_another_organization_sees_nothing_of_a_notebook(client, orgs):
    a, b = orgs
    notebook_id = _notebook(client, a)
    file = _file(client, a, notebook_id)
    base = f"/v1/notebooks/{notebook_id}"
    calls = [
        client.get(base, headers=auth(b)),
        client.patch(base, headers=auth(b), json={"name": "x"}),
        client.delete(base, headers=auth(b)),
        client.get(f"{base}/files", headers=auth(b)),
        _add(client, b, notebook_id, "x.pdf"),
        client.patch(f"{base}/files/{file['document_id']}", headers=auth(b), json={"tags": {}}),
        client.delete(f"{base}/files/{file['document_id']}", headers=auth(b)),
        client.post(f"{base}/files/tags", headers=auth(b), json={"document_ids": [file["document_id"]], "set": {"a": 1}}),
        client.get(f"{base}/tags", headers=auth(b)),
    ]
    assert [c.status_code for c in calls] == [404] * len(calls)
    assert client.get("/v1/notebooks", headers=auth(b)).json()["notebooks"] == []
    assert client.get(base, headers=auth(a)).status_code == 200


@pytest.mark.parametrize("name", ["", "   ", "x" * 201, 5, None])
def test_a_notebook_name_is_one_to_200_characters(client, orgs, name):
    key, _ = orgs
    r = client.post("/v1/notebooks", headers=auth(key), json={"name": name})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_request")


@pytest.mark.parametrize("config", [
    {"parsing": {"mode": "bogus"}}, {"retrieval": {"chunking": {"size": 10}}}, {"enhance": {"correct": ["x"]}},
    {"other": {}}, [], "standard",
])
def test_an_invalid_config_is_a_400(client, orgs, config):
    key, _ = orgs
    r = _create(client, key, config=config)
    assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_request")


def test_agentic_is_refused_without_a_document_vlm(client, orgs, monkeypatch):
    key, _ = orgs
    monkeypatch.setattr(settings, "vlm_parser_url", "")
    r = _create(client, key, config={"parsing": {"mode": "agentic"}})
    assert (r.status_code, r.json()["error"]["code"]) == (422, "agentic_unavailable")
    monkeypatch.setattr(settings, "vlm_parser_url", "http://vlm.test")
    assert _create(client, key, config={"parsing": {"mode": "agentic"}}).status_code == 201


# --- adding files -------------------------------------------------------------------------------------------


def test_a_file_gets_the_notebooks_config_and_never_expires(client, orgs, session):
    key, _ = orgs
    config = {"retrieval": {"enabled": False, "chunking": {"size": 500}, "table_summaries": True},
              "enhance": {"summarize_figures": False}}
    notebook_id = _notebook(client, key, config=config)
    assert client.get(f"/v1/notebooks/{notebook_id}", headers=auth(key)).json()["config"]["retrieval"] == {
        "chunking": {"mode": "variable", "size": 500}, "table_summaries": True,
    }
    r = _add(client, key, notebook_id, "reports/2024/annual.pdf", tags={"year": 2024, "final": True, "team": "fin"})
    assert r.status_code == 202
    file = r.json()["file"]
    assert (file["path"], file["status"]) == ("reports/2024/annual.pdf", "queued")
    _same(file["tags"], {"year": 2024, "final": True, "team": "fin"})
    assert r.json()["job"]["kind"] == "parse" and file["job_id"] == r.json()["job"]["id"]
    doc = session.get(Document, file["document_id"])
    assert (doc.notebook_id, doc.notebook_path, doc.notebook_config_version) == (notebook_id, "reports/2024/annual.pdf", 1)
    assert doc.retrieval == {"enabled": True, "chunking": {"mode": "variable", "size": 500}, "table_summaries": True, "file_context": True}
    assert doc.enhance["summarize_figures"] is False and doc.parsing["mode"] == "standard"
    assert (doc.retention_hours, doc.expires_at) == (None, None)
    assert file["file"]["mode"] == "standard" and file["file"]["type"] == "application/pdf"


def test_the_same_bytes_at_a_path_make_nothing_new(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    first = _add(client, key, notebook_id)
    docs, jobs = session.scalar(select(func.count()).select_from(Document)), _jobs(session)
    again = _add(client, key, notebook_id)
    assert again.status_code == 200
    assert again.json() == {"file": first.json()["file"]}
    assert (session.scalar(select(func.count()).select_from(Document)), _jobs(session)) == (docs, jobs)


@pytest.mark.parametrize("path", ["", "/a.pdf", "a//b.pdf", "a/./b.pdf", "a/../b.pdf", "../a.pdf", "a\\b.pdf", "a/", "x" * 501])
def test_a_path_must_be_relative_and_normalized(client, orgs, path):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    r = _add(client, key, notebook_id, path)
    assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_path")
    assert _files(client, key, notebook_id) == []


def test_a_path_may_be_500_characters_and_nested(client, orgs):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    assert _add(client, key, notebook_id, "d/" * 249 + "ab").status_code == 202


def test_a_notebook_holds_a_limited_number_of_files(client, orgs, monkeypatch):
    key, _ = orgs
    monkeypatch.setattr(settings, "notebook_max_files", 2)
    notebook_id = _notebook(client, key)
    assert [_add(client, key, notebook_id, f"{i}.pdf").status_code for i in range(2)] == [202, 202]
    full = _add(client, key, notebook_id, "2.pdf")
    assert (full.status_code, full.json()["error"]["code"]) == (409, "notebook_full")
    assert _add(client, key, notebook_id, "1.pdf").status_code == 200  # an unchanged file is not a new one
    other = _notebook(client, key)
    assert _add(client, key, other, "0.pdf").status_code == 202  # the limit is per notebook


def test_a_removed_file_frees_its_place_and_its_path(client, orgs, monkeypatch):
    key, _ = orgs
    monkeypatch.setattr(settings, "notebook_max_files", 1)
    notebook_id = _notebook(client, key)
    file = _file(client, key, notebook_id)
    assert client.delete(f"/v1/notebooks/{notebook_id}/files/{file['document_id']}", headers=auth(key)).status_code == 202
    assert _add(client, key, notebook_id).status_code == 202


def test_an_unsupported_upload_is_refused_like_a_document(client, orgs):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    r = client.post(f"/v1/notebooks/{notebook_id}/files", headers=auth(key), files={"file": ("a.txt", b"hello")},
                    data={"path": "a.txt"})
    assert (r.status_code, r.json()["error"]["code"]) == (415, "unsupported_type")


def test_files_are_listed_in_path_order_with_file_info(client, orgs):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    _add(client, key, notebook_id, "b/two.pdf")
    _add(client, key, notebook_id, "a/one.pdf")
    files = _files(client, key, notebook_id)
    assert [f["path"] for f in files] == ["a/one.pdf", "b/two.pdf"]
    first = files[0]
    assert first["filename"] == "digital.pdf" and first["title"] == "digital"  # until the index job writes one
    assert first["file"]["pages"] and first["file"]["uploaded_at"] and first["file"]["mode"] == "standard"


# --- tags ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("tags", "named"), [
    ('{"Bad-Key": 1}', "Bad-Key"),
    ('{"' + "k" * 41 + '": 1}', "k" * 41),
    ('{"nested": {"a": 1}}', "nested"),
    ('{"items": [1]}', "items"),
    ('{"nothing": null}', "nothing"),
    ('{"long": "' + "x" * 201 + '"}', "long"),
    ('{"bad": NaN}', "bad"),
    ('{"bad": Infinity}', "bad"),
    (json.dumps({f"k{i}": i for i in range(21)}), "20"),
    ("[1]", "object"),
    ("not json", "JSON"),
])
def test_invalid_tags_are_a_400_naming_the_key(client, orgs, tags, named):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    r = _add(client, key, notebook_id, tags=tags)
    assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_tags")
    assert named in r.json()["error"]["message"]
    assert _files(client, key, notebook_id) == []


def test_valid_tag_values_are_strings_numbers_and_booleans(client, orgs):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    tags = {"a": "x" * 200, "b": 1.5, "c": -3, "d": False, "e": "2024-05-01", **{f"k{i}": i for i in range(15)}}
    assert len(tags) == 20
    _same(_add(client, key, notebook_id, tags=tags).json()["file"]["tags"], tags)


def test_tag_edits_enqueue_no_job(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    one = _file(client, key, notebook_id, "one.pdf", tags={"team": "a", "year": 2023})
    two = _file(client, key, notebook_id, "two.pdf")
    jobs = _jobs(session)
    base = f"/v1/notebooks/{notebook_id}"

    patched = client.patch(f"{base}/files/{two['document_id']}", headers=auth(key), json={"tags": {"team": "b"}})
    assert (patched.status_code, patched.json()["file"]["tags"]) == (200, {"team": "b"})

    bulk = client.post(f"{base}/files/tags", headers=auth(key), json={
        "document_ids": [one["document_id"], two["document_id"]], "set": {"year": 2024, "ok": True}, "unset": ["team", "none"],
    })
    assert bulk.status_code == 200
    _same({f["path"]: f["tags"] for f in bulk.json()["files"]},
          {"one.pdf": {"year": 2024, "ok": True}, "two.pdf": {"year": 2024, "ok": True}})
    replaced = client.patch(f"{base}/files/{one['document_id']}", headers=auth(key), json={"tags": {}})
    assert replaced.json()["file"]["tags"] == {}
    assert _jobs(session) == jobs


def test_a_tag_edit_names_only_current_files_of_the_notebook(client, orgs):
    a, b = orgs
    notebook_id, other = _notebook(client, a), _notebook(client, a)
    mine = _file(client, a, notebook_id, "mine.pdf", tags={"x": 1})
    elsewhere = _file(client, a, other, "other.pdf", tags={"x": 1})
    foreign = _file(client, b, _notebook(client, b), "foreign.pdf")
    base = f"/v1/notebooks/{notebook_id}"
    for stray in (elsewhere["document_id"], foreign["document_id"], "doc_missing"):
        r = client.post(f"{base}/files/tags", headers=auth(a), json={"document_ids": [mine["document_id"], stray], "set": {"x": 2}})
        assert r.status_code == 404
        assert client.patch(f"{base}/files/{stray}", headers=auth(a), json={"tags": {}}).status_code == 404
    assert _files(client, a, notebook_id)[0]["tags"] == {"x": 1}  # the whole request failed


def test_bulk_tags_check_the_limits_after_the_merge(client, orgs):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    full = _file(client, key, notebook_id, "full.pdf", tags={f"k{i}": i for i in range(20)})
    base = f"/v1/notebooks/{notebook_id}/files/tags"
    too_many = client.post(base, headers=auth(key), json={"document_ids": [full["document_id"]], "set": {"extra": 1}})
    assert (too_many.status_code, too_many.json()["error"]["code"]) == (400, "invalid_tags")
    swapped = client.post(base, headers=auth(key), json={"document_ids": [full["document_id"]], "set": {"extra": 1}, "unset": ["k0"]})
    assert swapped.status_code == 200
    bad = client.post(base, headers=auth(key), json={"document_ids": [full["document_id"]], "set": {"Bad": 1}})
    assert (bad.status_code, bad.json()["error"]["code"]) == (400, "invalid_tags")
    for body in ({"document_ids": [], "set": {"a": 1}}, {"document_ids": [full["document_id"]]}, {"set": {"a": 1}}):
        assert client.post(base, headers=auth(key), json=body).status_code == 400


def test_the_tags_in_use_are_listed_with_their_file_counts(client, orgs):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    _file(client, key, notebook_id, "1.pdf", tags={"team": "a", "year": 2024, "flag": True})
    _file(client, key, notebook_id, "2.pdf", tags={"team": "a", "year": 1, "flag": 1})
    _file(client, key, notebook_id, "3.pdf", tags={"team": "b"})
    tags = client.get(f"/v1/notebooks/{notebook_id}/tags", headers=auth(key)).json()["tags"]
    _same(tags, [
        {"key": "flag", "values": [{"value": True, "files": 1}, {"value": 1, "files": 1}]},
        {"key": "team", "values": [{"value": "a", "files": 2}, {"value": "b", "files": 1}]},
        {"key": "year", "values": [{"value": 1, "files": 1}, {"value": 2024, "files": 1}]},
    ])


# --- status -------------------------------------------------------------------------------------------------


def _counts(client, key, notebook_id) -> dict:
    return {s: n for s, n in client.get(f"/v1/notebooks/{notebook_id}", headers=auth(key)).json()["file_counts"].items() if n}


def test_a_file_is_queued_parsing_or_failed_by_its_parse_job(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    file = _file(client, key, notebook_id)
    assert (file["status"], _counts(client, key, notebook_id)) == ("queued", {"queued": 1})

    session.execute(update(Job).where(Job.id == file["job_id"]).values(status="running", stage="reading"))
    session.commit()
    running = _files(client, key, notebook_id)[0]
    assert (running["status"], running["stage"], running["job_id"]) == ("parsing", "reading", file["job_id"])
    assert _counts(client, key, notebook_id) == {"parsing": 1}

    session.execute(update(Job).where(Job.id == file["job_id"]).values(status="failed", error_code="corrupt"))
    session.commit()
    failed = _files(client, key, notebook_id)[0]
    assert (failed["status"], failed["error_code"], failed["job_id"]) == ("failed", "corrupt", file["job_id"])
    assert _counts(client, key, notebook_id) == {"failed": 1}


def test_a_parsed_file_is_indexing_then_ready_with_a_title(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key, config={"retrieval": {"table_summaries": False}})
    file = _file(client, key, notebook_id)
    work_one()  # the parse; it queues the index job
    assert _files(client, key, notebook_id)[0]["status"] == "indexing"
    index = session.scalar(select(Job).where(Job.document_id == file["document_id"], Job.kind == "index"))
    assert _files(client, key, notebook_id)[0]["job_id"] == index.id

    work_one()  # the index job
    assert _files(client, key, notebook_id)[0]["status"] == "ready"
    assert _counts(client, key, notebook_id) == {"ready": 1}
    doc = session.get(Document, file["document_id"], populate_existing=True)
    assert doc.title and doc.title == _files(client, key, notebook_id)[0]["title"]


def test_a_failed_index_job_fails_the_file(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    file = _file(client, key, notebook_id)
    work_one()
    session.execute(update(Job).where(Job.document_id == file["document_id"], Job.kind == "index")
                    .values(status="failed", error_code="internal"))
    session.commit()
    failed = _files(client, key, notebook_id)[0]
    assert (failed["status"], failed["error_code"]) == ("failed", "internal")


def _get_files_queries(client, key, notebook_id) -> int:
    queries = []

    def count(*args):
        queries.append(args[2])

    event.listen(engine, "before_cursor_execute", count)
    try:
        assert client.get(f"/v1/notebooks/{notebook_id}/files", headers=auth(key)).status_code == 200
    finally:
        event.remove(engine, "before_cursor_execute", count)
    return len(queries)


def test_listing_files_takes_the_same_queries_for_one_file_or_many(client, orgs, model_server):
    key, _ = orgs
    one, many = _notebook(client, key), _notebook(client, key)
    _file(client, key, one, "a.pdf")
    for i in range(3):
        _file(client, key, many, f"{i}.pdf")
    for _ in range(8):  # four parses (identical files are copied) and four index jobs
        work_one()
    assert {f["status"] for f in _files(client, key, many)} == {"ready"}
    assert _get_files_queries(client, key, many) == _get_files_queries(client, key, one)


# --- the title ----------------------------------------------------------------------------------------------


def _blocks(*blocks):
    return SimpleNamespace(result=SimpleNamespace(chunks=[SimpleNamespace(blocks=[
        SimpleNamespace(type=t, content=c, bbox=SimpleNamespace(page=p)) for t, c, p in blocks])]))


@pytest.mark.parametrize(("blocks", "filename", "title"), [
    ([("Text", "Intro", 1), ("Title", "  Annual Report 2024 \n", 1), ("Title", "Second", 1)], "a.pdf", "Annual Report 2024"),
    ([("Title", "On page two", 2)], "a.pdf", "On page two"),
    ([("Title", "On page three", 3)], "annual.report.pdf", "annual.report"),
    ([("Title", "  ", 1), ("Section Header", "Not a title", 1)], "scan.png", "scan"),
    ([("Title", "x" * 400, 1)], "a.pdf", "x" * 300),
    ([], "no_extension", "no_extension"),
    ([("Title", "Annual\n  Report   2024", 1)], "a.pdf", "Annual Report 2024"),
    ([], "folder/sub\\annual.report.pdf", "annual.report"),
])
def test_the_title_is_the_first_title_block_on_the_first_two_pages_else_the_filename(blocks, filename, title):
    assert indexing.document_title(_blocks(*blocks), filename) == title


# --- deletion -----------------------------------------------------------------------------------------------


def test_deleting_a_file_needs_the_delete_scope_and_goes_through_document_deletion(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    plain = _plain_key(session, _org_id(session))  # the same organization, without documents:delete
    file = _file(client, key, notebook_id)
    url = f"/v1/notebooks/{notebook_id}/files/{file['document_id']}"
    assert client.delete(url, headers=auth(plain)).status_code == 403
    assert len(_files(client, key, notebook_id)) == 1

    r = client.delete(url, headers=auth(key))
    assert (r.status_code, r.json()["document_id"]) == (202, file["document_id"])
    assert _files(client, key, notebook_id) == []
    assert client.get(f"/v1/documents/{file['document_id']}", headers=auth(key)).status_code == 404
    _janitor()
    assert session.get(Document, file["document_id"]) is None
    assert client.delete(url, headers=auth(key)).status_code == 404


def test_deleting_a_file_again_while_it_goes_returns_the_same_receipt(client, orgs):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    file = _file(client, key, notebook_id)
    url = f"/v1/notebooks/{notebook_id}/files/{file['document_id']}"
    first, again = client.delete(url, headers=auth(key)), client.delete(url, headers=auth(key))
    assert (first.status_code, again.status_code) == (202, 202)
    assert first.json() == again.json() == client.delete(f"/v1/documents/{file['document_id']}", headers=auth(key)).json()


def test_deleting_a_notebook_needs_the_delete_scope_and_the_janitor_removes_its_row(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    plain = _plain_key(session, _org_id(session))
    files = [_file(client, key, notebook_id, f"{i}.pdf") for i in range(2)]
    loose = add_document(session, session.scalar(select(Notebook.org_id)))
    assert client.delete(f"/v1/notebooks/{notebook_id}", headers=auth(plain)).status_code == 403
    assert client.get(f"/v1/notebooks/{notebook_id}", headers=auth(key)).status_code == 200

    r = client.delete(f"/v1/notebooks/{notebook_id}", headers=auth(key))
    assert (r.status_code, r.json()) == (202, {"id": notebook_id, "status": "deleting", "files_remaining": 2})
    base = f"/v1/notebooks/{notebook_id}"
    assert [client.get(base, headers=auth(key)).status_code, client.get(f"{base}/files", headers=auth(key)).status_code,
            _add(client, key, notebook_id, "new.pdf").status_code,
            client.patch(base, headers=auth(key), json={"name": "x"}).status_code] == [404] * 4
    again = client.delete(base, headers=auth(key))  # idempotent: the same answer while the files go
    assert (again.status_code, again.json()) == (202, {"id": notebook_id, "status": "deleting", "files_remaining": 2})
    assert client.delete(base, headers=auth(_plain_key(session, _org_id(session)))).status_code == 403
    assert client.get("/v1/notebooks", headers=auth(key)).json()["notebooks"] == []
    assert all(client.get(f"/v1/documents/{f['document_id']}", headers=auth(key)).status_code == 404 for f in files)

    assert NotebookRemoval(session).finish() == 0  # its files are not purged yet
    assert session.get(Notebook, notebook_id) is not None
    _janitor()
    assert NotebookRemoval(session).finish() == 1
    session.expire_all()
    assert session.get(Notebook, notebook_id) is None
    assert all(session.get(Document, f["document_id"]) is None for f in files)
    assert session.get(Document, loose.id) is not None


def test_the_janitor_loop_step_finishes_a_deletion_that_stopped_part_way(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    file = _file(client, key, notebook_id)
    session.execute(update(Notebook).where(Notebook.id == notebook_id).values(lifecycle="deleting"))
    session.commit()
    NotebookRemoval(session).finish()  # requests the deletion of the file left behind
    _janitor()
    assert NotebookRemoval(session).finish() == 1
    session.expire_all()
    assert session.get(Document, file["document_id"]) is None and session.get(Notebook, notebook_id) is None


def test_a_notebooks_chunk_sets_go_with_its_files(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    _file(client, key, notebook_id)
    work_one()
    work_one()
    assert session.scalar(select(func.count()).select_from(ChunkSet)) == 1
    client.delete(f"/v1/notebooks/{notebook_id}", headers=auth(key))
    _janitor()
    assert session.scalar(select(func.count()).select_from(ChunkSet)) == 0


def test_the_janitor_step_asks_again_for_a_failed_deletion(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    file = _file(client, key, notebook_id)
    client.delete(f"/v1/notebooks/{notebook_id}", headers=auth(key))
    session.execute(update(Deletion).where(Deletion.document_id == file["document_id"])
                    .values(status="failed", error_code="cleanup_failed"))
    session.commit()
    assert deletion.process_one() is False  # a failed deletion waits for a retry

    deletion._sweep_notebooks()  # the janitor loop's step, not NotebookRemoval.finish itself
    _janitor()
    deletion._sweep_notebooks()
    session.expire_all()
    assert session.get(Document, file["document_id"]) is None and session.get(Notebook, notebook_id) is None


# --- other routes keep a notebook's files in step with it ---------------------------------------------------


def test_a_notebook_files_settings_cannot_be_changed_by_a_reparse_or_a_batch(client, orgs, session):
    key, _ = orgs
    file = _file(client, key, _notebook(client, key))
    doc_id = file["document_id"]
    session.execute(update(Job).where(Job.document_id == doc_id).values(status="succeeded"))
    session.commit()
    for body in ({"retrieval": {"enabled": False}}, {"enhance": {}}, {"parsing": {"mode": "standard"}}):
        r = client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json=body)
        assert (r.status_code, r.json()["error"]["code"]) == (409, "notebook_file")
    batch = client.post("/v1/processes", headers=auth(key), json={"kind": "parse", "document_ids": [doc_id]})
    assert (batch.status_code, batch.json()["error"]["code"]) == (409, "notebook_file")
    assert client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key)).status_code == 202  # no settings: allowed
    assert session.get(Document, doc_id, populate_existing=True).retrieval["enabled"] is True


def test_a_new_notebook_and_its_files_need_the_embedding_server(client, orgs, monkeypatch):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    monkeypatch.setattr(settings, "embedding_url", "")
    for r in (_create(client, key), _add(client, key, notebook_id)):
        assert (r.status_code, r.json()["error"]["code"]) == (503, "model_server_unavailable")
    assert _files(client, key, notebook_id) == []


@pytest.mark.parametrize("name", ["a\x00b", "a\nb", "a\x7fb"])
def test_control_characters_are_refused(client, orgs, name):
    key, _ = orgs
    assert _create(client, key, name=name).status_code == 400
    notebook_id = _notebook(client, key)
    path = _add(client, key, notebook_id, name)
    assert (path.status_code, path.json()["error"]["code"]) == (400, "invalid_path")
    tag = _add(client, key, notebook_id, tags={"k": name})
    assert (tag.status_code, tag.json()["error"]["code"]) == (400, "invalid_tags")
    key_tag = _add(client, key, notebook_id, tags={name: 1})
    assert (key_tag.status_code, key_tag.json()["error"]["code"]) == (400, "invalid_tags")


def test_an_unchanged_upload_with_tags_updates_them_without_a_job(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    first = _add(client, key, notebook_id, tags={"a": 1})
    jobs_before = _jobs(session)
    same = _add(client, key, notebook_id, tags={"b": True})
    assert same.status_code == 200 and same.json()["file"]["document_id"] == first.json()["file"]["document_id"]
    _same(same.json()["file"]["tags"], {"b": True})
    kept = _add(client, key, notebook_id)  # no tags field: unchanged
    _same(kept.json()["file"]["tags"], {"b": True})
    assert _jobs(session) == jobs_before


def test_files_are_ordered_by_codepoint_and_tag_values_by_type(client, orgs):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    _file(client, key, notebook_id, "b.pdf", tags={"v": "x", "n": 10})
    _file(client, key, notebook_id, "B.pdf", tags={"v": True, "n": 9})
    _file(client, key, notebook_id, "a.pdf", tags={"v": "a", "n": 2.5})
    assert [f["path"] for f in _files(client, key, notebook_id)] == ["B.pdf", "a.pdf", "b.pdf"]
    tags = {t["key"]: [v["value"] for v in t["values"]] for t in client.get(f"/v1/notebooks/{notebook_id}/tags", headers=auth(key)).json()["tags"]}
    _same(tags, {"n": [2.5, 9, 10], "v": [True, "a", "x"]})


def test_a_notebook_file_indexed_without_a_title_gets_one_from_the_existing_index(client, orgs, session, model_server):
    key, _ = orgs
    file = _file(client, key, _notebook(client, key))
    work_one()
    work_one()
    session.execute(update(Document).where(Document.id == file["document_id"]).values(title=None))
    session.commit()
    jobs.enqueue(session, session.scalar(select(Document.org_id)), file["document_id"], kind="index")
    session.commit()
    work_one()  # the chunk set exists: the job is skipped, and still writes the title
    assert session.get(Document, file["document_id"], populate_existing=True).title
    assert session.scalar(select(func.count()).select_from(ChunkSet)) == 1


def test_the_document_list_holds_loose_documents_only(client, orgs):
    key, _ = orgs
    nb = _notebook(client, key)
    _file(client, key, nb)
    assert client.get("/v1/documents", headers=auth(key)).json()["documents"] == []
    ground_truth()
    up = client.post("/v1/documents", headers=auth(key), files={"file": ("digital.pdf", (OUT / "digital.pdf").read_bytes())})
    listed = client.get("/v1/documents", headers=auth(key)).json()["documents"]
    assert [d["id"] for d in listed] == [up.json()["document"]["id"]]
