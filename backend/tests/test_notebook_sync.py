"""Notebooks, phase N2 (SPEC.md §5 "Notebooks"): replacing a file, the sync plan, changing the configuration, the
`updating` status and the chunk set a file serves."""

import hashlib

import pytest
from sqlalchemy import event, func, select, update

from lexer_studio import deletion, notebooks
from lexer_studio.config import settings
from lexer_studio.db import ChunkSet, Deletion, Document, Job, Notebook, engine
from tests.conftest import auth, work_one
from tests.fixtures.make_fixtures import OUT, ground_truth
from tests.test_notebooks import _add, _counts, _file, _files, _janitor, _jobs, _notebook, _org_id


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(settings, "backup_retention", "none")
    monkeypatch.setattr(settings, "embedding_url", "http://embedding.test")


def _doc(session, document_id) -> Document:
    return session.get(Document, document_id, populate_existing=True)


def _ready(client, key, notebook_id, path="a.pdf", name="digital.pdf") -> dict:
    """A file parsed and indexed."""
    file = _file(client, key, notebook_id, path, name=name)
    work_one()
    work_one()
    return file


def _replace(client, key, notebook_id, name="handbook.pdf", path="a.pdf"):
    return _add(client, key, notebook_id, path, name=name)


def _file_at(client, key, notebook_id, path="a.pdf") -> dict:
    return next(f for f in _files(client, key, notebook_id) if f["path"] == path)


def _fail(session, document_id, kind="parse", code="corrupt") -> Job:
    job = session.scalars(select(Job).where(Job.document_id == document_id, Job.kind == kind).order_by(Job.created_at.desc())).first()
    job.status, job.error_code = "failed", code
    session.commit()
    return job


def _sha(name: str) -> str:
    ground_truth()
    return hashlib.sha256((OUT / name).read_bytes()).hexdigest()


def _entry(path, name="digital.pdf") -> dict:
    return {"path": path, "size": 1, "sha256": _sha(name)}


def _queries(run) -> int:
    """How many statements `run()` sends to the database."""
    seen = []

    def count(*args):
        seen.append(args[2])

    event.listen(engine, "before_cursor_execute", count)
    try:
        run()
    finally:
        event.remove(engine, "before_cursor_execute", count)
    return len(seen)


def _kinds(session, since: set) -> list[str]:
    return sorted(j.kind for j in session.scalars(select(Job)) if j.id not in since)


# --- replacing a file ---------------------------------------------------------------------------------------


def test_replacing_a_file_never_leaves_its_path_without_a_serving_set(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    old = _ready(client, key, notebook_id)["document_id"]
    org_id = _org_id(session)
    assert set(notebooks.serving_sets(session, org_id, [old])) == {old}

    r = _replace(client, key, notebook_id)  # a different file at the same path
    assert r.status_code == 202 and r.json()["job"]["kind"] == "parse"
    file = r.json()["file"]
    new = file["replacement"]["document_id"]
    assert file["document_id"] == old and file["status"] == "updating"
    assert (file["replacement"]["status"], file["replacement"]["job_id"]) == ("queued", r.json()["job"]["id"])
    assert _doc(session, new).replaces_id == old
    assert [f["document_id"] for f in _files(client, key, notebook_id)] == [old]  # one current file
    assert _counts(client, key, notebook_id) == {"updating": 1}

    work_one()  # the replacement's parse
    mid = _file_at(client, key, notebook_id)
    assert (mid["document_id"], mid["status"], mid["replacement"]["status"]) == (old, "updating", "indexing")
    assert set(notebooks.serving_sets(session, org_id, [old])) == {old}

    work_one()  # its index job: the swap
    done = _files(client, key, notebook_id)
    assert [(f["document_id"], f["status"], f["replacement"]) for f in done] == [(new, "ready", None)]
    assert set(notebooks.serving_sets(session, org_id, [new])) == {new}
    assert _doc(session, new).replaces_id is None and _doc(session, new).notebook_config_version == 1
    assert _doc(session, old).lifecycle == "deleting"
    assert session.scalar(select(Deletion.status).where(Deletion.document_id == old)) == "pending"
    _janitor()
    session.expire_all()
    assert session.get(Document, old) is None and session.get(Document, new) is not None
    assert [f["document_id"] for f in _files(client, key, notebook_id)] == [new]


def test_a_swap_clears_the_pointer_when_the_old_file_is_already_going(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    old = _ready(client, key, notebook_id)["document_id"]
    new = _replace(client, key, notebook_id).json()["file"]["replacement"]["document_id"]
    deletion.request(session, notebooks.Caller(org_id=_org_id(session), key_id="k", scopes=frozenset()), old)
    work_one()
    work_one()
    assert _doc(session, new).replaces_id is None
    assert session.scalar(select(func.count()).select_from(Deletion)) == 1  # not requested twice
    assert [f["document_id"] for f in _files(client, key, notebook_id)] == [new]


def test_a_newer_replacement_deletes_the_pending_one(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    old = _file(client, key, notebook_id, "a.pdf")["document_id"]
    first = _replace(client, key, notebook_id).json()["file"]["replacement"]["document_id"]
    second = _replace(client, key, notebook_id, "ledger.pdf")
    assert second.status_code == 202
    assert second.json()["file"]["document_id"] == old
    assert second.json()["file"]["replacement"]["document_id"] != first
    assert _doc(session, first).lifecycle == "deleting"
    assert session.scalar(select(Job.status).where(Job.document_id == first)) == "canceled"
    assert len(_files(client, key, notebook_id)) == 1


def test_the_same_bytes_as_the_pending_replacement_make_nothing(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    _file(client, key, notebook_id, "a.pdf")
    first = _replace(client, key, notebook_id)
    docs, jobs = session.scalar(select(func.count()).select_from(Document)), _jobs(session)
    again = _replace(client, key, notebook_id)
    assert again.status_code == 200 and again.json() == {"file": first.json()["file"]}
    assert (session.scalar(select(func.count()).select_from(Document)), _jobs(session)) == (docs, jobs)
    old_bytes = _add(client, key, notebook_id, "a.pdf")  # the current file's own bytes: unchanged as well
    assert old_bytes.status_code == 200 and (_jobs(session) == jobs)


def test_a_failed_replacement_leaves_the_old_file_current_and_shows_the_failure(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    old = _ready(client, key, notebook_id)["document_id"]
    failed_id = _replace(client, key, notebook_id).json()["file"]["replacement"]["document_id"]
    job = _fail(session, failed_id)
    file = _file_at(client, key, notebook_id)
    assert (file["document_id"], file["status"]) == (old, "ready")
    assert file["replacement"] == {"document_id": failed_id, "status": "failed", "job_id": job.id, "error_code": "corrupt"}
    assert file["update_error"] == {"document_id": failed_id, "job_id": job.id, "error_code": "corrupt"}
    assert _counts(client, key, notebook_id) == {"ready": 1}
    assert set(notebooks.serving_sets(session, _org_id(session), [old])) == {old}

    again = _replace(client, key, notebook_id)  # the same bytes again: a retry, not a no-op
    assert again.status_code == 202
    retry_id = again.json()["file"]["replacement"]["document_id"]
    assert retry_id != failed_id and _doc(session, failed_id).lifecycle == "deleting"
    _fail(session, retry_id)
    other = _replace(client, key, notebook_id, "ledger.pdf")  # other bytes replace a failed one too
    assert other.status_code == 202 and _doc(session, retry_id).lifecycle == "deleting"
    assert other.json()["file"]["replacement"]["document_id"] not in (failed_id, retry_id)


def test_a_failed_index_of_the_replacement_is_shown_too(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    _ready(client, key, notebook_id)
    new = _replace(client, key, notebook_id).json()["file"]["replacement"]["document_id"]
    work_one()
    job = _fail(session, new, "index", "internal")
    file = _file_at(client, key, notebook_id)
    assert (file["status"], file["replacement"]["status"], file["update_error"]["job_id"]) == ("ready", "failed", job.id)


def test_removing_a_file_deletes_its_pending_replacement(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    old = _file(client, key, notebook_id, "a.pdf")["document_id"]
    new = _replace(client, key, notebook_id).json()["file"]["replacement"]["document_id"]
    assert client.delete(f"/v1/notebooks/{notebook_id}/files/{old}", headers=auth(key)).status_code == 202
    assert (_doc(session, old).lifecycle, _doc(session, new).lifecycle) == ("deleting", "deleting")
    assert _files(client, key, notebook_id) == []
    _janitor()
    session.expire_all()
    assert session.scalar(select(func.count()).select_from(Document)) == 0


def test_deleting_a_notebook_deletes_pending_replacements_too(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    _file(client, key, notebook_id, "a.pdf")
    _replace(client, key, notebook_id)
    r = client.delete(f"/v1/notebooks/{notebook_id}", headers=auth(key))
    assert r.json()["files_remaining"] == 2
    assert {d.lifecycle for d in session.scalars(select(Document))} == {"deleting"}
    _janitor()
    assert notebooks.remove_deleted(session) == 1
    assert session.scalar(select(func.count()).select_from(Document)) == 0


def test_a_replacement_does_not_count_against_the_file_limit_and_keeps_tags(client, orgs, session, monkeypatch):
    key, _ = orgs
    monkeypatch.setattr(settings, "notebook_max_files", 1)
    notebook_id = _notebook(client, key)
    old = _file(client, key, notebook_id, "a.pdf", tags={"team": "a"})["document_id"]
    r = _replace(client, key, notebook_id)
    assert r.status_code == 202 and r.json()["file"]["document_id"] == old
    new = r.json()["file"]["replacement"]["document_id"]
    assert _doc(session, new).tags == {"team": "a"}  # a replacement keeps its file's tags
    client.patch(f"/v1/notebooks/{notebook_id}/files/{old}", headers=auth(key), json={"tags": {"team": "b"}})
    assert _doc(session, new).tags == {"team": "b"}  # and follows edits made while it waits
    assert _add(client, key, notebook_id, "other.pdf").json()["error"]["code"] == "notebook_full"


# --- the sync plan ------------------------------------------------------------------------------------------


def test_the_sync_plan_lists_what_to_upload_what_is_unchanged_and_what_is_missing(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    for path, name in (("same.pdf", "digital.pdf"), ("changed.pdf", "handbook.pdf"), ("pending.pdf", "ledger.pdf"), ("gone.pdf", "tables.pdf")):
        _file(client, key, notebook_id, path, name=name)
    _replace(client, key, notebook_id, "tables.pdf", "pending.pdf")  # a replacement waiting at pending.pdf
    docs, jobs = session.scalar(select(func.count()).select_from(Document)), _jobs(session)
    manifest = [
        _entry("same.pdf", "digital.pdf"), _entry("changed.pdf", "ledger.pdf"), _entry("pending.pdf", "tables.pdf"),
        _entry("new/file.pdf", "digital.pdf"),
    ]
    r = client.post(f"/v1/notebooks/{notebook_id}/sync-plan", headers=auth(key), json={"files": manifest})
    assert r.status_code == 200
    assert r.json() == {
        "upload": ["changed.pdf", "new/file.pdf"], "unchanged": ["same.pdf", "pending.pdf"], "missing": ["gone.pdf"],
    }
    assert (session.scalar(select(func.count()).select_from(Document)), _jobs(session)) == (docs, jobs)  # read-only

    pending = _file_at(client, key, notebook_id, "pending.pdf")["replacement"]["document_id"]
    _fail(session, pending)  # a failed replacement is to be sent again
    r = client.post(f"/v1/notebooks/{notebook_id}/sync-plan", headers=auth(key), json={"files": manifest})
    assert r.json()["upload"] == ["changed.pdf", "pending.pdf", "new/file.pdf"]


def test_the_sync_plan_of_an_empty_manifest_lists_every_file_as_missing(client, orgs):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    _file(client, key, notebook_id, "b.pdf")
    _file(client, key, notebook_id, "a.pdf")
    r = client.post(f"/v1/notebooks/{notebook_id}/sync-plan", headers=auth(key), json={"files": []})
    assert r.json() == {"upload": [], "unchanged": [], "missing": ["a.pdf", "b.pdf"]}


def test_the_sync_plan_is_per_notebook_and_organization(client, orgs):
    a, b = orgs
    notebook_id = _notebook(client, a)
    body = {"files": [_entry("a.pdf")]}
    assert client.post(f"/v1/notebooks/{notebook_id}/sync-plan", headers=auth(b), json=body).status_code == 404
    assert client.post("/v1/notebooks/nb_missing/sync-plan", headers=auth(a), json=body).status_code == 404
    client.delete(f"/v1/notebooks/{notebook_id}", headers=auth(a))
    assert client.post(f"/v1/notebooks/{notebook_id}/sync-plan", headers=auth(a), json=body).status_code == 404


GOOD = {"path": "a.pdf", "size": 1, "sha256": "a" * 64}


@pytest.mark.parametrize(("body", "code"), [
    ({}, "invalid_request"),
    ({"files": "x"}, "invalid_request"),
    ({"files": [GOOD], "extra": 1}, "invalid_request"),
    ({"files": [{**GOOD, "path": "a.pdf"}] * 2}, "invalid_request"),  # a duplicate path
    ({"files": [{k: v for k, v in GOOD.items() if k != "size"}]}, "invalid_request"),
    ({"files": [{**GOOD, "extra": 1}]}, "invalid_request"),
    ({"files": ["a.pdf"]}, "invalid_request"),
    ({"files": [{**GOOD, "path": "../a.pdf"}]}, "invalid_path"),
    ({"files": [{**GOOD, "path": 5}]}, "invalid_path"),
    ({"files": [{**GOOD, "size": -1}]}, "invalid_request"),
    ({"files": [{**GOOD, "size": True}]}, "invalid_request"),
    ({"files": [{**GOOD, "size": 1.5}]}, "invalid_request"),
    ({"files": [{**GOOD, "sha256": "A" * 64}]}, "invalid_request"),
    ({"files": [{**GOOD, "sha256": "a" * 63}]}, "invalid_request"),
    ({"files": [{**GOOD, "sha256": 7}]}, "invalid_request"),
    ({"files": [{**GOOD, "path": f"{i}.pdf"} for i in range(2001)]}, "invalid_request"),
])
def test_an_invalid_manifest_is_a_400(client, orgs, body, code):
    key, _ = orgs
    r = client.post(f"/v1/notebooks/{_notebook(client, key)}/sync-plan", headers=auth(key), json=body)
    assert (r.status_code, r.json()["error"]["code"]) == (400, code)


def test_a_manifest_may_hold_2000_files(client, orgs):
    key, _ = orgs
    files = [{**GOOD, "path": f"{i}.pdf"} for i in range(2000)]
    r = client.post(f"/v1/notebooks/{_notebook(client, key)}/sync-plan", headers=auth(key), json={"files": files})
    assert (r.status_code, len(r.json()["upload"])) == (200, 2000)


# --- changing the configuration -----------------------------------------------------------------------------


def _patch(client, key, notebook_id, **body):
    return client.patch(f"/v1/notebooks/{notebook_id}", headers=auth(key), json=body)


def test_the_same_config_is_a_no_op(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key, config={"retrieval": {"chunking": {"size": 500}}})
    _ready(client, key, notebook_id)
    jobs = _jobs(session)
    same = {"retrieval": {"enabled": False, "chunking": {"size": 500}}, "enhance": {}}  # equal once validated
    r = _patch(client, key, notebook_id, config=same, name="Renamed")
    assert (r.status_code, r.json()["config_version"], r.json()["name"]) == (200, 1, "Renamed")
    assert _jobs(session) == jobs and _counts(client, key, notebook_id) == {"ready": 1}


def test_a_config_change_is_refused_while_a_job_is_queued_or_running(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    file = _file(client, key, notebook_id, "a.pdf")  # first ingestion: its parse is queued
    new = {"retrieval": {"chunking": {"size": 500}}}
    for status in ("queued", "running"):
        session.execute(update(Job).where(Job.document_id == file["document_id"]).values(status=status))
        session.commit()
        r = _patch(client, key, notebook_id, config=new)
        assert (r.status_code, r.json()["error"]["code"]) == (409, "config_change_running")
    assert client.get(f"/v1/notebooks/{notebook_id}", headers=auth(key)).json()["config_version"] == 1
    assert _jobs(session) == 1

    session.execute(update(Job).where(Job.document_id == file["document_id"]).values(status="succeeded"))
    session.commit()
    assert _patch(client, key, notebook_id, config=new).status_code == 200


def test_a_second_change_is_refused_while_the_first_is_processing(client, orgs, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    _ready(client, key, notebook_id)
    assert _patch(client, key, notebook_id, config={"retrieval": {"chunking": {"size": 500}}}).status_code == 200
    r = _patch(client, key, notebook_id, config={"retrieval": {"chunking": {"size": 600}}})
    assert (r.status_code, r.json()["error"]["code"]) == (409, "config_change_running")


def test_a_retrieval_change_reindexes_and_the_old_set_keeps_serving(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    doc_id = _ready(client, key, notebook_id)["document_id"]
    org_id = _org_id(session)
    old_set = notebooks.serving_sets(session, org_id, [doc_id])[doc_id].id
    before = {j.id for j in session.scalars(select(Job))}

    r = _patch(client, key, notebook_id, config={"retrieval": {"chunking": {"size": 500}, "table_summaries": False}})
    assert (r.status_code, r.json()["config_version"]) == (200, 2)
    assert _kinds(session, before) == ["index"]  # no re-parse: only the retrieval settings changed
    doc = _doc(session, doc_id)
    assert doc.retrieval["chunking"]["size"] == 500 and doc.retrieval["enabled"] is True
    assert doc.notebook_config_version == 1  # the index job moves it, not the change
    file = _files(client, key, notebook_id)[0]
    assert (file["status"], file["update_error"]) == ("updating", None)
    assert _counts(client, key, notebook_id) == {"updating": 1}
    assert notebooks.serving_sets(session, org_id, [doc_id])[doc_id].id == old_set  # the old set serves meanwhile

    work_one()
    assert _doc(session, doc_id).notebook_config_version == 2
    assert _files(client, key, notebook_id)[0]["status"] == "ready"
    new_set = notebooks.serving_sets(session, org_id, [doc_id])[doc_id]
    assert new_set.id != old_set and new_set.chunk_size == 500
    assert session.scalar(select(func.count()).select_from(ChunkSet)) == 2


def test_a_parsing_or_enhance_change_reparses(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    doc_id = _ready(client, key, notebook_id)["document_id"]
    before = {j.id for j in session.scalars(select(Job))}
    r = _patch(client, key, notebook_id, config={"enhance": {"summarize_figures": False}, "retrieval": {"chunking": {"size": 500}}})
    assert r.status_code == 200
    assert _kinds(session, before) == ["parse"]  # one job, even though retrieval changed too
    assert _doc(session, doc_id).enhance["summarize_figures"] is False
    assert _files(client, key, notebook_id)[0]["status"] == "updating"

    work_one()  # the parse queues the index job
    mid = _files(client, key, notebook_id)[0]
    assert mid["status"] == "updating" and _doc(session, doc_id).notebook_config_version == 1
    work_one()
    assert _files(client, key, notebook_id)[0]["status"] == "ready" and _doc(session, doc_id).notebook_config_version == 2


def test_a_change_queues_exactly_one_job_per_current_file_and_replacement(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    a = _ready(client, key, notebook_id, "a.pdf")["document_id"]
    b = _ready(client, key, notebook_id, "b.pdf", "handbook.pdf")["document_id"]
    pending = _replace(client, key, notebook_id, "ledger.pdf", "a.pdf").json()["file"]["replacement"]["document_id"]
    _fail(session, pending)  # nothing is running now
    before = {j.id for j in session.scalars(select(Job))}

    r = _patch(client, key, notebook_id, config={"retrieval": {"chunking": {"size": 400}}})
    assert r.status_code == 200
    new = [j for j in session.scalars(select(Job)) if j.id not in before]
    assert sorted((j.document_id, j.kind) for j in new) == sorted([(a, "index"), (b, "index"), (pending, "parse")])  # no result to index yet
    for doc_id in (a, b, pending):
        assert _doc(session, doc_id).retrieval["chunking"]["size"] == 400
    assert {f["status"] for f in _files(client, key, notebook_id)} == {"updating"}


def test_an_invalid_change_is_refused(client, orgs, session, model_server, monkeypatch):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    _ready(client, key, notebook_id)
    jobs = _jobs(session)
    assert _patch(client, key, notebook_id, config={"parsing": {"mode": "bogus"}}).status_code == 400
    assert _patch(client, key, notebook_id).status_code == 400
    monkeypatch.setattr(settings, "vlm_parser_url", "")
    r = _patch(client, key, notebook_id, config={"parsing": {"mode": "vision"}})
    assert (r.status_code, r.json()["error"]["code"]) == (422, "vision_unavailable")
    assert (_jobs(session), client.get(f"/v1/notebooks/{notebook_id}", headers=auth(key)).json()["config_version"]) == (jobs, 1)


# --- status -------------------------------------------------------------------------------------------------


def test_a_failed_update_leaves_a_serving_file_ready_with_an_update_error(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    doc_id = _ready(client, key, notebook_id)["document_id"]
    _patch(client, key, notebook_id, config={"enhance": {"summarize_figures": False}})
    job = _fail(session, doc_id, "parse", "internal")  # the re-parse fails
    file = _files(client, key, notebook_id)[0]
    assert (file["status"], file["error_code"]) == ("ready", None)
    assert file["update_error"] == {"document_id": doc_id, "job_id": job.id, "error_code": "internal"}
    assert _counts(client, key, notebook_id) == {"ready": 1}


def test_a_failed_reindex_leaves_a_serving_file_ready_with_an_update_error(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    doc_id = _ready(client, key, notebook_id)["document_id"]
    _patch(client, key, notebook_id, config={"retrieval": {"chunking": {"size": 500}}})
    job = _fail(session, doc_id, "index", "internal")
    file = _files(client, key, notebook_id)[0]
    assert file["status"] == "ready" and file["update_error"] == {"document_id": doc_id, "job_id": job.id, "error_code": "internal"}
    assert _patch(client, key, notebook_id, config={"retrieval": {"chunking": {"size": 600}}}).status_code == 200  # tried again
    assert _files(client, key, notebook_id)[0]["update_error"] is None


def test_a_file_with_nothing_to_serve_stays_failed(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    file = _file(client, key, notebook_id, "a.pdf")
    job = _fail(session, file["document_id"])
    failed = _files(client, key, notebook_id)[0]
    assert (failed["status"], failed["error_code"], failed["job_id"], failed["update_error"]) == ("failed", "corrupt", job.id, None)
    assert _counts(client, key, notebook_id) == {"failed": 1}


def test_a_file_behind_on_the_config_version_with_no_job_under_way_is_ready(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    _ready(client, key, notebook_id)
    session.execute(update(Notebook).where(Notebook.id == notebook_id).values(config_version=5))
    session.commit()
    file = _files(client, key, notebook_id)[0]
    assert (file["status"], file["update_error"], file["replacement"]) == ("ready", None, None)


def test_the_status_query_count_does_not_grow_with_files_or_replacements(client, orgs, model_server):
    key, _ = orgs
    one, many = _notebook(client, key), _notebook(client, key)
    _file(client, key, one, "a.pdf")
    for i in range(3):
        _file(client, key, many, f"{i}.pdf")
    for _ in range(8):
        work_one()
    for notebook_id, paths in ((one, ["a.pdf"]), (many, ["0.pdf", "1.pdf", "2.pdf"])):
        for path in paths:
            assert _replace(client, key, notebook_id, path=path).status_code == 202

    def queries(notebook_id) -> int:
        return _queries(lambda: client.get(f"/v1/notebooks/{notebook_id}/files", headers=auth(key)))

    assert queries(many) == queries(one)
    assert {f["status"] for f in _files(client, key, many)} == {"updating"}


# --- the set a file serves ----------------------------------------------------------------------------------


def test_serving_sets_fall_back_to_the_newest_set_while_the_matching_one_is_missing(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    ready = _ready(client, key, notebook_id, "a.pdf")["document_id"]
    unindexed = _file(client, key, notebook_id, "b.pdf", name="handbook.pdf")["document_id"]
    org_id = _org_id(session)
    serving = notebooks.serving_sets(session, org_id, [ready, unindexed, "doc_unknown"])
    assert set(serving) == {ready}  # a document with no set is absent
    old = serving[ready]

    retrieval = {**_doc(session, ready).retrieval, "chunking": {"mode": "variable", "size": 500}}
    session.execute(update(Document).where(Document.id == ready).values(retrieval=retrieval))  # no set for these yet
    session.commit()
    assert notebooks.serving_sets(session, org_id, [ready])[ready].id == old.id
    assert notebooks.serving_sets(session, "org_other", [ready]) == {}  # another organization's documents are not served


def test_serving_sets_prefer_the_set_for_the_current_settings_and_use_few_queries(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    ids = [_ready(client, key, notebook_id, f"{i}.pdf")["document_id"] for i in range(2)]
    assert _patch(client, key, notebook_id, config={"retrieval": {"chunking": {"size": 500}}}).status_code == 200
    work_one()
    work_one()  # both re-indexed
    org_id = _org_id(session)
    sets = {}
    assert _queries(lambda: sets.update(notebooks.serving_sets(session, org_id, ids))) == 2
    assert {s.chunk_size for s in sets.values()} == {500} and set(sets) == set(ids)
    # The newest set is not the one for the settings once they change back to 1000.
    session.execute(update(Document).where(Document.id == ids[0]).values(
        retrieval={**_doc(session, ids[0]).retrieval, "chunking": {"mode": "variable", "size": 1000}}))
    session.commit()
    assert notebooks.serving_sets(session, org_id, ids[:1])[ids[0]].chunk_size == 1000


# --- review fixes: stray pending files, missed swaps, the folder as truth --------------------------------------


def _unswapped(client, key, notebook_id, monkeypatch, name="handbook.pdf") -> str:
    """A pending replacement with its chunk set built but not swapped in (the hook did not run)."""
    new = _replace(client, key, notebook_id, name).json()["file"]["replacement"]["document_id"]
    with monkeypatch.context() as m:
        m.setattr(notebooks, "index_finished", lambda *args: None)
        work_one()
        work_one()
    return new


def _caller(session):
    return notebooks.Caller(org_id=_org_id(session), key_id="k", scopes=frozenset())


def test_deleting_a_current_file_by_the_documents_api_deletes_its_pending_replacement(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    old = _file(client, key, notebook_id, "a.pdf")["document_id"]
    new = _replace(client, key, notebook_id).json()["file"]["replacement"]["document_id"]
    r = client.delete(f"/v1/documents/{old}", headers=auth(key))
    assert (r.status_code, r.json()["document_id"]) == (202, old)
    assert (_doc(session, old).lifecycle, _doc(session, new).lifecycle) == ("deleting", "deleting")
    again = client.delete(f"/v1/documents/{old}", headers=auth(key))  # the same receipt, nothing lost on repeat
    assert (again.status_code, again.json()) == (202, r.json())
    _janitor()
    session.expire_all()
    assert session.scalar(select(func.count()).select_from(Document)) == 0
    assert client.delete(f"/v1/documents/{old}", headers=auth(key)).status_code == 204


def test_deleting_a_pending_replacement_by_the_documents_api_leaves_the_file(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    old = _file(client, key, notebook_id, "a.pdf")["document_id"]
    new = _replace(client, key, notebook_id).json()["file"]["replacement"]["document_id"]
    assert client.delete(f"/v1/documents/{new}", headers=auth(key)).status_code == 202
    file = _files(client, key, notebook_id)[0]
    assert (file["document_id"], file["replacement"], _doc(session, old).lifecycle) == (old, None, "active")


def test_an_upload_after_the_file_was_removed_behind_the_notebook_deletes_the_stray_pending(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    old = _file(client, key, notebook_id, "a.pdf")["document_id"]
    stray = _replace(client, key, notebook_id).json()["file"]["replacement"]["document_id"]
    deletion.request(session, _caller(session), old)  # only the file: its pending replacement is left behind
    assert _files(client, key, notebook_id) == []
    r = _replace(client, key, notebook_id, "ledger.pdf")
    assert r.status_code == 202 and r.json()["file"]["replacement"] is None
    assert _doc(session, stray).lifecycle == "deleting"
    _janitor()
    session.expire_all()
    assert [f["document_id"] for f in _files(client, key, notebook_id)] == [r.json()["file"]["document_id"]]
    assert session.get(Document, stray) is None and session.get(Document, old) is None


def test_the_current_bytes_while_a_replacement_waits_delete_it(client, orgs, session):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    old = _file(client, key, notebook_id, "a.pdf")["document_id"]
    new = _replace(client, key, notebook_id).json()["file"]["replacement"]["document_id"]
    manifest = {"files": [_entry("a.pdf", "digital.pdf")]}
    plan = client.post(f"/v1/notebooks/{notebook_id}/sync-plan", headers=auth(key), json=manifest).json()
    assert plan["upload"] == ["a.pdf"]  # sent again, so that the upload settles it
    back = _add(client, key, notebook_id, "a.pdf")
    assert back.status_code == 200 and back.json()["file"]["document_id"] == old and back.json()["file"]["replacement"] is None
    assert _doc(session, new).lifecycle == "deleting"
    plan = client.post(f"/v1/notebooks/{notebook_id}/sync-plan", headers=auth(key), json=manifest).json()
    assert plan["unchanged"] == ["a.pdf"]


def test_a_swap_runs_when_the_chunk_set_already_exists(client, orgs, session, model_server, monkeypatch):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    old = _ready(client, key, notebook_id)["document_id"]
    new = _unswapped(client, key, notebook_id, monkeypatch)
    assert _doc(session, new).replaces_id == old
    from lexer_studio import jobs

    jobs.enqueue(session, _org_id(session), new, kind="index")
    session.commit()
    work_one()  # the skip path: the set is there
    assert _doc(session, new).replaces_id is None and _doc(session, old).lifecycle == "deleting"
    assert [f["document_id"] for f in _files(client, key, notebook_id)] == [new]


def test_the_janitor_finishes_a_swap_that_was_missed(client, orgs, session, model_server, monkeypatch):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    old = _ready(client, key, notebook_id)["document_id"]
    new = _unswapped(client, key, notebook_id, monkeypatch)
    _file(client, key, notebook_id, "b.pdf")
    other = _replace(client, key, notebook_id, "ledger.pdf", "b.pdf")  # a replacement still being parsed is left alone
    assert other.status_code == 202
    assert notebooks.finish_missed_swaps(session) == 1
    deletion._sweep_notebooks()
    assert _doc(session, new).replaces_id is None and _doc(session, old).lifecycle == "deleting"
    assert _file_at(client, key, notebook_id)["document_id"] == new
    assert _file_at(client, key, notebook_id, "b.pdf")["replacement"]["status"] == "queued"


def test_a_superseded_pending_whose_index_ends_later_does_not_swap(client, orgs, session, model_server, monkeypatch):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    old = _ready(client, key, notebook_id)["document_id"]
    first = _unswapped(client, key, notebook_id, monkeypatch)
    second = _replace(client, key, notebook_id, "ledger.pdf").json()["file"]["replacement"]["document_id"]
    assert _doc(session, first).lifecycle == "deleting"
    notebooks.index_finished(session, first)  # its job ended after the deletion was requested
    assert _doc(session, old).lifecycle == "active" and _doc(session, first).replaces_id == old
    file = _files(client, key, notebook_id)[0]
    assert (file["document_id"], file["replacement"]["document_id"]) == (old, second)


def test_a_swap_deletes_the_replacement_when_another_file_holds_the_path(client, orgs, session, model_server, monkeypatch):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    old = _ready(client, key, notebook_id)["document_id"]
    new = _unswapped(client, key, notebook_id, monkeypatch)
    deletion.request(session, _caller(session), old)
    taker = Document(
        id="doc_taker", org_id=_org_id(session), filename="t.pdf", content_type="application/pdf", size_bytes=1,
        sha256="1" * 64, notebook_id=notebook_id, notebook_path="a.pdf",
    )
    session.add(taker)
    session.commit()
    notebooks.index_finished(session, new)
    assert _doc(session, new).lifecycle == "deleting" and _doc(session, new).replaces_id == old
    assert _doc(session, "doc_taker").lifecycle == "active"


def test_a_change_is_refused_while_only_a_pending_replacement_has_a_job(client, orgs, session, model_server):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    _ready(client, key, notebook_id)
    _replace(client, key, notebook_id)  # its parse is queued; the file itself is idle
    r = _patch(client, key, notebook_id, config={"retrieval": {"chunking": {"size": 500}}})
    assert (r.status_code, r.json()["error"]["code"]) == (409, "config_change_running")


def test_a_refused_upload_deletes_nothing(client, orgs, session, monkeypatch):
    key, _ = orgs
    monkeypatch.setattr(settings, "vlm_parser_url", "http://vlm.test")
    notebook_id = _notebook(client, key, config={"parsing": {"mode": "vision"}})
    _file(client, key, notebook_id, "a.pdf")
    pending = _replace(client, key, notebook_id).json()["file"]["replacement"]["document_id"]
    monkeypatch.setattr(settings, "vlm_parser_url", "")
    r = _replace(client, key, notebook_id, "ledger.pdf")
    assert (r.status_code, r.json()["error"]["code"]) == (422, "vision_unavailable")
    assert _doc(session, pending).lifecycle == "active"


def test_a_patch_keeps_the_sections_it_leaves_out_and_ignores_the_order_of_correct(client, orgs, session, model_server):
    key, _ = orgs
    config = {"retrieval": {"chunking": {"size": 500}}, "enhance": {"correct": ["table", "text"]}}
    notebook_id = _notebook(client, key, config=config)
    _ready(client, key, notebook_id)
    jobs = _jobs(session)
    same = _patch(client, key, notebook_id, config={"enhance": {"correct": ["text", "table", "text"]}})
    assert (same.status_code, same.json()["config_version"], _jobs(session)) == (200, 1, jobs)
    assert same.json()["config"]["retrieval"]["chunking"]["size"] == 500
    changed = _patch(client, key, notebook_id, config={"parsing": {"mode": "fast"}, "retrieval": {"chunking": {"size": 600}}})
    assert changed.json()["config"]["enhance"]["correct"] == ["table", "text"] and changed.json()["config_version"] == 2


def test_serving_sets_skip_deleting_documents_and_sets_of_another_model(client, orgs, session, model_server, monkeypatch):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    kept = _ready(client, key, notebook_id, "a.pdf")["document_id"]
    gone = _ready(client, key, notebook_id, "b.pdf", "handbook.pdf")["document_id"]
    org_id = _org_id(session)
    client.delete(f"/v1/notebooks/{notebook_id}/files/{gone}", headers=auth(key))
    assert set(notebooks.serving_sets(session, org_id, [kept, gone])) == {kept}
    monkeypatch.setattr(settings, "embedding_model", "another-model")  # the stored sets are from the old one
    assert notebooks.serving_sets(session, org_id, [kept]) == {}


def test_status_counts_only_sets_search_can_serve(client, orgs, session, model_server, monkeypatch):
    key, _ = orgs
    notebook_id = _notebook(client, key)
    _ready(client, key, notebook_id, "a.pdf")
    assert _file_at(client, key, notebook_id)["status"] == "ready"

    monkeypatch.setattr(settings, "embedding_model", "another-model")  # the stored set is from the old one

    assert notebooks.serving_sets(session, _org_id(session), [_file_at(client, key, notebook_id)["document_id"]]) == {}
    assert _file_at(client, key, notebook_id)["status"] == "indexing"  # status and search agree: not ready
