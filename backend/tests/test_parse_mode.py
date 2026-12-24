"""Per-document parse modes (docs/m4-plan.md, B5): fast (Docling) or vision (a document VLM reads every page), set on
upload, on re-parse and on batches, kept with the document, and part of the parse version, the conversion's request
to the GPU service, the estimate and the warm-up."""

import json
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import func, select, text

from lexer_studio import conversion, eta, jobs, worker
from lexer_studio.config import settings
from lexer_studio.db import Document, Job, Organization, ParseResult, SessionLocal
from lexer_studio.gpu import remote
from lexer_studio.parse import version
from lexer_studio.schema import ParseConfig, Processing
from lexer_studio.vlmparse import warm
from tests.conftest import auth, work_one
from tests.fixtures.make_fixtures import OUT
from tests.test_processes import start
from tests.test_reuse import _parsed, parses  # noqa: F401  (parses: a fixture)

URL = "http://vlm.test"


@pytest.fixture
def vision(monkeypatch):
    """A server with a document VLM configured; the warm-up is recorded instead of sent."""
    monkeypatch.setattr(settings, "vlm_parser_url", URL)
    asked = []
    monkeypatch.setattr(warm, "start", lambda: asked.append(True))
    return asked


def _upload(client, key, parsing=None, *, query="", name="digital.pdf"):
    form = {} if parsing is None else {"parsing": parsing if isinstance(parsing, str) else json.dumps(parsing)}
    return client.post(
        f"/v1/documents{query}", headers=auth(key), files={"file": (name, (OUT / name).read_bytes())}, data=form
    )


def _mode(client, key, doc_id) -> str:
    return client.get(f"/v1/documents/{doc_id}", headers=auth(key)).json()["parsing"]["mode"]


# --- the setting: upload, re-parse, batches -------------------------------------------------------------------------


def test_a_document_is_parsed_fast_unless_it_says_vision(client, orgs, vision):
    key, _ = orgs
    default = _upload(client, key).json()["document"]
    fast = _upload(client, key, {"mode": "fast"}).json()["document"]
    chosen = _upload(client, key, {"mode": "vision"}).json()["document"]

    assert [d["parsing"] for d in (default, fast, chosen)] == [{"mode": "fast"}, {"mode": "fast"}, {"mode": "vision"}]
    assert _mode(client, key, chosen["id"]) == "vision"
    listed = client.get("/v1/documents", headers=auth(key)).json()["documents"]
    assert {d["id"]: d["parsing"]["mode"] for d in listed} == {
        default["id"]: "fast", fast["id"]: "fast", chosen["id"]: "vision"
    }


@pytest.mark.parametrize("parsing", [{"mode": "turbo"}, "not json", {"mode": 3}])
def test_an_invalid_parsing_setting_is_rejected_on_upload(client, orgs, session, vision, parsing):
    key, _ = orgs
    r = _upload(client, key, parsing)

    assert (r.status_code, r.json()["error"]["code"]) == (422, "invalid_request")
    assert session.scalar(select(func.count()).select_from(Document)) == 0


def test_vision_is_refused_without_a_document_vlm(client, orgs, session, monkeypatch):
    monkeypatch.setattr(settings, "vlm_parser_url", "")
    key, _ = orgs
    r = _upload(client, key, {"mode": "vision"})
    assert (r.status_code, r.json()["error"]["code"]) == (422, "vision_unavailable")
    assert session.scalar(select(func.count()).select_from(Document)) == 0
    assert _upload(client, key, {"mode": "fast"}).status_code == 202

    doc_id = _upload(client, key, query="?parse=false").json()["document"]["id"]
    again = client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"parsing": {"mode": "vision"}})
    assert (again.status_code, again.json()["error"]["code"]) == (422, "vision_unavailable")
    assert _mode(client, key, doc_id) == "fast"

    body = {"kind": "parse", "document_ids": [doc_id], "parsing": {"mode": "vision"}}
    batch = client.post("/v1/processes", headers=auth(key), json=body)
    assert (batch.status_code, batch.json()["error"]["code"]) == (422, "vision_unavailable")


def test_a_reparse_changes_the_mode_and_no_body_keeps_it(client, orgs, parses, vision):  # noqa: F811
    key, _ = orgs
    doc_id = _upload(client, key, query="?parse=false").json()["document"]["id"]
    assert _mode(client, key, doc_id) == "fast"

    started = client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"parsing": {"mode": "vision"}})
    assert started.status_code == 202
    assert _mode(client, key, doc_id) == "vision"
    work_one()
    assert client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key)).status_code == 202  # kept
    assert _mode(client, key, doc_id) == "vision"
    work_one()
    assert client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"retrieval": {}}).status_code == 202
    assert _mode(client, key, doc_id) == "vision"
    work_one()
    back = client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"parsing": {"mode": "fast"}})
    assert back.status_code == 202 and _mode(client, key, doc_id) == "fast"
    bad = client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"parsing": {"mode": "x"}})
    assert bad.status_code == 422


def test_a_batch_parses_each_document_in_the_mode_it_was_given(
    client, orgs, session, parses, vision  # noqa: F811
):
    key, _ = orgs
    a, b = (_upload(client, key, query="?parse=false").json()["document"]["id"] for _ in range(2))
    body = {"kind": "parse", "document_ids": [a, b], "enhance": {"summarize_figures": False},
            "parsing": {"mode": "vision"}}
    created = client.post("/v1/processes", headers={**auth(key), "Idempotency-Key": "v"}, json=body)

    assert created.status_code == 202
    assert created.json()["settings"]["parsing"] == {"mode": "vision"}
    session.expire_all()
    assert session.get(Document, a).parsing == {"mode": "vision"}  # the first document starts at once
    assert vision == [True]
    work_one()
    from lexer_studio import processes

    processes.reconcile()
    session.expire_all()
    assert session.get(Document, b).parsing == {"mode": "vision"}  # the next, once the first is done
    bad = client.post("/v1/processes", headers=auth(key), json={**body, "parsing": {"mode": "x"}})
    assert (bad.status_code, bad.json()["error"]["code"]) == (422, "invalid_request")


def test_a_batch_without_a_mode_keeps_the_documents_saved_mode(client, orgs, session, vision):
    key, _ = orgs
    doc_id = _upload(client, key, {"mode": "vision"}, query="?parse=false").json()["document"]["id"]
    assert start(client, key, [doc_id]).status_code == 202
    session.expire_all()
    assert session.get(Document, doc_id).parsing == {"mode": "vision"}


# --- the parse version ---------------------------------------------------------------------------------------------


def test_each_mode_has_its_own_parse_version_and_fast_is_todays():
    version.parse_version.cache_clear()
    assert version.parse_version("fast") != version.parse_version("vision")
    assert version.parse_version() == version.parse_version("fast")
    with pytest.raises(ValueError):
        version.parse_version("turbo")


# --- reuse never crosses modes -------------------------------------------------------------------------------------


def _modes_parsed(monkeypatch):
    seen = []
    inner = conversion.parse_document

    def parse(*args, **kwargs):
        seen.append(kwargs.get("mode", "fast"))
        return inner(*args, **kwargs)

    monkeypatch.setattr(conversion, "parse_document", parse)
    return seen


def test_a_result_is_never_reused_for_the_other_mode(client, orgs, session, parses, vision, monkeypatch):  # noqa: F811
    key, _ = orgs
    seen = _modes_parsed(monkeypatch)

    def parsed(mode):
        doc_id = _upload(client, key, {"mode": mode}).json()["document"]["id"]
        return doc_id, work_one()

    parsed("fast")
    _, _ = parsed("vision")  # the fast result is not copied
    parsed("fast")  # copies the fast one
    parsed("vision")  # copies the vision one
    assert seen == ["fast", "vision"]

    versions = {r.parse_version for r in session.scalars(select(ParseResult))}
    assert versions == {version.parse_version("fast"), version.parse_version("vision")}

    docs = session.scalars(select(Document).order_by(Document.created_at)).all()
    with SessionLocal() as s:
        fast_doc = s.get(Document, docs[2].id)
        fresh = Document(id="doc_x", org_id=fast_doc.org_id, filename="x.pdf", content_type="application/pdf",
                         size_bytes=1, sha256=fast_doc.sha256, parsing={"mode": "vision"}, enhance={})
        found = worker.reusable(s, fresh)
        assert found is not None and found["version"] == version.parse_version("vision")
        fresh.parsing = {"mode": "fast"}
        assert worker.reusable(s, fresh)["version"] == version.parse_version("fast")


def test_a_vision_result_is_not_found_for_a_fast_document_when_only_vision_exists(
    client, orgs, session, parses, vision  # noqa: F811
):
    key, _ = orgs
    _upload(client, key, {"mode": "vision"})
    work_one()
    with SessionLocal() as s:
        first = s.scalar(select(Document))
        other = Document(id="doc_y", org_id=first.org_id, filename="y.pdf", content_type="application/pdf",
                         size_bytes=1, sha256=first.sha256, parsing={"mode": "fast"}, enhance={})
        assert worker.reusable(s, other) is None
        other.parsing = {"mode": "vision"}
        assert worker.reusable(s, other) is not None


# --- the conversion and the GPU service ------------------------------------------------------------------------------


def _unavailable(seen):
    def call(*_, **kwargs):
        seen.append(kwargs)
        raise remote.Unavailable("no GPU in time")

    return call


@pytest.mark.parametrize("mode", ["fast", "vision"])
def test_fast_goes_to_the_service_and_vision_is_parsed_here(
    client, orgs, session, parses, vision, monkeypatch, mode  # noqa: F811
):
    """Vision never goes to the GPU parse service: the document VLM's GPU reads its pages, and the service's would
    only wait on it. Fast tries the service first (here unavailable) and parses here in fast mode."""
    key, _ = orgs
    seen, local = [], _modes_parsed(monkeypatch)
    monkeypatch.setattr(settings, "parse_service", "lexer-studio-parse")
    monkeypatch.setattr(remote, "call", _unavailable(seen))
    doc_id = _upload(client, key, {"mode": mode}).json()["document"]["id"]
    job = work_one()

    assert len(seen) == (1 if mode == "fast" else 0)
    assert all("mode" not in kwargs for kwargs in seen)  # the service is called as before modes
    assert local == [mode]
    result = session.scalar(select(ParseResult).where(ParseResult.document_id == doc_id))
    assert result.parse_version == version.parse_version(mode)
    assert session.get(Job, job.id).status == "succeeded"


def test_the_parse_app_needs_no_document_vlm_settings():
    """The GPU parse service only parses fast, so its app carries no VLM address or key."""
    from lexer_studio.gpu import parse_app

    assert not hasattr(parse_app, "SECRETS")


# --- the processing record -----------------------------------------------------------------------------------------


def test_processing_says_which_mode_made_the_result():
    base = {"budget_s": 1, "page_count": 1, "elapsed_s": 1, "preparation_s": 0, "passes": [], "timeout_stage": None}
    assert Processing(**base).mode == "fast"
    assert Processing(**base, mode="vision").mode == "vision"
    with pytest.raises(ValueError):
        Processing(**base, mode="turbo")
    assert ParseConfig().mode == "fast"


# --- the estimate ---------------------------------------------------------------------------------------------------


def test_a_queued_vision_job_is_estimated_with_vision_work(client, orgs, session, vision):
    key, _ = orgs
    job = _upload(client, key, {"mode": "vision"}).json()["job"]
    pages = session.scalar(select(Document.page_count))
    r = eta.rates(session)

    assert eta.initial_work(pages, False, vision=True) == [("prep", pages), ("vision", pages), ("finish", pages)]
    assert eta.kind("vlm_parse", False) == "vision"
    assert job["stage"] == "queued" and job["eta_s"] == round(r.seconds(eta.initial_work(pages, False, vision=True)))
    assert job["eta_s"] != round(r.seconds(eta.initial_work(pages, False)))


# --- the warm-up ----------------------------------------------------------------------------------------------------


def test_the_server_is_warmed_for_vision_jobs_only(client, orgs, parses, vision):  # noqa: F811
    key, _ = orgs
    _upload(client, key)
    _upload(client, key, {"mode": "fast"})
    assert vision == []
    _upload(client, key, {"mode": "vision"})
    assert vision == [True]
    doc_id = _upload(client, key, query="?parse=false").json()["document"]["id"]
    client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key))  # fast
    assert vision == [True]
    for _ in range(4):
        work_one()
    client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"parsing": {"mode": "vision"}})
    assert vision == [True, True]


def test_the_warm_up_sends_the_health_request_with_the_key_and_never_raises(monkeypatch):
    seen = []

    def handler(request):
        seen.append((request.url.path, request.headers.get("authorization")))
        return httpx.Response(200)

    assert warm.ping(URL, "secret", 5, httpx.MockTransport(handler)) is True
    assert seen == [("/health", "Bearer secret")]
    assert warm.ping(URL, "", 5, httpx.MockTransport(lambda r: httpx.Response(503))) is False

    def broken(request):
        raise httpx.ConnectError("refused")

    assert warm.ping(URL, "", 5, httpx.MockTransport(broken)) is False

    monkeypatch.setattr(settings, "vlm_parser_url", "")
    started = []
    monkeypatch.setattr(warm.threading, "Thread", lambda **kw: started.append(kw))
    warm.start()
    assert started == []  # nothing to warm without a server

    monkeypatch.setattr(settings, "vlm_parser_url", URL)

    def cannot_start(**kwargs):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(warm.threading, "Thread", cannot_start)
    warm.start()  # the job is queued anyway


def test_warm_up_runs_in_a_thread_that_does_not_block_the_caller(monkeypatch):
    monkeypatch.setattr(settings, "vlm_parser_url", URL)
    ran = []
    monkeypatch.setattr(warm, "ping", lambda *args: ran.append(args))
    thread = SimpleNamespace(started=False)

    class Thread:
        def __init__(self, target, args, name, daemon):
            thread.target, thread.args, thread.daemon = target, args, daemon

        def start(self):
            thread.started = True

    monkeypatch.setattr(warm.threading, "Thread", Thread)
    warm.start()
    assert thread.started and thread.daemon is True and ran == []  # the request is the thread's, not the caller's


def test_enqueue_parse_saves_the_mode_on_the_document(session, orgs, vision):
    from tests.conftest import add_document

    doc = add_document(session, session.scalar(select(Organization.id)))
    jobs.enqueue_parse(session, doc, parsing=ParseConfig(mode="vision"))
    assert doc.parsing == {"mode": "vision"} and vision == [True]
    jobs.enqueue_parse(session, doc)
    assert doc.parsing == {"mode": "vision"}  # kept


@pytest.mark.parametrize("mode", ["fast", "vision"])
def test_a_parse_job_keeps_the_mode_it_was_queued_with(client, orgs, session, vision, mode):
    from tests.conftest import add_document

    key, _ = orgs
    doc = add_document(session, session.scalar(select(Organization.id).where(Organization.name == "Org A")))
    job = jobs.enqueue_parse(session, doc, parsing=ParseConfig(mode=mode))
    session.commit()
    assert job.mode == mode
    doc.parsing = ParseConfig(mode="fast" if mode == "vision" else "vision").model_dump()  # changed later
    session.commit()
    session.refresh(job)
    assert job.mode == mode
    body = client.get(f"/v1/jobs/{job.id}", headers=auth(key)).json()
    assert body["mode"] == mode


def test_jobs_other_than_parsing_have_no_mode(session, orgs):
    from tests.conftest import add_document

    doc = add_document(session, session.scalar(select(Organization.id)))
    assert jobs.enqueue(session, doc.org_id, doc.id, kind="index").mode is None
    assert jobs.enqueue(session, doc.org_id, doc.id, kind="extract").mode is None


def test_init_db_fills_the_mode_of_parse_jobs_made_before_the_column(session, orgs):
    from lexer_studio.db import engine, init_db
    from tests.conftest import add_document

    doc = add_document(session, session.scalar(select(Organization.id)))
    made = {
        "plain": jobs.enqueue(session, doc.org_id, doc.id),
        "vision": jobs.enqueue(session, doc.org_id, doc.id),
        "index": jobs.enqueue(session, doc.org_id, doc.id, kind="index"),
    }
    made["vision"].stats = {"processing": {"mode": "vision"}}
    session.commit()
    ids = {name: job.id for name, job in made.items()}
    session.close()
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE jobs DROP COLUMN mode"))
    init_db()
    modes = dict(session.execute(select(Job.id, Job.mode).where(Job.id.in_(ids.values()))).all())
    assert {name: modes[i] for name, i in ids.items()} == {"plain": "fast", "vision": "vision", "index": None}
