"""Per-document parse modes (docs/m4-plan.md, B5; docs/fast-mode.md): standard (Docling), agentic (a document VLM reads
every page) or fast (rules over the PDF's own characters, no model), set on upload, on re-parse and on batches, kept
with the document, and part of the parse version, the conversion's request to the GPU service, the estimate and the
warm-up."""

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
def agentic(monkeypatch):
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


def test_a_document_is_parsed_by_docling_unless_it_says_otherwise(client, orgs, agentic):
    key, _ = orgs
    default = _upload(client, key).json()["document"]
    fast = _upload(client, key, {"mode": "fast"}).json()["document"]
    chosen = _upload(client, key, {"mode": "agentic"}).json()["document"]

    assert [d["parsing"]["mode"] for d in (default, fast, chosen)] == ["standard", "fast", "agentic"]
    assert _mode(client, key, chosen["id"]) == "agentic"
    listed = client.get("/v1/documents", headers=auth(key)).json()["documents"]
    assert {d["id"]: d["parsing"]["mode"] for d in listed} == {
        default["id"]: "standard", fast["id"]: "fast", chosen["id"]: "agentic"
    }


@pytest.mark.parametrize("parsing", [{"mode": "turbo"}, "not json", {"mode": 3}])
def test_an_invalid_parsing_setting_is_rejected_on_upload(client, orgs, session, agentic, parsing):
    key, _ = orgs
    r = _upload(client, key, parsing)

    assert (r.status_code, r.json()["error"]["code"]) == (422, "invalid_request")
    assert session.scalar(select(func.count()).select_from(Document)) == 0


def test_agentic_is_refused_without_a_document_vlm(client, orgs, session, monkeypatch):
    monkeypatch.setattr(settings, "vlm_parser_url", "")
    key, _ = orgs
    r = _upload(client, key, {"mode": "agentic"})
    assert (r.status_code, r.json()["error"]["code"]) == (422, "agentic_unavailable")
    assert session.scalar(select(func.count()).select_from(Document)) == 0
    assert _upload(client, key, {"mode": "standard"}).status_code == 202

    doc_id = _upload(client, key, query="?parse=false").json()["document"]["id"]
    again = client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"parsing": {"mode": "agentic"}})
    assert (again.status_code, again.json()["error"]["code"]) == (422, "agentic_unavailable")
    assert _mode(client, key, doc_id) == "standard"

    body = {"kind": "parse", "document_ids": [doc_id], "parsing": {"mode": "agentic"}}
    batch = client.post("/v1/processes", headers=auth(key), json=body)
    assert (batch.status_code, batch.json()["error"]["code"]) == (422, "agentic_unavailable")


def test_a_reparse_changes_the_mode_and_no_body_keeps_it(client, orgs, parses, agentic):  # noqa: F811
    key, _ = orgs
    doc_id = _upload(client, key, query="?parse=false").json()["document"]["id"]
    assert _mode(client, key, doc_id) == "standard"

    started = client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"parsing": {"mode": "agentic"}})
    assert started.status_code == 202
    assert _mode(client, key, doc_id) == "agentic"
    work_one()
    assert client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key)).status_code == 202  # kept
    assert _mode(client, key, doc_id) == "agentic"
    work_one()
    assert client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"retrieval": {}}).status_code == 202
    assert _mode(client, key, doc_id) == "agentic"
    work_one()
    back = client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"parsing": {"mode": "standard"}})
    assert back.status_code == 202 and _mode(client, key, doc_id) == "standard"
    bad = client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"parsing": {"mode": "x"}})
    assert bad.status_code == 422


def test_a_batch_parses_each_document_in_the_mode_it_was_given(
    client, orgs, session, parses, agentic  # noqa: F811
):
    key, _ = orgs
    a, b = (_upload(client, key, query="?parse=false").json()["document"]["id"] for _ in range(2))
    body = {"kind": "parse", "document_ids": [a, b], "enhance": {"summarize_figures": False},
            "parsing": {"mode": "agentic"}}
    created = client.post("/v1/processes", headers={**auth(key), "Idempotency-Key": "v"}, json=body)

    assert created.status_code == 202
    assert created.json()["settings"]["parsing"]["mode"] == "agentic"
    session.expire_all()
    assert session.get(Document, a).parsing["mode"] == "agentic"  # the first document starts at once
    assert agentic == [True]
    work_one()
    from lexer_studio import processes

    processes.reconcile()
    session.expire_all()
    assert session.get(Document, b).parsing["mode"] == "agentic"  # the next, once the first is done
    bad = client.post("/v1/processes", headers=auth(key), json={**body, "parsing": {"mode": "x"}})
    assert (bad.status_code, bad.json()["error"]["code"]) == (422, "invalid_request")


def test_a_batch_without_a_mode_keeps_the_documents_saved_mode(client, orgs, session, agentic):
    key, _ = orgs
    doc_id = _upload(client, key, {"mode": "agentic"}, query="?parse=false").json()["document"]["id"]
    assert start(client, key, [doc_id]).status_code == 202
    session.expire_all()
    assert session.get(Document, doc_id).parsing["mode"] == "agentic"


# --- the parse version ---------------------------------------------------------------------------------------------


def test_each_mode_has_its_own_parse_version_and_standard_is_the_default():
    version.parse_version.cache_clear()
    assert len({version.parse_version(mode) for mode in ("fast", "standard", "agentic")}) == 3
    assert version.parse_version() == version.parse_version("standard")
    with pytest.raises(ValueError):
        version.parse_version("turbo")


# --- reuse never crosses modes -------------------------------------------------------------------------------------


def _modes_parsed(monkeypatch):
    seen = []
    inner = conversion.parse_document

    def parse(*args, **kwargs):
        seen.append(kwargs.get("mode", "standard"))
        return inner(*args, **kwargs)

    monkeypatch.setattr(conversion, "parse_document", parse)
    return seen


def test_a_result_is_never_reused_for_the_other_mode(client, orgs, session, parses, agentic, monkeypatch):  # noqa: F811
    key, _ = orgs
    seen = _modes_parsed(monkeypatch)

    def parsed(mode):
        doc_id = _upload(client, key, {"mode": mode}).json()["document"]["id"]
        return doc_id, work_one()

    parsed("standard")
    _, _ = parsed("agentic")  # the fast result is not copied
    parsed("standard")  # copies the fast one
    parsed("agentic")  # copies the agentic one
    assert seen == ["standard", "agentic"]

    versions = {r.parse_version for r in session.scalars(select(ParseResult))}
    assert versions == {version.parse_version("standard"), version.parse_version("agentic")}

    docs = session.scalars(select(Document).order_by(Document.created_at)).all()
    with SessionLocal() as s:
        fast_doc = s.get(Document, docs[2].id)
        fresh = Document(id="doc_x", org_id=fast_doc.org_id, filename="x.pdf", content_type="application/pdf",
                         size_bytes=1, sha256=fast_doc.sha256, parsing={"mode": "agentic"}, enhance={})
        found = worker.reusable(s, fresh)
        assert found is not None and found["version"] == version.parse_version("agentic")
        fresh.parsing = {"mode": "standard"}
        assert worker.reusable(s, fresh)["version"] == version.parse_version("standard")


def test_a_agentic_result_is_not_found_for_a_fast_document_when_only_agentic_exists(
    client, orgs, session, parses, agentic  # noqa: F811
):
    key, _ = orgs
    _upload(client, key, {"mode": "agentic"})
    work_one()
    with SessionLocal() as s:
        first = s.scalar(select(Document))
        other = Document(id="doc_y", org_id=first.org_id, filename="y.pdf", content_type="application/pdf",
                         size_bytes=1, sha256=first.sha256, parsing={"mode": "standard"}, enhance={})
        assert worker.reusable(s, other) is None
        other.parsing = {"mode": "agentic"}
        assert worker.reusable(s, other) is not None


# --- the conversion and the GPU service ------------------------------------------------------------------------------


def _unavailable(seen):
    def call(*_, **kwargs):
        seen.append(kwargs)
        raise remote.Unavailable("no GPU in time")

    return call


@pytest.mark.parametrize("mode", ["fast", "standard", "agentic"])
def test_only_standard_goes_to_the_service(
    client, orgs, session, parses, agentic, monkeypatch, mode  # noqa: F811
):
    """Agentic never goes to the GPU parse service: the document VLM's GPU reads its pages, and the service's would
    only wait on it. Fast needs no GPU. Standard tries the service first (here unavailable) and parses here."""
    key, _ = orgs
    seen, local = [], _modes_parsed(monkeypatch)
    monkeypatch.setattr(settings, "parse_service", "lexer-studio-parse")
    monkeypatch.setattr(remote, "call", _unavailable(seen))
    doc_id = _upload(client, key, {"mode": mode}).json()["document"]["id"]
    job = work_one()

    assert len(seen) == (1 if mode == "standard" else 0)
    assert all("mode" not in kwargs for kwargs in seen)  # the service is called as before modes
    assert local == [mode]
    result = session.scalar(select(ParseResult).where(ParseResult.document_id == doc_id))
    assert result.parse_version == version.parse_version(mode)
    assert session.get(Job, job.id).status == "succeeded"


def test_the_parse_app_needs_no_document_vlm_settings():
    """The GPU parse service only parses in standard mode, so its app carries no VLM address or key."""
    from lexer_studio.gpu import parse_app

    assert not hasattr(parse_app, "SECRETS")


# --- the processing record -----------------------------------------------------------------------------------------


def test_processing_says_which_mode_made_the_result():
    base = {"budget_s": 1, "page_count": 1, "elapsed_s": 1, "preparation_s": 0, "passes": [], "timeout_stage": None}
    assert Processing(**base).mode == "standard"
    assert Processing(**base, mode="agentic").mode == "agentic"
    with pytest.raises(ValueError):
        Processing(**base, mode="turbo")
    assert ParseConfig().mode == "standard"


def test_a_result_from_when_docling_was_called_fast_says_standard():
    """Stored results never change, so the old name is read as the new one; the rule-based reader's own stays."""
    base = {"budget_s": 1, "page_count": 1, "elapsed_s": 1, "preparation_s": 0, "timeout_stage": None}
    ran = {"pages": [1, 1], "full_page_ocr": False, "timeout_s": 1, "elapsed_s": 1, "completed_pages": 1, "timed_out": False}
    assert Processing(**base, mode="fast", passes=[{"stage": "primary", **ran}]).mode == "standard"
    assert Processing(**base, mode="fast", passes=[{"stage": "text", **ran}]).mode == "fast"


def test_the_old_name_of_the_agentic_mode_is_still_read(client, orgs, agentic):
    """"vision" until 2027-01-01: stored results keep the name, and API clients may still send it."""
    base = {"budget_s": 1, "page_count": 1, "elapsed_s": 1, "preparation_s": 0, "passes": [], "timeout_stage": None}
    assert Processing(**base, mode="vision").mode == "agentic"

    key, _ = orgs
    sent = _upload(client, key, {"mode": "vision"}).json()
    assert (sent["document"]["parsing"]["mode"], sent["job"]["mode"]) == ("agentic", "agentic")


# --- the estimate ---------------------------------------------------------------------------------------------------


def test_a_queued_agentic_job_is_estimated_with_agentic_work(client, orgs, session, agentic):
    key, _ = orgs
    job = _upload(client, key, {"mode": "agentic"}).json()["job"]
    pages = session.scalar(select(Document.page_count))
    r = eta.rates(session)

    assert eta.initial_work(pages, False, agentic=True) == [("prep", pages), ("agentic", pages), ("finish", pages)]
    assert eta.kind("vlm_parse", False) == "agentic"
    assert job["stage"] == "queued" and job["eta_s"] == round(r.seconds(eta.initial_work(pages, False, agentic=True)))
    assert job["eta_s"] != round(r.seconds(eta.initial_work(pages, False)))


def test_a_fast_job_is_estimated_by_its_one_pass_and_leaves_the_other_rates_alone(client, orgs, session):
    key, _ = orgs
    before = eta.rates(session).s_per_page
    _upload(client, key, {"mode": "fast"})
    work_one()
    session.expire_all()
    # digital.pdf is shorter than a rate needs: count it three times
    job = session.scalar(select(Job).where(Job.kind == "parse"))
    stats = {**job.stats, "processing": {**job.stats["processing"], "page_count": 6}}
    job.stats = stats
    session.commit()
    after = eta.rates(session).s_per_page
    assert after["text"] < 1 and after["text"] != before["text"]
    assert {k: v for k, v in after.items() if k != "text"} == {k: v for k, v in before.items() if k != "text"}


# --- fast mode: rules only (docs/fast-mode.md) ----------------------------------------------------------------------


def test_a_fast_parse_runs_no_model_and_gives_the_laid_out_text(client, orgs, session, monkeypatch):
    """Figure summaries are on by default: a fast parse neither runs them nor keeps the model server up for them."""
    from lexer_studio.gpu import model_server
    from lexer_studio.parse import vlm_pass

    key, _ = orgs
    monkeypatch.setattr(settings, "vlm_url", "http://models.test")
    monkeypatch.setattr(vlm_pass, "probe", lambda *_: pytest.fail("a fast parse asked for the model server"))
    doc = _upload(client, key, {"mode": "fast"}).json()["document"]
    assert doc["enhance"]["summarize_figures"] is True
    assert model_server.busy(session) is False
    session.commit()
    job = work_one()

    assert session.get(Job, job.id).status == "succeeded"
    parse = client.get(f"/v1/documents/{doc['id']}/parse", headers=auth(key)).json()
    assert (parse["processing"]["mode"], parse["phase"]) == ("fast", "final")
    result = client.get(f"/v1/jobs/{job.id}/result", headers=auth(key)).json()
    assert result["job"]["mode"] == "fast"
    page = result["markdown"]["pages"][0]
    assert page["markdown"].startswith("# Northwind Logistics Annual Operations Report 2026")
    assert page["text"].startswith("Northwind Logistics Annual Operations Report 2026\n\n1. Executive Summary")


def test_a_scan_in_fast_mode_fails_and_says_which_modes_can_read_it(client, orgs, session):
    key, _ = orgs
    doc_id = _upload(client, key, {"mode": "fast"}, name="scanned.pdf").json()["document"]["id"]
    work_one()
    error = client.get(f"/v1/documents/{doc_id}", headers=auth(key)).json()["job"]["error"]
    assert error["code"] == "no_text"
    assert error["message"].endswith("Parse it in Standard or Agentic mode instead.")


# --- the warm-up ----------------------------------------------------------------------------------------------------


def test_the_server_is_warmed_for_agentic_jobs_only(client, orgs, parses, agentic):  # noqa: F811
    key, _ = orgs
    _upload(client, key)
    _upload(client, key, {"mode": "standard"})
    assert agentic == []
    _upload(client, key, {"mode": "agentic"})
    assert agentic == [True]
    doc_id = _upload(client, key, query="?parse=false").json()["document"]["id"]
    client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key))  # standard
    assert agentic == [True]
    for _ in range(4):
        work_one()
    client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"parsing": {"mode": "agentic"}})
    assert agentic == [True, True]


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


def test_enqueue_parse_saves_the_mode_on_the_document(session, orgs, agentic):
    from tests.conftest import add_document

    doc = add_document(session, session.scalar(select(Organization.id)))
    jobs.enqueue_parse(session, doc, parsing=ParseConfig(mode="agentic"))
    assert doc.parsing["mode"] == "agentic" and agentic == [True]
    jobs.enqueue_parse(session, doc)
    assert doc.parsing["mode"] == "agentic"  # kept


@pytest.mark.parametrize("mode", ["standard", "agentic"])
def test_a_parse_job_keeps_the_mode_it_was_queued_with(client, orgs, session, agentic, mode):
    from tests.conftest import add_document

    key, _ = orgs
    doc = add_document(session, session.scalar(select(Organization.id).where(Organization.name == "Org A")))
    job = jobs.enqueue_parse(session, doc, parsing=ParseConfig(mode=mode))
    session.commit()
    assert job.mode == mode
    doc.parsing = ParseConfig(mode="standard" if mode == "agentic" else "agentic").model_dump()  # changed later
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
        "agentic": jobs.enqueue(session, doc.org_id, doc.id),
        "index": jobs.enqueue(session, doc.org_id, doc.id, kind="index"),
    }
    made["agentic"].stats = {"processing": {"mode": "agentic"}}
    session.commit()
    ids = {name: job.id for name, job in made.items()}
    session.close()
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE jobs DROP COLUMN mode"))
    init_db()
    modes = dict(session.execute(select(Job.id, Job.mode).where(Job.id.in_(ids.values()))).all())
    assert {name: modes[i] for name, i in ids.items()} == {"plain": "standard", "agentic": "agentic", "index": None}


def test_init_db_renames_docling_from_fast_to_standard_once(client, orgs, session):
    from lexer_studio.db import Notebook, Process, engine, init_db
    from tests.conftest import add_document

    org = session.scalar(select(Organization.id))
    doc, agentic = add_document(session, org), add_document(session, org)
    doc.parsing, agentic.parsing = {"mode": "fast"}, {"mode": "agentic"}
    job = jobs.enqueue(session, org, doc.id, mode="fast")
    notebook = Notebook(id="nb_1", org_id=org, name="n", config={"parsing": {"mode": "fast"}, "enhance": {}})
    batch = Process(id="proc_1", org_id=org, kind="parse", fingerprint="f",
                    settings={"enhance": {}, "parsing": {"mode": "fast"}, "z": 1, "a": 2})
    session.add_all([notebook, batch])
    session.commit()
    with engine.begin() as conn:  # as a database made before the rename has it
        conn.execute(text("""ALTER TABLE documents ALTER COLUMN parsing SET DEFAULT '{"mode": "fast"}'::jsonb"""))
    init_db()
    session.expire_all()
    assert (doc.parsing, agentic.parsing) == ({"mode": "standard"}, {"mode": "agentic"})
    assert (job.mode, notebook.config["parsing"]) == ("standard", {"mode": "standard"})
    assert list(batch.settings.items()) == [("enhance", {}), ("parsing", {"mode": "standard"}), ("z", 1), ("a", 2)]

    doc.parsing = {"mode": "fast"}  # chosen after the rename: the rule-based reader
    session.commit()
    init_db()
    session.expire_all()
    assert doc.parsing == {"mode": "fast"}


def test_init_db_renames_vision_to_agentic(client, orgs, session):
    from lexer_studio.db import Notebook, Process, init_db
    from tests.conftest import add_document

    org = session.scalar(select(Organization.id))
    doc, other = add_document(session, org), add_document(session, org)
    doc.parsing, other.parsing = {"mode": "vision"}, {"mode": "fast"}
    job, kept = jobs.enqueue(session, org, doc.id, mode="vision"), jobs.enqueue(session, org, other.id, mode="fast")
    notebook = Notebook(id="nb_1", org_id=org, name="n", config={"parsing": {"mode": "vision"}, "enhance": {}})
    batch = Process(id="proc_1", org_id=org, kind="parse", fingerprint="f",
                    settings={"enhance": {}, "parsing": {"mode": "vision"}, "z": 1, "a": 2})
    session.add_all([notebook, batch])
    session.commit()
    for _ in range(2):  # every start of the API and the workers
        init_db()
        session.expire_all()
        assert (doc.parsing, other.parsing) == ({"mode": "agentic"}, {"mode": "fast"})
        assert (job.mode, kept.mode) == ("agentic", "fast")
        assert notebook.config == {"parsing": {"mode": "agentic"}, "enhance": {}}
        assert list(batch.settings.items()) == [("enhance", {}), ("parsing", {"mode": "agentic"}), ("z", 1), ("a", 2)]
