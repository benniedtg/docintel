from sqlalchemy import update

from docintel import jobs
from docintel.gpu import model_server
from docintel.config import settings
from docintel.db import Job, ModelServer
from tests.conftest import add_document, auth, upload
from tests.fixtures.make_fixtures import OUT

RETRIEVAL_ON = {"enabled": True, "chunking": {"mode": "variable", "size": 1000}}


def _set_state(session, state: str) -> None:
    model_server.get(session)
    session.execute(update(ModelServer).values(state=state))
    session.commit()


def _claim(session):
    return jobs.claim(session, settings.lease_s, settings.max_attempts)


def test_the_managed_flag_alone_makes_index_jobs_wait_for_the_server(session, org, monkeypatch):
    monkeypatch.setattr(settings, "models_managed", True)  # the API and worker hold no Modal token
    assert model_server.managed()
    doc = add_document(session, org[0])
    jobs.enqueue(session, org[0], doc.id, kind="index")
    session.commit()

    _set_state(session, "down")
    assert _claim(session) is None
    _set_state(session, "ready")
    assert _claim(session).kind == "index"


def test_managed_index_jobs_wait_unspent_until_the_server_is_ready(session, org, monkeypatch):
    monkeypatch.setattr(settings, "models_managed", True)
    doc = add_document(session, org[0])
    index = jobs.enqueue(session, org[0], doc.id, kind="index")
    session.commit()

    for state in ("down", "starting", "failed"):
        _set_state(session, state)
        assert _claim(session) is None
    session.refresh(index)
    assert (index.status, index.attempts) == ("queued", 0)

    parse = jobs.enqueue(session, org[0], doc.id)  # parsing needs no model server
    session.commit()
    assert _claim(session).id == parse.id

    _set_state(session, "ready")
    assert _claim(session).id == index.id


def test_by_hand_index_jobs_do_not_wait_for_a_state(session, org):
    assert not settings.models_managed
    doc = add_document(session, org[0])
    index = jobs.enqueue(session, org[0], doc.id, kind="index")
    session.commit()
    assert _claim(session).id == index.id  # no model_servers row at all


def test_busy_with_index_jobs_and_parses_of_retrieval_documents(session, org):
    plain = add_document(session, org[0])
    searchable = add_document(session, org[0])
    searchable.retrieval = RETRIEVAL_ON
    session.commit()
    assert not model_server.busy(session)

    parse = jobs.enqueue(session, org[0], plain.id)
    session.commit()
    assert not model_server.busy(session)  # retrieval off: this parse never needs the server

    retrieval_parse = jobs.enqueue(session, org[0], searchable.id)
    session.commit()
    assert model_server.busy(session)

    session.execute(update(Job).where(Job.id.in_([parse.id, retrieval_parse.id])).values(status="succeeded"))
    index = jobs.enqueue(session, org[0], plain.id, kind="index")
    session.commit()
    assert model_server.busy(session)

    session.execute(update(Job).where(Job.id == index.id).values(status="failed"))
    session.commit()
    assert not model_server.busy(session)


def test_demand_and_status(session, monkeypatch):
    assert model_server.status(session)["state"] == "unmanaged"
    monkeypatch.setattr(settings, "models_managed", True)
    assert model_server.status(session) == {
        "state": "down", "phase": None, "eta_s": round(model_server.FIRST_START_S), "error": None,
    }
    model_server.demand(session)
    assert model_server.get(session).demand_at is not None

    session.execute(update(ModelServer).values(state="starting", phase="starting_container",
                                               started_at=ModelServer.demand_at, last_start_s=400))
    session.commit()
    assert 30 <= model_server.status(session)["eta_s"] <= 400
    _set_state(session, "ready")
    assert model_server.status(session)["eta_s"] == 0


def test_warm_and_parses_with_retrieval_on_ask_for_the_server(client, orgs, session, monkeypatch):
    key, _ = orgs
    assert client.post("/v1/model-server/warm", headers=auth(key)).json()["state"] == "unmanaged"
    assert session.get(ModelServer, model_server.ID) is None  # by hand: nothing to start, nothing recorded

    monkeypatch.setattr(settings, "models_managed", True)
    warm = client.post("/v1/model-server/warm", headers=auth(key))
    assert warm.status_code == 200 and warm.json()["state"] == "down"
    assert model_server.get(session).demand_at is not None

    def demanded_by(call) -> bool:
        session.execute(update(ModelServer).values(demand_at=None))
        session.commit()
        call()
        return model_server.get(session).demand_at is not None

    assert not demanded_by(lambda: upload(client, key, "digital.pdf"))
    assert demanded_by(lambda: upload(client, key, "digital.pdf", RETRIEVAL_ON))
    file = {"file": ("digital.pdf", (OUT / "digital.pdf").read_bytes())}
    doc_id = client.post("/v1/documents?parse=false", headers=auth(key), files=file).json()["document"]["id"]
    assert demanded_by(
        lambda: client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key), json={"retrieval": RETRIEVAL_ON})
    )
    assert client.get("/v1/model-server", headers=auth(key)).json()["state"] == "down"
    assert client.get("/v1/model-server").status_code == 401
