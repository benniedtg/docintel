"""Documents expire: deleted a fixed time after their first parse finished (deletion.expire_due)."""

from datetime import timedelta

import pytest
from sqlalchemy import func, select

from lexer_studio import deletion, jobs
from lexer_studio.config import settings
from lexer_studio.db import Deletion, Document, Job, Organization
from tests.conftest import add_document, auth, upload


@pytest.fixture(autouse=True)
def _no_backups(monkeypatch):
    monkeypatch.setattr(settings, "backup_retention", "none")


def _org(session) -> str:
    return session.scalar(select(Organization.id).where(Organization.name == "Org A"))


def _doc(session, hours: float | None = 48.0) -> Document:
    doc = add_document(session, _org(session))
    doc.retention_hours = hours
    session.commit()
    return doc


def _finish(session, job: Job, status: str = "succeeded", hours_ago: float = 0.0) -> Job:
    job.status = status
    job.finished_at = func.now() - timedelta(hours=hours_ago)
    session.commit()
    session.refresh(job)
    return job


def _parsed(session, doc: Document, status: str = "succeeded", hours_ago: float = 0.0) -> Job:
    return _finish(session, jobs.enqueue(session, doc.org_id, doc.id, mode="fast"), status, hours_ago)


def _sweep(session) -> int:
    count = deletion.expire_due(session)
    session.expire_all()
    return count


@pytest.mark.parametrize(("hours", "kept"), [(48, 48), (0, None)])
def test_an_upload_keeps_the_retention_set_when_it_was_uploaded(client, orgs, session, monkeypatch, hours, kept):
    monkeypatch.setattr(settings, "document_retention_hours", hours)
    key, _ = orgs
    body = upload(client, key, "digital.pdf").json()
    assert body["document"]["expires_at"] is None  # not parsed yet
    assert session.get(Document, body["document"]["id"]).retention_hours == kept


def test_the_clock_starts_when_the_first_parse_finishes_and_never_moves(session, orgs):
    doc = _doc(session)
    queued = jobs.enqueue(session, doc.org_id, doc.id, mode="fast")
    session.commit()
    assert _sweep(session) == 0
    assert session.get(Document, doc.id).expires_at is None  # nothing has finished

    first = _finish(session, queued, "failed", hours_ago=10)  # any outcome starts it
    _sweep(session)
    assert session.get(Document, doc.id).expires_at == first.finished_at + timedelta(hours=48)

    _parsed(session, doc)  # a re-parse finishing later
    _sweep(session)
    assert session.get(Document, doc.id).expires_at == first.finished_at + timedelta(hours=48)


def test_a_document_past_its_time_is_deleted_whatever_happened_since(client, orgs, session):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    _finish(session, session.scalar(select(Job).where(Job.document_id == doc_id)), hours_ago=49)
    doc = session.get(Document, doc_id)
    _parsed(session, doc, hours_ago=1)  # re-parsed an hour ago
    extract = jobs.enqueue(session, doc.org_id, doc.id, kind="extract")  # and work still queued
    session.commit()

    assert _sweep(session) == 1
    assert session.get(Document, doc_id).lifecycle == "deleting"
    assert session.get(Job, extract.id).status == "canceled"
    rec = session.scalar(select(Deletion).where(Deletion.document_id == doc_id))
    assert rec.actor_key_id == deletion.EXPIRY_ACTOR
    assert client.get(f"/v1/documents/{doc_id}", headers=auth(key)).status_code == 404

    while deletion.process_one():
        pass
    session.expire_all()
    assert session.get(Document, doc_id) is None
    assert session.scalar(select(func.count()).select_from(Job).where(Job.document_id == doc_id)) == 0
    assert _sweep(session) == 0  # nothing left to expire


def test_documents_without_retention_or_not_yet_due_stay(session, orgs):
    legacy = _doc(session, hours=None)  # uploaded before expiry, or with it off
    _parsed(session, legacy, hours_ago=100)
    recent = _doc(session)
    _parsed(session, recent, hours_ago=47)

    assert _sweep(session) == 0
    assert session.get(Document, legacy.id).expires_at is None
    assert session.get(Document, recent.id).expires_at is not None
    assert {d.lifecycle for d in session.scalars(select(Document))} == {"active"}


def test_the_api_shows_when_a_document_expires(client, orgs, session):
    key, _ = orgs
    doc = _doc(session)
    job = _parsed(session, doc, hours_ago=1)
    _sweep(session)
    body = client.get(f"/v1/documents/{doc.id}", headers=auth(key)).json()
    assert body["expires_at"] is not None
    assert session.get(Document, doc.id).expires_at == job.finished_at + timedelta(hours=48)
