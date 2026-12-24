"""Permanent document deletion: access ends at once, every owned artifact and row goes, nothing comes back."""

import json
import logging
import os
import signal
import subprocess
import sys
import time
from datetime import timedelta

import pytest
from docling.models.stages.ocr.rapid_ocr_model import RapidOcrModel
from sqlalchemy import func, select, update

from lexer_studio import conversion, deletion, jobs
from lexer_studio.auth import create_org
from lexer_studio.config import settings
from lexer_studio.db import ChunkRow, ChunkSet, Deletion, Document, Job, ParseResult, SessionLocal
from lexer_studio.procs import process_started_at, writer_alive
from lexer_studio.storage import attempt_key, doc_key, storage, trash_key
from tests.conftest import auth, upload, work_one
from tests.fixtures.make_fixtures import OUT, merge


@pytest.fixture(autouse=True)
def _no_backups(monkeypatch):
    monkeypatch.setattr(settings, "backup_retention", "none")


def _delete(client, key, doc_id):
    return client.delete(f"/v1/documents/{doc_id}", headers=auth(key))


def _janitor():
    """Run the janitor until it has nothing left to do now."""
    for _ in range(50):
        if not deletion.process_one():
            return
    raise AssertionError("janitor did not settle")


def _receipt(client, key, deletion_id):
    return client.get(f"/v1/deletions/{deletion_id}", headers=auth(key)).json()


def _org_id(client, key):
    return client.get("/v1/me", headers=auth(key)).json()["org_id"]


def _rows(session, doc_id):
    return (
        session.scalar(select(func.count()).select_from(Document).where(Document.id == doc_id)),
        session.scalar(select(func.count()).select_from(Job).where(Job.document_id == doc_id)),
        session.scalar(select(func.count()).select_from(ParseResult).where(ParseResult.document_id == doc_id)),
    )


def _fail_ocr_on_page_2(monkeypatch):
    original = RapidOcrModel.__call__

    def fail(self, conv_res, page_batch):
        pages = list(page_batch)
        if any(p.page_no == 2 for p in pages):
            raise RuntimeError("injected OCR failure")
        yield from original(self, conv_res, pages)

    monkeypatch.setattr(RapidOcrModel, "__call__", fail)


def test_document_and_everything_derived_from_it_are_removed(client, orgs, session, monkeypatch):
    key, _ = orgs
    doc_id = upload(client, key, "mixed.pdf").json()["document"]["id"]
    org_id = _org_id(client, key)
    work_one()
    first = client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()
    with monkeypatch.context() as m:  # a second, partial result
        _fail_ocr_on_page_2(m)
        client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key))
        work_one()
    second = client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()
    assert (first["status"], second["status"]) == ("succeeded", "partial")
    # Files from before results were immutable, and an attempt that never published.
    for name in ("parse-attempt1.json", "normalized.pdf", "pages/1.webp", "parses/job_x/attempt-9/result.json"):
        storage.write_bytes(doc_key(org_id, doc_id, name), b"old")
    files = storage.list_files(doc_key(org_id, doc_id))
    links = [
        f"/v1/documents/{doc_id}", f"/v1/documents/{doc_id}/parse", f"/v1/documents/{doc_id}/file",
        f"/v1/documents/{doc_id}/pdf", f"/v1/documents/{doc_id}/pages/1/image",
        f"/v1/parse_results/{first['parse_result_id']}", f"/v1/parse_results/{second['parse_result_id']}/pdf",
        f"/v1/parse_results/{first['parse_result_id']}/pages/1/image", f"/v1/jobs/{first['job_id']}",
    ]
    assert all(client.get(link, headers=auth(key)).status_code == 200 for link in links)

    r = _delete(client, key, doc_id)

    assert r.status_code == 202
    accepted = r.json()
    assert {k: accepted[k] for k in ("schema_version", "operation", "document_id", "status", "stage")} == {
        "schema_version": "1.0.0", "operation": "document_deletion", "document_id": doc_id,
        "status": "pending", "stage": "access_revoked",
    }
    assert accepted["deletion_id"].startswith("del_") and accepted["error"] is None
    for link in links:  # inaccessible at once, before any cleanup ran
        assert client.get(link, headers=auth(key)).status_code == 404, link
    assert client.get("/v1/documents", headers=auth(key)).json()["documents"] == []
    assert client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key)).status_code == 404
    assert session.scalar(select(func.count()).select_from(Job).where(Job.status == "queued")) == 0

    _janitor()

    done = _receipt(client, key, accepted["deletion_id"])
    assert (done["status"], done["stage"], done["error"]) == ("completed", "finished", None)
    assert done["summary"] == {"objects_deleted": len(files), "content_rows_deleted": 5}  # 1 document, 2 jobs, 2 results
    assert done["completed_at"] is not None
    assert storage.is_fenced(doc_key(org_id, doc_id)) and storage.list_files(doc_key(org_id, doc_id)) == []
    assert storage.list_files(trash_key(accepted["deletion_id"])) == []
    assert _rows(session, doc_id) == (0, 0, 0)
    for link in links:
        assert client.get(link, headers=auth(key)).status_code == 404, link


def test_an_indexed_documents_chunk_sets_are_removed(client, orgs, session, model_server):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf", {"enabled": True}).json()["document"]["id"]
    work_one()
    work_one()  # index
    keep = upload(client, key, "digital.pdf", {"enabled": True}).json()["document"]["id"]
    work_one()
    work_one()
    chunks = session.scalar(select(func.count()).select_from(ChunkRow).join(ChunkSet).where(ChunkSet.document_id == doc_id))
    assert chunks > 0

    accepted = _delete(client, key, doc_id).json()
    _janitor()

    done = _receipt(client, key, accepted["deletion_id"])
    assert done["status"] == "completed"
    # 1 document, 2 jobs (parse, index), 2 results (preliminary, final), 1 chunk set and its chunks
    assert done["summary"]["content_rows_deleted"] == 6 + chunks
    sets = session.scalars(select(ChunkSet.document_id)).all()
    assert sets == [keep] and session.scalar(select(func.count()).select_from(ChunkRow)) == chunks


def test_queued_job_is_canceled_and_never_runs(client, orgs, session):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]

    _delete(client, key, doc_id)

    assert jobs.claim(session, settings.lease_s, settings.max_attempts) is None
    _janitor()
    assert _rows(session, doc_id) == (0, 0, 0)


def _start_worker(log_path):
    return subprocess.Popen(
        [sys.executable, "-m", "lexer_studio.cli", "worker"],
        env={**os.environ, "LEXER_STUDIO_POLL_INTERVAL_S": "0.2"},
        stdout=log_path.open("w"), stderr=subprocess.STDOUT, start_new_session=True,
    )


def test_running_conversion_is_killed_and_publishes_nothing(client, orgs, session, tmp_path):
    big = tmp_path / "big.pdf"
    merge([(OUT / "digital.pdf", [0, 1] * 30)], big)  # 60 pages: still converting when the delete arrives
    key, _ = orgs
    doc_id = client.post("/v1/documents", headers=auth(key), files={"file": ("big.pdf", big.read_bytes())}).json()[
        "document"]["id"]
    org_id = _org_id(client, key)
    session.commit()  # hold no transaction open while the worker runs
    worker = _start_worker(tmp_path / "worker.log")

    def job():
        with SessionLocal() as s:
            return s.scalar(select(Job).where(Job.document_id == doc_id))

    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if job().writer_pid is not None and storage.list_files(doc_key(org_id, doc_id, "parses")):
                break  # the converter is writing this attempt
            time.sleep(0.2)
        else:
            raise AssertionError((tmp_path / "worker.log").read_text()[-2000:])
        converter_pid, lock = job().writer_pid, job().writer_lock
        assert writer_alive("another-container", converter_pid, None, lock), "the converter holds its writer lock"

        assert _delete(client, key, doc_id).status_code == 202
        stopped = time.monotonic() + 15
        while job().writer_stopped_at is None and time.monotonic() < stopped:
            time.sleep(0.2)
        assert job().writer_stopped_at is not None, "the conversion was not stopped"
        assert process_started_at(converter_pid) is None, "the converter process is still running"
        assert not writer_alive("another-container", converter_pid, None, lock), "its lock went with it"
        _janitor()
        assert worker.poll() is None, "the worker should keep running"
    finally:
        os.killpg(worker.pid, signal.SIGTERM)
        worker.wait(timeout=60)

    assert _rows(session, doc_id) == (0, 0, 0)
    assert storage.is_fenced(doc_key(org_id, doc_id)) and storage.list_files(doc_key(org_id, doc_id)) == []
    assert session.scalar(select(Deletion.status).where(Deletion.document_id == doc_id)) == "completed"


def _recheck_now(session):
    session.execute(update(Deletion).values(next_check_at=func.now() - timedelta(seconds=1)))
    session.commit()


def test_a_writer_in_a_killed_container_does_not_block_deletion(client, orgs, session):
    """Under Compose the worker runs in another container (its own hostname and pids), so the janitor cannot
    check its converter by pid. When that container is killed mid-parse, nothing confirms the writer stopped."""
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    job = jobs.claim(session, settings.lease_s, settings.max_attempts)
    hold = "from lexer_studio.procs import hold_writer_lock; print(hold_writer_lock(), flush=True); import time; time.sleep(600)"
    converter = subprocess.Popen([sys.executable, "-c", hold], stdout=subprocess.PIPE, text=True)  # as _serve does
    try:
        lock = converter.stdout.readline().strip()
        assert lock
        started = process_started_at(converter.pid)
        assert jobs.record_writer(session, job, "a1b2c3d4e5f6", converter.pid, started, lock)
        deletion_id = _delete(client, key, doc_id).json()["deletion_id"]
        os.kill(converter.pid, signal.SIGSTOP)  # stalled, not gone: it holds its lock and may still write

        _janitor()
        assert _receipt(client, key, deletion_id)["stage"] == "stopping_writers"
    finally:
        converter.kill()  # the container is killed: the worker never records that its converter stopped
        converter.wait()
    _recheck_now(session)
    _janitor()

    done = _receipt(client, key, deletion_id)
    assert (done["status"], done["stage"]) == ("completed", "finished")
    assert _rows(session, doc_id) == (0, 0, 0)


def test_a_writer_that_cannot_be_checked_is_never_assumed_stopped(client, orgs, session):
    """A writer on another host (its lock file is not here), or one recorded before writer locks: the deletion
    keeps waiting rather than purge under a process that may still write."""
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    other = upload(client, key, "digital.pdf").json()["document"]["id"]
    for lock in ("0" * 32, None):
        job = jobs.claim(session, settings.lease_s, settings.max_attempts)
        session.execute(update(Job).where(Job.id == job.id).values(
            writer_host="elsewhere", writer_pid=os.getpid(), writer_lock=lock))
        session.commit()
    ids = [_delete(client, key, d).json()["deletion_id"] for d in (doc_id, other)]

    for _ in range(2):
        _janitor()
        _recheck_now(session)

    assert [_receipt(client, key, i)["stage"] for i in ids] == ["stopping_writers"] * 2
    assert _rows(session, doc_id)[0] == _rows(session, other)[0] == 1


def test_a_late_writer_cannot_recreate_anything(client, orgs, session):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    org_id = _org_id(client, key)
    stale = jobs.claim(session, settings.lease_s, settings.max_attempts)  # claimed, then deleted under it
    _delete(client, key, doc_id)
    _janitor()

    with pytest.raises(OSError):
        storage.write_new(attempt_key(org_id, doc_id, stale.id, stale.attempt, "result.json"), b"late")
    # The stale attempt's converter finishing late: it cannot even read the original, and writes nothing.
    reply = conversion.convert(conversion.request(stale, time.monotonic(), "application/pdf",
                                                  attempt_key(org_id, doc_id, stale.id, stale.attempt)))
    assert reply["ok"] is False
    assert storage.is_fenced(doc_key(org_id, doc_id)) and storage.list_files(doc_key(org_id, doc_id)) == []
    with SessionLocal() as s:  # and it can no longer publish or even claim to own the job
        assert jobs.renew(s, stale, 60) is False


def test_failed_cleanup_is_reported_and_a_retry_resumes(client, orgs, session, monkeypatch):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    work_one()
    files = len(storage.list_files(doc_key(_org_id(client, key), doc_id)))
    deletion_id = _delete(client, key, doc_id).json()["deletion_id"]
    real, calls = storage.delete_file, []

    def fail_on_third(key):  # two files go, then the purge fails
        calls.append(key)
        if len(calls) == 3:
            raise PermissionError("denied")
        return real(key)

    monkeypatch.setattr(storage, "delete_file", fail_on_third)

    _janitor()

    failed = _receipt(client, key, deletion_id)
    assert (failed["status"], failed["stage"], failed["error"]["code"]) == ("failed", "purging_objects", "cleanup_failed")
    assert failed["completed_at"] is None
    assert client.get(f"/v1/documents/{doc_id}", headers=auth(key)).status_code == 404  # still inaccessible

    monkeypatch.setattr(storage, "delete_file", real)
    retry = _delete(client, key, doc_id)
    assert (retry.status_code, retry.json()["deletion_id"], retry.json()["status"]) == (202, deletion_id, "pending")
    _janitor()
    done = _receipt(client, key, deletion_id)
    assert done["status"] == "completed"
    assert done["summary"]["objects_deleted"] == files  # the files removed before the failure are counted too
    assert _rows(session, doc_id) == (0, 0, 0)


def test_a_janitor_that_dies_mid_cleanup_is_resumed(client, orgs, session):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    org_id = _org_id(client, key)
    deletion_id = _delete(client, key, doc_id).json()["deletion_id"]
    rec = deletion.claim(session)  # the janitor claims it, fences storage, then dies
    storage.fence(doc_key(org_id, doc_id), trash_key(deletion_id))
    session.execute(update(Deletion).values(stage="purging_objects", locked_until=func.now() - timedelta(seconds=1)))
    session.commit()

    _janitor()  # its lease expired: another janitor (or the restarted one) takes over

    assert _receipt(client, key, rec.id)["status"] == "completed"
    assert storage.list_files(trash_key(deletion_id)) == [] and _rows(session, doc_id) == (0, 0, 0)


def test_repeat_delete_and_unknown_ids(client, orgs, session):
    key, other = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]

    first, again = _delete(client, key, doc_id), _delete(client, key, doc_id)
    assert (first.status_code, again.status_code) == (202, 202)
    assert first.json()["deletion_id"] == again.json()["deletion_id"]
    _janitor()
    done = _delete(client, key, doc_id)
    assert (done.status_code, done.content) == (204, b"")

    unknown = _delete(client, key, "doc_doesnotexist")
    cross_org = _delete(client, other, doc_id)
    assert (unknown.status_code, cross_org.status_code) == (404, 404)
    assert unknown.json()["error"]["code"] == cross_org.json()["error"]["code"] == "not_found"
    assert client.get(f"/v1/deletions/{first.json()['deletion_id']}", headers=auth(other)).status_code == 404

    _, no_scope = create_org(session, "Org C")
    mine = upload(client, no_scope, "digital.pdf").json()["document"]["id"]
    r = _delete(client, no_scope, mine)
    assert (r.status_code, r.json()["error"]["code"]) == (403, "forbidden")
    assert client.get("/v1/me", headers=auth(no_scope)).json()["scopes"] == []


def test_restoring_a_backup_cannot_bring_a_deleted_document_back(client, orgs, session):
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    org_id = _org_id(client, key)
    original = storage.read_bytes(doc_key(org_id, doc_id, "original"))
    deletion_id = _delete(client, key, doc_id).json()["deletion_id"]
    _janitor()

    # A backup from before the deletion is restored: database rows (without the deletion record) and files.
    session.execute(Deletion.__table__.delete())
    session.add(Document(id=doc_id, org_id=org_id, filename="restored.pdf", content_type="application/pdf",
                         size_bytes=len(original), sha256="0" * 64))
    session.commit()
    storage.path(doc_key(org_id, doc_id)).unlink()  # the restore replaced the tombstone with the folder
    storage.write_bytes(doc_key(org_id, doc_id, "original"), original)

    from fastapi.testclient import TestClient

    from lexer_studio.api import app

    with TestClient(app) as restarted:  # startup applies the ledger before serving anything
        assert restarted.get(f"/v1/documents/{doc_id}", headers=auth(key)).status_code == 404
        assert restarted.get("/v1/documents", headers=auth(key)).json()["documents"] == []
        _janitor()
        receipt = _receipt(restarted, key, deletion_id)
    assert receipt["status"] == "completed"
    assert _rows(session, doc_id) == (0, 0, 0)
    assert storage.is_fenced(doc_key(org_id, doc_id)) and storage.list_files(doc_key(org_id, doc_id)) == []


def test_unknown_backup_retention_never_reports_completed(client, orgs, session, monkeypatch):
    monkeypatch.setattr(settings, "backup_retention", "unknown")
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    deletion_id = _delete(client, key, doc_id).json()["deletion_id"]

    _janitor()
    waiting = _receipt(client, key, deletion_id)
    session.execute(update(Deletion).values(next_check_at=func.now() - timedelta(seconds=1)))  # a day later
    session.commit()
    _janitor()
    still = _receipt(client, key, deletion_id)

    for r in (waiting, still):
        assert (r["status"], r["stage"], r["retained_until"], r["completed_at"]) == (
            "awaiting_retention", "waiting_for_retention", None, None)
    assert _rows(session, doc_id) == (0, 0, 0)  # purged; only the backups' copies are unaccounted for


def test_backup_retention_window_is_shown_and_waited_out(client, orgs, session, monkeypatch):
    monkeypatch.setattr(settings, "backup_retention", "30")
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    deletion_id = _delete(client, key, doc_id).json()["deletion_id"]

    _janitor()
    waiting = _receipt(client, key, deletion_id)
    rec = session.get(Deletion, deletion_id)
    assert (waiting["status"], waiting["completed_at"]) == ("awaiting_retention", None)
    assert rec.retained_until - rec.purged_at == timedelta(days=30)

    shift = timedelta(days=31)  # 31 days pass
    session.execute(update(Deletion).values(purged_at=Deletion.purged_at - shift,
                                            retained_until=Deletion.retained_until - shift,
                                            next_check_at=Deletion.next_check_at - shift))
    session.commit()
    _janitor()
    assert _receipt(client, key, deletion_id)["status"] == "completed"


def test_the_same_bytes_uploaded_again_are_a_new_document(client, orgs):
    key, _ = orgs
    first = upload(client, key, "digital.pdf").json()["document"]["id"]
    _delete(client, key, first)
    again = upload(client, key, "digital.pdf").json()["document"]["id"]

    assert again != first
    assert client.get(f"/v1/documents/{again}", headers=auth(key)).status_code == 200
    _janitor()
    assert client.get(f"/v1/documents/{again}", headers=auth(key)).status_code == 200


def test_deletion_activity_and_logs_hold_no_content(client, orgs, caplog):
    caplog.set_level(logging.INFO)
    key, _ = orgs
    name = "Secret-Merger-Plan.pdf"
    data = (OUT / "digital.pdf").read_bytes()
    doc_id = client.post("/v1/documents", headers=auth(key), files={"file": (name, data)}).json()["document"]["id"]
    work_one()
    _delete(client, key, doc_id)
    _janitor()

    activity = client.get("/v1/deletions", headers=auth(key)).json()["deletions"]
    assert [a["document_id"] for a in activity] == [doc_id]
    text = json.dumps(activity) + caplog.text
    for secret in (name, "Secret-Merger", "Northwind", "Executive Summary"):
        assert secret not in text, secret
