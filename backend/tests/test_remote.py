"""The GPU parse service as the worker uses it (gpu/remote.py, conversion.py): the document travels in an
ephemeral Volume and the call carries ids and numbers only; no GPU in time, a failed call or a crash in the parser
means the document is parsed here, in the same attempt; a document the parser rejects is rejected; a stopped
converter cancels the call. Modal is faked here; backend/tools/modal_bench.py calls the real service."""

import io
import logging
import os
import signal
import tarfile
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import modal.exception
import numpy as np
import pypdfium2 as pdfium
import pytest

from docintel import conversion
from docintel.config import settings
from docintel.gpu import parse_service as service
from docintel.gpu import remote
from tests.conftest import auth, upload, work_one
from tests.fixtures.make_fixtures import OUT


class _Volume:
    def __init__(self):
        self.files: dict[str, bytes] = {}

    @contextmanager
    def batch_upload(self):
        yield SimpleNamespace(put_file=lambda f, path: self.files.__setitem__(path, f.read()))

    def read_file(self, path: str):
        yield self.files[path]


class _Queue:
    def __init__(self):
        self.items: list = []

    def put(self, item) -> None:
        self.items.append(item)

    def get_many(self, n: int, block: bool = True):
        taken, self.items = self.items[:n], self.items[n:]
        return taken


class _Call:
    """A spawned call: `container` runs on the first poll (the GPU came); None never comes."""

    def __init__(self, container, volume, queue):
        self.container, self.volume, self.queue = container, volume, queue
        self.canceled = False
        self.reply = None

    def get(self, timeout: float):
        if self.container is None:
            time.sleep(min(timeout, 0.02))
            raise TimeoutError()  # Python's own, as Modal's client raises it when there is no result yet
        if self.reply is None:
            self.reply = self.container(self.volume, self.queue)
            raise TimeoutError()  # its progress is read before the result
        return self.reply

    def cancel(self, terminate_containers: bool = False) -> None:
        self.canceled = "with its container" if terminate_containers else "input only"


class _Modal:
    """What remote.py uses of modal, recording the spawn's arguments and what was deleted."""

    def __init__(self, container):
        self.container = container
        self.deleted: list[str] = []
        self.spawned: tuple | None = None
        self.call: _Call | None = None
        self.Volume = SimpleNamespace(ephemeral=lambda version: self._ephemeral(_Volume(), "volume"))
        self.Queue = SimpleNamespace(ephemeral=lambda: self._ephemeral(_Queue(), "queue"))
        self.Cls = SimpleNamespace(from_name=lambda app, name: lambda: SimpleNamespace(
            parse=SimpleNamespace(spawn=self._spawn)
        ))

    @contextmanager
    def _ephemeral(self, obj, kind: str):
        try:
            yield obj
        finally:
            self.deleted.append(kind)

    def _spawn(self, volume, queue, *args, **kwargs):
        self.spawned = (args, kwargs)
        self.call = _Call(self.container, volume, queue)
        return self.call


def _container(reply: dict, archive: bytes = b"archive", restored: bool = False):
    """A container up before the call; or, `restored`, one restored for it from a snapshot saved an hour ago."""
    def run(volume, queue):
        assert volume.files[remote.ORIGINAL] == b"%PDF-document"
        queue.put({"started": time.time()})
        queue.put({"progress": {"stage": "reading", "work": [("page", 3)]}})
        volume.files[remote.RESULT] = archive
        now = time.time()
        timings = ({"boot": now - 3600, "ready": now - 3590, "restored": now} if restored
                   else {"boot": now - 10, "ready": now - 5, "restored": now - 5})
        return {**reply, "container": {**timings, "devices": {}}}

    return run


def _call(**kwargs):
    return remote.call(b"%PDF-document", "application/pdf", document_id="doc_1", job_id="job_1", budget_s=100.0,
                       elapsed_s=2.0, **kwargs)


def test_the_document_goes_through_the_volume_and_the_call_carries_ids_and_numbers(monkeypatch):
    fake = _Modal(_container({"ok": True, "status": "succeeded", "pages": 3, "summary": {}}))
    monkeypatch.setattr(remote, "modal", fake)
    progress = []

    reply, archive = _call(on_progress=progress.append)

    assert (reply["ok"], archive) == (True, b"archive")
    assert progress == [{"stage": "reading", "work": [("page", 3)]}]
    args, kwargs = fake.spawned
    assert not any(isinstance(v, bytes) for v in [*args, *kwargs.values()])
    assert fake.deleted == ["queue", "volume"]
    assert reply["client"]["cold"] is False


def test_figure_classification_requires_matching_parse_versions(monkeypatch):
    from docintel.parse.version import parse_version

    fake = _Modal(_container({"ok": True, "summary": {"parse_version": "older-version"}}))
    monkeypatch.setattr(remote, "modal", fake)
    with pytest.raises(remote.Unavailable, match="parse version"):
        _call(classify_figures=True)

    fake = _Modal(_container({"ok": True, "summary": {"parse_version": parse_version()}}))
    monkeypatch.setattr(remote, "modal", fake)
    reply, _ = _call(classify_figures=True)
    assert reply["ok"]
    assert fake.spawned[1]["classify_figures"] is True


def test_a_container_restored_for_the_call_counts_as_cold(monkeypatch):
    fake = _Modal(_container({"ok": True, "status": "succeeded", "pages": 3, "summary": {}}, restored=True))
    monkeypatch.setattr(remote, "modal", fake)

    reply, _ = _call()

    client = reply["client"]
    assert (client["cold"], client["restored"], client["startup_s"]) == (True, True, 0.0)
    assert 0 <= client["wait_s"] < 60  # the restore, not the hour since the snapshot


def test_with_no_gpu_in_time_the_call_is_canceled(monkeypatch):
    fake = _Modal(container=None)
    monkeypatch.setattr(remote, "modal", fake)
    monkeypatch.setattr(settings, "remote_wait_s", 0.1)

    with pytest.raises(remote.Unavailable, match="no GPU in time"):
        _call()
    assert (fake.call.canceled, fake.deleted) == ("with its container", ["queue", "volume"])


def test_a_failed_call_means_parsing_here(monkeypatch):
    def timed_out(volume, queue):
        raise modal.exception.FunctionTimeoutError("the function ran past its timeout")

    monkeypatch.setattr(remote, "modal", _Modal(timed_out))

    with pytest.raises(remote.Unavailable, match="call failed: FunctionTimeoutError"):
        _call()


def test_a_crash_in_the_parser_means_parsing_here(monkeypatch):
    fake = _Modal(_container({"ok": False, "code": "internal", "message": "Unexpected error"}))
    monkeypatch.setattr(remote, "modal", fake)

    with pytest.raises(remote.Unavailable, match="parser crashed"):
        _call()


def test_a_stopped_converter_cancels_the_call(monkeypatch):
    fake = _Modal(container=None)
    monkeypatch.setattr(remote, "modal", fake)
    threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGTERM)).start()
    handler = signal.getsignal(signal.SIGTERM)

    with pytest.raises(SystemExit):
        _call()
    assert (fake.call.canceled, fake.deleted) == ("with its container", ["queue", "volume"])
    assert signal.getsignal(signal.SIGTERM) is handler


def _service_call(data, content_type, *, document_id, job_id, budget_s, elapsed_s, on_progress=None, **_):
    """The service's own parse, in this process, as the reply and archive the real call returns."""
    reply = service.parse(None, data, content_type, document_id=document_id, job_id=job_id, budget_s=budget_s,
                          elapsed_s=elapsed_s, recipe=True)
    archive = reply.pop("archive", b"")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        assert "./normalized.pdf" not in tar.getnames()  # the converter makes it from the upload
    reply["container"] = {"devices": {"default": {"layout": "cuda:0"}}}
    reply["client"] = {"gpu": "NVIDIA A10", "cold": False, "upload_s": 0.1, "wait_s": 0.0, "startup_s": 0.0,
                       "download_s": 0.1}
    return reply, archive


def _parse(client, key, monkeypatch, call):
    monkeypatch.setattr(settings, "parse_service", "docintel-parse")
    monkeypatch.setattr(remote, "call", call)
    doc_id = upload(client, key, "tables.pdf").json()["document"]["id"]
    work_one()
    return doc_id, client.get(f"/v1/documents/{doc_id}", headers=auth(key)).json()["job"]


def test_the_converter_writes_what_the_service_parsed(client, orgs, monkeypatch, caplog):
    key, _ = orgs
    with caplog.at_level(logging.INFO, logger="docintel.worker"):
        doc_id, job = _parse(client, key, monkeypatch, _service_call)

    assert job["status"] == "succeeded"
    assert "succeeded: 3 pages" in caplog.text and "GPU (NVIDIA A10)" in caplog.text  # where it ran: the log only
    assert job["stats"]["parse_service"]["path"] == "service"
    assert job["stats"]["devices"] == {"default": {"layout": "cuda:0"}}
    parsed = client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()
    here = service.parse(None, (OUT / "tables.pdf").read_bytes(), "application/pdf", document_id="d", job_id="j")
    assert len(parsed["result"]["chunks"][0]["blocks"]) == here["summary"]["blocks"]
    image = client.get(f"/v1/documents/{doc_id}/pages/1/image", headers=auth(key))
    assert (image.status_code, image.headers["content-type"]) == (200, "image/webp")
    with tarfile.open(fileobj=io.BytesIO(here["archive"])) as tar:
        sent = tar.extractfile("./normalized.pdf").read()
    made = client.get(f"/v1/documents/{doc_id}/pdf", headers=auth(key)).content
    assert _renders(made) == _renders(sent)


def _renders(data: bytes) -> list[bytes]:
    return [np.asarray(page.render(scale=0.5).to_pil()).tobytes() for page in pdfium.PdfDocument(data)]


def test_when_the_service_cant_take_it_the_document_is_parsed_here(client, orgs, monkeypatch, caplog):
    def unavailable(*_, **__):
        raise remote.Unavailable("no GPU in time")

    key, _ = orgs
    with caplog.at_level(logging.INFO, logger="docintel.worker"):
        doc_id, job = _parse(client, key, monkeypatch, unavailable)

    assert job["status"] == "succeeded"
    assert "CPU (no GPU in time)" in caplog.text
    assert job["stats"]["parse_service"] == {"path": "here", "reason": "no GPU in time"}
    assert client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()["result"]["chunks"][0]["blocks"]


def test_a_document_the_parser_rejects_is_not_parsed_again_here(client, orgs, monkeypatch):
    def rejected(*_, **__):
        return {"ok": False, "code": "encrypted", "message": "The PDF is encrypted."}, b""

    def parse_here(*_, **__):
        raise AssertionError("parsed again here")

    monkeypatch.setattr(conversion, "parse_document", parse_here)
    key, _ = orgs
    _, job = _parse(client, key, monkeypatch, rejected)

    assert (job["status"], job["error"]["code"]) == ("failed", "encrypted")
