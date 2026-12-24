"""Failed or incomplete processing is reported with a clear code (SPEC.md §4, M1 DoD 6)."""

import time

import pytest
from docling.models.stages.ocr.rapid_ocr_model import RapidOcrModel

from lexer_studio.config import settings
from lexer_studio.parse import ingest
from tests.conftest import auth, upload, work_one


def _job(client, key, doc_id):
    return client.get(f"/v1/documents/{doc_id}", headers=auth(key)).json()["job"]


@pytest.mark.parametrize(("name", "code"), [("encrypted.pdf", "encrypted"), ("truncated.pdf", "corrupt")])
def test_unreadable_pdf_fails_the_job_with_its_code(client, orgs, name, code):
    key, _ = orgs
    doc_id = upload(client, key, name).json()["document"]["id"]
    work_one()

    job = _job(client, key, doc_id)
    assert (job["status"], job["error"]["code"]) == ("failed", code)
    assert job["error"]["message"]
    r = client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key))
    assert (r.status_code, r.json()["error"]["code"]) == (409, code)


def test_too_many_pages(client, orgs, monkeypatch):
    monkeypatch.setattr(settings, "max_pages", 1)
    key, _ = orgs
    doc_id = upload(client, key, "digital.pdf").json()["document"]["id"]
    work_one()

    job = _job(client, key, doc_id)
    assert (job["status"], job["error"]["code"]) == ("failed", "too_many_pages")
    assert "limit is 1" in job["error"]["message"]


def test_budget_spent_before_conversion_fails_the_job_with_the_stage(client, orgs, monkeypatch):
    monkeypatch.setattr(settings, "max_timeout_s", 1)
    prepare = ingest.prepare
    monkeypatch.setattr(ingest, "prepare", lambda *a: (time.sleep(1.5), prepare(*a))[1])  # preparation outlasts it
    key, _ = orgs
    doc_id = upload(client, key, "long.pdf").json()["document"]["id"]
    work_one()

    job = _job(client, key, doc_id)
    assert (job["status"], job["error"]["code"]) == ("failed", "timeout")
    assert "while preparing pages" in job["error"]["message"]


STALL_S = 8
GUARD_S = 5


def test_a_page_that_stalls_fails_alone_and_every_other_page_finishes(client, orgs, monkeypatch):
    """Real Docling output: OCR stalls on page 5, past every guard. The chunk is stopped and its unfinished pages are
    converted again in halves (engine.convert), down to page 5 alone: only it fails, with a timeout."""
    monkeypatch.setattr(settings, "guard_min_s", GUARD_S)
    monkeypatch.setattr(settings, "guard_s_per_page", 0)
    original = RapidOcrModel.__call__

    def stall_on_page_5(self, conv_res, page_batch):
        pages = list(page_batch)
        if any(p.page_no == 5 for p in pages):
            time.sleep(STALL_S)
        yield from original(self, conv_res, pages)

    monkeypatch.setattr(RapidOcrModel, "__call__", stall_on_page_5)
    key, _ = orgs
    doc_id = upload(client, key, "long.pdf").json()["document"]["id"]  # 12 pages: one chunk
    work_one()

    job = _job(client, key, doc_id)
    assert job["status"] == "partial", job["error"]
    parsed = client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()
    assert {p["page"]: p["error"]["code"] for p in parsed["pages"] if p["error"]} == {5: "timeout"}
    assert job["stats"]["failed_pages"] == [5]
    assert {b["bbox"]["page"] for b in parsed["result"]["chunks"][0]["blocks"]} == set(range(1, 13)) - {5}
    assert parsed["errors"] and all(e["code"] == "timeout" for e in parsed["errors"])  # Docling's run-wide summaries
    processing = job["stats"]["processing"]
    assert processing["timeout_stage"] == "primary pages 1-12"
    assert [5, 5] in [p["pages"] for p in processing["passes"] if p["timed_out"]]


def test_one_failing_page_gives_a_partial_result_with_that_page_flagged(client, orgs, monkeypatch):
    original = RapidOcrModel.__call__

    def fail_on_page_2(self, conv_res, page_batch):
        pages = list(page_batch)
        if any(p.page_no == 2 for p in pages):
            raise RuntimeError("injected OCR failure")
        yield from original(self, conv_res, pages)

    monkeypatch.setattr(RapidOcrModel, "__call__", fail_on_page_2)
    key, _ = orgs
    doc_id = upload(client, key, "mixed.pdf").json()["document"]["id"]  # page 2 is the scanned page
    work_one()

    job = _job(client, key, doc_id)
    assert job["status"] == "partial"
    assert job["stats"]["failed_pages"] == [2]
    parsed = client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()
    pages = {p["page"]: p for p in parsed["pages"]}
    assert parsed["status"] == "partial"
    assert pages[2]["error"]["code"] == "page_failed"
    assert "injected OCR failure" in pages[2]["error"]["message"]
    assert pages[1]["error"] is None and pages[3]["error"] is None
    assert {b["bbox"]["page"] for b in parsed["result"]["chunks"][0]["blocks"]} == {1, 3}
