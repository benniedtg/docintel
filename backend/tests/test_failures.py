"""Failed or incomplete processing is reported with a clear code (SPEC.md §4, M1 DoD 6)."""

import time

import pytest
from docling.models.stages.ocr.tesseract_ocr_cli_model import TesseractOcrCliModel

from docintel.config import settings
from docintel.parse import ingest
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
    monkeypatch.setattr(settings, "startup_budget_s", 1)
    monkeypatch.setattr(settings, "per_page_budget_s", 0)
    deskew = ingest.deskew_pages
    monkeypatch.setattr(ingest, "deskew_pages", lambda *a: (time.sleep(1.5), deskew(*a)))  # preparation outlasts it
    key, _ = orgs
    doc_id = upload(client, key, "long.pdf").json()["document"]["id"]
    work_one()

    job = _job(client, key, doc_id)
    assert (job["status"], job["error"]["code"]) == ("failed", "timeout")
    assert "while preparing pages" in job["error"]["message"]


PASS_TIMEOUT_S = 15


def test_docling_timeout_keeps_the_pages_that_finished(client, orgs, monkeypatch):
    """Real Docling output: per-page timeout errors plus a page-less summary, which must not erase finished pages."""
    monkeypatch.setattr(settings, "startup_budget_s", PASS_TIMEOUT_S)
    monkeypatch.setattr(settings, "per_page_budget_s", 0)
    original = TesseractOcrCliModel.__call__
    calls = 0

    def stall_after_first_batch(self, conv_res, page_batch):
        nonlocal calls
        calls += 1
        if calls > 1:
            time.sleep(PASS_TIMEOUT_S + 2)
        yield from original(self, conv_res, page_batch)

    monkeypatch.setattr(TesseractOcrCliModel, "__call__", stall_after_first_batch)
    key, _ = orgs
    doc_id = upload(client, key, "long.pdf").json()["document"]["id"]  # 12 pages: one primary pass
    work_one()

    job = _job(client, key, doc_id)
    assert job["status"] == "partial", job["error"]
    parsed = client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()
    finished = {p["page"] for p in parsed["pages"] if p["error"] is None}
    timed_out = {p["page"] for p in parsed["pages"] if p["error"] and p["error"]["code"] == "timeout"}
    assert finished and timed_out
    assert finished | timed_out == set(range(1, 13))
    assert job["stats"]["failed_pages"] == sorted(timed_out)
    assert {b["bbox"]["page"] for b in parsed["result"]["chunks"][0]["blocks"]} == finished
    # The pass summary, and possibly a reading-order notice: both run-wide, neither tied to a page
    assert {(e["code"], e["stage"], tuple(e["pages"])) for e in parsed["errors"]} == {("timeout", "primary", (1, 12))}
    assert any(e["message"].startswith("Pipeline stage timeout") for e in parsed["errors"])
    processing = job["stats"]["processing"]
    assert (processing["page_count"], processing["timeout_stage"]) == (12, "primary pages 1-12")
    assert processing["passes"][0]["completed_pages"] == len(finished)


def test_one_failing_page_gives_a_partial_result_with_that_page_flagged(client, orgs, monkeypatch):
    original = TesseractOcrCliModel.__call__

    def fail_on_page_2(self, conv_res, page_batch):
        pages = list(page_batch)
        if any(p.page_no == 2 for p in pages):
            raise RuntimeError("injected OCR failure")
        yield from original(self, conv_res, pages)

    monkeypatch.setattr(TesseractOcrCliModel, "__call__", fail_on_page_2)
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
