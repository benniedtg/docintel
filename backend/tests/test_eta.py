"""Estimated time left: rates from finished jobs, the work a parse reports as it goes, and the API's stage and eta_s."""

import pytest
from sqlalchemy import select

from lexer_studio import eta, jobs
from lexer_studio.config import settings
from lexer_studio.db import Job, new_id
from lexer_studio.parse.pipeline import parse_document
from tests.conftest import add_document, auth, upload, work_one
from tests.fixtures.make_fixtures import OUT


def _pass(stage: str, pages: int, elapsed_s: float, *, full_page_ocr: bool = False, tables: bool = True) -> dict:
    return {
        "stage": stage, "pages": [1, pages], "full_page_ocr": full_page_ocr, "tables": tables, "elapsed_s": elapsed_s,
        "completed_pages": pages,
    }


def _finished(session, org_id: str, status: str, stats: dict) -> None:
    doc = add_document(session, org_id)
    session.add(Job(id=new_id("job"), org_id=org_id, document_id=doc.id, kind="parse", status=status, attempts=1,
                    stats=stats))
    session.commit()


def test_rates_default_until_there_is_history(session):
    assert eta.rates(session) == eta.Rates(eta.DEFAULT_S_PER_PAGE)


def test_rates_come_from_this_deployments_finished_jobs(session, org):
    # 20 pages read in two chunks, in 40 s and 60 s; 6 read again with full-page OCR in 30 s; 20 s preparing, 10 s
    # finishing.
    passes = [_pass("primary", 10, 40.0), _pass("primary", 10, 60.0), _pass("ocr_fallback", 6, 30.0, full_page_ocr=True)]
    stats = {"duration_s": 160.0, "processing": {"page_count": 20, "preparation_s": 20.0, "passes": passes}}
    _finished(session, org[0], "succeeded", stats)
    # A failed job's stats say nothing about the rates.
    failed = {"duration_s": 999.0, "processing": {"page_count": 20, "preparation_s": 900.0, "passes": passes}}
    _finished(session, org[0], "failed", failed)

    r = eta.rates(session)

    assert r.s_per_page["prep"] == pytest.approx(1.0)
    assert r.s_per_page["page"] == pytest.approx(5.0)
    assert r.s_per_page["ocr"] == pytest.approx(5.0)
    assert r.s_per_page["finish"] == pytest.approx(0.5)
    assert r.s_per_page["scan"] == eta.DEFAULT_S_PER_PAGE["scan"]  # no history of scans yet


def test_rates_skip_the_passes_of_jobs_read_text_first(session, org):
    """Before 2026-11-21, documents of 10 pages or more were read without table structure, then their table pages
    again: neither pass is a page read with its tables."""
    passes = [_pass("primary", 20, 40.0, tables=False), _pass("tables", 5, 60.0)]
    _finished(session, org[0], "succeeded",
              {"duration_s": 110.0, "processing": {"page_count": 20, "preparation_s": 0.0, "passes": passes}})

    r = eta.rates(session)
    assert r.s_per_page["page"] == eta.DEFAULT_S_PER_PAGE["page"]
    assert r.s_per_page["finish"] == pytest.approx(0.5)  # (110 s - 100 s of passes) over 20 pages


def test_rates_read_stats_recorded_before_text_first(session, org):
    old = _pass("primary", 10, 50.0)
    del old["tables"]  # every pass recognized tables then
    _finished(session, org[0], "succeeded",
              {"duration_s": 52.0, "processing": {"page_count": 10, "preparation_s": 1.0, "passes": [old]}})

    assert eta.rates(session).s_per_page["page"] == pytest.approx(5.0)


def test_seconds_of_the_work_left():
    r = eta.Rates({**eta.DEFAULT_S_PER_PAGE, "page": 2.0, "finish": 0.5})
    assert r.seconds([("page", 10), ("finish", 10)]) == pytest.approx(20 + 5)


def test_the_whole_parse_is_planned_from_the_page_count():
    assert eta.initial_work(3, image_only=False) == [("prep", 3), ("page", 3), ("finish", 3)]
    assert eta.initial_work(40, image_only=False) == [("prep", 40), ("page", 40), ("finish", 40)]
    assert eta.initial_work(40, image_only=True) == [("prep", 40), ("scan", 40), ("finish", 40)]


def test_a_parse_reports_each_stage_with_the_work_left(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "chunk_pages", 1)  # the fixture's 3 pages: one chunk each
    reports = []
    parse_document(
        (OUT / "tables.pdf").read_bytes(), "application/pdf", tmp_path / "w", document_id="d", job_id="j",
        on_progress=lambda stage, work: reports.append((stage, list(work))),
    )

    assert [stage for stage, _ in reports] == ["preparing", "reading", "reading", "reading", "finishing"]
    assert reports[0][1] == [("prep", 3), ("page", 3), ("finish", 3)]
    # Before each chunk: it and the chunks after it, then finishing.
    assert [work for _, work in reports[1:4]] == [
        [("page", 1), ("page", 1), ("page", 1), ("finish", 3)],
        [("page", 1), ("page", 1), ("finish", 3)],
        [("page", 1), ("finish", 3)],
    ]
    assert reports[-1][1] == [("finish", 3)]


def test_a_running_job_shows_its_stage_and_time_left(client, orgs, session, monkeypatch):
    job_id = upload(client, orgs[0], "tables.pdf").json()["job"]["id"]
    seen = []
    progress = jobs.progress

    def recorded(s, job, stage, seconds_left):
        progress(s, job, stage, seconds_left)
        out = client.get(f"/v1/jobs/{job_id}", headers=auth(orgs[0])).json()
        seen.append((stage, seconds_left, out["status"], out["stage"], out["eta_s"]))

    monkeypatch.setattr(jobs, "progress", recorded)
    work_one()

    assert [s[0] for s in seen][:2] == ["preparing", "reading"] and seen[-1][0] == "finishing"
    for stage, seconds_left, status, shown_stage, eta_s in seen:
        assert (status, shown_stage) == ("running", stage)
        assert abs(eta_s - seconds_left) <= 1
    done = client.get(f"/v1/jobs/{job_id}", headers=auth(orgs[0])).json()
    assert done["status"] == "succeeded" and (done["stage"], done["eta_s"]) == (None, None)


def test_queued_jobs_wait_for_the_jobs_ahead(client, orgs, session):
    first = upload(client, orgs[0], "tables.pdf").json()
    second = upload(client, orgs[0], "digital.pdf").json()
    assert first["document"]["page_count"] == 3  # counted at upload, before the parse
    r = eta.rates(session)
    own_first = r.seconds(eta.initial_work(3, image_only=False))
    own_second = r.seconds(eta.initial_work(second["document"]["page_count"], image_only=False))

    assert (first["job"]["stage"], first["job"]["eta_s"]) == ("queued", round(own_first))
    listed = {d["id"]: d["job"] for d in client.get("/v1/documents", headers=auth(orgs[0])).json()["documents"]}
    assert listed[second["document"]["id"]]["eta_s"] == round(own_first + own_second)

    # The first starts and reports 100 s left: the second waits for those, then its own.
    claimed = jobs.claim(session, settings.lease_s, settings.max_attempts)
    assert claimed.id == first["job"]["id"]
    jobs.progress(session, claimed, "tables", 100)
    one = client.get(f"/v1/jobs/{first['job']['id']}", headers=auth(orgs[0])).json()
    two = client.get(f"/v1/jobs/{second['job']['id']}", headers=auth(orgs[0])).json()
    assert one["stage"] == "tables" and 99 <= one["eta_s"] <= 100
    assert two["stage"] == "queued" and 99 + own_second - 1 <= two["eta_s"] <= 100 + own_second + 1


def test_the_estimate_never_runs_past_the_jobs_deadline(client, orgs, session):
    job_id = upload(client, orgs[0], "tables.pdf").json()["job"]["id"]
    claimed = jobs.claim(session, settings.lease_s, settings.max_attempts)
    assert jobs.set_budget(session, claimed, 30)
    jobs.progress(session, claimed, "reading", 10_000)

    eta_s = client.get(f"/v1/jobs/{job_id}", headers=auth(orgs[0])).json()["eta_s"]
    assert 0 < eta_s <= 30
    assert session.scalar(select(Job.eta_at).where(Job.id == job_id)) is not None


def test_a_queued_parse_with_enhancement_counts_the_vlm_pass(client, orgs, session, monkeypatch):
    monkeypatch.setattr(settings, "vlm_url", "http://vlm.test")
    job = upload(client, orgs[0], "tables.pdf").json()["job"]
    assert job["eta_s"] == round(eta.rates(session).seconds(eta.initial_work(3, image_only=False, vlm=True)))


def test_waiting_for_the_model_server_is_no_kind_of_work(session, org):
    passes = [_pass("primary", 10, 40.0), _pass("vlm", 10, 20.0)]
    _finished(session, org[0], "succeeded", {"duration_s": 375.0, "processing": {
        "page_count": 10, "preparation_s": 10.0, "passes": passes, "server_wait_s": 300.0}})

    r = eta.rates(session)

    assert r.s_per_page["vlm"] == pytest.approx(2.0)
    assert r.s_per_page["finish"] == pytest.approx(0.5)
