"""Text first: a long document's text and layout are published as a preliminary result before table structure,
the slow part, is recognized; the final result then replaces it."""

import pytest
from sqlalchemy import select, text

from docintel import jobs
from docintel.db import ParseResult, engine, init_db
from docintel.parse import engine as parse_engine
from docintel.parse.engine import _table_ranges
from docintel.parse.pipeline import parse_document
from tests.conftest import auth, upload, work_one
from tests.fixtures.make_fixtures import OUT


@pytest.fixture
def text_first(monkeypatch):
    """The fixtures are a few pages long; treat them as long documents."""
    monkeypatch.setattr(parse_engine, "TEXT_FIRST_MIN_PAGES", 1)


def _parse(tmp_path, name: str) -> tuple[list, object]:
    preliminary = []
    final = parse_document(
        (OUT / name).read_bytes(), "application/pdf", tmp_path / "w", document_id="d", job_id="j",
        on_preliminary=preliminary.append,
    )
    return preliminary, final


def test_text_comes_first_then_tables(tmp_path, text_first):
    preliminary, final = _parse(tmp_path, "tables.pdf")

    assert len(preliminary) == 1
    early = preliminary[0]
    assert (early.phase, final.phase) == ("preliminary", "final")
    assert [(p.stage, p.tables) for p in early.processing.passes] == [("primary", False)]
    assert [(p.stage, p.tables) for p in final.processing.passes] == [("primary", False), ("tables", True)]
    assert 0 < final.processing.preliminary_s <= final.processing.elapsed_s

    # The same blocks, in the same places; only the tables gain their structure.
    early_blocks, final_blocks = early.result.chunks[0].blocks, final.result.chunks[0].blocks
    assert [(b.id, b.type, b.bbox) for b in early_blocks] == [(b.id, b.type, b.bbox) for b in final_blocks]
    for before, after in zip(early_blocks, final_blocks):
        if before.type == "Table":
            assert before.cells is None and after.cells
            assert before.content and not before.content.startswith("<")  # its text, readable before structure
            assert all(c.text in before.content for c in after.cells)
        else:
            assert before.content == after.content


def _content(response) -> tuple:
    """What a parse produced, without its timings."""
    return response.result.model_dump(), [p.model_dump() for p in response.pages]


@pytest.mark.parametrize("name", ["tables.pdf", "rotated_tables.pdf", "contents.pdf", "mixed.pdf", "long.pdf"])
def test_the_tables_pass_reuses_the_layout_of_the_text_pass(tmp_path, text_first, monkeypatch, name):
    restored = []
    restore = parse_engine._restore
    monkeypatch.setattr(
        parse_engine, "_restore", lambda conv_res, page, kept: (restored.append(page.page_no), restore(conv_res, page, kept))
    )
    _, reused = _parse(tmp_path / "reused", name)
    monkeypatch.setattr(parse_engine, "REUSE_LAYOUT", False)
    _, read_again = _parse(tmp_path / "read_again", name)

    tables_passes = [p for p in reused.processing.passes if p.stage == "tables"]
    if tables_passes:
        assert restored  # the table pages were not read again
    assert len(restored) == len(set(restored))
    assert _content(reused) == _content(read_again)


def test_short_documents_get_tables_in_one_pass(tmp_path):
    preliminary, final = _parse(tmp_path, "tables.pdf")  # 3 pages, below TEXT_FIRST_MIN_PAGES

    assert preliminary == []
    assert [(p.stage, p.tables) for p in final.processing.passes] == [("primary", True)]
    assert final.processing.preliminary_s is None
    assert all(b.cells for b in final.result.chunks[0].blocks if b.type == "Table")


def test_documents_without_tables_publish_no_preliminary_result(tmp_path, text_first):
    preliminary, final = _parse(tmp_path, "digital.pdf")

    assert preliminary == [] and not any(b.type == "Table" for b in final.result.chunks[0].blocks)
    assert [p.stage for p in final.processing.passes] == ["primary"]


def test_table_passes_bridge_short_gaps_of_native_pages():
    native = [True] * 10 + [False] + [True] * 9
    assert _table_ranges([1, 3, 4, 8], native, poor=set()) == [(1, 4), (8, 8)]  # gap of 1 bridged, of 3 not
    assert _table_ranges([10, 12], native, poor=set()) == [(10, 10), (12, 12)]  # page 11 is image-only
    assert _table_ranges([1, 3], native, poor={2}) == [(1, 1), (3, 3)]  # page 2 is re-run for its poor text


def test_page_images_are_written_alongside_the_conversion(tmp_path, text_first):
    preliminary, final = _parse(tmp_path, "tables.pdf")

    pages = sorted((tmp_path / "w" / "pages").iterdir())
    assert [p.name for p in pages] == [f"{n}.webp" for n in range(1, final.usage.num_pages + 1)]
    assert [(p.width, p.height) for p in preliminary[0].pages] == [(p.width, p.height) for p in final.pages]


def test_preliminary_result_is_served_while_tables_are_recognized(client, orgs, text_first, monkeypatch):
    key, _ = orgs
    doc_id = upload(client, key, "tables.pdf").json()["document"]["id"]
    seen = {}
    publish = jobs.publish_preliminary

    def publish_and_look(session, job, result, **kwargs):
        published = publish(session, job, result, **kwargs)
        # The worker is still running the tables pass: what does a client see now?
        seen["parse"] = client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()
        seen["job"] = client.get(f"/v1/jobs/{job.id}", headers=auth(key)).json()
        seen["image"] = client.get(f"/v1/parse_results/{result.id}/pages/1/image", headers=auth(key)).status_code
        return published

    monkeypatch.setattr(jobs, "publish_preliminary", publish_and_look)
    job = work_one()

    early = seen["parse"]
    assert (early["phase"], seen["job"]["status"], seen["image"]) == ("preliminary", "running", 200)
    assert all(b["cells"] is None for b in early["result"]["chunks"][0]["blocks"] if b["type"] == "Table")

    final = client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()
    assert final["phase"] == "final" and final["parse_result_id"] != early["parse_result_id"]
    assert client.get(f"/v1/jobs/{job.id}", headers=auth(key)).json()["status"] == "succeeded"
    # The preliminary result stays available by its id, unchanged.
    assert client.get(f"/v1/parse_results/{early['parse_result_id']}", headers=auth(key)).json() == early


def test_a_reparse_keeps_the_complete_result_until_its_final_one(client, orgs, session, text_first, monkeypatch):
    key, _ = orgs
    doc_id = upload(client, key, "tables.pdf").json()["document"]["id"]
    work_one()
    first = client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()
    seen = []
    publish = jobs.publish_preliminary

    def publish_and_look(*args, **kwargs):
        published = publish(*args, **kwargs)
        seen.append(client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()["parse_result_id"])
        return published

    monkeypatch.setattr(jobs, "publish_preliminary", publish_and_look)
    client.post(f"/v1/documents/{doc_id}/parse", headers=auth(key))
    work_one()

    assert seen == [first["parse_result_id"]]
    phases = session.scalars(select(ParseResult.phase).where(ParseResult.document_id == doc_id)).all()
    assert sorted(phases) == ["final", "final", "preliminary", "preliminary"]


def test_init_db_lets_an_attempt_publish_twice_on_an_older_schema(session):
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE parse_results DROP CONSTRAINT IF EXISTS uq_parse_results_job_phase"))
        conn.execute(text("ALTER TABLE parse_results ADD CONSTRAINT parse_results_job_id_key UNIQUE (job_id)"))
        conn.execute(text("ALTER TABLE parse_results ADD CONSTRAINT parse_results_storage_prefix_key UNIQUE (storage_prefix)"))

    init_db()

    with engine.connect() as conn:
        names = set(conn.scalars(text(
            "SELECT conname FROM pg_constraint WHERE conrelid = 'parse_results'::regclass"
        )))
        indexes = set(conn.scalars(text("SELECT indexname FROM pg_indexes WHERE tablename = 'parse_results'")))
    assert not names & {"parse_results_job_id_key", "parse_results_storage_prefix_key"}
    assert "uq_parse_results_job_phase" in indexes
