"""engine.convert in chunks: how pages are planned, how a chunk stopped by its guard is converted again, and chunks
converted in a pool of processes."""

import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest
from docling.datamodel.base_models import FailureCategory

from lexer_studio.config import settings
from lexer_studio.errors import ErrorCode
from lexer_studio.parse import adapter, engine
from lexer_studio.parse.budget import Deadline
from lexer_studio.parse.pipeline import parse_document
from lexer_studio.parse.pool import ChunkPool
from tests.fixtures.make_fixtures import OUT, Recorder, _Flow


def _timeout(page: int | None):
    return SimpleNamespace(category=FailureCategory.TIMEOUT, page_no=page, error_message="Pipeline stage timeout")


def _fake(slow: frozenset[int] = frozenset(), poor: frozenset[int] = frozenset(), calls: list | None = None):
    """convert_pages without Docling: a chunk finishes its pages in order until it reaches a page in `slow`, where its
    guard stops it; the rest of the chunk is unfinished, with timeout errors. Pages in `poor` have unusable text."""

    def convert_pages(pdf_path, first, last, full_page_ocr, timeout_s):
        if calls is not None:
            calls.append((first, last, full_page_ocr))
        done, errors = [], []
        for p in range(first, last + 1):
            if p in slow:
                errors = [_timeout(q) for q in range(p, last + 1)] + [_timeout(None)]
                break
            done.append(SimpleNamespace(page_no=p))
        scores = {
            p.page_no: SimpleNamespace(parse_score=0.1 if p.page_no in poor and not full_page_ocr else 1.0)
            for p in done
        }
        return SimpleNamespace(pages=done, errors=errors, confidence=SimpleNamespace(pages=scores)), {}

    return convert_pages


def _without_docling(monkeypatch, convert_pages) -> None:
    """engine.convert with a fake convert_pages, and no table check (its results are not Docling's)."""
    monkeypatch.setattr(engine, "convert_pages", convert_pages)
    monkeypatch.setattr(engine, "check_tables", lambda run, pdf_path, deadline: None)


def _deadline(pages: int, budget_s: float | None = None) -> Deadline:
    return Deadline(pages, started=time.monotonic(), budget_s=budget_s)


def test_pages_are_cut_into_near_equal_chunks(monkeypatch):
    monkeypatch.setattr(settings, "chunk_pages", 16)
    assert engine._chunks(1, 16) == [(1, 16)]
    assert engine._chunks(1, 17) == [(1, 9), (10, 17)]
    sizes = [last - first + 1 for first, last in engine._chunks(1, 245)]
    assert (len(sizes), min(sizes), max(sizes), sum(sizes)) == (16, 15, 16, 245)


def test_image_only_pages_get_full_page_ocr_and_poor_text_is_read_again(monkeypatch):
    monkeypatch.setattr(settings, "chunk_pages", 4)
    calls = []
    _without_docling(monkeypatch, _fake(poor=frozenset({2}), calls=calls))
    runs = engine.convert(Path("doc.pdf"), [True] * 6 + [False] * 3, _deadline(9))

    assert calls == [(1, 3, False), (4, 6, False), (7, 9, True), (2, 2, True)]
    assert [r.stage for r in runs] == ["primary"] * 3 + ["ocr_fallback"]


def test_a_chunk_stopped_by_its_guard_is_converted_again_in_halves_down_to_the_page_that_stalls(monkeypatch):
    monkeypatch.setattr(settings, "chunk_pages", 16)
    _without_docling(monkeypatch, _fake(slow=frozenset({5})))
    runs = engine.convert(Path("doc.pdf"), [True] * 16, _deadline(16))

    assert [(r.first, r.last) for r in runs] == [(1, 16), (5, 10), (11, 16), (5, 7), (8, 10), (5, 5), (6, 7)]
    sources, errors = adapter._outcomes(runs, 16)
    assert set(sources) == set(range(1, 17)) - {5}
    assert list(errors) == [5] and errors[5].code == ErrorCode.TIMEOUT


def test_nothing_is_converted_again_once_the_jobs_cap_is_spent(monkeypatch):
    _without_docling(monkeypatch, _fake(slow=frozenset({5})))
    runs = engine.convert(Path("doc.pdf"), [True] * 16, _deadline(16, budget_s=0))

    assert [(r.first, r.last, r.timeout_s) for r in runs] == [(1, 16, 0)]


class _InlinePool:
    def __init__(self, convert_pages):
        self.convert_pages = convert_pages

    def submit(self, pdf_path, first, last, full_page_ocr, timeout_s, remaining_s):
        future = Future()
        result, titles = self.convert_pages(pdf_path, first, last, full_page_ocr, timeout_s)
        future.set_result((result, titles, 0.5, {}, (0, 0)))
        return future


def test_a_pool_converts_the_same_chunks_round_by_round(monkeypatch):
    monkeypatch.setattr(settings, "chunk_pages", 16)
    runs = engine.convert(Path("doc.pdf"), [True] * 16, _deadline(16), pool=_InlinePool(_fake(slow=frozenset({5}))))

    assert [(r.first, r.last) for r in runs] == [(1, 16), (5, 10), (11, 16), (5, 7), (8, 10), (5, 5), (6, 7)]
    assert {r.elapsed_s for r in runs} == {0.5}  # timed in the pool's process


def _read(response):
    return (
        response.status,
        [(b.type, b.content, b.bbox.page) for b in response.result.chunks[0].blocks],
        [(p.page, p.error) for p in response.pages],
    )


def test_chunks_converted_in_other_processes_give_the_same_response(tmp_path, monkeypatch):
    """They come back pickled, without their PDF handles."""
    monkeypatch.setattr(settings, "chunk_pages", 1)  # tables.pdf's 3 pages: 3 chunks, side by side
    data = (OUT / "tables.pdf").read_bytes()
    here = parse_document(data, "application/pdf", tmp_path / "here", document_id="d", job_id="j")
    pool = ChunkPool(2, warm_up=OUT / "digital.pdf")
    try:
        pool.start()
        there = parse_document(data, "application/pdf", tmp_path / "there", document_id="d", job_id="j", pool=pool)
    finally:
        pool.close()

    assert _read(there) == _read(here)
    assert [p.pages for p in there.processing.passes] == [[1, 1], [2, 2], [3, 3]]


PROSE = (
    "Depots open at six and close at ten. Drivers sign the vehicle log before leaving the yard, and the duty manager "
    "checks it at the end of each shift. Missing entries are followed up the next morning."
)


def _headed(path: Path, pages: list[list[tuple[str, int]]], bookmarks: bool) -> None:
    """Pages of headings, each over two paragraphs; with bookmarks, each heading also gets an outline entry at its
    depth (0 = top)."""
    flow = _Flow(Recorder(path), "Northwind Annual Report")
    for i, headings in enumerate(pages):
        if i:
            flow.new_page()
        for text, depth in headings:
            if bookmarks:
                key = f"h{i}-{text}"
                flow.r.c.bookmarkHorizontal(key, 72, flow.y + 13)
                flow.r.c.addOutlineEntry(text, key, level=depth)
            flow.heading(text)
            flow.para(PROSE)
            flow.para(PROSE)
    flow.new_page()
    flow.r.c.save()


@pytest.mark.parametrize("bookmarks", [False, True], ids=["numbering", "bookmarks"])
def test_heading_levels_are_ranked_over_the_whole_document_not_per_chunk(tmp_path, monkeypatch, bookmarks):
    """Docling ranks levels per conversion, compressed to the levels it sees: a chunk that starts after "PART I"
    would put "2." at level 1. The levels come from the numbering, or from the bookmarks when the headings have
    none."""
    if bookmarks:
        pages = [[("Part one", 0), ("Overview", 1), ("Scope", 2)], [("Terms", 2), ("Operations", 1)],
                 [("Depots", 2), ("Fleet", 2)]]
    else:
        pages = [[("PART I", 0), ("1. Overview", 1), ("1.1 Scope", 2)], [("1.2 Terms", 2), ("2. Operations", 1)],
                 [("2.1 Depots", 2), ("2.2 Fleet", 2)]]
    pdf = tmp_path / "headed.pdf"
    _headed(pdf, pages, bookmarks)
    expected = [(page, text, depth + 1) for page, headings in enumerate(pages, 1) for text, depth in headings]
    for chunk_pages in (16, 1):
        monkeypatch.setattr(settings, "chunk_pages", chunk_pages)
        response = parse_document(pdf.read_bytes(), "application/pdf", tmp_path / f"w{chunk_pages}",
                                  document_id="d", job_id="j")
        found = [(b.bbox.page, b.content, b.level) for b in response.result.chunks[0].blocks
                 if b.type == "Section Header"]
        assert found == expected, f"chunks of {chunk_pages} pages"
