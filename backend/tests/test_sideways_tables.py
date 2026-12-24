"""Tables Docling cannot read in order, as one annual report prints them (Tables B1 and B2): laid sideways on an
upright page, or on a page drawn sideways, each line stored as short glyph runs, last run first. Docling joined
those runs in stored order ("ng i o ng O"), and TableFormer read the sideways table as if upright, rows as columns.

The fixture (make_fixtures.rotated_tables) draws the same table on eight pages: an upright control, upright with
runs last first, sideways at 90, 180 and 270 degrees on an upright page, and whole pages drawn turned by 90, 270
and 180 degrees, which orientation sets upright with /Rotate.
"""

import pypdfium2 as pdfium
import pytest
from docling_core.types.doc import BoundingBox, CoordOrigin
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen.canvas import Canvas

from lexer_studio.config import settings
from lexer_studio.parse import ingest, sideways
from lexer_studio.parse.pipeline import parse_document
from lexer_studio.parse.pool import ChunkPool
from lexer_studio.parse.sideways import _page_chars, _rotate, _text
from tests.fixtures.make_fixtures import OUT, rotated_tables

UPRIGHT, RUNS_LAST_FIRST = 1, 2
TABLE_TURNED = [3, 4, 5]  # text running up, down, upside down
PAGE_TURNED = [6, 7, 8]  # /Rotate 90, 270, 180


@pytest.fixture(scope="module")
def truth():
    return rotated_tables(OUT / "rotated_tables.pdf")


@pytest.fixture(scope="module")
def parsed(truth, tmp_path_factory):
    return parse_document(
        (OUT / "rotated_tables.pdf").read_bytes(), "application/pdf", tmp_path_factory.mktemp("w"),
        document_id="d", job_id="j",
    )


def _table(response, page: int):
    tables = [b for b in response.result.chunks[0].blocks if b.type == "Table" and b.bbox.page == page]
    assert len(tables) == 1
    return tables[0]


def _cells(cells) -> dict[tuple[int, int, int, int], str]:
    """Non-empty cells by (row, col, row_span, col_span)."""
    return {(c.row, c.col, c.row_span, c.col_span): c.text for c in cells if c.text}


def _expected(truth, page: int) -> dict[tuple[int, int, int, int], str]:
    return {(c["row"], c["col"], c["row_span"], c["col_span"]): c["text"] for c in truth[page - 1]["cells"]}


@pytest.mark.parametrize("page", [RUNS_LAST_FIRST, *TABLE_TURNED, *PAGE_TURNED])
def test_tables_read_as_printed(parsed, truth, page):
    """Every value, both heading rows, the group headings over three columns each, rows and columns in place."""
    block = _table(parsed, page)
    assert _cells(block.cells) == _expected(truth, page)
    assert block.confidence == "high"


def test_the_upright_control_is_left_as_docling_reads_it(parsed, truth):
    block = _table(parsed, UPRIGHT)
    # Docling's own conventions: an en dash read as a hyphen, a line break after a hyphen as a space
    docling = {k: v.replace("–", "-").replace("Non-binary", "Non- binary") for k, v in _expected(truth, UPRIGHT).items()}
    assert _cells(block.cells) == docling
    assert block.confidence == "high"


def test_pages_turn_and_tables_are_fixed_only_where_needed(parsed, truth):
    assert [p.rotation for p in parsed.pages] == [t["rotation"] for t in truth]
    assert parsed.processing.tables_turned == len(TABLE_TURNED)
    assert parsed.processing.table_text_rebuilt == 1 + len(PAGE_TURNED)


def test_chunks_converted_in_other_processes_check_their_tables_there(parsed, tmp_path, monkeypatch):
    """Each converter process checks the tables of the chunks it converts (engine.check_tables), recognizing turned
    pages itself: the same tables as here."""
    monkeypatch.setattr(settings, "chunk_pages", 3)  # eight pages: three chunks, side by side
    pool = ChunkPool(2, warm_up=OUT / "digital.pdf")
    try:
        pool.start()
        there = parse_document((OUT / "rotated_tables.pdf").read_bytes(), "application/pdf", tmp_path,
                               document_id="d", job_id="j", pool=pool)
    finally:
        pool.close()

    def tables(response):
        return [(b.bbox.page, b.confidence, _cells(b.cells)) for b in response.result.chunks[0].blocks
                if b.type == "Table"]

    assert tables(there) == tables(parsed)
    assert (there.processing.tables_turned, there.processing.table_text_rebuilt) == (
        parsed.processing.tables_turned, parsed.processing.table_text_rebuilt)


@pytest.mark.parametrize("page", [UPRIGHT, RUNS_LAST_FIRST, *TABLE_TURNED, *PAGE_TURNED])
def test_cells_sit_where_they_are_printed(parsed, truth, page):
    """Highlights: each cell's box on the page's display, centered in the cell it was read from."""
    boxes = {(c["row"], c["col"]): c["box"] for c in truth[page - 1]["cells"]}
    cells = [c for c in _table(parsed, page).cells if c.text]
    assert len(cells) == len(boxes)
    for c in cells:
        left, top, right, bottom = boxes[(c.row, c.col)]
        x, y = c.bbox.left + c.bbox.width / 2, c.bbox.top + c.bbox.height / 2
        assert left <= x <= right and top <= y <= bottom, (c.text, (x, y), boxes[(c.row, c.col)])


def test_a_table_left_sideways_is_not_called_high_confidence(monkeypatch, tmp_path):
    """Out of time to recognize it again, the sideways table stays as Docling read it, rows as columns: layout and
    page-text scores still rate it 0.97, but its block's confidence is low."""
    src = pdfium.PdfDocument(OUT / "rotated_tables.pdf")
    one = pdfium.PdfDocument.new()
    one.import_pages(src, [TABLE_TURNED[0] - 1])
    one.save(tmp_path / "sideways.pdf")
    monkeypatch.setattr(sideways, "_turned", lambda *a: None)
    response = parse_document(
        (tmp_path / "sideways.pdf").read_bytes(), "application/pdf", tmp_path / "w", document_id="d", job_id="j"
    )
    block = _table(response, 1)
    assert response.processing.tables_turned == 0
    assert block.confidence == "low"
    assert block.granular_confidence.parse_confidence < 0.6


def test_ordinary_tables_are_left_alone(tmp_path):
    response = parse_document(
        (OUT / "tables.pdf").read_bytes(), "application/pdf", tmp_path / "w", document_id="d", job_id="j"
    )
    assert (response.processing.tables_turned, response.processing.table_text_rebuilt) == (0, 0)


def _box(l, t, r, b):  # noqa: E741
    return BoundingBox(l=l, t=t, r=r, b=b, coord_origin=CoordOrigin.TOPLEFT)


def test_text_is_read_by_position():
    word = [(_box(10 + 5 * i, 0, 14.6 + 5 * i, 10), ch) for i, ch in enumerate("Grand")]
    second = [(_box(10 + 5 * i, 10.5, 14.6 + 5 * i, 20.5), ch) for i, ch in enumerate("total")]
    assert _text(list(reversed(second + word))) == "Grand total"  # lines top to bottom, whatever the order given
    hyphen = [(_box(0, 0, 5, 10), "N"), (_box(5.2, 0, 10, 10), "o"), (_box(10.2, 0, 15, 10), "n"),
              (_box(15.2, 3, 18, 7), "-"), (_box(0, 10.5, 5, 20.5), "b"), (_box(5.2, 10.5, 10, 20.5), "y")]
    assert _text(hyphen) == "Non-by"  # a line ending in a hyphen continues the word
    spaced = [(_box(0, 0, 5, 10), "1"), (_box(5.2, 0, 10, 10), "2"), (_box(14, 0, 19, 10), "3")]
    assert _text(spaced) == "12 3"


def test_text_drawn_twice_in_place_is_read_once(tmp_path):
    c = Canvas(str(tmp_path / "overprint.pdf"), pagesize=letter)
    for dx in (0, 0.3):  # faux bold: the same word again, a fraction of a point to the right
        c.drawString(72 + dx, 700, "Total")
    c.save()
    assert _text(_page_chars(pdfium.PdfDocument(tmp_path / "overprint.pdf"), 1)[0]) == "Total"


@pytest.mark.parametrize("turn", [90, 180, 270])
def test_turning_a_box_and_back_returns_it(turn):
    box, (w, h) = _box(10, 20, 60, 30), (200, 100)
    turned_w, turned_h = (h, w) if turn in (90, 270) else (w, h)
    back = _rotate(_rotate(box, turn, w, h), (360 - turn) % 360, turned_w, turned_h)
    assert (back.l, back.t, back.r, back.b) == pytest.approx((10, 20, 60, 30))


def test_a_page_cut_from_a_spread_has_only_its_own_characters():
    """pdfium's text API ignores the crop box; the right page of a spread must not see the left page's text."""
    pdf, _ = ingest.split_spreads(pdfium.PdfDocument(OUT / "spread.pdf"))
    digital = pdfium.PdfDocument(OUT / "digital.pdf")

    for page in (1, 2):
        cut, own = _page_chars(pdf, page)[0], _page_chars(digital, page)[0]
        assert sorted(text for _, text in cut) == sorted(text for _, text in own)
        assert all(0 <= box.l and box.r <= 612 for box, _ in cut)
