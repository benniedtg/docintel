import json

import pytest

from lexer_studio.vlmparse import ovis, paddle, tables
from lexer_studio.vlmparse.page import parse_page, read_regions
from lexer_studio.vlmparse.regions import PageFailed, Region
from tests.vlmparse_data import MODELS, ids, record, recorded

CATEGORIES = {
    "abstract", "algorithm", "aside_text", "chart", "content", "display_formula", "doc_title", "figure_title", "footer",
    "footer_image", "footnote", "formula_number", "header", "header_image", "image", "inline_formula", "number",
    "paragraph_title", "reference_content", "seal", "table", "text", "vertical_text", "vision_footnote",
}
ALL = recorded()


def regions(model: str, stem: str, number: int) -> list[Region]:
    return read_regions(record(model, stem, number), number)


def texts(model: str, stem: str, number: int, *kinds: str) -> list[str]:
    return [r.text for r in regions(model, stem, number) if not kinds or r.kind in kinds]


@pytest.mark.parametrize(("model", "stem", "number"), ALL, ids=ids(ALL))
def test_every_recorded_page_reads_to_regions_inside_the_page(model, stem, number):
    found = regions(model, stem, number)
    assert found
    assert [r.order for r in found] == list(range(len(found)))
    for r in found:
        left, top, width, height = r.box
        assert 0 <= left and 0 <= top and left + width <= 1 and top + height <= 1
        assert width > 0 and height > 0
        assert r.kind in CATEGORIES
        assert r.page == number
        if r.kind == "table":
            assert r.table is not None and r.table.num_rows >= 1


def test_ovis_headings_lose_their_marks_and_give_a_level():
    record_ = {"model": "ovisocr3", "finish_reason": "stop", "raw": json.dumps([
        {"bbox": [0, 0, 500, 50], "category": "doc_title", "content": "# The Title"},
        {"bbox": [0, 60, 500, 100], "category": "paragraph_title", "content": "## One"},
        {"bbox": [0, 110, 500, 150], "category": "paragraph_title", "content": "### One point one"},
        {"bbox": [0, 160, 500, 200], "category": "paragraph_title", "content": "Bare"},
    ])}
    found = ovis.read_regions(record_, 1)
    assert [r.text for r in found] == ["The Title", "One", "One point one", "Bare"]
    assert [r.level for r in found] == [None, 1, 2, None]


def test_ovis_reads_a_fenced_reply_and_prose_around_the_array():
    items = [{"bbox": [10, 10, 200, 40], "category": "text", "content": "hello"}]
    for raw in (f"```json\n{json.dumps(items)}\n```", f"Here you go: {json.dumps(items)} done"):
        found = ovis.read_regions({"raw": raw, "finish_reason": "stop"}, 1)
        assert [r.text for r in found] == ["hello"]


def test_ovis_skips_an_item_without_a_box_and_clamps_the_rest():
    raw = json.dumps([
        {"category": "text", "content": "no box"},
        {"bbox": [900, 900, 1200, 1100], "category": "text", "content": "past the edge"},
    ])
    found = ovis.read_regions({"raw": raw, "finish_reason": "stop"}, 1)
    assert [r.text for r in found] == ["past the edge"]
    left, top, width, height = found[0].box
    assert left + width == 1 and top + height == 1


@pytest.mark.parametrize(
    "bad", [{"raw": "not json at all", "finish_reason": "stop"}, {"raw": "[]", "finish_reason": "length"},
            {"raw": '{"a": 1}', "finish_reason": "stop"}, {"raw": None, "finish_reason": "stop"}],
)
def test_ovis_reply_that_cannot_be_used_fails_the_page(bad):
    with pytest.raises(PageFailed):
        ovis.read_regions(bad, 1)
    result = parse_page({"model": "ovisocr3", **bad}, page=1)
    assert result.failed and result.blocks == []


def test_paddle_crop_cut_off_or_missing_layout_fails_the_page():
    good = record("paddleocr-vl", "invoice_classic_s1", 1)
    cut = json.loads(json.dumps(good))
    cut["crops"][3]["finish_reason"] = "length"
    assert "length" in (parse_page(cut, page=1).failed or "")
    assert parse_page({"model": "paddleocr-vl", "layout": {}}, page=1).failed
    assert parse_page({"model": "nothing-known"}, page=1).failed


def test_paddle_reading_order_rules():
    def box(label, left, top, order=None):
        return {"label": label, "coordinate": [left, top, left + 100, top + 40], "order": order}

    boxes = list(enumerate([
        box("footer", 50, 1900), box("text", 50, 300, 1), box("header", 900, 50), box("table", 50, 500),
        box("text", 50, 800, 2), box("header", 50, 55), box("table", 50, 1500),
    ]))
    order = [b["label"] + str(b["coordinate"][1]) for _, b in paddle.reading_order(boxes)]
    # headers first, left to right in a line; a table before the first ordered box below its top; footers last
    assert order == ["header55", "header50", "text300", "table500", "text800", "table1500", "footer1900"]


@pytest.mark.parametrize("model", MODELS)
def test_invoice_reads_in_order_with_its_tables_last(model):
    found = regions(model, "invoice_classic_s1", 1)
    kinds = [r.kind for r in found]
    assert kinds[-2:] == ["table", "table"]
    assert texts(model, "invoice_classic_s1", 1)[0] == "Wattle Print Ltd"
    rows = texts(model, "invoice_classic_s1", 1, "text")
    assert rows.index("Invoice No: TX41776") < rows.index("Invoice Date: 31 August 2025") < rows.index("Currency: USD")


@pytest.mark.parametrize("model", MODELS)
def test_statement_pages_read_title_then_its_table(model):
    for number, accounts in ((1, 2), (2, 3), (3, 1)):
        found = regions(model, "bank_statement_s3", number)
        tables_at = [i for i, r in enumerate(found) if r.kind == "table"]
        assert len(tables_at) == accounts
        titles = [i for i, r in enumerate(found) if r.kind == "paragraph_title"]
        for title, table in zip(titles, [t for t in tables_at if titles and t > titles[0]]):
            assert title < table
        assert found[-1].kind == "number" and found[-1].text == f"Page {number}"


@pytest.mark.parametrize("model", MODELS)
def test_merged_header_table_keeps_its_spans(model):
    table = next(r.table for r in regions(model, "tables", 1) if r.kind == "table")
    by_text = {c.text: c for c in table.table_cells if c.text in ("Region", "2025", "2026")}
    assert by_text["Region"].row_span == 2
    assert by_text["2025"].col_span == 2 and by_text["2026"].col_span == 2


@pytest.mark.parametrize(("model", "number"), [(m, n) for m in MODELS for n in (3, 8)])
def test_rotated_tables_pages_read(model, number):
    table = next(r.table for r in regions(model, "rotated_tables", number) if r.kind == "table")
    assert table.num_rows == 6 and table.num_cols >= 7
    assert {"Ongoing", "Casual"} <= {c.text for c in table.table_cells}


def test_otsl_spans_empty_cells_and_markup_inside_text():
    grid = tables.otsl_grid("<fcel>A<lcel><fcel>B<nl><fcel>C<fcel>x < y<ecel><nl><fcel>D<fcel>E<fcel>z<nl><fcel>p")
    cells = {(c.start_row_offset_idx, c.start_col_offset_idx): c for c in grid.table_cells}
    assert (grid.num_rows, grid.num_cols) == (4, 3)
    assert cells[0, 0].col_span == 2 and cells[0, 0].row_span == 1
    assert cells[1, 1].text == "x < y" and cells[1, 2].text == ""
    assert cells[2, 2].text == "z"
    assert (3, 0) in cells and cells[3, 2].text == ""  # a short last row is padded
    assert tables.otsl_grid("no cells here") is None


def test_otsl_two_dimensional_span_and_header_tokens():
    grid = tables.otsl_grid("<fcel>big<lcel><fcel>c<nl><ucel><xcel><fcel>d<nl><ched>h<rhed>r<fcel>e")
    cells = {(c.start_row_offset_idx, c.start_col_offset_idx): c for c in grid.table_cells}
    assert (cells[0, 0].row_span, cells[0, 0].col_span) == (2, 2)
    assert cells[2, 0].column_header and cells[2, 1].row_header


def test_otsl_literal_backslash_n_in_a_cell_is_a_space():
    grid = tables.otsl_grid("<fcel>Cardiology\\nOncology<nl>")
    assert grid.table_cells[0].text == "Cardiology Oncology"


def test_header_rows_are_flagged_when_the_model_flagged_none():
    grid = tables.with_header_rows(tables.otsl_grid("<fcel>Item<fcel>Qty<nl><fcel>Bolt<fcel>12<nl><fcel>Nut<fcel>7<nl>"))
    assert [c.column_header for c in grid.table_cells] == [True, True, False, False, False, False]
    merged = tables.with_header_rows(tables.otsl_grid(
        "<fcel>Region<fcel>2025<lcel><nl><ucel><fcel>Q1<fcel>Q2<nl><fcel>North<fcel>5<fcel>6<nl>"))
    assert {c.text for c in merged.table_cells if c.column_header} == {"Region", "2025", "Q1", "Q2"}
    flagged = tables.otsl_grid("<ched>A<ched>B<nl><fcel>1<fcel>2<nl>")
    assert tables.with_header_rows(flagged) is flagged


def test_a_table_without_a_rectangular_grid_keeps_its_text():
    record_ = {"model": "ovisocr3", "finish_reason": "stop", "raw": json.dumps([
        {"bbox": [0, 0, 500, 500], "category": "table", "content": "<table><tr><td>a</td></tr><tr><td>b</td><td>c</td></tr></table>"},
    ])}
    (found,) = ovis.read_regions(record_, 1)
    assert found.table is None and found.text == "a b c"


def test_ovis_word_spotting_reads_words_in_order():
    spotted = ovis.read_words({"finish_reason": "stop", "raw": json.dumps([
        {"bbox": [500, 100, 600, 120], "text": "world"}, {"bbox": [100, 100, 200, 120], "text": "hello"},
        {"bbox": [100, 300, 200, 320], "text": "next"},
    ])})
    assert [w.text for w in spotted] == ["hello", "world", "next"]
    assert ovis.read_words({"finish_reason": "length", "raw": "[]"}) == []
