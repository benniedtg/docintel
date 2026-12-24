"""The two adapter faults B3 found (docs/m4-plan.md, Part B), on the recorded replies:

1. PaddleOCR-VL's layout model boxes only part of some pages (a form's title but not its fields, a page's header), and
   the adapter dropped every word outside a box: such text now comes back from the text layer (or a scan's OCR words).
2. Table cells that did not read as the parser's: group rows flagged as header rows, a totals box or a continued table's
   first row taken for a header, <ul> items run together, a unit written as math, words run together in the text
   layer's words.
"""

import copy
import json
from collections import Counter

import pytest
from docling_core.types.doc import TableData
from docling_core.types.doc import TableCell as DoclingCell

from lexer_studio.retrieval.chunking import _Table
from lexer_studio.vlmparse import page, tables
from lexer_studio.vlmparse.agree import agreement, spaced
from tests.vlmparse_data import MODELS, ids, native, parsed, pdf, record, recorded, spotting

PADDLE, OVIS = "paddleocr-vl", "ovisocr3"
NATIVE = [(m, s, n) for m, s, n in recorded() if native(s, n) is not None]
# Pages whose text layer reads out of order or overprinted (the fixture draws two lines on top of each other); a count
# of characters is still right for them, so they stay in the check.


def letters(text: str) -> Counter:
    return Counter(c for c in text.lower() if c.isalnum())


def blocks_text(blocks) -> str:
    return " ".join(
        [b.content for b in blocks] + [c.text for b in blocks for c in b.cells or []]
    )


def table_of(model: str, stem: str, number: int = 1, which: int = 0):
    return [b for b in parsed(model, stem, number).blocks if b.type == "Table"][which]


# --- 1. text outside the model's regions ------------------------------------------------------------------------


@pytest.mark.parametrize(("model", "stem", "number"), NATIVE, ids=ids(NATIVE))
def test_every_character_of_a_born_digital_page_is_in_some_block(model, stem, number):
    """The page's own characters, counted: nothing the page prints is left out of the parse, whatever the layout
    model boxed (a region the model read twice is not counted twice either: blocks may only hold more)."""
    text = pdf(stem)[number - 1].get_textpage().get_text_range()
    missing = letters(text) - letters(blocks_text(parsed(model, stem, number).blocks))
    assert not missing, dict(missing)


@pytest.mark.parametrize("stem", ["registration_form_s3", "registration_form_s8"])
def test_a_form_the_layout_model_did_not_box_is_read_from_the_text_layer(stem):
    """The layout model boxed only the form's title; the fields are the text layer's words, in lines."""
    blocks = parsed(PADDLE, stem, 1).blocks
    assert len(record(PADDLE, stem, 1)["crops"]) == 1  # the layout model's one box: the title
    texts = [b.content for b in blocks]
    assert texts[0] == "Membership Registration"
    assert any(t.startswith("Full name ") for t in texts) and any(t.startswith("Membership number MBR-") for t in texts)
    loose = [b for b in blocks if b.content != "Membership Registration"]
    assert len(loose) >= 10
    for b in loose:
        assert b.type == "Text" and b.confidence == "high"
        assert b.granular_confidence.text_source == "native" and b.granular_confidence.parse_confidence is None
        assert b.granular_confidence.weakest_source == "layout" and b.vlm is None
    tops = [b.bbox.top for b in blocks]
    assert tops == sorted(tops)  # reading order: top to bottom


def test_loose_text_keeps_the_pages_exact_characters_and_boxes():
    blocks = parsed(PADDLE, "invoice_split_s1", 1).blocks
    block = next(b for b in blocks if b.content.startswith("Cobalt Ridge Hydraulics"))
    assert block.content.splitlines()[:2] == ["Cobalt Ridge Hydraulics & Sons Pty Ltd", "157 Linden Parade"]
    assert 0.03 < block.bbox.top < 0.06 and block.bbox.height > 0.05  # the name down to the ABN line
    assert block.bbox.left < 0.2 and block.bbox.page == 1


def test_a_scans_loose_text_comes_from_its_ocr_words_and_stays_low():
    """PaddleOCR-VL's layout missed lines of the scan; the words are a word-spotting reply's (the pipeline passes the
    OCR's), so the text is one reading only."""
    stem = "annual_report_cover_s1_scan"
    rec = record(PADDLE, stem, 1)
    bare = page.parse_page(rec, page=1)
    found = page.parse_page(rec, page=1, spotting=spotting(OVIS, stem, 1))
    names = " ".join(b.content for b in found.blocks)
    assert "Fenwick Glassworks Group" not in " ".join(b.content for b in bare.blocks)
    assert "Fenwick Glassworks Group" in names and "Registered office" in names and "Chair Odette" in names
    added = [b for b in found.blocks if b not in bare.blocks and b.granular_confidence.weakest_source == "layout"
             and b.granular_confidence.parse_confidence is None]
    assert added and all(b.confidence == "low" and b.granular_confidence.text_source == "ocr" for b in added)


def test_a_region_the_model_left_empty_gives_its_words_back():
    rec = copy.deepcopy(record(OVIS, "invoice_classic_s1", 1))
    items = json.loads(rec["raw"])
    gone = items[4]["content"]
    items[4]["content"] = ""
    rec["raw"] = json.dumps(items)
    blocks = page.parse_page(rec, page=1, native=native("invoice_classic_s1", 1)).blocks
    assert any(b.content == gone for b in blocks)


@pytest.mark.parametrize("stem", sorted({s for m, s, n in NATIVE if m == OVIS}))
def test_text_the_model_read_is_not_added_a_second_time(stem):
    """OvisOCR3 boxes every line of these pages: no block is a loose one."""
    for number in sorted({n for m, s, n in NATIVE if m == OVIS and s == stem}):
        for b in parsed(OVIS, stem, number).blocks:
            assert not (b.granular_confidence.weakest_source == "layout" and b.granular_confidence.parse_confidence is None)


# --- spaces: the text layer's words run together where letters are set close -------------------------------------


def test_spaces_do_not_decide_whether_two_readings_agree_and_each_readings_breaks_are_kept():
    assert agreement("Invoicenumber INV-67369", "Invoice numberINV-67369") == 1.0
    assert spaced("Invoicenumber INV-67369", "Invoice numberINV-67369") == "Invoice number INV-67369"
    assert spaced("Date ofbirth", "Date of birth") == "Date of birth"
    assert spaced("Total $5", "Totl $5") == "Total $5"  # not the same characters: the PDF's text, as it is


@pytest.mark.parametrize("model", MODELS)
def test_a_cell_of_a_label_and_its_value_on_two_lines_is_read_twice_with_its_space(model):
    """invoice_compact_s9: the text layer's words are 'Invoicenumber', and PaddleOCR-VL wrote 'numberINV-67369'; the
    cell is neither (the copy errors of B3's Paddle fields run came from such cells)."""
    block = table_of(model, "invoice_compact_s9")
    assert [c.text for c in block.cells][:3] == ["Invoice number INV-67369", "Invoice date 26/08/2026", "Due date 09/09/2026"]
    assert block.confidence == "high" and block.granular_confidence.parse_confidence == 1.0


# --- 2. tables as the parser's cells --------------------------------------------------------------------------


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("stem", ["lab_report_s1", "lab_report_s4", "lab_report_s5"])
def test_a_group_row_is_data_and_the_header_is_the_first_row(model, stem):
    """Today's parser: 5 columns named by row 0, 'Full Blood Count' a row of its own below."""
    block = table_of(model, stem)
    grid = _Table.of(block)
    assert grid.header_rows == 1
    assert grid.names == ["Test", "Result", "Units", "Reference range", "Flag"]
    group = [c for c in block.cells if c.text == "Full Blood Count"]
    assert group and group[0].row == 1 and not group[0].is_column_header
    assert not any(c.is_column_header for c in block.cells if c.row == 1)


@pytest.mark.parametrize("model", MODELS)
def test_a_scanned_lab_report_has_the_same_header(model):
    block = table_of(model, "lab_report_s1_scan")
    assert _Table.of(block).header_rows == 1 and not any(c.is_column_header for c in block.cells if c.row > 0)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(("stem", "number", "which"), [("invoice_classic_s1", 1, 1), ("purchase_order_s1", 1, 1)])
def test_a_totals_box_has_no_header(model, stem, number, which):
    if (model, stem, number) not in recorded(model):
        pytest.skip("not recorded for this model")
    block = table_of(model, stem, number, which)
    assert block.cells[0].text.startswith("Subtotal")
    assert _Table.of(block).header_rows == 0 and not any(c.is_column_header for c in block.cells)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(("stem", "number"), [("invoice_long_s4", 2), ("invoice_long_s10", 2)])
def test_a_tables_continuation_on_the_next_page_has_no_header_row(model, stem, number):
    """Its first row is a line item (it holds numbers), not column names."""
    block = table_of(model, stem, number)
    assert _Table.of(block).header_rows == 0 and not any(c.is_column_header for c in block.cells)


@pytest.mark.parametrize("model", MODELS)
def test_a_tables_own_header_is_still_found(model):
    assert _Table.of(table_of(model, "invoice_long_s4", 1)).names == ["Description", "Qty", "Unit price", "Amount"]
    assert _Table.of(table_of(model, "provider_directory_s4")).names == ["Provider", "Phone", "Address", "Specialties"]


@pytest.mark.parametrize("model", MODELS)
def test_list_items_in_a_cell_keep_the_bullets_the_page_prints(model):
    """OvisOCR3 writes <ul><li>; the cells' text ran together ('OncologyRespiratory Medicine'). Today's parser gives the
    text layer's: bullets and spaces, which the extractor splits on."""
    block = table_of(model, "provider_directory_s4")
    cell = next(c for c in block.cells if c.row == 1 and c.col == 3)
    assert cell.text == "• Oncology • Respiratory Medicine • Ophthalmology • Paediatrics"


def test_math_in_a_cell_is_the_text_the_page_prints():
    """PaddleOCR-VL writes the unit 10^12/L as inline math."""
    block = table_of(PADDLE, "lab_report_s1")
    assert any(c.text == "10^12/L" for c in block.cells)
    assert not any("\\(" in c.text or "{{" in c.text for c in block.cells)


# --- the grid rules on small tables ---------------------------------------------------------------------------


def grid(rows: list[list[str]], spans: dict[tuple[int, int], int] | None = None) -> TableData:
    """rows of cell texts; spans: (row, col) -> columns the cell spans (the cells it covers are left out of `rows`)."""
    spans = spans or {}
    cells = []
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            if text is None:
                continue
            width = spans.get((r, c), 1)
            cells.append(DoclingCell(
                start_row_offset_idx=r, end_row_offset_idx=r + 1, start_col_offset_idx=c, end_col_offset_idx=c + width,
                row_span=1, col_span=width, text=text, column_header=False, row_header=False,
            ))
    return TableData(num_rows=len(rows), num_cols=len(rows[0]), table_cells=cells)


def headers(data: TableData) -> list[int]:
    return sorted({c.start_row_offset_idx for c in tables.with_header_rows(data).table_cells if c.column_header})


def test_header_rows_stop_at_a_group_row_that_spans_the_table():
    data = grid([["Test", "Result", "Units"], ["Full Blood Count", None, None], ["Haemoglobin", "139", "g/L"]], {(1, 0): 3})
    assert headers(data) == [0]


def test_header_rows_stop_at_a_group_row_of_empty_cells():
    data = grid([["Test", "Result", "Units"], ["Liver Function", "", ""], ["Albumin", "40", "g/L"]])
    assert headers(data) == [0]


def test_a_two_row_header_with_more_than_one_cell_in_its_second_row_stays_two_rows():
    data = grid([["Region", "2025", None, "Total"], ["", "Q1", "Q2", ""], ["North", "5", "6", "11"]], {(0, 1): 2})
    assert headers(data) == [0, 1]


def test_a_first_row_of_amounts_is_not_a_header_but_a_row_of_years_is():
    assert headers(grid([["Subtotal", "$1,500.00"], ["GST", "$150.00"]])) == []
    assert headers(grid([["Item", "2024", "2025"], ["Sales", "10", "12"]])) == [0]
    assert headers(grid([["Cable tie pack", "44", "4.06"], ["Safety vest", "12", "31.84"]])) == []


def test_a_table_without_numbers_has_one_header_row_however_short():
    assert headers(grid([["Name", "Role"], ["Ann", "Chair"], ["Bob", "Auditor"]])) == [0]
    assert headers(grid([["Name", "Role"], ["Ann", "Chair"], ["Bob", "Auditor"], ["Cy", "CFO"], ["Di", "CEO"]])) == [0]


def test_flagged_headers_are_left_as_the_model_flagged_them():
    flagged = tables.otsl_grid("<ched>A<ched>B<nl><fcel>1<fcel>2<nl>")
    assert tables.with_header_rows(flagged) is flagged


def test_html_list_items_and_line_breaks_are_separated_in_a_cell():
    data = tables.html_grid(
        "<table><tr><td>Name</td><td>Specialties</td></tr>"
        "<tr><td>Dr A</td><td><ul><li>One</li><li>Two words</li></ul></td></tr>"
        "<tr><td>Dr B</td><td>Cardiology<br>Oncology</td></tr></table>"
    )
    assert [c.text for c in data.table_cells if c.start_col_offset_idx == 1] == [
        "Specialties", "• One • Two words", "Cardiology Oncology"
    ]


def test_inline_math_in_otsl_is_plain_text():
    data = tables.otsl_grid(r"<fcel>Units<nl><fcel>\(10^{{12}}/L\)<nl><fcel>\(\mu\)mol<nl>")
    assert [c.text for c in data.table_cells] == ["Units", "10^12/L", r"\mu" + "mol"]


@pytest.mark.parametrize("stem", ["lab_report_s1", "lab_report_s2", "lab_report_s4", "lab_report_s5"])
def test_a_group_row_the_model_merged_across_the_table_is_a_cell_of_the_first_column(stem):
    """PaddleOCR-VL writes 'Full Blood Count' as one cell over all five columns; the list extraction takes a row for a
    group row when its other columns are empty, and a merged cell filled them all (panels read 1 of 4)."""
    if (PADDLE, stem, 1) not in recorded(PADDLE):
        pytest.skip("not recorded")
    block = table_of(PADDLE, stem)
    groups = [c for c in block.cells if c.row > 0 and c.text and not any(o.row == c.row and o.col != c.col and o.text for o in block.cells)]
    assert groups and all(c.col == 0 and c.col_span == 1 for c in groups)
    grid_ = _Table.of(block)
    assert [grid_.text_of(i) for i in grid_.grid[1][1:]] == [""] * 4  # no cell fills the other columns


def test_only_a_single_merged_cell_in_a_body_row_is_split():
    data = grid([["Test", "Result", "Units"], ["Liver", None, None], ["Total", "", "5"], ["Notes", None, None]], {(1, 0): 3, (3, 0): 3})
    out = tables.with_split_group_rows(tables.with_header_rows(data))
    assert [(c.text, c.col_span) for c in out.table_cells if c.start_row_offset_idx in (1, 3)] == [("Liver", 1), ("Notes", 1)]
    header = grid([["Lab results", None, None], ["Test", "Result", "Units"], ["Albumin", "40", "g/L"]], {(0, 0): 3})
    flagged = tables.with_split_group_rows(tables.with_header_rows(header))
    assert next(c for c in flagged.table_cells if c.text == "Lab results").col_span == 3  # a title above the header stays
