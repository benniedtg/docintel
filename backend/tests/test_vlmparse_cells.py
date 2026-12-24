import copy
import json
import math

import pytest

from lexer_studio.parse.sideways import _key
from lexer_studio.vlmparse import page, words
from lexer_studio.vlmparse.cells import match_cells
from lexer_studio.vlmparse.words import Word
from tests.test_vlmparse_blocks import doctored, reparse
from tests.vlmparse_data import MODELS, SCANNED, ids, native, parsed, record, recorded

ALL = recorded()
INVOICES = [(m, s, n) for m, s, n in ALL if s.startswith("invoice") and s not in SCANNED]


def tables_of(model: str, stem: str, number: int):
    return [b for b in parsed(model, stem, number).blocks if b.type == "Table"]


def filled(block):
    return [c for c in block.cells if c.text.strip()]


def inside(block_cell, native_page) -> str:
    box = (block_cell.bbox.left, block_cell.bbox.top, block_cell.bbox.left + block_cell.bbox.width,
           block_cell.bbox.top + block_cell.bbox.height)
    return " ".join(words.lines_in(native_page, box, pad=0))


@pytest.mark.parametrize(("model", "stem", "number"), INVOICES, ids=ids(INVOICES))
def test_every_cell_of_a_born_digital_invoice_table_has_a_box_holding_its_words(model, stem, number):
    for block in tables_of(model, stem, number):
        for cell in filled(block):
            assert cell.bbox is not None, cell.text
            assert _key(inside(cell, native(stem, number))) == _key(cell.text), cell.text


def test_cells_of_a_merged_header_and_a_page_turned_over_are_placed():
    for model in MODELS:
        for stem, number in (("tables", 1), ("rotated_tables", 3), ("rotated_tables", 8)):
            found = tables_of(model, stem, number)
            for block in found:
                share = sum(c.bbox is not None for c in filled(block)) / len(filled(block))
                assert share >= 0.9, (model, stem, number, share)
            if (stem, number) == ("tables", 1):
                assert any(c.col_span > 1 for b in found for c in b.cells)


def test_a_sideways_tables_cells_are_boxed_where_its_turned_text_is():
    block = tables_of("paddleocr-vl", "rotated_tables", 3)[0]
    cell = next(c for c in block.cells if c.text == "Ongoing")
    assert _key(inside(cell, native("rotated_tables", 3))).casefold() == "ongoing"
    assert block.bbox.height > block.bbox.width  # the table runs along the page


def test_a_matched_cell_takes_the_pdfs_text_and_a_table_that_agrees_is_high():
    def change(items):
        items[11]["content"] = items[11]["content"].replace("Trolley wheel set", "TROLLEY WHEEL SET")

    block = reparse(doctored("invoice_classic_s1", 1, change), "invoice_classic_s1").blocks[11]
    assert block.type == "Table" and block.confidence == "high" and block.vlm is None
    assert "Trolley wheel set" in block.content and "TROLLEY" not in block.content


def test_a_cell_that_differs_from_the_pdf_keeps_its_box_makes_the_table_low_and_keeps_the_pdfs_reading():
    def change(items):
        items[11]["content"] = items[11]["content"].replace("4,776.09", "4,778.09")

    block = reparse(doctored("invoice_classic_s1", 1, change), "invoice_classic_s1").blocks[11]
    cell = next(c for c in block.cells if c.text == "4,778.09")
    assert cell.bbox is not None
    assert block.confidence == "low" and block.granular_confidence.parse_confidence < 1
    assert block.vlm.scope == "table" and "4,776.09" in block.vlm.before and "4,778.09" not in block.vlm.before


def test_a_cell_whose_text_is_nowhere_on_the_page_has_no_box_and_the_table_is_low():
    def change(items):
        items[11]["content"] = items[11]["content"].replace("Floor marking tape", "Zzyzx quartz widget", 1)

    block = reparse(doctored("invoice_classic_s1", 1, change), "invoice_classic_s1").blocks[11]
    missing = [c for c in filled(block) if c.bbox is None]
    assert [c.text for c in missing] == ["Zzyzx quartz widget"]
    assert block.confidence == "low"


def test_matching_words_across_wrapped_lines_and_far_columns():
    def word(text, left, top, line):
        box = (left, top, left + 0.05, top + 0.02)
        return Word(text, box, 0, line, box)

    found = [word("Long", 0.1, 0.1, 0), word("note", 0.16, 0.1, 0), word("12", 0.6, 0.1, 0),
             word("wrapped", 0.1, 0.12, 1), word("34", 0.6, 0.12, 1)]
    from docling_core.types.doc import TableCell
    def cell(text, row, col):
        return TableCell(text=text, start_row_offset_idx=row, end_row_offset_idx=row + 1, start_col_offset_idx=col,
                         end_col_offset_idx=col + 1, row_span=1, col_span=1)

    reads = match_cells([cell("Long note wrapped", 0, 0), cell("12", 0, 1), cell("34", 1, 1), cell("absent", 2, 0)], found)
    assert [r.text if r else None for r in reads] == ["Long note wrapped", "12", "34", None]
    assert all(math.isclose(a, b) for a, b in zip(reads[0].box, (0.1, 0.1, 0.21, 0.14)))


def spotting_from_words(stem: str, number: int) -> dict:
    """A word_spotting reply as the model would give it for a scan of the page: the text layer's words, on the 0-1000 grid."""
    items = [
        {"bbox": [math.floor(w.box[0] * 1000), math.floor(w.box[1] * 1000), math.ceil(w.box[2] * 1000), math.ceil(w.box[3] * 1000)],
         "text": w.text}
        for w in words.words_in(native(stem, number), (0, 0, 1, 1))
    ]
    return {"finish_reason": "stop", "raw": json.dumps(items)}


def test_a_scans_cells_are_boxed_from_word_spotting_and_their_text_stays_the_models():
    rec = record("ovisocr3", "lab_report_s1", 1)
    result = page.parse_page(rec, page=1, native=None, spotting=spotting_from_words("lab_report_s1", 1))
    (block,) = [b for b in result.blocks if b.type == "Table"]
    boxed = sum(c.bbox is not None for c in filled(block)) / len(filled(block))
    assert boxed > 0.95
    assert block.granular_confidence.text_source == "ocr" and block.vlm is None
    assert [c.text for c in block.cells] == [c.text for c in tables_of("ovisocr3", "lab_report_s1", 1)[0].cells]


def test_a_scans_whole_table_spotted_as_one_entry_places_no_cell():
    for stem in ("invoice_long_s1_scan", "lab_report_s1_scan"):
        (block,) = [b for b in parsed("ovisocr3", stem, 1).blocks if b.type == "Table"]
        assert all(c.bbox is None for c in block.cells)
        assert block.confidence == "low" and block.granular_confidence.parse_confidence == 0.0


def test_cell_box_shares_report(capsys):
    """Not an assertion about the numbers: the share of non-empty table cells given a box, per model (shown with -s)."""
    with capsys.disabled():
        for model in MODELS:
            for label, scanned in (("born-digital", False), ("scanned", True)):
                cells = [
                    c for m, stem, number in recorded(model) if (stem in SCANNED) == scanned
                    for b in tables_of(m, stem, number) for c in filled(b)
                ]
                boxed = sum(c.bbox is not None for c in cells)
                print(f"\n{model} {label}: {boxed}/{len(cells)} non-empty cells with a box")
    assert cells


def test_a_failed_page_has_no_blocks():
    for rec in (doctored("invoice_classic_s1", 1, lambda items: None), copy.deepcopy(record("ovisocr3", "tables", 1))):
        rec["finish_reason"] = "length"
        result = page.parse_page(rec, page=1)
        assert result.blocks == [] and "length" in result.failed
    broken = copy.deepcopy(record("ovisocr3", "tables", 1))
    broken["raw"] = broken["raw"][:200]
    result = page.parse_page(broken, page=1)
    assert result.blocks == [] and result.failed
