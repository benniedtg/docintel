"""Rows TableFormer merged, split along their text lines (rows.py)."""

from types import SimpleNamespace

from docling_core.types.doc import BoundingBox, CoordOrigin, TableCell
from docling_core.types.doc.page import BoundingRectangle, TextCell

from lexer_studio.parse.rows import split_collapsed

LINE = 20  # text lines 12 points high, 20 apart


def box(l, t, r, b) -> BoundingBox:
    return BoundingBox(l=l, t=t, r=r, b=b, coord_origin=CoordOrigin.TOPLEFT)


def text(l, line, r, words, top=100) -> TextCell:
    t = top + line * LINE
    return TextCell(rect=BoundingRectangle.from_bounding_box(box(l, t, r, t + 12)), text=words, orig=words,
                    from_ocr=True)


def cell(row, col, t, b, l, r, words="", header=False) -> TableCell:
    return TableCell(bbox=box(l, t, r, b), text=words, row_span=1, col_span=1, start_row_offset_idx=row,
                     end_row_offset_idx=row + 1, start_col_offset_idx=col, end_col_offset_idx=col + 1,
                     column_header=header)


COLUMNS = ((40, 90), (100, 300), (310, 360))


def table(cells, lines) -> SimpleNamespace:
    return SimpleNamespace(table_cells=cells, num_rows=1 + max(c.start_row_offset_idx for c in cells), num_cols=3,
                           cluster=SimpleNamespace(cells=lines))


def grid(t) -> list[list[str]]:
    out = [["" for _ in range(t.num_cols)] for _ in range(t.num_rows)]
    for c in t.table_cells:
        out[c.start_row_offset_idx][c.start_col_offset_idx] = c.text
    return out


def ledger(total_row: bool = False) -> SimpleNamespace:
    """A header row, then the body as one row of three tall cells: entry 01's description wraps onto a second line
    and its rate is printed on that line; with total_row, a row below it."""
    header = [cell(0, k, 75, 92, l, r, w, header=True) for k, ((l, r), w) in enumerate(zip(COLUMNS, ("Code", "Item", "Rate")))]
    body = [cell(1, k, 98, 178, l, r) for k, (l, r) in enumerate(COLUMNS)]
    total = [cell(2, k, 182, 196, l, r, w) for k, ((l, r), w) in enumerate(zip(COLUMNS, ("", "Total", "11%")))]
    if not total_row:
        total = []
    lines = [
        text(42, -1.2, 80, "Code"), text(102, -1.2, 140, "Item"), text(312, -1.2, 350, "Rate"),
        text(42, 0, 60, "01"), text(102, 0, 280, "Footwear with outer"),
        text(102, 1, 200, "soles of rubber"), text(312, 1, 340, "5%"),
        text(42, 2, 60, "02"), text(102, 2, 200, "Other footwear"), text(312, 2, 340, "6%"),
        text(42, 3, 60, "03"), text(102, 3, 200, "Parts"),
        text(102, 4.2, 140, "Total"), text(312, 4.2, 340, "11%"),
    ]
    return table(header + body + total, lines)


def test_a_body_merged_into_one_row_gets_a_row_per_entry():
    t = ledger()
    assert split_collapsed(t, 800) == 1
    assert grid(t) == [
        ["Code", "Item", "Rate"],
        ["01", "Footwear with outer soles of rubber", "5%"],
        ["02", "Other footwear", "6%"],
        ["03", "Parts", ""],
    ]
    assert t.num_rows == 4
    assert not any(c.column_header for c in t.table_cells if c.start_row_offset_idx > 0)


def test_a_row_with_one_wrapped_cell_is_left_alone():
    cells = [cell(0, k, 98, 178, l, r, "x") for k, (l, r) in enumerate(COLUMNS)]
    lines = [text(42, 0, 60, "01"), text(312, 0, 340, "5%")]
    lines += [text(102, n, 280, f"a long description, line {n}") for n in range(4)]
    t = table(cells, lines)
    assert split_collapsed(t, 800) == 0
    assert t.num_rows == 1 and t.table_cells == cells


def test_a_row_spanning_rows_is_left_alone():
    t = ledger()
    t.table_cells[0].end_row_offset_idx = 2  # "Code" spans the header and the body
    t.table_cells[0].row_span = 2
    assert split_collapsed(t, 800) == 0
    assert t.num_rows == 2


def test_tables_found_with_more_rows_are_left_alone():
    """A row of tall cells in a table of three rows or more is mostly a real row of wrapped text."""
    t = ledger(total_row=True)
    assert split_collapsed(t, 800) == 0
    assert t.num_rows == 3


def test_a_header_row_of_wrapped_titles_is_left_alone():
    cells = [cell(0, k, 98, 178, l, r, "x", header=True) for k, (l, r) in enumerate(COLUMNS)]
    lines = [text(l + 2, n, l + 40, w) for (l, _), words in zip(COLUMNS, (("Posted", "Speed", "Prior to", "Work"),
             ("Spacing of", "Advance", "Signs", "(A)"), ("Taper", "Length", "(Feet)", "(L)"))) for n, w in enumerate(words)]
    t = table(cells, lines)
    assert split_collapsed(t, 800) == 0


def test_cells_of_wrapped_paragraphs_are_left_alone():
    cells = [cell(0, k, 98, 178, l, r, "x") for k, (l, r) in enumerate(COLUMNS)]
    prose = ["Upon request, attend meetings of", "the council in person or remotely,", "and seek feedback from the",
             "members on the various issues"]
    lines = [text(42, 0, 60, "1.")]
    lines += [text(102, n, 290, w) for n, w in enumerate(prose)]
    lines += [text(312, n, 358, "with the members") for n in range(3)]
    t = table(cells, lines)
    assert split_collapsed(t, 800) == 0
