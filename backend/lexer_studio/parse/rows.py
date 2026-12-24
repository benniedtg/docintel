"""Table rows that TableFormer merged. A table ruled between its columns but not between its rows sometimes comes
back with each column as one tall cell: the whole body is one row (RD-TableBench dev: about 20 of 492 tables, with
1 or 2 rows found where the reference has 9 to 51). Such a row is split again along its text lines. Each line where
the row's first column holding several lines starts an entry begins a new row; a line with no text in that column
(wrapped text, a value printed on an entry's last line) stays in the row above it.

Only tables found with MAX_ROWS rows or fewer are split: in a table found with more, a row of several tall cells is
mostly a real row of wrapped text, ruled off from the next (splitting those cost more on RD-TableBench dev than the
merged ones gained).

Header rows are left alone (a wrapped header is one row), and so are rows whose first such column is prose (cells
of wrapped paragraphs, figures.prose_share): their lines are not entries."""

from docling_core.types.doc import BoundingBox, CoordOrigin, TableCell

from lexer_studio.parse.figures import PROSE_SHARE, prose_share, text_rows

# A row is split only when it holds MIN_LINES text lines or more, MIN_TALL of its cells hold MIN_ENTRIES lines or
# more each (a header row with one wrapped cell is left alone), and its first such column starts MIN_ENTRIES entries.
MIN_LINES = 4
MIN_TALL = 2
MIN_ENTRIES = 3
MAX_ROWS = 2


def split_collapsed(table, page_height: float) -> int:
    """Splits the merged rows of a predicted table (docling's Table: table_cells, num_rows, cluster.cells), in place.
    Returns how many rows were split."""
    if table.num_rows > MAX_ROWS:
        return 0
    split = 0
    for row in reversed(range(table.num_rows)):  # bottom up: rows below a split are renumbered, those above are not
        cells = [c for c in table.table_cells if c.start_row_offset_idx <= row < c.end_row_offset_idx]
        if not cells or any(c.end_row_offset_idx - c.start_row_offset_idx > 1 or c.column_header for c in cells):
            continue
        new = _split(sorted(cells, key=lambda c: c.start_col_offset_idx), table.cluster.cells, page_height)
        if new is None:
            continue
        added = max(c.end_row_offset_idx for c in new) - row - 1
        kept = []
        for c in table.table_cells:
            if c.start_row_offset_idx > row:
                c.start_row_offset_idx += added
                c.end_row_offset_idx += added
            if c.start_row_offset_idx != row:
                kept.append(c)
        table.table_cells = kept + new
        table.num_rows += added
        split += 1
    return split


def _split(cells: list[TableCell], text: list, page_height: float) -> list[TableCell] | None:
    """The row's cells, one row per entry, or None when the row does not look merged."""
    boxes: list[tuple[float, float, float, float, int, int]] = []  # l, t, r, b, cell, text index
    for i, t in enumerate(text):
        if not t.text.strip():
            continue
        b = t.rect.to_bounding_box().to_top_left_origin(page_height)
        x, y = (b.l + b.r) / 2, (b.t + b.b) / 2
        for k, c in enumerate(cells):
            box = c.bbox.to_top_left_origin(page_height) if c.bbox is not None else None
            if box is not None and box.l <= x <= box.r and box.t <= y <= box.b:
                boxes.append((b.l, b.t, b.r, b.b, k, i))
                break
    lines = text_rows(boxes)
    if len(lines) < MIN_LINES:
        return None
    line_of = {box[5]: n for n, line in enumerate(lines) for box in line}
    held = [sorted({line_of[b[5]] for b in boxes if b[4] == k}) for k in range(len(cells))]
    tall = [k for k, held_lines in enumerate(held) if len(held_lines) >= MIN_ENTRIES]
    if len(tall) < MIN_TALL:
        return None
    anchor = tall[0]  # the first column holding several lines: each of its lines starts an entry
    if prose_share([(b[:4], text[b[5]].text.strip()) for b in boxes if b[4] == anchor]) >= PROSE_SHARE:
        return None
    starts = held[anchor]
    starts = [0, *starts[1:]]  # lines above its first entry belong to the first row
    row = cells[0].start_row_offset_idx
    out = []
    for s, first in enumerate(starts):
        last = starts[s + 1] if s + 1 < len(starts) else len(lines)
        for k, c in enumerate(cells):
            mine = sorted((b for b in boxes if b[4] == k and first <= line_of[b[5]] < last),
                          key=lambda b: (line_of[b[5]], b[0]))
            if not mine:
                continue
            out.append(TableCell(
                bbox=BoundingBox(l=min(b[0] for b in mine), t=min(b[1] for b in mine), r=max(b[2] for b in mine),
                                 b=max(b[3] for b in mine), coord_origin=CoordOrigin.TOPLEFT),
                text=" ".join(text[b[5]].text.strip() for b in mine),
                row_span=1, col_span=c.col_span,
                start_row_offset_idx=row + s, end_row_offset_idx=row + s + 1,
                start_col_offset_idx=c.start_col_offset_idx, end_col_offset_idx=c.end_col_offset_idx,
                column_header=c.column_header and s == 0, row_header=c.row_header, row_section=c.row_section,
            ))
    return out
