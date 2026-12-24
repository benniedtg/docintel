"""A table as the models write it (HTML, or OTSL) as a grid, and a grid as the block's content."""

import re

from docling_core.transforms.serializer.html import HTMLDocSerializer
from docling_core.transforms.serializer.markdown import MarkdownDocSerializer
from docling_core.types.doc import DoclingDocument, TableData
from docling_core.types.doc import TableCell as DoclingCell
from lxml import html

from lexer_studio.parse.adapter import _table_format
from lexer_studio.parse.vlm import _table_data
from lexer_studio.schema import TableFormat

_INLINE_MATH = re.compile(r"\\\((.*?)\\\)")
# Inline math that is only a superscript or subscript ($^{1,2,*}$, \\(^{\\dagger}\\)): an affiliation or footnote mark.
_MARK_MATH = re.compile(r"\$\s*([\^_][^$]*?)\s*\$|\\\(\s*([\^_].*?)\s*\\\)")
_MARK_BODY = re.compile(r"[\^_]\s*(?:\{([^{}]*)\}|(\\[A-Za-z#]+|[A-Za-z0-9*]))")
_MARK_COMMANDS = {
    "\\dagger": "\u2020", "\\ddagger": "\u2021", "\\S": "\u00a7", "\\P": "\u00b6", "\\ast": "*",
    "\\star": "\u22c6", "\\#": "#",
}
_MARK_COMMAND = re.compile(r"\\(?:[A-Za-z]+|#)")
_MARK_TEXT = re.compile(r"[A-Za-z0-9*,\s\u2020\u2021\u00a7\u00b6\u22c6#]*")
_GROUP_BRACES = re.compile(r"\{+([^{}]*)\}+")
OTSL_TOKEN = re.compile(r"<(fcel|ecel|lcel|ucel|xcel|ched|rhed|srow|nl)>")
_BREAK = re.compile(r"<br\s*/?>|</li\s*>|</p\s*>", re.IGNORECASE)
_BULLET = re.compile(r"<li\b[^>]*>", re.IGNORECASE)
# A cell that is a number, an amount or a year: what a header row does not hold.
_NUMBER = re.compile(r"[\s$€£(+-]*\d[\d,.\s]*[%)]?")
_YEAR = re.compile(r"(?:FY\s*)?(?:19|20)\d\d")  # a header's year, as opposed to an amount
MAX_HEADER_ROWS = 3


def _mark(found: re.Match) -> str:
    body = _MARK_BODY.fullmatch(found[1] or found[2])
    if body is None:
        return found[0]
    inner = _MARK_COMMAND.sub(lambda c: _MARK_COMMANDS.get(c[0], "\\"), body[1] if body[1] is not None else body[2])
    return inner if _MARK_TEXT.fullmatch(inner) else found[0]


def plain_marks(text: str) -> str:
    """Inline math that is only one superscript or subscript of marks (digits, letters, *, commas, \\dagger \\ddagger \\S
    \\P \\ast \\star \\#), how OvisOCR3 writes an affiliation or footnote mark ($^{1,2,*}$), as the characters the page
    prints. Any other math is left as written."""
    return _MARK_MATH.sub(_mark, text)


def _plain_math(text: str) -> str:
    """A cell's inline math (\\(10^{{12}}/L\\), how PaddleOCR-VL writes a unit with a power) as the text the page
    prints: no delimiters, no braces around a group."""
    return _INLINE_MATH.sub(lambda found: _GROUP_BRACES.sub(r"\1", found[1]).strip(), plain_marks(text))


def otsl_grid(markup: str) -> TableData | None:
    """OTSL (docling's table format: <fcel> a cell, <ecel> an empty one, <lcel> merged with the cell on its left,
    <ucel> with the one above, <xcel> both, <nl> ends a row) as a grid; None when it holds no cell. Cell text is
    whatever lies between tokens, so a "<" inside it does not break the parse. Short rows are padded with empty cells."""
    parts = OTSL_TOKEN.split(markup)
    rows: list[list[tuple[str, str]]] = [[]]
    for token, text in zip(parts[1::2], parts[2::2]):
        if token == "nl":
            rows.append([])
        else:
            rows[-1].append((token, _plain_math(text.replace("\\n", " ").strip())))  # the model writes a line break in a cell as \n
    if not rows[-1]:
        rows.pop()
    width = max((len(r) for r in rows), default=0)
    if not width:
        return None
    rows = [r + [("ecel", "")] * (width - len(r)) for r in rows]
    cells = []
    for r, row in enumerate(rows):
        for c, (token, text) in enumerate(row):
            if token in ("lcel", "ucel", "xcel"):
                continue
            cols = 1
            while c + cols < width and row[c + cols][0] in ("lcel", "xcel"):
                cols += 1
            span = 1
            while r + span < len(rows) and rows[r + span][c][0] in ("ucel", "xcel"):
                span += 1
            cells.append(DoclingCell(
                start_row_offset_idx=r, end_row_offset_idx=r + span, start_col_offset_idx=c, end_col_offset_idx=c + cols,
                row_span=span, col_span=cols, text=text, column_header=token == "ched", row_header=token == "rhed",
            ))
    return TableData(num_rows=len(rows), num_cols=width, table_cells=cells)


def html_grid(markup: str) -> TableData | None:
    """HTML <table> as a grid (parse/vlm.py's reader); None when it is not one rectangular table. A line break or the
    end of a list item or paragraph is a space, and a list item starts with the bullet the page prints for it, so a
    cell's items stay apart (<ul> items would otherwise run together)."""
    data = _table_data(_BREAK.sub(" ", _BULLET.sub(" \u2022 ", markup)))
    if data is not None:
        data = data.model_copy(update={"table_cells": [c.model_copy(update={"text": plain_marks(c.text)}) for c in data.table_cells]})
    return data


def plain_text(markup: str) -> str:
    """The text of markup (HTML or OTSL), where no grid could be read from it."""
    try:
        text = html.fromstring(OTSL_TOKEN.sub(" ", markup).replace("<", " <")).text_content()
    except Exception:  # lxml raises several kinds on empty or odd input
        text = OTSL_TOKEN.sub(" ", markup)
    return " ".join(text.split())


def _numeric(text: str) -> bool:
    return bool(_NUMBER.fullmatch(text))


def _group_row(data: TableData, row: int) -> bool:
    """One cell with text starts in the row, whatever the columns it spans: the name of a group of the rows below."""
    return sum(1 for c in data.table_cells if c.start_row_offset_idx == row and c.text.strip()) <= 1


def _data_number(text: str) -> bool:
    """A number or an amount that is not a year: what a header row does not hold (a year is a column's name)."""
    return _numeric(text) and not _YEAR.fullmatch(text.strip())


def with_header_rows(data: TableData) -> TableData:
    """The grid with its column header rows flagged, when the model flagged none (HTML without <th>, OTSL without
    <ched>), as the parser flags them: the rows above the first one holding a number that is not a year, at most
    MAX_HEADER_ROWS, else one row; none when the first row holds such a number (a totals box, a table's continuation
    on the next page); never past a group row (one cell with text: "Full Blood Count" over its tests), which is data;
    never fewer than the first row's tallest merged cell covers. Retrieval names a table's columns from these rows,
    and the list extraction reads the rows below them."""
    if any(c.column_header or c.row_header for c in data.table_cells) or data.num_rows < 2:
        return data
    first = [c for c in data.table_cells if c.start_row_offset_idx == 0]
    numbered = [r for r in range(data.num_rows) if any(_data_number(c.text) for c in data.table_cells if c.start_row_offset_idx == r)]
    rows = numbered[0] if numbered else 1  # no number anywhere: nothing tells the header from the data but row 0
    if rows and not 1 <= rows <= MAX_HEADER_ROWS:
        rows = 1
    rows = next((r for r in range(1, rows) if _group_row(data, r)), rows)
    if rows:
        rows = max(rows, max(c.end_row_offset_idx for c in first))
    rows = min(rows, data.num_rows - 1)
    cells = [c.model_copy(update={"column_header": c.start_row_offset_idx < rows}) for c in data.table_cells]
    return TableData(num_rows=data.num_rows, num_cols=data.num_cols, table_cells=cells)


def with_split_group_rows(data: TableData) -> TableData:
    """A group row a model wrote as one cell merged across the table ("Full Blood Count" over its tests) as a cell of
    its first column, the way the parser has it: the list extraction takes a row for a group row when its other
    columns are empty, and a merged cell fills them all."""
    headers = {c.start_row_offset_idx for c in data.table_cells if c.column_header}
    cells = [
        c.model_copy(update={"end_col_offset_idx": c.start_col_offset_idx + 1, "col_span": 1})
        if c.start_row_offset_idx and c.start_row_offset_idx not in headers and c.col_span > 1 and c.row_span == 1 and c.text.strip()
        and sum(1 for o in data.table_cells if o.start_row_offset_idx == c.start_row_offset_idx and o.text.strip()) == 1
        else c
        for c in data.table_cells
    ]
    return TableData(num_rows=data.num_rows, num_cols=data.num_cols, table_cells=cells)


def serialize(data: TableData) -> tuple[str, TableFormat]:
    """The table's block content and its format, by the parser's rule (adapter._table_format)."""
    doc = DoclingDocument(name="vlm-table")
    table = doc.add_table(data)
    format_ = _table_format(table)
    serializer = MarkdownDocSerializer(doc=doc) if format_ == "markdown" else HTMLDocSerializer(doc=doc)
    return serializer.serialize(item=table).text, format_
