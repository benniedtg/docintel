"""The tables and texts on a spreadsheet's sheet."""

import html
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from lexer_studio.errors import ErrorCode, ProcessingError
from lexer_studio.schema import TableFormat
from lexer_studio.sheets.source import Limit, RawSheet


@dataclass
class Cell:
    """A filled cell with the rows and columns of the sheet that it covers."""

    row: int
    column: int
    last_row: int
    last_column: int
    text: str

    @property
    def line(self) -> str:
        return " ".join(self.text.split())


@dataclass
class SheetTable:
    cells: list[Cell]  # by row, then column
    rows: dict[int, int]  # the place in the table of each of the sheet's rows that it has
    columns: dict[int, int]
    header_rows: int

    MAX_MERGED = 4  # Markdown can't merge cells: a table with more is written as HTML, as in any other parse

    def place(self, cell: Cell) -> tuple[int, int, int, int]:
        """The cell's row and column in the table, and how many of each it covers."""
        row, column = self.rows[cell.row], self.columns[cell.column]
        return row, column, self.rows[cell.last_row] - row + 1, self.columns[cell.last_column] - column + 1

    @property
    def width(self) -> int:
        return max(self.columns.values()) + 1

    @property
    def area(self) -> int:
        """The places in its grid, empty ones too; more when merged cells lie over each other."""
        covered = sum(height * width for *_, height, width in map(self.place, self.cells))
        return max((max(self.rows.values()) + 1) * self.width, covered)

    @property
    def format(self) -> TableFormat:
        merged = sum(height * width > 1 for *_, height, width in map(self.place, self.cells))
        return "html" if merged > self.MAX_MERGED else "markdown"

    def write(self) -> str:
        """The table as its block's text, without empty rows."""
        rows: dict[int, list[Cell]] = defaultdict(list)
        for cell in self.cells:
            rows[self.rows[cell.row]].append(cell)
        return self._markdown(rows) if self.format == "markdown" else self._html(rows)

    def _markdown(self, rows: dict[int, list[Cell]]) -> str:
        lines = []
        for cells in rows.values():
            texts = [""] * self.width
            for cell in cells:
                texts[self.columns[cell.column]] = cell.line.replace("|", "\\|")
            lines.append("| " + " | ".join(texts) + " |")
        return "\n".join([lines[0], "|" + " --- |" * self.width, *lines[1:]])

    def _html(self, rows: dict[int, list[Cell]]) -> str:
        covered = {
            (row + r, column + k)
            for row, column, height, width in map(self.place, self.cells) for r in range(height) for k in range(width)
        }
        lines = []
        for row, cells in rows.items():
            tag = "th" if row < self.header_rows else "td"
            written = {k: f"<{tag}></{tag}>" for k in range(self.width) if (row, k) not in covered}
            for cell in cells:
                _, column, height, width = self.place(cell)
                spans = (f' rowspan="{height}"' if height > 1 else "") + (f' colspan="{width}"' if width > 1 else "")
                written[column] = f"<{tag}{spans}>{html.escape(cell.line, quote=False)}</{tag}>"
            lines.append("<tr>" + "".join(text for _, text in sorted(written.items())) + "</tr>")
        return f"<table>{''.join(lines)}</table>"


class Regions:
    """Cuts a sheet into its tables and the texts beside them, in reading order. A text is given as its cell.

    A sheet is one table, but for the titles above it: rows of one filled cell each. With `subtables` it is first cut at every
    row and column that is empty from one side to the other, again and again, so that each table, and each text that stands
    apart, is found on its own.
    """

    MAX_PARTS = 500  # more are no tables: a list with an empty row after each of its rows
    MAX_TEXTS = 20  # rows of one cell: more are a list of values, not lines of text
    _AMOUNT = re.compile(r"[^\w(]*\(?[^\w(]*\d[\d.,\s]*[^\d/:-]{0,4}")
    _YEAR = re.compile(r"(?:19|20)\d\d")
    _DATE = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}.*|\d{1,2}[- ][A-Z][a-z]{2,8}[- ]\d{2,4}|[A-Z][a-z]{2,8} \d{1,2}, \d{4}")

    def __init__(self, sheet: RawSheet, subtables: bool):
        self._sheet, self._subtables = sheet, subtables
        reach = {(top, left): (bottom, right) for top, left, bottom, right in sheet.merged}
        self._cells = []
        for (row, column), text in sorted(sheet.cells.items()):
            bottom, right = reach.get((row, column), (row, column))
            self._cells.append(Cell(row, column, min(bottom, sheet.rows), min(right, sheet.columns), text))

    def __iter__(self) -> Iterator[SheetTable | Cell]:
        parts = self._cut(self._cells) if self._subtables else []
        for cells in parts if 0 < len(parts) <= self.MAX_PARTS else [self._cells]:
            if cells:
                yield from self._read(cells)

    @classmethod
    def _cut(cls, cells: list[Cell]) -> list[list[Cell]]:
        """The groups of cells that no empty row or column crosses, from the top down and then from the left."""
        found, pending = [], [cells] if cells else []
        while pending:
            group = pending.pop()
            parts = cls._split(group, "row", "last_row")
            if len(parts) == 1:
                parts = cls._split(group, "column", "last_column")
            if len(parts) == 1:
                found.append(group)
            else:
                pending += reversed(parts)
        return found

    @staticmethod
    def _split(cells: list[Cell], start: str, end: str) -> list[list[Cell]]:
        parts: list[list[Cell]] = []
        reached = 0
        for cell in sorted(cells, key=lambda c: getattr(c, start)):
            if not parts or getattr(cell, start) > reached + 1:
                parts.append([])
            parts[-1].append(cell)
            reached = max(reached, getattr(cell, end))
        return [sorted(part, key=lambda c: (c.row, c.column)) for part in parts]

    def _read(self, cells: list[Cell]) -> Iterator[SheetTable | Cell]:
        rows: dict[int, list[Cell]] = defaultdict(list)
        for cell in cells:
            rows[cell.row].append(cell)
        lines = [*rows.values()]
        titles = next((n for n, line in enumerate(lines) if len(line) > 1), len(lines))
        if titles < len(lines):  # the others may be the names of some columns: further in, and right above the next row
            first = min(cell.column for cell in cells)
            while titles and lines[titles - 1][0].column > first and lines[titles - 1][0].last_row + 1 == lines[titles][0].row:
                titles -= 1
        if titles > self.MAX_TEXTS:
            titles = 0
        for line in lines[:titles]:
            yield line[0]
        if lines[titles:]:
            yield self._table(lines[titles:])

    def _table(self, lines: list[list[Cell]]) -> SheetTable:
        headers, cells = self._headers(lines), [cell for line in lines for cell in line]
        table = SheetTable(
            cells,
            self._places({(c.row, c.last_row) for c in cells}, self._sheet.hidden_rows, lines[headers][0].row),
            self._places({(c.column, c.last_column) for c in cells}, self._sheet.hidden_columns),
            header_rows=headers,
        )
        if table.area > Limit.PLACES:
            where = f'the sheet "{self._sheet.name}"' if self._sheet.name else "the file"
            raise ProcessingError(ErrorCode.FILE_TOO_LARGE, f"The cells of {where} are too far apart to read as a table.")
        return table

    @staticmethod
    def _places(spans: set[tuple[int, int]], hidden: list[tuple[int, int]], body: int = 0) -> dict[int, int]:
        """Gives the lines in use, rows or columns, their places in the table. Empty lines between them leave one place empty,
        whatever their number, and none where the table's body begins; a hidden line shares the place before it."""
        skipped = {line for first, last in hidden for line in range(first, last + 1)}
        places: dict[int, int] = {}
        place, before = -1, None
        for first, last in sorted(spans):
            for line in range(first if before is None else max(first, before + 1), last + 1):
                if line not in skipped:
                    gap = before is not None and line != body and any(n not in skipped for n in range(before + 1, line))
                    place += 2 if gap else 1
                places[line], before = place, line
        return places

    def _headers(self, lines: list[list[Cell]]) -> int:
        """How many of the first rows name the columns: none when the first one already holds values."""
        count = 0
        while count < len(lines) - 1 and self._names(lines[count]):
            count += 1
            # Only under a name that covers several columns stand the names of each.
            if len(lines[count - 1]) > 1 and all(cell.column == cell.last_column for cell in lines[count - 1]):
                break
        return count

    def _names(self, line: list[Cell]) -> bool:
        """A row of names has no amount (a year may be one), and begins with no date and no label such as "Name:"."""
        texts = [cell.line for cell in line]
        return (
            not any(t in ("TRUE", "FALSE") or (self._AMOUNT.fullmatch(t) and not self._YEAR.fullmatch(t)) for t in texts)
            and not self._DATE.fullmatch(texts[0]) and not texts[0].endswith(":")
        )
