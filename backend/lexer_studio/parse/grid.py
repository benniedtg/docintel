"""Rebuild a table's rows and columns from the PDF's own word positions, without a vision model.

A prototype: the pipeline does not use it yet. tools/compare_tables.py measures it against TableFormer, to
decide whether born-digital tables can skip TableFormer (seconds per table) when the rebuild checks out.

Financial tables in born-digital PDFs are mostly regular: one text line per row, numbers in aligned columns.
Rows come from words that share a line; columns from the horizontal gaps that no number crosses. Header text
spanning several number columns becomes a spanning cell. `ok` says whether the result passed checks that a
clean grid would pass; anything else should go to TableFormer.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from statistics import median

# Words on one line closer than this (times the line height) belong to the same cell. A space is ~0.25 em;
# columns in the tables measured are 1 em or more apart.
WORD_GAP_EM = 0.45
# Two numbers in a column whose right edges differ by more than this (times the line height) are not aligned.
ALIGN_EM = 0.6
# Share of a column's numbers that must line up on their right edge (numbers are right-aligned in such tables).
ALIGNED_SHARE = 0.8

_NUMBER = re.compile(r"^[(\-–−]?[$€£¥]?\s?\d[\d,.\s]*%?\)?$|^[-–—]$|^(?i:nil|n/?a)$")
_YEAR = re.compile(r"^(19|20)\d\d$")  # in a header, not a value
# Stacked header lines join only when their texts are centred within this (times the line height) of each other.
STACK_EM = 1.0


def is_number(text: str) -> bool:
    """A value such as 1,234 (5.6) - 12% n/a; a year is header text, not a value."""
    return bool(_NUMBER.match(text)) and not _YEAR.match(text)


@dataclass
class Word:
    text: str
    l: float  # noqa: E741  (points, top-left origin)
    t: float
    r: float
    b: float


@dataclass
class Cell:
    row: int
    col: int
    row_span: int
    col_span: int
    text: str


@dataclass
class Grid:
    rows: int
    cols: int
    cells: list[Cell] = field(default_factory=list)
    ok: bool = False
    reason: str = ""  # why it is not ok


@dataclass
class _Phrase:
    words: list[Word]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def l(self) -> float:  # noqa: E743
        return self.words[0].l

    @property
    def r(self) -> float:
        return self.words[-1].r

    @property
    def numeric(self) -> bool:
        return is_number(self.text)


def _lines(words: list[Word]) -> list[list[Word]]:
    """Words grouped into text lines: a word joins a line when they overlap by half the smaller height."""
    lines: list[list[Word]] = []
    bands: list[tuple[float, float]] = []
    for w in sorted(words, key=lambda w: (w.t + w.b) / 2):
        for i, (top, bottom) in enumerate(bands):
            overlap = min(bottom, w.b) - max(top, w.t)
            if overlap >= 0.5 * min(bottom - top, w.b - w.t):
                lines[i].append(w)
                bands[i] = (min(top, w.t), max(bottom, w.b))
                break
        else:
            lines.append([w])
            bands.append((w.t, w.b))
    order = sorted(range(len(lines)), key=lambda i: bands[i][0])
    return [sorted(lines[i], key=lambda w: w.l) for i in order]


def _phrases(line: list[Word], height: float) -> list[_Phrase]:
    out: list[_Phrase] = []
    for w in line:
        if out and w.l - out[-1].r <= WORD_GAP_EM * height:
            out[-1].words.append(w)
        else:
            out.append(_Phrase([w]))
    return out


def _columns(rows: list[list[_Phrase]]) -> list[tuple[float, float]]:
    """Column extents: the x-intervals covered by the phrases of rows that hold numbers, merged where they
    overlap. Header rows are left out: their text may span several columns."""
    spans = sorted((p.l, p.r) for row in rows if any(p.numeric for p in row) for p in row)
    columns: list[tuple[float, float]] = []
    for left, right in spans:
        if columns and left <= columns[-1][1]:
            columns[-1] = (columns[-1][0], max(columns[-1][1], right))
        else:
            columns.append((left, right))
    return columns


def _covered(phrase: _Phrase, columns: list[tuple[float, float]]) -> list[int]:
    """Columns the phrase overlaps; if none, the nearest one."""
    hit = [i for i, (left, right) in enumerate(columns) if phrase.l < right and phrase.r > left]
    if hit:
        return hit
    middle = (phrase.l + phrase.r) / 2
    return [min(range(len(columns)), key=lambda i: abs((columns[i][0] + columns[i][1]) / 2 - middle))]


def rebuild(words: list[Word]) -> Grid:
    """Rows and columns of the table made of `words` (those inside its region)."""
    words = [w for w in words if w.text.strip()]
    if not words:
        return Grid(0, 0, reason="no text")
    height = median(w.b - w.t for w in words)
    rows = [_phrases(line, height) for line in _lines(words)]
    columns = _columns(rows)
    if not columns:
        return Grid(len(rows), 1, [Cell(i, 0, 1, 1, " ".join(p.text for p in row)) for i, row in enumerate(rows)],
                    reason="no numbers")

    lines: list[tuple[dict[int, Cell], bool]] = []  # per text line: its cells by first column; has numbers
    centres: dict[int, float] = {}  # id(cell) -> horizontal centre of its text
    clashes = 0
    for row in rows:
        taken: dict[int, Cell] = {}
        for phrase in row:
            cols = _covered(phrase, columns)
            first = cols[0]
            if first in taken:  # two phrases in one column on one line: keep both texts
                if phrase.numeric and _NUMBER.match(taken[first].text.split(" ")[-1]):
                    clashes += 1  # two numbers in one cell: the columns are wrong
                taken[first].text += " " + phrase.text
                continue
            taken[first] = Cell(0, first, 1, len(cols), phrase.text)
            centres[id(taken[first])] = (phrase.l + phrase.r) / 2
        lines.append((taken, any(p.numeric for p in row)))

    merged = _join_wrapped(lines, lambda a, b: abs(centres[id(a)] - centres[id(b)]) <= STACK_EM * height)
    grid = Grid(len(merged), len(columns))
    for r, (cells, _) in enumerate(merged):
        for cell in cells.values():
            cell.row = r
            grid.cells.append(cell)

    body = [row for row in rows if any(p.numeric for p in row)]
    first_body = next(i for i, (_, numeric) in enumerate(merged) if numeric)
    prose = [cells for cells, numeric in merged[first_body:] if not numeric and any(c > 0 for c in cells)]
    if len(columns) < 2 or len(body) < 2:
        grid.reason = "fewer than 2 columns or number rows"
    elif prose:  # a line of text beside the labels without numbers: cells wrap over lines (a text table)
        grid.reason = "text wraps over several lines in a cell"
    elif clashes:
        grid.reason = f"{clashes} lines with two numbers in one column"
    elif (bad := _misaligned(body, columns, height)) is not None:
        grid.reason = f"numbers in column {bad + 1} are not aligned"
    else:
        grid.ok = True
    return grid


def _join_wrapped(
    lines: list[tuple[dict[int, Cell], bool]], centred: Callable[[Cell, Cell], bool]
) -> list[tuple[dict[int, Cell], bool]]:
    """Join text that wraps onto another line into one row: header lines stacked over the same columns
    (above the first line with numbers, each text centred over the one below), and a row label continued on a
    line of its own (the continuation starts in lower case; a capitalized line on its own is a section heading)."""
    first_body = next((i for i, (_, numeric) in enumerate(lines) if numeric), len(lines))
    out: list[tuple[dict[int, Cell], bool]] = []
    for i, (cells, numeric) in enumerate(lines):
        if out:
            prev, prev_numeric = out[-1]
            stacked = (
                i < first_body
                and all(c.col_span == 1 for c in [*prev.values(), *cells.values()])
                and set(prev) <= set(cells)
                and all(centred(cell, cells[col]) for col, cell in prev.items())
            )
            if stacked:
                for col, cell in prev.items():
                    cells[col].text = f"{cell.text} {cells[col].text}"
                out[-1] = (cells, numeric)
                continue
            label = cells.get(0)
            continued = (
                i >= first_body and label is not None and 0 in prev and label.text[:1].islower()
                and (set(cells) == {0} or (set(prev) == {0} and not prev_numeric))
            )
            if continued:
                joined = {**prev, **{c: cell for c, cell in cells.items() if c != 0}}
                joined[0] = Cell(0, 0, 1, prev[0].col_span, f"{prev[0].text} {label.text}")
                out[-1] = (joined, numeric or prev_numeric)
                continue
        out.append((cells, numeric))
    return out


def _misaligned(body: list[list[_Phrase]], columns: list[tuple[float, float]], height: float) -> int | None:
    """The first number column whose numbers do not share a right edge (or a left one), if any."""
    edges: dict[int, list[tuple[float, float]]] = {}
    for row in body:
        for p in row:
            if p.numeric:
                edges.setdefault(_covered(p, columns)[0], []).append((p.l, p.r))
    for col, spans in sorted(edges.items()):
        if len(spans) < 2:
            continue
        for side in (1, 0):  # right-aligned, else left-aligned
            mid = median(s[side] for s in spans)
            if sum(abs(s[side] - mid) <= ALIGN_EM * height for s in spans) >= ALIGNED_SHARE * len(spans):
                break
        else:
            return col
    return None
