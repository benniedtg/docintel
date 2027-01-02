"""A parse's tables as sheets: one per table, and one for a table that goes on over several pages."""

import re

from pydantic import BaseModel

from lexer_studio.schema import Block, ParseResponse
from lexer_studio.sheets.looks import Looks, SheetCell
from lexer_studio.sheets.names import SheetNames
from lexer_studio.sheets.plain import PlainText


class Part(BaseModel):
    """One table block of a sheet."""

    block_id: str
    page: int
    row: int  # the sheet's row where its rows begin


class Sheet(BaseModel):
    name: str
    parts: list[Part]
    cells: list[SheetCell]  # rows counted over the whole sheet; a box is on its own part's page


class Spreadsheet(BaseModel):
    """GET /v1/parse_results/{id}/spreadsheet."""

    sheets: list[Sheet]


class SheetBook:
    """The sheets of a parse result, in reading order, named after their page and the table's caption, else the heading above;
    those of a workbook keep its sheets' names.

    A table goes on over the page only when nothing stands between its parts and the next page repeats its header rows. That
    is stricter than extraction's joining (extract/tables.py), which finds list items and may look further: here a wrong join
    would mix two tables in one sheet, while a missed one only gives a sheet more.
    """

    MIN_COLUMNS = 2  # a table of one column is a boxed text or a list of contents
    # "Table 3. Yields by soil", "Tabelle 2 Kosten", and not "Table 3 shows the yields".
    _CAPTION = re.compile(r"\W*(?:(?i:tab)\w*\.?|表)\s*\(?[A-Z]?[0-9IVX]+(?:[.\-][0-9]+)*(?:\)?[.:)|–—-]|\s*$|\s+[^a-z\s])")
    _BESIDE = 0.05  # of the page's height: a caption stands no further from its table
    _WORD = re.compile(r"[^\W_]+")
    _TOTAL = re.compile(r"(sub ?|grand |net )?total|closing balance|balance due|amount due")

    def __init__(self, response: ParseResponse):
        pages: dict[int, list[Block]] = {}
        for chunk in response.result.chunks:
            for block in chunk.blocks:
                if block.type not in ("Header", "Footer"):
                    pages.setdefault(block.bbox.page, []).append(block)
        names, self._plain = SheetNames(), PlainText()
        workbook = {page.page for page in response.pages if page.sheet}
        self.sheets: list[Sheet] = []
        for page, blocks in sorted(pages.items()):
            heading, captions = "Table", self._captions(blocks)
            before = pages.get(page - 1, [None])[-1]
            for n, block in enumerate(blocks):
                if block.type in ("Title", "Section Header"):
                    heading = block.content
                if not self.is_table(block):
                    continue
                repeated = self._repeated(before, block) if n == 0 else 0
                if not repeated:
                    name = heading if page in workbook else f"p{page} {self._plain.read(captions.get(block.id, heading))}"
                    self.sheets.append(Sheet(name=names.add(name), parts=[], cells=[]))
                self._add(self.sheets[-1], block, repeated)
        for sheet in self.sheets:
            Looks.spans(sheet.cells)
            Looks.align(sheet.cells)

    @classmethod
    def is_table(cls, block: Block) -> bool:
        return block.type == "Table" and bool(block.cells) and cls._size(block)[1] >= cls.MIN_COLUMNS

    @classmethod
    def count(cls, response: ParseResponse) -> int:
        """The tables that have a place in a sheet."""
        return sum(cls.is_table(block) for chunk in response.result.chunks for block in chunk.blocks)

    @staticmethod
    def _size(block: Block) -> tuple[int, int]:
        return max(c.row + c.row_span for c in block.cells), max(c.col + c.col_span for c in block.cells)

    @classmethod
    def _captions(cls, blocks: list[Block]) -> dict[str, str]:
        """The captions of a page's tables, by the table's id: each goes to the table under it, else to the one above."""
        found = {}
        for caption in blocks:
            if caption.type == "Table" or not cls._CAPTION.match(caption.content):
                continue
            box, near = caption.bbox, []
            for table in filter(cls.is_table, blocks):
                t = table.bbox
                if t.left < box.left + box.width and box.left < t.left + t.width:
                    under = t.top + t.height / 2 > box.top + box.height / 2
                    gap = t.top - box.top - box.height if under else box.top - t.top - t.height
                    if gap <= cls._BESIDE:
                        near.append((not under, gap, table.id))
            if near:
                found.setdefault(min(near)[2], caption.content)
        return found

    def _add(self, sheet: Sheet, block: Block, repeated: int) -> None:
        """Puts the block's rows under the sheet's, without its `repeated` header rows."""
        first, indents = max((c.row + c.row_span for c in sheet.cells), default=0), Looks.indents(block)
        sheet.parts.append(Part(block_id=block.id, page=block.bbox.page, row=first))
        sheet.cells += [
            SheetCell(**dict(c) | {
                "row": first + c.row - repeated, "text": self._plain.read(c.text), "indent": 0 if c.col else indents.get(c.row, 0),
            })
            for c in block.cells if c.row >= repeated
        ]

    @classmethod
    def _repeated(cls, before: Block | None, block: Block) -> int:
        """How many header rows of the table at the end of the page before `block` opens with; 0: it is another table."""
        if before is None or not cls.is_table(before) or cls._size(before)[1] != cls._size(block)[1]:
            return 0
        above, here = cls._rows(before), cls._rows(block)
        if cls._ends(above):
            return 0
        # The first row, and those under it that the parse marked as header rows: any other may be a row of data that the
        # first page has too.
        headers = 1
        while all(c.is_column_header for c in block.cells if c.row == headers) and headers < len(here):
            headers += 1
        n = 0
        while n < min(headers, len(above)) and above[n] == here[n]:
            n += 1
        named = any(any(ch.isalpha() for ch in text) for row in here[:n] for *_, text in row)  # not only years
        whole = all(c.row + c.row_span <= n for c in block.cells if c.row < n)
        return n if named and whole else 0

    @classmethod
    def _rows(cls, block: Block) -> list[list[tuple[int, int, int, str]]]:
        rows: list[list[tuple[int, int, int, str]]] = [[] for _ in range(cls._size(block)[0])]
        for c in sorted(block.cells, key=lambda c: c.col):
            rows[c.row].append((c.col, c.row_span, c.col_span, " ".join(cls._WORD.findall(c.text.lower()))))
        return rows

    @classmethod
    def _ends(cls, rows: list[list[tuple[int, int, int, str]]]) -> bool:
        """The last row is the table's total: what follows is another table, whatever its header."""
        return any(cls._TOTAL.match(text) for *_, text in rows[-1])
