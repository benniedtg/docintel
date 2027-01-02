"""Logical tables for list extraction (M4 plan, Phase 2; D4, D5): a document's tables joined across pages and read as
rows of cells, and the grouping of rows into list items. Pure code on a parse result: no model, database or I/O."""

import re
from collections.abc import Collection
from dataclasses import dataclass

# _Table and _aligned are private: the grid model and column alignment that search's continued tables use
from lexer_studio.retrieval.chunking import _aligned, _Table
from lexer_studio.schema import BBox, Block, ParseResponse

TOTAL_LABELS = frozenset({
    "subtotal", "sub total", "total", "totals", "grand total", "invoice total", "total due", "amount due",
    "balance due", "total amount", "net total", "carried forward", "balance carried forward",
})
SUMMARY_LABELS = frozenset({  # after a total row: tax and discount rows of the totals, whatever their cell count
    "gst", "tax", "vat", "sales tax", "goods and services tax", "total gst", "total tax", "discount", "less discount",
    "rounding",
})
BALANCE_LABELS = frozenset({
    "opening balance", "closing balance", "brought forward", "balance brought forward", "previous balance",
})
_WORD = re.compile(r"[^\W_]+")  # a run of letters and digits


@dataclass(frozen=True)
class Cell:
    block_id: str
    index: int  # position in the block's `cells`
    row: int  # the cell's own row and column as in `cells` (its top-left when merged)
    col: int
    text: str  # whitespace collapsed
    bbox: BBox | None


@dataclass(frozen=True)
class Row:
    block_id: str
    row: int  # the grid row, numbered as in the block's `cells` (M3's prompt id is f"{block_id}.r{row}")
    cells: tuple[Cell | None, ...]  # one per column; a merged cell appears in every position it covers; None where none


@dataclass(frozen=True)
class LogicalTable:
    id: str  # the first part's block id
    parts: tuple[str, ...]  # block ids of its parts in reading order, the first included
    pages: tuple[int, ...]  # the page of each part
    repeats: tuple[str, ...]  # block ids of identical copies on later pages: never read
    columns: tuple[str, ...]  # column names from the first part's header rows ("" where none)
    rows: tuple[Row, ...]  # the data rows of all parts, in order


def _norm(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


def _names_match(a: Collection[str], b: Collection[str]) -> bool:
    """Over the positions where both names are non-empty, more than half are equal, and there is at least one."""
    pairs = [(x, y) for x, y in zip(map(_norm, a), map(_norm, b)) if x and y]
    return bool(pairs) and 2 * sum(x == y for x, y in pairs) > len(pairs)


@dataclass
class _Chain:
    parts: list[_Table]
    repeats: list[str]

    @property
    def last_page(self) -> int:
        return self.parts[-1].block.bbox.page


def _signature(b: Block) -> tuple:
    return tuple((c.row, c.col, c.row_span, c.col_span, _norm(c.text)) for c in b.cells or [])


def _heading_ok(prev: Block | None, page: int, earlier: list[Block]) -> bool:
    """Rule 3: a table right under a heading of its own starts a new table."""
    if prev is None or prev.bbox.page != page or prev.type not in ("Section Header", "Title"):
        return True
    heading = _norm(prev.content)
    return any(_norm(b.content) == heading for b in earlier)


def logical_tables(response: ParseResponse) -> list[LogicalTable]:
    """The document's tables with cells, joined across pages (D5), in order of their first part. A spreadsheet's sheets are
    no pages of one another: each of its tables stays as it is."""
    sheets = {page.page for page in response.pages if page.sheet}
    blocks = [b for c in response.result.chunks for b in c.blocks]
    by_page: dict[int, list[Block]] = {}
    for b in blocks:
        by_page.setdefault(b.bbox.page, []).append(b)
    chains: list[_Chain] = []
    first_seen: dict[tuple, tuple[_Chain, int]] = {}  # signature -> its first occurrence's chain and page
    non_repeats_on_page: dict[int, int] = {}
    # (page, grid columns) -> its tables, repeats left out: a statement's next account, with the same columns as the
    # account above it, is a table of its own even when its header repeats the first one's
    of_width: dict[tuple[int, int], list[str]] = {}
    for n, b in enumerate(blocks):
        table = _Table.of(b) if b.type == "Table" and b.cells else None
        if table is None:
            continue
        _header_mostly_flagged(table)
        page = b.bbox.page
        if page in sheets:
            chains.append(_Chain([table], []))
            continue
        sig = _signature(b)
        seen = first_seen.get(sig)
        if seen is not None and seen[1] < page:
            seen[0].repeats.append(b.id)
            continue
        earlier_here = non_repeats_on_page.get(page, 0)
        non_repeats_on_page[page] = earlier_here + 1
        width = len(table.grid[0])
        here = of_width.setdefault((page, width), [])
        before = of_width.get((page - 1, width), [])
        chain = None
        if not here:  # only the first table of its width on a page continues, and only the last such table before it
            chain = next((c for c in chains if before and c.parts[-1].block.id == before[-1]
                          and _joins(c, table, earlier_here, blocks[n - 1] if n else None, by_page)), None)
        here.append(b.id)
        if chain is None:
            chain = _Chain([], [])
            chains.append(chain)
        elif table.header_rows:  # header rows that don't repeat the table's names are data, as the chunker reads them
            table = _Table.of(b, chain.parts[0])
        chain.parts.append(table)
        first_seen.setdefault(sig, (chain, page))
    return [_build(c) for c in chains]


def _header_mostly_flagged(t: _Table) -> None:
    """A first row the parse flagged only partly as column header (a lab report's "Test" cell over a column of row
    headers) is the table's header when more than half its filled cells are flagged and none holds a digit; the
    table then has column names, and a continuation that repeats them joins. Search's chunker keeps its own rule."""
    if t.header_rows or t.n_rows < 2:
        return
    cells = [t.block.cells[i] for i in dict.fromkeys(t.grid[0]) if i >= 0 and t.text_of(i)]
    if len(cells) < 2 or 2 * sum(c.is_column_header for c in cells) <= len(cells):
        return
    if any(ch.isdigit() for c in cells for ch in c.text):
        return
    t.header_rows = 1
    t.names = [t.text_of(i) for i in t.grid[0]]


def _joins(chain: _Chain, u: _Table, earlier_here: int, prev: Block | None, by_page: dict[int, list[Block]]) -> bool:
    page = u.block.bbox.page
    first, last = chain.parts[0], chain.parts[-1]
    if chain.last_page != page - 1 or len(u.grid[0]) != len(first.grid[0]):
        return False
    if u.header_rows > 0 and _names_match(u.names, first.names):
        pass  # the table's header, repeated
    elif u.header_rows > 0 and not _header_is_data(u, last):
        return False  # a header of its own: a new table
    elif earlier_here or not _aligned(last.block, u.block):
        return False  # no header, or a data row the parse flagged as one: the part joins by its place and columns
    return _heading_ok(prev, page, by_page.get(page - 1, []))


def _numeric_columns(t: _Table) -> set[int]:
    """Columns where most of the data rows' filled cells hold a digit."""
    out = set()
    for k in range(len(t.grid[0])):
        texts = [t.text_of(t.grid[r][k]) for r in range(t.header_rows, t.n_rows)]
        filled = [x for x in texts if x]
        if filled and 2 * sum(any(ch.isdigit() for ch in x) for x in filled) > len(filled):
            out.add(k)
    return out


def _header_is_data(u: _Table, last: _Table) -> bool:
    """The parse flagged a data row as `u`'s header: in the columns where the table holds numbers, its filled header
    cells all hold a digit, and there is at least one."""
    cells = [x for k in _numeric_columns(last) if k < len(u.names) and (x := u.names[k])]
    return bool(cells) and all(any(ch.isdigit() for ch in x) for x in cells)


def _build(chain: _Chain) -> LogicalTable:
    first = chain.parts[0]
    columns = tuple(first.names)
    rows: list[Row] = []
    for part in chain.parts:
        b = part.block
        cells = [
            Cell(b.id, i, c.row, c.col, " ".join(c.text.split()), c.bbox) for i, c in enumerate(b.cells)
        ]
        for r in range(part.header_rows, part.n_rows):
            row = Row(b.id, r, tuple(cells[i] if i >= 0 else None for i in part.grid[r]))
            texts = [c.text if c else "" for c in row.cells]
            if any(texts) and not _names_match(texts, columns):
                rows.append(row)
    return LogicalTable(first.block.id, tuple(p.block.id for p in chain.parts),
                        tuple(p.block.bbox.page for p in chain.parts), tuple(chain.repeats), columns, tuple(rows))


def number_columns(table: LogicalTable) -> set[int]:
    """Columns where most of the rows' filled cells are a number: a digit and no letter."""
    out = set()
    for k in range(len(table.columns)):
        filled = [c.text for row in table.rows if (c := row.cells[k]) and c.text]
        numbers = [x for x in filled if any(ch.isdigit() for ch in x) and not any(ch.isalpha() for ch in x)]
        if 2 * len(numbers) > len(filled):
            out.add(k)
    return out


def _filled(row: Row) -> int:
    """The number of distinct non-empty cells (a merged cell counts once)."""
    return len({c.index for c in row.cells if c and c.text})


def _labelled(row: Row, labels: frozenset[str]) -> bool:
    return any(c and _norm(c.text) in labels for c in row.cells)


def _unflagged_header(row: Row, digits: Collection[int]) -> bool:
    """Every number or date anchor cell is filled and none holds a digit: column names the parse didn't flag."""
    cells = [row.cells[a] if a < len(row.cells) else None for a in digits]
    return bool(cells) and all(c is not None and c.text and not any(ch.isdigit() for ch in c.text) for c in cells)


def items(
    table: LogicalTable, anchors: Collection[int], digits: Collection[int] = ()
) -> list[tuple[Row, ...]]:
    """The table's rows grouped into list items (D4). `anchors`: columns of the fields that are not text; `digits`:
    those of number and date fields: a part's grid row 0, read as data, is a header when it holds no digit."""
    out: list[list[Row]] = []
    current: list[Row] | None = None
    after_total = False
    part: str | None = None
    for row in table.rows:
        top = row.block_id != part
        if top:
            part, after_total = row.block_id, False
            if row.row == 0 and _unflagged_header(row, digits):  # row 0 is data only when no header was flagged
                continue
        if _labelled(row, TOTAL_LABELS):
            current, after_total = None, True
            continue
        if after_total:
            if _filled(row) <= 2 or _labelled(row, SUMMARY_LABELS):
                continue
            after_total = False
        if _labelled(row, BALANCE_LABELS):
            current = None
            continue
        if anchors and all(not (c := row.cells[a] if a < len(row.cells) else None) or not c.text for a in anchors):
            if current is not None:
                current.append(row)
            continue
        current = [row]
        out.append(current)
    return [tuple(i) for i in out]


def _section_total(row: Row) -> bool:
    """A cell whose first word is "total" or "subtotal" ("Total expenses", "Sub total"): carried-forward and balance
    rows, which repeat on every page of a long list, are not."""
    return any(c and _norm(c.text).startswith(("total", "subtotal", "sub total")) for c in row.cells)


def sectioned(table: LogicalTable, anchors: Collection[int], digits: Collection[int] = ()) -> bool:
    """Items start both before and after a total row: the table holds sections (a statement's expenses, then its
    income), and a list may be only one of them. `anchors` and `digits` as for `items`."""
    starts = {(it[0].block_id, it[0].row) for it in items(table, anchors, digits)}
    at = [n for n, row in enumerate(table.rows) if (row.block_id, row.row) in starts]
    return len(at) >= 2 and any(_section_total(table.rows[n]) for n in range(at[0] + 1, at[-1]))
