"""Variable chunking (SPEC §5, M2a): a parse result's blocks grouped into chunks of about `size` characters.

A deterministic function of a parse result and a size, counted in characters of a chunk's `content`. Chunks fall
between 0.75 and 1.25 x size, except where a rule can't reach that range (a document, or something kept together,
smaller or larger than it):

1. A new group starts at each Title and Section Header.
2. A header stays with the block after it, a figure or table with its caption, consecutive list items with each
   other.
3. A group over the maximum is split at the largest vertical gap between its units (a page break or a column
   change counts as the largest), preferring gaps that leave both sides at least the minimum. A text block still
   too long is split at sentence ends.
4. A table too long is split between rows, never inside one (rows joined by a row span stay together); its header
   rows repeat in every part. Parts of a split block are filled up to `size`, not the maximum, so that what is
   around them can still merge with them.
5. A group under the minimum merges with the next while the result fits; the last one merges backward.
6. Page breaks are not boundaries in themselves.

Header and Footer blocks stay in a chunk's block list but are left out of its content and embed text. Every table
with recognized structure also gets one entry per data row, for exact lookups, up to ROW_ENTRIES rows: a longer one (a
spreadsheet) is found by its chunks alone.

A table continued on the next page (`_continuations`) takes the first part's column names and caption in its embed
text and its row entries. Its blocks, `content` and `cites` don't change: each part stays its page's own block.

Table summaries (`retrieval.table_summaries`, M2c Phase 7) are made by the index job from `table_texts` and passed
to `entries`, which puts each into the embed text of every chunk holding its table, after the table's caption. Never
into `content` or row entries; without summaries the entries are the same as before.
"""

import html
import math
import re
from dataclasses import dataclass, field

from lexer_studio.markdown import block_markdown
from lexer_studio.schema import Block, CellRef, ChunkOut, Cite, ParseResponse

FURNITURE = ("Header", "Footer")
HEADERS = ("Title", "Section Header")
SEP = "\n\n"
PATH_SEP = " › "
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_TABLE_CAPTION = re.compile(r"^(table|tab\.)\s*[0-9A-Z]", re.IGNORECASE)
# What `entries` writes for the same input. A chunk set made by another version counts as missing (reindex rebuilds
# it). 1: M2a. 2: continued tables. Figure entries require new parse fields, so existing indexes remain valid.
VERSION = 2
COLUMN_TOLERANCE = 0.02  # of the page width: how far a continued table's column left edges may move
ROW_ENTRIES = 1000  # data rows; embedding 25,000 would take the GPU about 4 minutes (docs/spreadsheet-plan.md, S18)
SUMMARY_ROWS = 20  # data rows a table summary is made from
# Characters of a table's text a summary is made from, at most: with the prompt and reply, inside the VLM's 8,192
# tokens even at a token per character (Qwen reads each digit as one).
SUMMARY_CHARS = 6000


@dataclass(frozen=True)
class Piece:
    """A block, or a part of one (some sentences of a long text, some rows of a table), as a chunk holds it."""

    block: Block
    md: str  # its Markdown in the chunk's content ("" for furniture, and for a figure written by its caption)
    embed: str  # its text in the chunk's embed text
    rows: tuple[int, int] | None = None  # a table part: its first and last data row
    furniture: bool = False
    attach: str | None = None  # a table's caption: "next" when it precedes the table, "prev" when it follows
    table: "_Table | None" = field(default=None, compare=False)  # a whole table block: its grid, names and header


Unit = list[Piece]


def entries(
    response: ParseResponse, size: int = 1000, summaries: dict[str, str] | None = None, prefix: str | None = None
) -> list[ChunkOut]:
    """The result's chunks, table data rows and enhanced figures, numbered in that order. A `prefix` (the file's title
    and path, file context) starts every entry's embed text, before its heading path; `content` never has it."""
    blocks = [b for c in response.result.chunks for b in c.blocks]
    body = [b for b in blocks if b.type not in FURNITURE]
    if not body:
        return []
    lo, hi = 0.75 * size, 1.25 * size
    paths = _paths(body)
    captions, tables = _tables(body)
    sheets = {page.page for page in response.pages if page.sheet}
    for table in tables.values():
        if table is not None:
            table.sheet = table.block.bbox.page in sheets

    groups: list[list[Unit]] = []
    for unit in _units(blocks, body, captions, tables):
        first = next(p for p in unit if not p.furniture)
        if not groups or first.block.type in HEADERS:
            groups.append([unit])
        else:
            groups[-1].append(unit)
    parts = [_flat(part) for group in groups for part in _split(group, size)]
    chunks = [_chunk(pieces, paths, captions, summaries or {}, prefix) for pieces in _merge(parts, lo, hi)]
    out = [ChunkOut(kind="chunk", ordinal=i, **c) for i, c in enumerate(chunks)]
    for row in _table_rows(body, paths, captions, tables, prefix):
        out.append(ChunkOut(kind="table_row", ordinal=len(out), **row))
    for k, figure in enumerate(body):
        if figure.type != "Figure" or not (figure.description or figure.figure_text or figure.chart):
            continue
        caption = next(
            (neighbor.content for neighbor in body[max(0, k - 1) : k + 2] if _is_caption(neighbor, figure)),
            _figure_caption(figure),
        )
        rows = (
            ["; ".join(f"{column}: {value}" for column, value in zip(figure.chart.columns, row))
             for row in figure.chart.rows] if figure.chart else []
        )
        content = "\n".join(t for t in [caption, figure.description, figure.figure_text, *rows] if t)
        head = _head(prefix, PATH_SEP.join(paths[figure.id]))
        out.append(ChunkOut(
            kind="figure", ordinal=len(out), content=content, embed=f"{head}\n{content}" if head else content,
            block_ids=[figure.id], pages=[figure.bbox.page],
            cites=[Cite(id=figure.id, type="Figure", page=figure.bbox.page, bbox=figure.bbox)],
        ))
    return out


def table_texts(response: ParseResponse) -> dict[str, str]:
    """What each table's summary is made from: table block id -> its caption, column names and first SUMMARY_ROWS data
    rows as records (a continuation's caption and names are its first part's), at most SUMMARY_CHARS. Tables without
    recognized cells or data are left out."""
    body = [b for c in response.result.chunks for b in c.blocks if b.type not in FURNITURE]
    captions, tables = _tables(body)
    out = {}
    for block_id, table in tables.items():
        data = [r for r in range(table.header_rows, table.n_rows) if table.record(r)] if table else []
        if not data:
            continue
        lines = [f"Caption: {captions[block_id][1]}"] if block_id in captions else []
        lines.append(table.text(range(table.header_rows, data[:SUMMARY_ROWS][-1] + 1)))
        text = "\n".join(lines)
        out[block_id] = text if len(text) <= SUMMARY_CHARS else text[:SUMMARY_CHARS].rsplit("\n", 1)[0]
    return out


def _tables(body: list[Block]) -> tuple[dict[str, tuple[str, str]], dict[str, "_Table | None"]]:
    """Each table's caption (a continuation's is its first part's) and grid."""
    captions = _table_captions(body)
    links = _continuations(body, captions)
    tables: dict[str, _Table | None] = {}
    for b in body:  # in order, so a first part's table exists before its continuations'
        if b.type == "Table":
            tables[b.id] = _Table.of(b, tables[links[b.id]] if b.id in links else None)
    captions |= {u: captions[t] for u, t in links.items() if t in captions}
    return captions, tables


# --- units: what stays together (rule 2) ---------------------------------------------------------------------------


def _units(
    blocks: list[Block], body: list[Block], captions: dict[str, tuple[str, str]], tables: dict[str, "_Table | None"]
) -> list[Unit]:
    atoms: list[list[Block]] = []
    captioned: set[str] = set()
    attach: dict[str, str] = {}
    taken: set[str] = set()
    for k, b in enumerate(body):
        if b.id in taken:
            continue
        caption = captions[b.id][0] if b.id in captions else None
        if caption and k > 0 and body[k - 1].id == caption and len(atoms[-1]) == 1 and atoms[-1][0] is body[k - 1]:
            atoms[-1].append(b)
            attach[caption] = "next"
        elif caption and k + 1 < len(body) and body[k + 1].id == caption:
            atoms.append([b, body[k + 1]])
            taken.add(caption)
            attach[caption] = "prev"
        elif b.type == "Figure":
            if k + 1 < len(body) and _is_caption(body[k + 1], b):
                atoms.append([b, body[k + 1]])
                taken.add(body[k + 1].id)
                captioned.add(b.id)
            elif k > 0 and len(atoms[-1]) == 1 and atoms[-1][0] is body[k - 1] and _is_caption(body[k - 1], b):
                atoms[-1].append(b)
                captioned.add(b.id)
            else:
                atoms.append([b])
        elif b.type == "List Item" and k > 0 and body[k - 1].type == "List Item" and atoms[-1][-1] is body[k - 1]:
            atoms[-1].append(b)
        else:
            atoms.append([b])

    units: list[list[Block]] = []
    pending: list[Block] = []
    for atom in atoms:
        if len(atom) == 1 and atom[0].type in HEADERS:
            pending.append(atom[0])
        else:
            units.append(pending + atom)
            pending = []
    if pending:
        units.append(pending)

    # Header and Footer blocks join the unit of the body block before them (the first unit if none).
    unit_of = {b.id: u for u, unit in enumerate(units) for b in unit}
    members: list[list[Block]] = [[] for _ in units]
    current = 0
    for b in blocks:
        if b.type in FURNITURE:
            members[current].append(b)
        else:
            current = unit_of[b.id]
            members[current].append(b)
    return [[_piece(b, b.id in captioned, attach.get(b.id), tables.get(b.id)) for b in unit] for unit in members]


def _is_caption(text: Block, figure: Block) -> bool:
    caption = _figure_caption(figure)
    original = text.vlm.before if text.vlm is not None else text.content
    return bool(caption) and text.type == "Text" and text.bbox.page == figure.bbox.page and original.strip() == caption


def _figure_caption(figure: Block) -> str:
    return (figure.vlm.before if figure.vlm is not None else figure.content).strip()


def _piece(b: Block, captioned: bool, attach: str | None, table: "_Table | None") -> Piece:
    if b.type in FURNITURE:
        return Piece(b, "", "", furniture=True)
    if b.type == "Figure" and captioned and not b.description:
        return Piece(b, "", "")  # its caption block writes the text once
    if b.type == "Table":
        embed = table.text(range(table.header_rows, table.n_rows)) if table else b.content
        return Piece(b, b.content, embed, table=table)
    return Piece(b, block_markdown(b), b.content, attach=attach)


# --- splitting (rules 3 and 4) and merging (rule 5) -----------------------------------------------------------------


def _size(pieces: list[Piece]) -> int:
    """Length of the content these pieces make: their Markdown joined by blank lines."""
    lengths = [len(p.md) for p in pieces if p.md.strip()]
    return sum(lengths) + len(SEP) * max(len(lengths) - 1, 0)


def _flat(units: list[Unit]) -> list[Piece]:
    return [p for u in units for p in u]


def _split(units: list[Unit], size: int) -> list[list[Unit]]:
    lo, hi = 0.75 * size, 1.25 * size
    if _size(_flat(units)) <= hi:
        return [units]
    if len(units) == 1:
        return [[u] for u in _split_unit(units[0], size)]
    # Content length of units[i:j] from prefix sums: lengths plus a separator between non-empty units.
    lengths, nonempty = [0], [0]
    for u in units:
        n = _size(u)
        lengths.append(lengths[-1] + n)
        nonempty.append(nonempty[-1] + (n > 0))

    def length(i: int, j: int) -> int:
        return lengths[j] - lengths[i] + len(SEP) * max(nonempty[j] - nonempty[i] - 1, 0)

    def key(i: int):
        left, right = length(0, i), length(i, len(units))
        return (left >= lo and right >= lo, _gap(units[i - 1], units[i]), -abs(left - right), -i)

    i = max(range(1, len(units)), key=key)
    return _split(units[:i], size) + _split(units[i:], size)


def _gap(a: Unit, b: Unit) -> float:
    """Vertical space between two units; a page break or a column change counts as the largest."""
    x = next(p.block for p in reversed(a) if not p.furniture).bbox
    y = next(p.block for p in b if not p.furniture).bbox
    if x.page != y.page or y.top < x.top or y.left >= x.left + x.width:
        return math.inf
    return y.top - (x.top + x.height)


def _glue(p: Piece) -> bool:
    """Pieces that go with what follows them: headers, a figure written by its caption, a caption above its table."""
    return not p.furniture and (p.block.type in HEADERS or not p.md.strip() or p.attach == "next")


def _split_unit(unit: Unit, size: int) -> list[Unit]:
    """A unit over the maximum: list items apart, and a block too long in parts; headers stay with what follows."""
    hi = 1.25 * size
    atoms: list[list[Piece]] = []
    glue: list[Piece] = []
    for p in unit:
        if (p.furniture or p.attach == "prev") and atoms and not glue:
            atoms[-1].append(p)
        elif p.furniture or _glue(p):
            glue.append(p)
        else:
            atoms.append(glue + [p])
            glue = []
    if glue:
        if atoms:
            atoms[-1].extend(glue)
        else:
            atoms.append(glue)

    exploded: list[list[Piece]] = []
    for atom in atoms:
        main = next((i for i, p in enumerate(atom) if not p.furniture and not _glue(p)), None)
        if _size(atom) <= hi or main is None:
            exploded.append(atom)
            continue
        before, after = atom[:main], atom[main + 1:]
        around = sum(_size(x) + len(SEP) for x in (before, after) if _size(x))
        parts = _explode(atom[main], max(size - around, size / 2))
        exploded.append(before + parts[:1])
        exploded.extend([p] for p in parts[1:])
        exploded[-1].extend(after)

    out: list[Unit] = []
    for atom in exploded:
        if out and _size(out[-1] + atom) > hi:
            out.append(atom)
        elif out:
            out[-1] = out[-1] + atom
        else:
            out.append(atom)
    return out


def _explode(p: Piece, limit: float) -> list[Piece]:
    b = p.block
    if b.type == "Table":
        table = p.table
        if table is not None and table.n_rows > table.header_rows:
            return table.parts(b, limit)
    prefix = len(block_markdown(b, ""))
    return [Piece(b, block_markdown(b, s), s) for s in _split_text(b.content, limit - prefix)]


def _split_text(text: str, limit: float) -> list[str]:
    """Sentences packed up to the limit; a sentence longer than that is split between words (a word, by length)."""
    words: list[str] = []
    for sentence in _SENTENCE_END.split(text.strip()):
        if len(sentence) <= limit:
            words.append(sentence)
            continue
        for word in sentence.split():
            words.extend(word[i:i + int(limit)] for i in range(0, len(word), max(int(limit), 1)))
    parts: list[str] = []
    for w in words:
        if parts and len(parts[-1]) + 1 + len(w) <= limit:
            parts[-1] = f"{parts[-1]} {w}"
        else:
            parts.append(w)
    return parts or [text]


def _merge(groups: list[list[Piece]], lo: float, hi: float) -> list[list[Piece]]:
    out: list[list[Piece]] = []
    for g in groups:
        if out and _size(out[-1]) < lo and _size(out[-1] + g) <= hi:
            out[-1] = out[-1] + g
        else:
            out.append(g)
    if len(out) > 1 and _size(out[-1]) < lo and _size(out[-2] + out[-1]) <= hi:
        out[-2:] = [out[-2] + out[-1]]
    return out


# --- tables ---------------------------------------------------------------------------------------------------------


@dataclass
class _Table:
    """A recognized table laid out on its grid: which cell covers each position."""

    block: Block
    grid: list[list[int]]  # cell index at each (row, col), -1 where none
    header_rows: int
    names: list[str]  # column names: the header rows' texts, top to bottom
    sheet: bool = False  # of a spreadsheet, whose empty cells are not among the block's cells

    @classmethod
    def of(cls, b: Block, first: "_Table | None" = None) -> "_Table | None":
        """`first`: the first part of the table `b` continues. `b` takes its column names; header rows that repeat
        them stay header rows, and any others are read as data (a parser may flag a continuation's first row)."""
        cells = b.cells
        if not cells:
            return None
        n_rows = max(c.row + c.row_span for c in cells)
        n_cols = max(c.col + c.col_span for c in cells)
        grid = [[-1] * n_cols for _ in range(n_rows)]
        for i, c in enumerate(cells):
            for r in range(c.row, c.row + c.row_span):
                for k in range(c.col, c.col + c.col_span):
                    grid[r][k] = i
        header_rows = 0
        while header_rows < n_rows and all(
            cells[i].is_column_header for i in grid[header_rows] if i >= 0 and cells[i].row == header_rows
        ):
            header_rows += 1
        if header_rows == n_rows:  # all headers: read every row as data
            header_rows = 0
        table = cls(b, grid, header_rows, [])
        for k in range(n_cols):
            seen: list[int] = []
            for r in range(header_rows):
                i = grid[r][k]
                if i >= 0 and i not in seen and table.text_of(i):
                    seen.append(i)
            table.names.append(" / ".join(table.text_of(i) for i in seen))
        if first is not None:
            if table.names != first.names:
                table.header_rows = 0
            table.names = list(first.names)
        return table

    @property
    def n_rows(self) -> int:
        return len(self.grid)

    def text_of(self, i: int) -> str:
        return " ".join(self.block.cells[i].text.split()) if i >= 0 else ""

    def record(self, r: int) -> str:
        """One row as "Column: value; Column: value" (a merged cell once)."""
        out = []
        for k, i in enumerate(self.grid[r]):
            value = self.text_of(i)
            if not value or (k > 0 and self.grid[r][k - 1] == i):
                continue
            out.append(f"{self.names[k]}: {value}" if self.names[k] else value)
        return "; ".join(out)

    def text(self, rows: range) -> str:
        """The rows as embed text: the column names, then one record per row."""
        names = [n for k, n in enumerate(self.names) if n and (k == 0 or n != self.names[k - 1])]
        lines = [f"Columns: {' | '.join(names)}"] if names else []
        lines += [rec for r in rows if (rec := self.record(r))]
        return "\n".join(lines)

    def row_groups(self) -> list[tuple[int, int]]:
        """Data rows, joined where a cell spans several of them."""
        cells = self.block.cells
        groups, r = [], self.header_rows
        while r < self.n_rows:
            end, k = r, r
            while k <= end:
                end = max([end] + [cells[i].row + cells[i].row_span - 1 for i in self.grid[k] if i >= 0])
                k += 1
            groups.append((r, end))
            r = end + 1
        return groups

    def _md_row(self, r: int) -> str:
        return "| " + " | ".join(self.text_of(i).replace("|", "\\|") for i in self.grid[r]) + " |"

    def _html_row(self, r: int, last: int) -> str:
        out = []
        for k, i in enumerate(self.grid[r]):
            c = self.block.cells[i] if i >= 0 else None
            if c is None and self.sheet:  # left out, it would move the ones after it a column to the left
                out.append("<td></td>")
            if c is None or c.row != r or c.col != k:
                continue
            tag = "th" if c.is_column_header or c.is_row_header else "td"
            spans = (f' rowspan="{span}"' if (span := min(c.row_span, last - r + 1)) > 1 else "") + (
                f' colspan="{c.col_span}"' if c.col_span > 1 else ""
            )
            out.append(f"<{tag}{spans}>{html.escape(self.text_of(i))}</{tag}>")
        return f"<tr>{''.join(out)}</tr>"

    def parts(self, b: Block, limit: float) -> list[Piece]:
        """Split between row groups into parts that fit the limit, each repeating the header rows, written in the
        table's own format."""
        markdown = b.table_format != "html"
        sep = "| " + " | ".join("---" for _ in self.grid[0]) + " |"

        def rows(first: int, last: int) -> list[str]:
            return [self._md_row(r) if markdown else self._html_row(r, last) for r in range(first, last + 1)]

        def render(lines: list[str]) -> str:
            if markdown:
                return "\n".join([lines[0], sep, *lines[1:]])
            return f"<table>{''.join(lines)}</table>"

        head = rows(0, self.header_rows - 1) if self.header_rows else []
        packs: list[list[tuple[int, int]]] = []
        for g in self.row_groups():
            if packs and len(render(head + [ln for a, z in packs[-1] + [g] for ln in rows(a, z)])) <= limit:
                packs[-1].append(g)
            else:
                packs.append([g])
        out = []
        for pack in packs:
            first, last = pack[0][0], pack[-1][1]
            md = render(head + [ln for a, z in pack for ln in rows(a, z)])
            out.append(Piece(b, md, self.text(range(first, last + 1)), rows=(first, last)))
        return out


def _table_captions(body: list[Block]) -> dict[str, tuple[str, str]]:
    """Table block id -> (caption block id, caption): an adjacent Text block on its page reading "Table 3 …"."""
    out = {}
    for k, b in enumerate(body):
        if b.type != "Table":
            continue
        for j in (k - 1, k + 1):
            if 0 <= j < len(body):
                c = body[j]
                if c.type == "Text" and c.bbox.page == b.bbox.page and _TABLE_CAPTION.match(c.content.strip()):
                    out[b.id] = (c.id, " ".join(c.content.split()))
                    break
    return out


def _continuations(body: list[Block], captions: dict[str, tuple[str, str]]) -> dict[str, str]:
    """Table block id -> the id of the table's first part, for each part continuing a table from the page before
    (research §2). Part U continues table T when T is the last body block on its page (its own caption may follow
    it), U is the first on the next page and has no caption of its own, both have cells, and they have the same
    number of grid columns with left edges within COLUMN_TOLERANCE. A chain resolves to its first part."""
    pages: dict[int, list[Block]] = {}
    for b in body:
        pages.setdefault(b.bbox.page, []).append(b)
    out: dict[str, str] = {}
    for page in sorted(pages):
        on = pages[page]
        t = on[-1]
        if len(on) > 1 and on[-2].type == "Table" and captions.get(on[-2].id, ("",))[0] == t.id:
            t = on[-2]  # the table's own caption, read after it
        u = pages.get(page + 1, [None])[0]
        if t.type == "Table" and u is not None and u.type == "Table" and u.id not in captions and _aligned(t, u):
            out[u.id] = out.get(t.id, t.id)
    return out


def _aligned(t: Block, u: Block) -> bool:
    """Both have cells, the same number of grid columns, and each column's left edge (from cells spanning one
    column) within COLUMN_TOLERANCE."""
    if not t.cells or not u.cells or any(c.bbox is None for c in [*t.cells, *u.cells]):
        return False  # a table read by the VLM has cells without boxes

    def columns(b: Block) -> tuple[int, dict[int, float]]:
        lefts: dict[int, float] = {}
        for c in b.cells:
            if c.col_span == 1:
                lefts[c.col] = min(lefts.get(c.col, c.bbox.left), c.bbox.left)
        return max(c.col + c.col_span for c in b.cells), lefts

    (nt, lt), (nu, lu) = columns(t), columns(u)
    shared = lt.keys() & lu.keys()
    return nt == nu and bool(shared) and all(abs(lt[k] - lu[k]) <= COLUMN_TOLERANCE for k in shared)


def _table_rows(
    body: list[Block], paths: dict[str, list[str]], captions: dict[str, tuple[str, str]],
    tables: dict[str, "_Table | None"], prefix: str | None,
) -> list[dict]:
    out = []
    for b in body:
        table = tables.get(b.id)
        if table is None or table.n_rows - table.header_rows > ROW_ENTRIES:
            continue
        path = PATH_SEP.join(paths[b.id])
        caption = captions[b.id][1] if b.id in captions else ""
        title = caption or path
        # Without a caption the path is already in the content, so the embed text takes none of it again.
        head = _head(prefix, path if caption else "")
        by_row: dict[int, list[CellRef]] = {}
        for c in sorted(b.cells, key=lambda c: (c.row, c.col)):
            for r in range(c.row, c.row + c.row_span):
                by_row.setdefault(r, []).append(CellRef(row=c.row, col=c.col, bbox=c.bbox))
        for r in range(table.header_rows, table.n_rows):
            record = table.record(r)
            if not record:
                continue
            content = f"{title} — {record}" if title else record
            out.append({
                "content": content,
                "embed": f"{head}\n{content}" if head else content,
                "block_ids": [b.id],
                "pages": [b.bbox.page],
                "cites": [Cite(id=b.id, type=b.type, page=b.bbox.page, bbox=b.bbox, rows=[r, r], cells=by_row[r])],
            })
    return out


# --- assembling a chunk ---------------------------------------------------------------------------------------------


def _paths(body: list[Block]) -> dict[str, list[str]]:
    """Each block's heading path: the Title and Section Headers it sits under (a header's own path excludes it)."""
    stack: list[tuple[int, str]] = []
    out = {}
    for b in body:
        if b.type in HEADERS:
            level = 0 if b.type == "Title" else (b.level or 1)
            while stack and stack[-1][0] >= level:
                stack.pop()
            out[b.id] = [t for _, t in stack]
            stack.append((level, " ".join(b.content.split())))
        else:
            out[b.id] = [t for _, t in stack]
    return out


def _head(prefix: str | None, path: str) -> str:
    """The first line of an entry's embed text: the file context, then the heading path."""
    return f"{prefix}{PATH_SEP}{path}" if prefix and path else prefix or path


def _chunk(
    pieces: list[Piece], paths: dict[str, list[str]], captions: dict[str, tuple[str, str]], summaries: dict[str, str],
    prefix: str | None,
) -> dict:
    body = [p for p in pieces if not p.furniture]
    ids = list(dict.fromkeys(p.block.id for p in pieces))
    texts = [_head(prefix, PATH_SEP.join(paths[body[0].block.id]))] if body else []
    summarized: set[str] = set()
    for p in body:
        text = p.embed
        if p.block.id in summaries and p.block.id not in summarized:  # once per chunk, before the table's text
            summarized.add(p.block.id)
            text = f"{summaries[p.block.id]}\n{text}"
        caption = captions.get(p.block.id) if p.block.type == "Table" else None
        if caption and caption[0] not in ids:  # a later part of a table, away from its caption
            text = f"{caption[1]}\n{text}"
        texts.append(text)

    cites: dict[str, Cite] = {}
    for p in body:
        b, c = p.block, cites.get(p.block.id)
        if c is None:
            cites[b.id] = Cite(id=b.id, type=b.type, page=b.bbox.page, bbox=b.bbox, rows=list(p.rows) if p.rows else None)
        elif p.rows and c.rows:
            c.rows = [min(c.rows[0], p.rows[0]), max(c.rows[1], p.rows[1])]
    return {
        "content": SEP.join(p.md for p in body if p.md.strip()),
        "embed": SEP.join(t for t in texts if t.strip()),
        "block_ids": ids,
        "pages": sorted({p.block.bbox.page for p in pieces}),
        "cites": list(cites.values()),
    }
