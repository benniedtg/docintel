"""Reads a list whose items hold lists from the document's tables (M4 plan, Phase 10; D3, D4, D6, D8, D11). One mapping
call names the tables and their columns; code picks a strategy for each table from the reply and reads the cells:

- split: a row is an item, and a list of single values is one cell split on its separator;
- group: rows under group rows; each group row is an item, the rows below it are its inner list's items;
- by parent: a table holds only an inner list's items, and belongs to the parent item above it. The parents come from
  the text route (`outer_only`), and `read_by_parent` gives each the first named table after it.

Anything else, or no table named, is left to the text route, which reads the items and their lists in one call. Pure
code on the mapping reply: the model call is injected, as in lists.py."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from lexer_studio.extract import lists, tables
from lexer_studio.extract.lists import (
    GroupColumn,
    InnerReading,
    ListReading,
    TableMapping,
    _is_date,
    _is_text,
    _record,
)
from lexer_studio.extract.schema import ArrayNode, LeafNode
from lexer_studio.extract.tables import Cell, LogicalTable, Row
from lexer_studio.gpu import models
from lexer_studio.schema import Block, ParseResponse

Strategy = Literal["split", "group", "parent"]

_LINES = re.compile(r"\r\n|\r|\n| | ")
# a bullet character; a hyphen or asterisk only at the start of a line or after a space, and before one
_BULLET = re.compile(r"[•·▪]|(?:^|(?<=\s))[-*](?=\s)", re.MULTILINE)


def outer_only(array: ArrayNode) -> ArrayNode:
    """The array without its inner lists: what the text route reads when each parent's list comes from a table."""
    return replace(array, arrays=())


# --- choosing the strategy ------------------------------------------------------------------------------------------


def _mapped_lists(array: ArrayNode, mapping: TableMapping) -> list[ArrayNode]:
    """The inner lists with a leaf in a column of the table."""
    return [i for i in array.arrays if any(mapping.columns[leaf.path] is not None for leaf in i.leaves)]


def strategy(array: ArrayNode, mapping: TableMapping) -> Strategy | None:
    """How a mapped table is read, or None when it is none of the three: no inner list mapped, a group over more than
    one list, outer fields in a row that also holds an inner list's object fields, or two lists in one table without
    outer fields. A table with group, outer columns and inner columns is read as a group."""
    inner = _mapped_lists(array, mapping)
    if not inner:
        return None
    if mapping.group is not None:
        return "group" if len(inner) == 1 else None
    if any(mapping.columns[leaf.path] is not None for leaf in array.leaves):
        return "split" if all(lists.is_value_list(i) for i in inner) else None
    return "parent" if len(inner) == 1 else None


# --- splitting a cell -----------------------------------------------------------------------------------------------


def split_cell(raw: str, separator: str) -> list[str]:
    """The values one cell lists: its raw text split on the separator, each part's whitespace collapsed, empty parts
    dropped. "none" keeps the cell whole. The raw text is the block's own: `Cell.text` has lost its line breaks."""
    if separator == "none":
        parts = [raw]
    elif separator == "line_break":
        parts = _LINES.split(raw)
    elif separator == "bullet":
        parts = _BULLET.split(raw)
    else:
        parts = raw.split("," if separator == "comma" else ";")
    return [text for p in parts if (text := " ".join(p.split()))]


def _with_text(row: Row, cell: Cell, text: str) -> Row:
    """The row with the cell's text replaced (in every position the cell covers), so that a part of a cell is read and
    cited like a cell: its quote is the part."""
    part = replace(cell, text=text)
    return replace(row, cells=tuple(part if c is not None and c.index == cell.index else c for c in row.cells))


def _times(a: float | None, b: float | None) -> float | None:
    return a * b if a is not None and b is not None else None


# --- reading rows ---------------------------------------------------------------------------------------------------


def _columns(leaves: Sequence[LeafNode], mapping: TableMapping) -> tuple[list[int], list[int]]:
    """The anchor columns (not text) and the number and date columns of the leaves' mapped columns."""
    anchors = sorted({c for leaf in leaves if not _is_text(leaf) and (c := mapping.columns[leaf.path]) is not None})
    digits = sorted({
        c for leaf in leaves
        if (leaf.type in ("number", "integer") or _is_date(leaf)) and (c := mapping.columns[leaf.path]) is not None
    })
    return anchors, digits


def _item(
    leaves: Sequence[LeafNode], mapping: TableMapping, rows: Sequence[Row], sections: bool, blocks: dict[str, Block],
    image: bool,
) -> dict[str, dict]:
    """One item's field records from its rows. In a table with sections nothing is high: the list may be one of them."""
    return {
        leaf.path: _record(
            leaf, mapping.table, mapping.columns[leaf.path], None if sections else mapping.probabilities[leaf.path],
            rows, blocks, image,
        )
        for leaf in leaves
    }


def _read(
    leaves: Sequence[LeafNode], mapping: TableMapping, part: LogicalTable, sections: bool, blocks: dict[str, Block],
    image: bool,
) -> list[dict[str, dict]]:
    """The items of `part`'s rows by the row model (D4); the date order is the whole table's."""
    anchors, digits = _columns(leaves, mapping)
    return [_item(leaves, mapping, rows, sections, blocks, image) for rows in tables.items(part, anchors, digits)]


def _sectioned(leaves: Sequence[LeafNode], mapping: TableMapping, part: LogicalTable) -> bool:
    return tables.sectioned(part, *_columns(leaves, mapping))


# --- the result being built -----------------------------------------------------------------------------------------


@dataclass
class _Out:
    """Outer items and their inner items so far, with D8's limits: MAX_ITEMS outer items, and MAX_ITEMS items of each
    inner list across all outer items."""

    array: ArrayNode
    items: list[dict[str, dict]] = field(default_factory=list)
    inner: dict[str, list[tuple[dict[str, dict], ...]]] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    cut: set[str] = field(default_factory=set)
    truncated: bool = False

    def __post_init__(self) -> None:
        self.inner = {i.path: [] for i in self.array.arrays}
        self.counts = dict.fromkeys(self.inner, 0)

    def full(self) -> bool:
        if len(self.items) >= lists.MAX_ITEMS:
            self.truncated = True
        return self.truncated

    def add(self, item: dict[str, dict], inner: dict[str, list[dict[str, dict]]]) -> None:
        self.items.append(item)
        for path, kept in self.inner.items():
            rows = inner.get(path, [])
            room = max(lists.MAX_ITEMS - self.counts[path], 0)
            if len(rows) > room:
                self.cut.add(path)
                rows = rows[:room]
            self.counts[path] += len(rows)
            kept.append(tuple(rows))


def _finish(out: _Out, mappings: Sequence[TableMapping], usage: dict) -> ListReading:
    inner = {
        path: InnerReading(
            tuple(rows), out.truncated or path in out.cut, "table",
            tuple(m for m in mappings if any(i.path == path for i in _mapped_lists(out.array, m))),
        )
        for path, rows in out.inner.items()
    }
    return ListReading("table", tuple(mappings), tuple(out.items), out.truncated, usage, inner=inner)


# --- split: one item per row, a list of single values in a cell -----------------------------------------------------


def _parts(
    inner: ArrayNode, mapping: TableMapping, rows: Sequence[Row], sections: bool, blocks: dict[str, Block],
    image: bool,
) -> list[dict[str, dict]]:
    """The inner items of a list of single values: each part of the item's cells in the column. A part is confident
    only when both the column and the separator were (their probabilities multiply)."""
    leaf = inner.leaves[0]
    col = mapping.columns[leaf.path]
    separator, probability = mapping.separators[inner.path]
    probability = None if sections else _times(mapping.probabilities[leaf.path], probability)
    out = []
    for row, cell in lists._cells(rows, col):
        for text in split_cell(blocks[cell.block_id].cells[cell.index].text, separator):
            record = _record(leaf, mapping.table, col, probability, [_with_text(row, cell, text)], blocks, image)
            out.append({leaf.path: record})
    return out


def _split(array: ArrayNode, mapping: TableMapping, out: _Out, blocks: dict[str, Block], image: bool) -> None:
    anchors, digits = _columns(array.leaves, mapping)
    sections = tables.sectioned(mapping.table, anchors, digits)
    lists_ = _mapped_lists(array, mapping)
    for rows in tables.items(mapping.table, anchors, digits):
        if out.full():
            return
        out.add(
            _item(array.leaves, mapping, rows, sections, blocks, image),
            {i.path: _parts(i, mapping, rows, sections, blocks, image) for i in lists_},
        )


# --- group: rows under group rows -----------------------------------------------------------------------------------


def _filled(row: Row, col: int) -> bool:
    cell = row.cells[col] if col < len(row.cells) else None
    return cell is not None and bool(cell.text)


def _is_group_row(row: Row, group: int, keys: Sequence[int]) -> bool:
    """The group column is filled and none of the inner list's key columns is. In a group table such a row is always
    a group row, never a wrapped line of the row above; only a total or balance label is not (it is read as one)."""
    return (
        _filled(row, group) and not any(_filled(row, k) for k in keys)
        and not tables._labelled(row, tables.TOTAL_LABELS | tables.BALANCE_LABELS)
    )


def _segments(table: LogicalTable, group: int, keys: Sequence[int]) -> list[tuple[Row | None, list[Row]]]:
    """The table's rows split at its group rows: each group row with the rows below it; the rows above the first one
    have no group row."""
    out: list[tuple[Row | None, list[Row]]] = [(None, [])]
    for row in table.rows:
        if _is_group_row(row, group, keys):
            out.append((row, []))
        else:
            out[-1][1].append(row)
    return out if out[0][1] else out[1:]


def _head(
    array: ArrayNode, mapping: TableMapping, row: Row | None, sections: bool, blocks: dict[str, Block], image: bool
) -> dict[str, dict]:
    """The outer item's records from its group row: the group's name fills the group's field, a mapped column of the
    row fills another. Without a group row (the rows above the first) every field is not found."""
    group = mapping.group
    out = {}
    for leaf in array.leaves:
        col, probability = mapping.columns[leaf.path], mapping.probabilities[leaf.path]
        if group is not None and leaf.path == group.leaf:
            col, probability = group.column, group.probability
        if row is None:
            col = None
        out[leaf.path] = _record(
            leaf, mapping.table, col, None if sections else probability, [row] if row is not None else [], blocks, image
        )
    return out


def _group(array: ArrayNode, mapping: TableMapping, out: _Out, blocks: dict[str, Block], image: bool) -> None:
    (inner,) = _mapped_lists(array, mapping)
    assert mapping.group is not None
    anchors, _ = _columns(inner.leaves, mapping)
    mapped = [c for leaf in inner.leaves if (c := mapping.columns[leaf.path]) is not None]
    keys = [c for c in anchors or mapped if c != mapping.group.column]
    segments = _segments(mapping.table, mapping.group.column, keys)
    body = replace(mapping.table, rows=tuple(r for _, rows in segments for r in rows))
    sections = _sectioned(inner.leaves, mapping, body)
    for head, rows in segments:
        if out.full():
            return
        part = replace(mapping.table, rows=tuple(rows))
        out.add(
            _head(array, mapping, head, sections, blocks, image),
            {inner.path: _read(inner.leaves, mapping, part, sections, blocks, image)},
        )


def inferred_group(array: ArrayNode, mapping: TableMapping) -> TableMapping | None:
    """A table the reply gave only an inner list's columns but that reads as a group table: its first row and at
    least one more only name something in the first column, with the inner list's key columns empty (a lab report's
    panels over their results). The mapping with that group filling the item's first text field, or None. The model
    didn't choose the group, so its names are never `high` (no probability). The first row must be a group row: a
    statement's table starts with a transaction, and its wrapped descriptions are not groups."""
    (inner,) = _mapped_lists(array, mapping)
    field_ = next((leaf for leaf in array.leaves if _is_text(leaf)), None)
    if field_ is None or 0 not in {mapping.columns[leaf.path] for leaf in inner.leaves if _is_text(leaf)}:
        return None
    anchors, _ = _columns(inner.leaves, mapping)
    mapped = [c for leaf in inner.leaves if (c := mapping.columns[leaf.path]) is not None]
    keys = [c for c in anchors or mapped if c != 0]
    rows = mapping.table.rows
    if not keys or not rows or not _is_group_row(rows[0], 0, keys):
        return None
    if sum(_is_group_row(r, 0, keys) for r in rows) < 2:
        return None
    return replace(mapping, group=GroupColumn(0, field_.path, None))


# --- the reading ----------------------------------------------------------------------------------------------------


def read_nested_table_list(
    array: ArrayNode, response: ParseResponse, call: Callable[[str, dict, int], models.Reply], *,
    instructions: str | None = None, image: bool = False,
) -> ListReading:
    """Reads a list with lists inside its items from the document's tables: one mapping call, then every row by code.
    Tables read with the row model (split, group) give the outer items; when the reply holds none of those but tables
    for the lists of single parents, the result is a "text" reading whose `by_parent` holds them, to be finished by
    `read_by_parent` once the text route has read the parents. With no usable table the route is "text". Tables for
    parents are ignored when others give the items. An httpx.HTTPStatusError from `call` propagates."""
    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    text = ListReading("text", (), (), False, usage)
    entries = lists.mapping_entries(array, response, instructions, lists.NESTED_REPLY_TOKENS)
    if not entries:
        return text
    reply = call(
        lists.mapping_prompt(array, entries, instructions), lists.mapping_schema(array, entries),
        lists.NESTED_REPLY_TOKENS,
    )
    usage.update(calls=1, prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens)
    chosen = [(m, s) for m in lists.parse_mapping(reply, array, entries) if (s := strategy(array, m)) is not None]
    chosen = [(g, "group") if s == "parent" and (g := inferred_group(array, m)) else (m, s) for m, s in chosen]
    rowwise = [(m, s) for m, s in chosen if s != "parent"]
    if not rowwise:
        return replace(text, by_parent=tuple(m for m, _ in chosen))

    blocks = {b.id: b for chunk in response.result.chunks for b in chunk.blocks}
    out = _Out(array)
    for mapping, kind in rowwise:
        (_split if kind == "split" else _group)(array, mapping, out, blocks, image)
        if out.truncated:
            break
    return _finish(out, [m for m, _ in rowwise], usage)


# --- by parent ------------------------------------------------------------------------------------------------------


def _position(item: dict[str, dict], order: dict[str, int]) -> int | None:
    """Where the parent starts in reading order: its earliest evidence block."""
    seen = [order[e["block_id"]] for record in item.values() for e in record["evidence"] if e["block_id"] in order]
    return min(seen) if seen else None


def read_by_parent(
    array: ArrayNode, pending: ListReading, parents: ListReading, response: ParseResponse, blocks: dict[str, Block],
    image: bool,
) -> ListReading:
    """Gives each parent of the text route's reading its inner list from tables (D11): each table of
    `pending.by_parent` belongs to the nearest parent above it, the one whose earliest evidence block comes last
    before the table in reading order, and a parent's tables are read in order. So a parent with nothing of its own
    (a statement's account with no transactions) takes no table from the parent below it. A parent with no table, or
    no evidence, gets an empty list; tables before the first parent are not read. `array` is the full list; the
    parents were read with `outer_only(array)`. Inner items count across parents toward MAX_ITEMS. A list with no
    table named gets no items. An error in `parents` gives no parents and no inner items."""
    order = {b.id: n for n, b in enumerate(b for chunk in response.result.chunks for b in chunk.blocks)}
    where = [_position(item, order) for item in parents.items]
    inner: dict[str, InnerReading] = {}
    for inner_list in array.arrays:
        named = [m for m in pending.by_parent if _mapped_lists(array, m)[0].path == inner_list.path]
        owned: list[list[TableMapping]] = [[] for _ in where]
        for m in sorted(named, key=lambda m: order[m.table.id]):
            above = [i for i, at in enumerate(where) if at is not None and at < order[m.table.id]]
            if above:
                owned[max(above, key=lambda i: (where[i], -i))].append(m)  # a tie goes to the first parent
        used: list[TableMapping] = []
        rows: list[tuple[dict[str, dict], ...]] = []
        total, cut = 0, False
        for mine in owned:
            items = []
            for m in mine:
                used.append(m)
                items += _read(inner_list.leaves, m, m.table, _sectioned(inner_list.leaves, m, m.table), blocks, image)
            room = max(lists.MAX_ITEMS - total, 0)
            cut = cut or len(items) > room
            total += min(len(items), room)
            rows.append(tuple(items[:room]))
        inner[inner_list.path] = InnerReading(tuple(rows), cut or parents.truncated, "table", tuple(used))
    return replace(parents, inner=inner)
