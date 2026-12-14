"""What an extraction prompt reads: the document as one line per block or table row, whole or the part a search finds
(M3 plan, Phase 4; N2, N4, N5, D5). Builds no prompt and calls no model except search's embed and rerank."""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from sqlalchemy.orm import Session

from docintel.db import ChunkSet, Document, ParseResult
from docintel.extract.schema import ITEM, LeafNode
from docintel.retrieval import indexing, search

# _Table is private: the grid chunks and row entries are made from
from docintel.retrieval.chunking import FURNITURE, _Table
from docintel.schema import Block, ParseResponse, RetrievalConfig, SearchHit

# Prompt tokens per character of the document part of extraction prompts: measured 0.32 on Tier B dev (arXiv, legal,
# accounting) and 0.26 on Tier A; at 0.254 a "5,000-token" context reached 7,355 prompt tokens (docs/m3-eval.md,
# Phase 6).
TOKENS_PER_CHAR = 0.33
TABLE_TOKENS_PER_CHAR = 0.47  # the same for table text
CONTEXT_TOKENS = 5_000  # B, the context budget per prompt: 2,500 lost fields to the context (docs/m3-eval.md, "B")
SEARCH_HITS = 10  # search hits per field; not varied: at B 5,000 the context misses 2 of 237 Tier B dev fields
MAX_MODEL_LEN = 8192  # the model server's --max-model-len
PROMPT_OVERHEAD = 362  # M2c's fixed prompt tokens (chat template and the like)
FRONT_TOKENS = 1_000  # the first page's share of every search context: Tier B dev 59 -> 73 of 87 (docs/m3-eval.md)

_HEADER = "Table header"
_ROW = "Table row"
_MODEL_FIGURE = "Figure, described by a model (not the document's text)"
_WORDS = re.compile(r"\s+")


@dataclass(frozen=True)
class Line:
    id: str  # "p1-b3", or a table row "p3-b2.r4"
    block_id: str
    row: int | None  # the row number as in the block's `cells`, for a table row
    page: int
    text: str  # the rendered line, "[id] Type: text"
    tokens: int  # math.ceil(len(text) * ratio)


@dataclass(frozen=True)
class DocumentView:
    lines: tuple[Line, ...]  # reading order
    tokens: int  # sum of line tokens


@dataclass(frozen=True)
class GroupContext:
    strategy: Literal["document", "search"]
    lines: tuple[Line, ...]  # reading order
    ids: tuple[str, ...]  # the lines' ids, in order: reply_schema's enum
    context_blocks: tuple[str, ...]  # unique block ids of the lines, in reading order (N4)
    tokens: int


def _collapse(text: str) -> str:
    return _WORDS.sub(" ", text).strip()


def _line(id: str, block: Block, row: int | None, text: str, ratio: float) -> Line:
    return Line(id, block.id, row, block.bbox.page, text, math.ceil(len(text) * ratio))


def _figure_parts(block: Block) -> str:
    parts = [block.description, f"Text in the figure: {block.figure_text}" if block.figure_text else None]
    if block.chart:
        parts += ["; ".join(f"{c}: {v}" for c, v in zip(block.chart.columns, row)) for row in block.chart.rows]
    return " | ".join(p for p in (_collapse(p) for p in parts if p) if p)


def _table_lines(block: Block, table: _Table) -> list[Line]:
    lines = []
    for r in range(table.n_rows):
        cells, previous = [], None
        for i in table.grid[r]:
            if i < 0 or i != previous:  # a cell merged across columns appears once
                cells.append(table.text_of(i))
            previous = i
        if not any(cells):
            continue
        label = _HEADER if r < table.header_rows else _ROW
        id = f"{block.id}.r{r}"
        lines.append(_line(id, block, r, f"[{id}] {label}: {' | '.join(cells)}".rstrip(), TABLE_TOKENS_PER_CHAR))
    return lines


def document_view(response: ParseResponse) -> DocumentView:
    """The result's blocks in reading order, one line each (a table with cells: one line per row)."""
    blocks = [b for c in response.result.chunks for b in c.blocks]
    pages: dict[str, set[int]] = {}
    for b in blocks:
        if b.type in FURNITURE:
            pages.setdefault(_collapse(b.content), set()).add(b.bbox.page)
    n_pages = max(response.usage.num_pages, 1)
    seen: set[str] = set()
    lines: list[Line] = []
    for b in blocks:
        text = _collapse(b.content)
        if b.type in FURNITURE and len(pages[text]) * 2 >= n_pages:  # on half the pages or more: once, the first
            if text in seen:
                continue
            seen.add(text)
        if b.type == "Figure" and (b.description or b.figure_text or b.chart) and (parts := _figure_parts(b)):
            lines.append(_line(b.id, b, None, f"[{b.id}] {_MODEL_FIGURE}: {parts}", TOKENS_PER_CHAR))
        elif b.type == "Table" and (table := _Table.of(b)) is not None:
            lines += _table_lines(b, table)
        elif text:
            lines.append(_line(b.id, b, None, f"[{b.id}] {b.type}: {text}", TOKENS_PER_CHAR))
    return DocumentView(tuple(lines), sum(line.tokens for line in lines))


def choose_strategy(view: DocumentView, budget: int = CONTEXT_TOKENS) -> Literal["document", "search"]:
    return "document" if view.tokens <= budget else "search"


def _context(strategy: Literal["document", "search"], lines: Sequence[Line]) -> GroupContext:
    return GroupContext(
        strategy=strategy, lines=tuple(lines), ids=tuple(line.id for line in lines),
        context_blocks=tuple(dict.fromkeys(line.block_id for line in lines)), tokens=sum(line.tokens for line in lines),
    )


def document_context(view: DocumentView) -> GroupContext:
    return _context("document", view.lines)


def field_query(leaf: LeafNode) -> str:
    """The field's name, title and description as a plain query: a description is not a websearch query, so quotes,
    a leading "-" and the word "or" (which `search.run` would read as syntax) are dropped."""
    name = " ".join(s.replace("_", " ") for s in leaf.segments if s != ITEM)
    text = ". ".join(p for p in (name, leaf.title, leaf.description) if p)
    words = (w.lstrip("-") for w in text.replace('"', "").split())
    return " ".join(w for w in words if w and w.lower() != "or")


def search_context(
    session: Session, chunk_set: ChunkSet, view: DocumentView, group: Sequence[LeafNode],
    budget: int = CONTEXT_TOKENS, hits: int = SEARCH_HITS,
) -> GroupContext:
    """The lines of the document's first page, furniture included, in reading order while they stay within
    `min(FRONT_TOKENS, budget)` (it stops at the first line that would pass it; 0 turns it off), then the lines of
    the group's fields' search hits: best first, round-robin across fields, within the rest of `budget`. All put back
    in reading order. The chunk set leaves page furniture out, so search alone never returns a margin stamp."""
    by_block: dict[str, list[int]] = {}
    for k, line in enumerate(view.lines):
        by_block.setdefault(line.block_id, []).append(k)

    def header(k: int) -> bool:
        line = view.lines[k]
        return line.row is not None and line.text.startswith(f"[{line.id}] {_HEADER}: ")

    def positions(hit: SearchHit) -> set[int]:
        out: set[int] = set()
        for cite in hit.blocks:
            block = by_block.get(cite.id, [])  # absent: an empty block, or a header collapsed into its first one
            rows = [k for k in block if view.lines[k].row is not None]
            if cite.rows and rows:
                first, last = cite.rows[0], cite.rows[-1]
                out |= {k for k in rows if header(k) or first <= view.lines[k].row <= last}
            else:
                out |= set(block)
        return out

    per_field = [search.run(session, chunk_set, field_query(leaf), limit=hits) for leaf in group]
    taken: set[int] = set()
    used = 0
    if view.lines:
        first_page = min(line.page for line in view.lines)
        for k, line in enumerate(view.lines):
            if line.page != first_page:
                continue
            if used + line.tokens > min(FRONT_TOKENS, budget):
                break
            taken.add(k)
            used += line.tokens
    for rank in range(max(map(len, per_field), default=0)):
        for found in per_field:
            if rank >= len(found):
                continue
            new = positions(found[rank]) - taken
            cost = sum(view.lines[k].tokens for k in new)
            if used + cost <= budget:
                taken |= new
                used += cost
    return _context("search", [view.lines[k] for k in sorted(taken)])


def find_chunk_set(session: Session, document: Document, result: ParseResult) -> ChunkSet | None:
    """The document's own set when its retrieval is on and one exists, else the default setting's; None if neither.
    Never builds, writes or queues anything."""
    retrieval = RetrievalConfig.model_validate(document.retrieval)
    if retrieval.enabled and (own := indexing.find_set(session, result.id, retrieval)) is not None:
        return own
    return indexing.find_set(session, result.id, RetrievalConfig())
