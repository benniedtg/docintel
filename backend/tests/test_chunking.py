"""Variable chunking (SPEC.md §5, M2a DoD "Chunks follow the rules"): each rule on synthetic blocks, then the rules
as properties over the parsed generated fixtures."""

import pytest

from lexer_studio.retrieval import chunking
from lexer_studio.retrieval.chunking import FURNITURE, HEADERS, entries
from lexer_studio.schema import (
    BBox, Block, ChartData, Chunk, ChunkOut, Cite, FullResult, GranularConfidence, ParseResponse, TableCell, Usage, VLMReading,
)

SIZE = 200  # chunks of 150-250 characters
LO, HI = 0.75 * SIZE, 1.25 * SIZE


def block(id: str, type: str = "Text", content: str = "", *, page: int = 1, top: float = 0.1, height: float = 0.02,
          left: float = 0.1, width: float = 0.8, level: int | None = None, cells: list[TableCell] | None = None,
          table_format: str | None = None) -> Block:
    return Block(
        id=id, type=type, content=content, confidence="high", granular_confidence=GranularConfidence(parse_confidence=0.9),
        bbox=BBox(left=left, top=top, width=width, height=height, page=page, original_page=page),
        level=level, cells=cells, table_format=table_format,
    )


def response(blocks: list[Block]) -> ParseResponse:
    pages = max(b.bbox.page for b in blocks)
    return ParseResponse(
        job_id="job_x", duration=0, document_id="doc_x", status="succeeded", pages=[], usage=Usage(num_pages=pages),
        result=FullResult(chunks=[Chunk(content="", embed="", blocks=blocks)]),
    )


def text(n: int, tag: str = "x") -> str:
    """Exactly n characters of sentences."""
    out, i = "", 0
    while len(out) < n:
        out += f"Sentence {i} about {tag} has a few words. "
        i += 1
    out = out[: n - 1]
    return (out[:-1] + "s" if out.endswith(" ") else out) + "."


def chunks(blocks: list[Block], size: int = SIZE) -> list[ChunkOut]:
    return [e for e in entries(response(blocks), size) if e.kind == "chunk"]


def ids(cs: list[ChunkOut]) -> list[list[str]]:
    return [c.block_ids for c in cs]


def stack(specs: list[tuple], gap: float = 0.01, page: int = 1, top: float = 0.05) -> list[Block]:
    """Blocks laid out top to bottom: (id, type, content[, extra kwargs])."""
    out = []
    for spec in specs:
        id, type, content, *extra = spec
        kw = extra[0] if extra else {}
        out.append(block(id, type, content, page=kw.pop("page", page), top=kw.pop("top", top), **kw))
        top += 0.02 + gap
    return out


# --- rules on synthetic blocks ----------------------------------------------------------------------------------


def test_groups_start_at_each_header():
    blocks = stack([
        ("t", "Title", "Handbook"),
        ("a", "Text", text(170, "intro")),
        ("h1", "Section Header", "Returns", {"level": 1}),
        ("b", "Text", text(170, "returns")),
        ("h2", "Section Header", "Fuel", {"level": 1}),
        ("c", "Text", text(170, "fuel")),
    ])
    assert ids(chunks(blocks)) == [["t", "a"], ["h1", "b"], ["h2", "c"]]


def test_small_groups_merge_forward_and_the_last_backward():
    blocks = stack([
        ("h1", "Section Header", "One", {"level": 1}), ("a", "Text", text(50)),
        ("h2", "Section Header", "Two", {"level": 1}), ("b", "Text", text(50)),
        ("h3", "Section Header", "Three", {"level": 1}), ("c", "Text", text(170)),
        ("h4", "Section Header", "Four", {"level": 1}), ("d", "Text", text(30)),
    ])
    cs = chunks(blocks)
    assert ids(cs) == [["h1", "a", "h2", "b"], ["h3", "c", "h4", "d"]]
    assert all(len(c.content) <= HI for c in cs)


def test_a_header_stays_with_the_block_after_it():
    blocks = stack([("h0", "Section Header", "Before", {"level": 1}), ("a", "Text", text(180))]) + [
        block("h1", "Section Header", "Across the page break", level=1, top=0.95),
        block("b", "Text", text(180), page=2, top=0.05),
    ]
    assert ids(chunks(blocks)) == [["h0", "a"], ["h1", "b"]]


def test_a_figure_keeps_its_caption_written_once():
    caption = "Figure 3: Sorter layout at the Perth hub"
    blocks = stack([
        ("a", "Text", text(140)),
        ("fig", "Figure", caption, {"height": 0.3}),
        ("cap", "Text", caption),
        ("b", "Text", text(140)),
    ])
    cs = chunks(blocks)
    holder = next(c for c in cs if "fig" in c.block_ids)
    assert "cap" in holder.block_ids
    assert holder.content.count(caption) == 1
    assert sum(c.content.count(caption) for c in cs) == 1


def test_an_enhanced_figure_is_searchable_with_its_chart_and_caption():
    caption = "Figure 3. Distribution volume."
    description = "Throughput increased in the second period."
    blocks = stack([
        ("t", "Title", "Distribution"),
        ("fig", "Figure", description),
        ("cap", "Text", caption),
    ])
    figure = blocks[1]
    figure.description = description
    figure.vlm = VLMReading(scope="figure", model="Qwen", revision="test", before=caption)
    figure.figure_text = "Pallets per hour"
    figure.chart = ChartData(columns=["Period", "Volume"], rows=[["2", "30"]])
    current = entries(response(blocks))
    looks_up = next(e for e in current if e.kind == "figure")
    assert looks_up.block_ids == ["fig"]
    assert [c.id for c in looks_up.cites] == ["fig"]
    assert looks_up.embed.splitlines() == [
        "Distribution", caption, description, "Pallets per hour", "Period: 2; Volume: 30",
    ]
    assert any(description in e.content and caption in e.content for e in current if e.kind == "chunk")


def test_a_list_run_stays_whole():
    items = [(f"li{i}", "List Item", f"Item {i}: check tyres, lights and mirrors.") for i in range(4)]
    blocks = stack([("a", "Text", text(120)), *items, ("b", "Text", text(120))])
    holder = [c for c in chunks(blocks) if "li0" in c.block_ids]
    assert len(holder) == 1 and all(f"li{i}" in holder[0].block_ids for i in range(4))


def six(gaps: list[float], **where) -> list[Block]:
    """Six 80-character blocks (490 with separators) with these gaps after the first five; `where` places some."""
    blocks, top = [], 0.05
    for k, id in enumerate("abcdef"):
        blocks.append(block(id, "Text", text(80, id), **{"top": top, **where.get(id, {})}))
        top += 0.02 + (gaps[k] if k < 5 else 0)
    return blocks


def test_an_oversized_group_splits_at_the_largest_gap():
    # Evenness alone would split after "c"; the larger gap after "b" wins.
    assert ids(chunks(six([0.01, 0.06, 0.01, 0.01, 0.01]))) == [["a", "b"], ["c", "d"], ["e", "f"]]


def test_gaps_that_leave_both_sides_big_enough_are_preferred():
    # The large gap after "a" would leave 80 characters on its left, under the minimum: the most even split wins.
    assert ids(chunks(six([0.08, 0.01, 0.01, 0.01, 0.01]))) == [["a", "b", "c"], ["d", "e", "f"]]


def test_a_page_break_counts_as_the_largest_gap():
    on_page_2 = {id: {"page": 2, "top": 0.05 + 0.03 * k} for k, id in enumerate("cdef")}
    assert ids(chunks(six([0.01] * 5, **on_page_2))) == [["a", "b"], ["c", "d"], ["e", "f"]]


def test_a_column_change_counts_as_the_largest_gap():
    left = {id: {"width": 0.4} for id in "ab"}
    right = {id: {"top": 0.05 + 0.03 * k, "left": 0.55, "width": 0.4} for k, id in enumerate("cdef")}
    assert ids(chunks(six([0.01] * 5, **left, **right))) == [["a", "b"], ["c", "d"], ["e", "f"]]


def test_a_long_text_block_splits_at_sentence_ends():
    long = text(900, "policy")
    cs = chunks([block("h", "Section Header", "Leave policy", level=1), block("a", "Text", long, top=0.2)])
    assert len(cs) > 1
    assert all(len(c.content) <= HI for c in cs)
    assert cs[0].block_ids == ["h", "a"] and all(c.block_ids == ["a"] for c in cs[1:])
    body = [c.content.removeprefix("## Leave policy\n\n") for c in cs]
    assert all(part.endswith(".") for part in body)
    assert " ".join(body).split() == long.split()


def table(rows: list[list[str]], header_rows: int = 1, row_spans: dict[tuple[int, int], int] | None = None,
          table_format: str = "markdown", id: str = "tbl", top: float = 0.2, page: int = 1, left: float = 0.1) -> Block:
    row_spans = row_spans or {}
    covered = {(r + k, c) for (r, c), n in row_spans.items() for k in range(1, n)}
    cells = [
        TableCell(row=r, col=c, row_span=row_spans.get((r, c), 1), col_span=1, text=t, is_column_header=r < header_rows,
                  is_row_header=False, bbox=BBox(left=left + 0.2 * c, top=top + 0.02 * r, width=0.2, height=0.02,
                                                 page=page, original_page=page))
        for r, row in enumerate(rows) for c, t in enumerate(row) if (r, c) not in covered
    ]
    if table_format == "html":
        content = "<table>" + "".join("<tr>" + "".join(f"<td>{t}</td>" for t in row) + "</tr>" for row in rows) + "</table>"
    else:
        content = "\n".join("| " + " | ".join(row) + " |" for row in rows)
    return block(id, "Table", content, top=top, height=0.02 * len(rows), cells=cells, table_format=table_format,
                 page=page)


def test_an_oversized_table_splits_between_rows_and_repeats_its_header():
    rows = [["Depot", "Code", "Vans"]] + [[f"Depot {i}", f"DEP-{i:03d}", str(10 + i)] for i in range(20)]
    # Rows 5 and 6 share one merged "Depot" cell: they must stay in one part.
    tbl = table(rows, row_spans={(5, 0): 2})
    cs = chunks([tbl])
    assert len(cs) > 1
    header = "| Depot | Code | Vans |"
    assert all(c.content.startswith(header + "\n| --- | --- | --- |\n") for c in cs)
    parts = [c.cites[0].rows for c in cs]
    assert parts[0][0] == 1 and parts[-1][1] == 20
    assert all(b[0] == a[1] + 1 for a, b in zip(parts, parts[1:]))  # contiguous, no overlap
    assert all(last != 5 for _, last in parts)  # never a boundary between rows 5 and 6
    assert all(len(c.content) <= HI for c in cs)


def test_html_table_parts_keep_their_spans():
    rows = [["Depot", "Code", "Vans"]] + [[f"Depot {i}", f"DEP-{i:03d}", str(10 + i)] for i in range(12)]
    cs = chunks([table(rows, row_spans={(3, 0): 2}, table_format="html")], size=400)
    assert len(cs) > 1
    assert all(c.content.startswith("<table><tr><th>Depot</th><th>Code</th><th>Vans</th></tr>") for c in cs)
    assert sum('rowspan="2"' in c.content for c in cs) == 1


def test_header_and_footer_are_listed_but_not_written():
    blocks = [
        block("hd", "Header", "NORTHWIND CONFIDENTIAL", top=0.01),
        block("a", "Text", text(180), top=0.1),
        block("ft", "Footer", "Page 1", top=0.97),
        block("b", "Text", text(180), page=2, top=0.1),
    ]
    cs = chunks(blocks)
    assert [i for c in cs for i in c.block_ids] == ["hd", "a", "ft", "b"]
    assert not any("CONFIDENTIAL" in c.content + c.embed or "Page 1" in c.content + c.embed for c in cs)
    assert all(cite.type not in FURNITURE for c in cs for cite in c.cites)


def test_embed_writes_tables_as_records():
    tbl = table([["Depot", "Vans"], ["Perth", "42"], ["Melbourne", "57"]], top=0.3)
    blocks = stack([("h", "Section Header", "Fleet", {"level": 1}), ("cap", "Text", "Table 2: Vans by depot")]) + [tbl]
    c = chunks(blocks)[0]
    assert c.embed == "Fleet\n\nTable 2: Vans by depot\n\nColumns: Depot | Vans\nDepot: Perth; Vans: 42\nDepot: Melbourne; Vans: 57"
    assert c.content.endswith(tbl.content)  # an unsplit table keeps its own content


def test_heading_path_prefixes_embed():
    blocks = stack([
        ("t", "Title", "Operations Handbook"),
        ("a", "Text", text(170, "intro")),
        ("h", "Section Header", "Fleet", {"level": 1}),
        ("s", "Section Header", "Maintenance", {"level": 2}),
        ("b", "Text", text(170, "service")),
        ("c", "Text", text(170, "tyres")),
    ])
    cs = chunks(blocks)
    assert cs[1].embed.startswith("Operations Handbook\n\nFleet\n\nMaintenance\n\n")
    assert cs[2].embed.startswith("Operations Handbook › Fleet › Maintenance\n\n")


def test_table_rows_are_entries_citing_their_cells():
    blocks = stack([("h", "Section Header", "Fleet", {"level": 1}), ("cap", "Text", "Table 2: Vans by depot")]) + [
        table([["Depot", "Vans"], ["Perth", "42"], ["Melbourne", "57"]], top=0.3)
    ]
    rows = [e for e in entries(response(blocks), SIZE) if e.kind == "table_row"]
    assert [r.content for r in rows] == ["Table 2: Vans by depot — Depot: Perth; Vans: 42",
                                         "Table 2: Vans by depot — Depot: Melbourne; Vans: 57"]
    assert rows[0].embed == "Fleet\nTable 2: Vans by depot — Depot: Perth; Vans: 42"
    cite = rows[1].cites[0]
    assert cite.id == "tbl" and cite.rows == [2, 2] and [(c.row, c.col) for c in cite.cells] == [(2, 0), (2, 1)]
    assert [r.ordinal for r in rows] == [1, 2]  # after the chunks


def test_same_input_same_chunks():
    blocks = stack([("t", "Title", "Handbook"), ("a", "Text", text(900)), ("h", "Section Header", "B", {"level": 1}),
                    ("b", "Text", text(400))])
    r = response(blocks)
    assert entries(r) == entries(r) == entries(ParseResponse.model_validate_json(r.model_dump_json()))


# --- tables continued on the next page (M2c Phase 4, D4) ------------------------------------------------------------

COLS = ["Date", "Van", "Cost"]
DATA = [[f"2026-09-{d:02d}", f"NW-{100 + d}", f"{d}.50"] for d in range(1, 9)]
CAPTION = "Table 1: Van costs"


def continued(second: Block, *, after_first: tuple[Block, ...] = (), on_page_2: tuple[Block, ...] = (),
              after_second: tuple[Block, ...] = ()) -> list[Block]:
    """Table 1 ends page 1, its caption printed above it but read after it (as the parser reads captions); then
    page 2 starts with `on_page_2` and the second table."""
    first = table([COLS, *DATA[:4]], id="t1", top=0.7)
    caption = block("cap", "Text", CAPTION, top=0.65)
    return [first, caption, *after_first, *on_page_2, second, *after_second]


def links(blocks: list[Block]) -> dict[str, str]:
    body = [b for b in blocks if b.type not in FURNITURE]
    return chunking._continuations(body, chunking._table_captions(body))


def rows_of(blocks: list[Block], block_id: str) -> list[str]:
    return [e.content for e in entries(response(blocks), SIZE) if e.kind == "table_row" and e.block_ids == [block_id]]


def test_a_headerless_continuation_takes_the_first_parts_names_and_caption():
    blocks = continued(table(DATA[4:], header_rows=0, id="t2", top=0.05, page=2))
    assert links(blocks) == {"t2": "t1"}
    assert rows_of(blocks, "t2")[0] == f"{CAPTION} — Date: 2026-09-05; Van: NW-105; Cost: 5.50"
    part = next(c for c in chunks(blocks) if c.block_ids == ["t2"])  # in a chunk of its own, away from its caption
    assert part.embed.startswith(f"{CAPTION}\nColumns: Date | Van | Cost\nDate: 2026-09-05;")
    assert part.content == blocks[-1].content  # content doesn't change


def test_a_continuation_repeating_its_header_keeps_its_records_and_gains_the_caption(monkeypatch):
    blocks = continued(table([COLS, *DATA[4:]], id="t2", top=0.05, page=2))
    after = rows_of(blocks, "t2")
    monkeypatch.setattr(chunking, "_continuations", lambda body, captions: {})
    before = rows_of(blocks, "t2")
    assert before[0] == "Date: 2026-09-05; Van: NW-105; Cost: 5.50"
    assert after == [f"{CAPTION} — {r}" for r in before]


def test_a_flagged_header_row_that_doesnt_repeat_the_names_is_data():
    # A parser may flag a continuation's first data row as a column header (it does on ledger.pdf's page 2).
    blocks = continued(table(DATA[4:], header_rows=1, id="t2", top=0.05, page=2))
    assert len(rows_of(blocks, "t2")) == 4
    assert rows_of(blocks, "t2")[0] == f"{CAPTION} — Date: 2026-09-05; Van: NW-105; Cost: 5.50"


def test_a_chain_of_continuations_resolves_to_the_first_part():
    blocks = continued(table(DATA[4:6], header_rows=0, id="t2", top=0.05, page=2),
                       after_second=(table(DATA[6:], header_rows=0, id="t3", top=0.05, page=3),))
    assert links(blocks) == {"t2": "t1", "t3": "t1"}
    assert rows_of(blocks, "t3")[0].startswith(f"{CAPTION} — Date: 2026-09-07;")


@pytest.mark.parametrize("case", ["heading before", "caption before", "own caption", "other column count",
                                  "columns shifted", "not last on its page"])
def test_no_link(case):
    second = table(DATA[4:], header_rows=0, id="t2", top=0.1, page=2)
    kw = {}
    if case == "heading before":
        kw["on_page_2"] = (block("h", "Section Header", "Fuel", page=2, top=0.05, level=1),)
    elif case == "caption before":
        kw["on_page_2"] = (block("c2", "Text", "Table 2: Fuel costs", page=2, top=0.05),)
    elif case == "own caption":  # read after it, like Table 1's: a table of its own
        kw["after_second"] = (block("c2", "Text", "Table 2: Fuel costs", page=2, top=0.05),)
    elif case == "other column count":
        second = table([r[:2] for r in DATA[4:]], header_rows=0, id="t2", top=0.1, page=2)
    elif case == "columns shifted":
        second = table(DATA[4:], header_rows=0, id="t2", top=0.1, page=2, left=0.1 + 0.03)
    elif case == "not last on its page":
        kw["after_first"] = (block("n", "Text", "Costs exclude GST.", top=0.9),)
    assert links(continued(second, **kw)) == {}


def test_columns_within_the_tolerance_still_link():
    assert links(continued(table(DATA[4:], header_rows=0, id="t2", top=0.1, page=2, left=0.1 + 0.015))) == {"t2": "t1"}


# --- the rules as properties over the generated fixtures ---------------------------------------------------------

# --- table summaries (M2c Phase 7) ----------------------------------------------------------------------------------

SUMMARY = "Vans kept at each depot."


def test_a_summary_goes_into_embed_after_the_caption_and_nowhere_else():
    tbl = table([["Depot", "Vans"], ["Perth", "42"], ["Melbourne", "57"]], top=0.3)
    blocks = stack([("h", "Section Header", "Fleet", {"level": 1}), ("cap", "Text", "Table 2: Vans by depot")]) + [tbl]
    plain, summed = entries(response(blocks), SIZE), entries(response(blocks), SIZE, {"tbl": SUMMARY})
    assert summed[0].embed == (f"Fleet\n\nTable 2: Vans by depot\n\n{SUMMARY}\nColumns: Depot | Vans\n"
                               "Depot: Perth; Vans: 42\nDepot: Melbourne; Vans: 57")
    assert summed[0].content == plain[0].content
    assert summed[1:] == plain[1:]  # the row entries
    assert entries(response(blocks), SIZE, {}) == plain


def test_every_chunk_holding_a_split_table_has_its_summary_once():
    rows = [["Depot", "Code", "Vans"]] + [[f"Depot {i}", f"DEP-{i:03d}", str(10 + i)] for i in range(20)]
    plain = chunks([table(rows)])
    summed = [e for e in entries(response([table(rows)]), SIZE, {"tbl": SUMMARY}) if e.kind == "chunk"]
    assert len(summed) > 1
    assert all(c.embed.count(SUMMARY) == 1 and c.embed.startswith(f"{SUMMARY}\nColumns: Depot | Code | Vans\n")
               for c in summed)
    assert [c.content for c in summed] == [c.content for c in plain]


def test_a_continuation_away_from_its_caption_has_the_caption_then_its_summary():
    blocks = continued(table(DATA[4:], header_rows=0, id="t2", top=0.05, page=2))
    cs = [e for e in entries(response(blocks), SIZE, {"t1": "First part.", "t2": "Second part."}) if e.kind == "chunk"]
    part = next(c for c in cs if c.block_ids == ["t2"])
    assert part.embed.startswith(f"{CAPTION}\nSecond part.\nColumns: Date | Van | Cost\nDate: 2026-09-05;")


def test_a_table_text_holds_the_caption_names_and_first_rows():
    rows = [["Depot", "Vans"]] + [[f"Depot {i}", str(i)] for i in range(25)]
    blocks = stack([("cap", "Text", "Table 2: Vans by depot")]) + [table(rows, top=0.3), block("t0", "Table", "| a |", top=0.9)]
    texts = chunking.table_texts(response(blocks))
    assert list(texts) == ["tbl"]  # a table without recognized cells has none
    lines = texts["tbl"].split("\n")
    assert lines[:3] == ["Caption: Table 2: Vans by depot", "Columns: Depot | Vans", "Depot: Depot 0; Vans: 0"]
    assert lines[-1] == "Depot: Depot 19; Vans: 19" and len(lines) == 22


def test_a_continuations_table_text_has_the_first_parts_caption_and_names():
    blocks = continued(table(DATA[4:], header_rows=0, id="t2", top=0.05, page=2))
    texts = chunking.table_texts(response(blocks))
    assert texts["t2"].startswith(f"Caption: {CAPTION}\nColumns: Date | Van | Cost\nDate: 2026-09-05;")


def test_a_long_table_text_is_cut_between_records(monkeypatch):
    rows = [["Depot", "Vans"]] + [[f"Depot {i}", str(i)] for i in range(10)]
    full = chunking.table_texts(response([table(rows)]))["tbl"].split("\n")
    monkeypatch.setattr(chunking, "SUMMARY_CHARS", 120)
    cut = chunking.table_texts(response([table(rows)]))["tbl"]
    assert len(cut) <= 120 and 2 < len(cut.split("\n")) < len(full)
    assert cut.split("\n") == full[: len(cut.split("\n"))]


FIXTURES = ["digital.pdf", "tables.pdf", "mixed.pdf", "long.pdf", "handbook.pdf"]


def check_rules(r: ParseResponse, size: int) -> None:
    lo, hi = 0.75 * size, 1.25 * size
    blocks = [b for c in r.result.chunks for b in c.blocks]
    by_id = {b.id: b for b in blocks}
    body = [b for b in blocks if b.type not in FURNITURE]
    es = entries(r, size)
    cs = [e for e in es if e.kind == "chunk"]
    n = [len(c.content) for c in cs]

    for i, c in enumerate(cs):
        # Sizes in range, except where a rule can't reach it.
        if n[i] > hi:
            kept = [x for x in c.cites if x.type not in HEADERS]
            assert len(kept) == 1 and kept[0].type == "Table", f"chunk {i} is {n[i]} characters"
        if n[i] < lo and len(cs) > 1:
            neighbour = n[i + 1] if i + 1 < len(cs) else n[i - 1]
            assert n[i] + 2 + neighbour > hi, f"chunk {i} ({n[i]}) could have merged"
        # No chunk ends with a header (unless the document does).
        if c is not cs[-1]:
            assert c.cites[-1].type not in HEADERS
        assert all(i in by_id for i in c.block_ids) and all(x.id in by_id for x in c.cites)

    # Every non-furniture block is in a chunk; only split blocks are in several.
    holders: dict[str, list[ChunkOut]] = {}
    for c in cs:
        for x in c.cites:
            holders.setdefault(x.id, []).append(c)
    for b in body:
        assert b.id in holders, f"{b.id} is in no chunk"
        if len(holders[b.id]) > 1:
            cites = [x for c in holders[b.id] for x in c.cites if x.id == b.id]
            assert all(x.rows for x in cites) if b.type == "Table" else len(b.content) > hi / 2

    # Table parts cover every data row once, in order.
    for b in body:
        parts = [x.rows for c in holders.get(b.id, []) for x in c.cites if x.id == b.id and x.rows]
        if parts:
            assert all(q[0] == p[1] + 1 for p, q in zip(parts, parts[1:]))

    # Figures with their captions; short list runs whole.
    for k, b in enumerate(body):
        if b.type == "Figure" and b.content.strip() and k + 1 < len(body) and body[k + 1].content.strip() == b.content.strip():
            assert holders[b.id] == holders[body[k + 1].id]
    run: list[Block] = []
    for b in body + [block("end", "Text", "")]:
        if b.type == "List Item":
            run.append(b)
            continue
        if len(run) > 1 and sum(len(x.content) + 4 for x in run) <= hi / 2:
            assert all(holders[x.id] == holders[run[0].id] for x in run)
        run = []

    assert es == entries(ParseResponse.model_validate_json(r.model_dump_json()), size)


@pytest.mark.parametrize("size", [500, 1000, 2000])
@pytest.mark.parametrize("name", FIXTURES)
def test_fixture_chunks_follow_the_rules(parsed, name, size):
    response_, _ = parsed(name)
    check_rules(response_, size)


def test_ledger_rows_on_continued_pages_have_the_column_names(parsed):
    r, _ = parsed("ledger.pdf")
    rows = [e for e in entries(r, 1000) if e.kind == "table_row"]
    later = [e.content for e in rows if e.pages[0] in (2, 3)]
    assert len(rows) == 46 and later  # every data row, the page-2 part's first one too
    assert all(e.startswith("Table 1: Van maintenance, September 2026 — Date: ") and "; Van: " in e and "; Work: " in e
               and "; Cost: " in e for e in later)


@pytest.mark.parametrize("name", FIXTURES)
def test_other_fixtures_change_only_by_continuation_captions(parsed, name, monkeypatch):
    r, _ = parsed(name)
    after = entries(r, 1000)
    body = [b for c in r.result.chunks for b in c.blocks if b.type not in FURNITURE]
    captions = chunking._table_captions(body)
    linked = {u: captions[t][1] for u, t in chunking._continuations(body, captions).items() if t in captions}
    monkeypatch.setattr(chunking, "_continuations", lambda body, captions: {})
    before = entries(r, 1000)
    assert len(before) == len(after)
    for b, a in zip(before, after, strict=True):
        assert (b.kind, b.block_ids, b.pages, b.cites, b.content if b.kind == "chunk" else "") == (
            a.kind, a.block_ids, a.pages, a.cites, a.content if a.kind == "chunk" else "")
        caption = next((linked[i] for i in a.block_ids if i in linked), None)
        if caption is None:
            assert a == b
        elif a.kind == "chunk":  # unchanged, or the caption added before the part (when the chunk lacks it)
            assert a.embed == b.embed or a.embed.replace(f"{caption}\n", "", 1) == b.embed
        else:  # the same record, titled with the first part's caption
            assert a.content == f"{caption} — {b.content.split(' — ', 1)[-1]}"


@pytest.mark.parametrize("name", ["tables.pdf", "handbook.pdf", "ledger.pdf"])
def test_summaries_change_only_the_embed_text_of_chunks_holding_their_tables(parsed, name):
    r, _ = parsed(name)
    texts = chunking.table_texts(r)
    assert texts
    summaries = {k: f"Summary of table {k}." for k in texts}
    plain, summed = entries(r, 1000), entries(r, 1000, summaries)
    assert len(plain) == len(summed)
    for p, s in zip(plain, summed, strict=True):
        assert s.model_copy(update={"embed": p.embed}) == p
        embed = s.embed
        for k in (s.block_ids if s.kind == "chunk" else []):
            if k in summaries:
                assert embed.count(summaries[k]) == 1
                embed = embed.replace(f"{summaries[k]}\n", "", 1)
        assert embed == p.embed


@pytest.mark.parametrize("golden_name", ["search_golden.json", "ledger_golden.json"])
def test_golden_search_texts_are_on_their_pages(parsed, golden_name):
    """Each expected text of a golden file (tests/fixtures/*_golden.json) is in a block on its labelled page (a
    needs_all item: each on its own page) and in an index entry; a question naming a page names that one. Answerable
    items have answers; unanswerable ones have no expected text, page or answer."""
    import json
    import re

    from tests.fixtures.make_fixtures import OUT

    golden = json.loads((OUT.parent / golden_name).read_text())
    r, _ = parsed(golden["fixture"])
    blocks = [(b.bbox.page, " ".join(b.content.split())) for c in r.result.chunks for b in c.blocks]
    index = [" ".join(e.content.split()) for e in entries(r)]
    for q in golden["queries"]:
        if not q.get("answerable", True):
            assert not q["expect"] and "answer" not in q and "page" not in q, q["query"]
            continue
        pages = q["page"] if q.get("needs_all") else [q["page"]] * len(q["expect"])
        assert q["expect"] and q["answer"] and len(pages) == len(q["expect"]), q["query"]
        if named := re.search(r"\bpage (\d+)", q["query"]):
            assert int(named[1]) == q["page"], q["query"]
        for text_, page in zip(q["expect"], pages, strict=True):
            assert any(p == page and text_ in b for p, b in blocks), (q["query"], text_, page)
            assert any(text_ in e for e in index), (q["query"], text_)


def test_haystack_filler_states_no_golden_text(tmp_path):
    """manual.pdf's filler, read from its generator (its 194 pages aren't parsed), holds no expected text or answer of
    the handbook's golden queries, and its tables are numbered from 101."""
    import json
    import re

    from tests.fixtures.make_fixtures import OUT, filler

    pages = filler(tmp_path / "filler.pdf")
    text = " ".join(" ".join(b["text"] for p in pages for b in p).split()).casefold()
    golden = json.loads((OUT.parent / "search_golden.json").read_text())
    strings = {s for q in golden["queries"] for s in q["expect"] + q.get("answer", [])}
    assert [s for s in strings if " ".join(s.split()).casefold() in text] == []
    numbers = [int(n) for n in re.findall(r"\btable (\d+)", text)]
    assert numbers and min(numbers) >= 101


def test_tables_read_by_the_vlm_have_no_boxes_and_do_not_continue_each_other():
    parts = [table([["Name", "Qty"], ["North", "9"]], id=f"t{page}", page=page) for page in (1, 2)]
    for part in parts:
        for cell in part.cells:
            cell.bbox = None

    rows = [e for e in entries(response(parts)) if e.kind == "table_row"]

    assert [e.block_ids for e in rows] == [["t1"], ["t2"]]


def test_cite_of_a_row_with_a_cell_without_a_box_survives_storage():
    """Rows are stored with exclude_none, so a cell the parse could not place comes back without a bbox key."""
    parts = [table([["Name", "Qty"], ["North", "9"]], id="t1")]
    parts[0].cells[2].bbox = None
    row = next(e for e in entries(response(parts)) if e.kind == "table_row")

    stored = [c.model_dump(exclude_none=True) for c in row.cites]

    assert [Cite.model_validate(c) for c in stored] == row.cites


# --- file context (notebooks): the file's title and path start every entry's embed text ----------------------------

PREFIX = "Annual report 2024 — reports/2024/annual.pdf"


def test_file_context_starts_each_chunks_embed_text_before_its_heading_path():
    blocks = stack([
        ("t", "Title", "Handbook"), ("a", "Text", text(170)),
        ("h", "Section Header", "Fleet", {"level": 1}), ("b", "Text", text(170)),
    ])
    plain, prefixed = entries(response(blocks), SIZE), entries(response(blocks), SIZE, prefix=PREFIX)
    assert [e.content for e in prefixed] == [e.content for e in plain]  # content never has it
    assert prefixed[0].embed == f"{PREFIX}\n\n" + plain[0].embed  # no heading path above the title: the prefix alone
    assert prefixed[1].embed.startswith(f"{PREFIX} › Handbook\n\nFleet\n\n")
    assert all(PREFIX not in e.content for e in prefixed)


def test_file_context_reaches_table_row_and_figure_entries():
    caption = "Table 2: Vans by depot"
    blocks = stack([("h", "Section Header", "Fleet", {"level": 1}), ("cap", "Text", caption)]) + [
        table([["Depot", "Vans"], ["Perth", "42"]], top=0.3)
    ]
    (row,) = [e for e in entries(response(blocks), SIZE, prefix=PREFIX) if e.kind == "table_row"]
    assert row.embed == f"{PREFIX} › Fleet\n{caption} — Depot: Perth; Vans: 42"
    assert row.content == f"{caption} — Depot: Perth; Vans: 42"

    bare = [table([["Depot", "Vans"], ["Perth", "42"]], top=0.3)]  # no caption: the content has no path to repeat
    (row,) = [e for e in entries(response(bare), SIZE, prefix=PREFIX) if e.kind == "table_row"]
    assert row.embed == f"{PREFIX}\nDepot: Perth; Vans: 42"

    blocks = stack([("t", "Title", "Distribution"), ("fig", "Figure", "Throughput rose.")])
    blocks[1].description, blocks[1].figure_text = "Throughput rose.", "Pallets per hour"
    (fig,) = [e for e in entries(response(blocks), SIZE, prefix=PREFIX) if e.kind == "figure"]
    assert fig.embed.splitlines()[:2] == [f"{PREFIX} › Distribution", "Throughput rose."]
    assert PREFIX not in fig.content


def test_without_a_prefix_entries_are_what_they_were():
    blocks = stack([("t", "Title", "Handbook"), ("a", "Text", text(300))])
    assert entries(response(blocks), SIZE) == entries(response(blocks), SIZE, prefix=None)
    assert chunking.VERSION == 2  # sets made without file context stay valid
