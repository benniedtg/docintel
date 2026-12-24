"""Logical tables and list items (M4 plan, Phase 2; D4, D5): joining across pages, rows, and item grouping, on tables
built in code."""

from lexer_studio.extract.tables import Cell, LogicalTable, Row, _filled, items, logical_tables, sectioned
from lexer_studio.retrieval.chunking import COLUMN_TOLERANCE
from lexer_studio.schema import BBox, Block, Chunk, FullResult, GranularConfidence, ParseResponse, TableCell, Usage

LEFTS = [0.05, 0.15, 0.40, 0.50, 0.62, 0.74, 0.86]


def box(left: float, top: float, page: int) -> BBox:
    return BBox(left=left, top=top, width=0.08, height=0.02, page=page, original_page=page)


def block(id: str, type: str = "Text", content: str = "", *, page: int = 1, top: float = 0.1,
          cells: list[TableCell] | None = None) -> Block:
    return Block(
        id=id, type=type, content=content, confidence="high",
        granular_confidence=GranularConfidence(parse_confidence=0.9),
        bbox=BBox(left=0.05, top=top, width=0.9, height=0.02, page=page, original_page=page), cells=cells,
    )


def tbl(id: str, rows: list[list[str]], *, page: int = 1, header: int = 1, lefts: list[float] | None = None,
        top: float = 0.3, boxes: bool = True) -> Block:
    lefts = lefts or LEFTS
    cells = [
        TableCell(row=r, col=c, row_span=1, col_span=1, text=t, is_column_header=r < header, is_row_header=False,
                  bbox=box(lefts[c], top + 0.02 * r, page) if boxes else None)
        for r, row in enumerate(rows) for c, t in enumerate(row)
    ]
    return block(id, "Table", "|", page=page, top=top, cells=cells)


def merged(id: str, specs: list[tuple[int, int, int, int, str]], *, header: int = 1, page: int = 1) -> Block:
    """A table from (row, col, row_span, col_span, text) cells."""
    cells = [
        TableCell(row=r, col=c, row_span=rs, col_span=cs, text=t, is_column_header=r < header, is_row_header=False,
                  bbox=box(LEFTS[c], 0.3 + 0.02 * r, page))
        for r, c, rs, cs, t in specs
    ]
    return block(id, "Table", "|", page=page, cells=cells)


def parse(blocks: list[Block]) -> ParseResponse:
    pages = max(b.bbox.page for b in blocks)
    return ParseResponse(
        job_id="job_x", duration=0, document_id="doc_x", status="succeeded", pages=[], usage=Usage(num_pages=pages),
        result=FullResult(chunks=[Chunk(content="", embed="", blocks=blocks)]),
    )


def texts(row: Row) -> list[str]:
    return [c.text if c else "" for c in row.cells]


HEAD = ["Item", "Description", "Qty", "Unit price", "Amount"]
L5 = [0.05, 0.2, 0.5, 0.65, 0.8]


def lines(id: str, page: int, rows: list[list[str]], head=HEAD, header: int = 1, lefts=L5, top: float = 0.3,
          boxes: bool = True) -> Block:
    return tbl(id, [head, *rows] if header else rows, page=page, header=header, lefts=lefts, top=top, boxes=boxes)


def row(n: int, desc: str = "", qty: str = "1", price: str = "2.00", amount: str = "2.00") -> list[str]:
    return [str(n) if qty else "", desc or f"Part {n}", qty, price, amount]


def heading(page: int, text: str = "Order") -> Block:
    return block(f"p{page}-h", "Section Header", text, page=page, top=0.05)


# 1. The 9-page invoice layout

INV_HEAD = ["Line No.", "Description", "Qty", "Unit", "Unit price", "Tax", "Amount"]
BOX_ROWS = [["Ref", "Label", "Code", "Note", "Size", "Mark"], ["a1", "Alpha", "c1", "n1", "s1", "m1"],
            ["a2", "Beta", "c2", "n2", "s2", "m2"], ["a3", "Gamma", "c3", "n3", "s3", "m3"]]


def inv_row(n: int) -> list[str]:
    return [str(n), f"Widget {n}", "2", "ea", "1.50", "0.15", "3.00"]


def wrap_row(n: int) -> list[str]:
    return ["", f"continued text {n}", "", "", "", "", ""]


def invoice() -> ParseResponse:
    sizes = [6, 18, 5, 5, 6, 6, 3]
    blocks, n = [], 0
    for p, size in enumerate(sizes, start=1):
        rows = []
        if p == 2:  # 6 items, each with 2 wrapped rows
            for _ in range(6):
                n += 1
                rows += [inv_row(n), wrap_row(n), wrap_row(n + 100)]
        else:
            for _ in range(size):
                n += 1
                rows.append(inv_row(n))
        head = ["No."] + INV_HEAD[1:] if p == 1 else INV_HEAD
        blocks += [
            block(f"p{p}-h", "Section Header", "Invoice details", page=p, top=0.05),
            block(f"p{p}-kv", "Key Value", "Date: x", page=p, top=0.1),
            tbl(f"p{p}-t", [head, *rows], page=p, top=0.3),
            tbl(f"p{p}-box", BOX_ROWS, page=p, lefts=[0.05, 0.2, 0.35, 0.5, 0.65, 0.8], top=0.8),
            block(f"p{p}-f", "Footer", "Page", page=p, top=0.97),
        ]
    totals = tbl("p8-tot", [["Subtotal", "100.00"], ["GST", "10.00"], ["Freight", "5.00"], ["Total", "115.00"],
                            ["Paid", "0.00"], ["Due", "115.00"], ["Terms", "30 days"]], page=8, header=0,
                 lefts=[0.5, 0.8], top=0.5)
    for p in (8, 9):
        blocks += [block(f"p{p}-h", "Section Header", "Invoice details", page=p, top=0.05)]
        if p == 8:
            blocks.append(totals)
        blocks += [tbl(f"p{p}-box", BOX_ROWS, page=p, lefts=[0.05, 0.2, 0.35, 0.5, 0.65, 0.8], top=0.8),
                   block(f"p{p}-f", "Footer", "Page", page=p, top=0.97)]
    return parse(blocks)


def test_nine_page_invoice():
    resp = invoice()
    tables = logical_tables(resp)
    assert [t.id for t in tables] == ["p1-t", "p1-box", "p8-tot"]
    li, bx, tot = tables
    assert li.parts == tuple(f"p{p}-t" for p in range(1, 8)) and li.pages == tuple(range(1, 8))
    assert len(li.rows) == 49
    assert li.columns[0] == "No."
    assert bx.parts == ("p1-box",) and len(bx.repeats) == 8 and len(bx.rows) == 3
    assert bx.repeats == tuple(f"p{p}-box" for p in range(2, 10))
    assert tot.parts == ("p8-tot",) and len(tot.rows) == 7 and tot.columns == ("", "")
    grouped = items(li, anchors={2, 4, 6})
    assert len(grouped) == 37
    assert [len(g) for g in grouped if len(g) > 1] == [3] * 6
    wrapped = next(g for g in grouped if len(g) == 3)
    assert texts(wrapped[1])[1].startswith("continued text") and wrapped[0].block_id == "p2-t"


# 2. Headerless continuations


def continued(second: Block, *, extra_before: Block | None = None) -> list[Block]:
    first = lines("a", 1, [row(1), row(2)])
    return [heading(1), first, heading(2), *([extra_before] if extra_before else []), second]


def tail(**kw) -> Block:
    return lines("b", 2, [row(3), row(4)], header=0, **kw)


def test_headerless_part_joins_by_alignment_under_a_repeated_page_heading():
    (t,) = logical_tables(parse(continued(tail())))
    assert t.parts == ("a", "b") and len(t.rows) == 4 and [r.row for r in t.rows] == [1, 2, 0, 1]


def test_headerless_part_with_other_column_count_does_not_join():
    other = tbl("b", [row(3)[:4], row(4)[:4]], page=2, header=0, lefts=L5[:4])
    assert len(logical_tables(parse(continued(other)))) == 2


def test_headerless_part_with_misaligned_columns_does_not_join():
    shift = COLUMN_TOLERANCE * 2
    far = tail(lefts=[x + shift for x in L5])
    assert len(logical_tables(parse(continued(far)))) == 2
    near = tail(lefts=[x + COLUMN_TOLERANCE / 2 for x in L5])
    assert len(logical_tables(parse(continued(near)))) == 1


def test_headerless_part_after_another_table_on_its_page_does_not_join():
    other = tbl("o", [["K", "V"], ["a", "b"]], page=2, lefts=[0.1, 0.5], top=0.1)
    tables = logical_tables(parse(continued(tail(), extra_before=other)))
    assert [t.parts for t in tables] == [("a",), ("o",), ("b",)]


# 3. Headings


def test_tables_under_their_own_headings_stay_apart():
    head = ["Date", "Memo", "Amount"]
    lf = [0.1, 0.4, 0.7]
    blocks = [
        block("h1", "Section Header", "Deposits", page=1, top=0.1),
        tbl("dep", [head, ["1 Jan", "Pay", "10"]], page=1, header=1, lefts=lf),
        block("h2", "Section Header", "Withdrawals", page=2, top=0.1),
        tbl("wd", [head, ["2 Jan", "Rent", "5"]], page=2, header=1, lefts=lf),
    ]
    assert [t.parts for t in logical_tables(parse(blocks))] == [("dep",), ("wd",)]


def test_same_pair_joins_when_the_heading_is_on_the_page_before_too():
    head = ["Date", "Memo", "Amount"]
    lf = [0.1, 0.4, 0.7]
    blocks = [
        block("h1", "Section Header", "Deposits", page=1, top=0.1),
        tbl("dep", [head, ["1 Jan", "Pay", "10"]], page=1, lefts=lf),
        block("h2", "Section Header", "Deposits", page=2, top=0.1),
        tbl("dep2", [head, ["2 Jan", "Pay", "5"]], page=2, lefts=lf),
    ]
    (t,) = logical_tables(parse(blocks))
    assert t.parts == ("dep", "dep2") and len(t.rows) == 2


def test_only_the_last_table_of_its_width_continues_and_only_into_the_first_on_the_next_page():
    """A statement: account A's and account B's tables on page 1, B's continued at the top of page 2, then account
    C's table under its own text, every part with the same header."""
    head = ["Date", "Description", "Amount"]
    lf = [0.1, 0.4, 0.7]
    blocks = [
        block("a-h", "Section Header", "Account A", page=1, top=0.1),
        tbl("a", [head, ["1 Jan", "Pay", "10"]], page=1, lefts=lf, top=0.15),
        block("b-h", "Section Header", "Account B", page=1, top=0.4),
        tbl("b", [head, ["2 Jan", "Rent", "5"]], page=1, lefts=lf, top=0.45),
        tbl("b2", [head, ["3 Jan", "Fee", "1"]], page=2, lefts=lf, top=0.1),
        block("c-h", "Section Header", "Account C", page=2, top=0.3),
        block("c-n", "Text", "Account number: 123", page=2, top=0.33),
        tbl("c", [head, ["4 Jan", "Pay", "7"]], page=2, lefts=lf, top=0.4),
    ]
    assert [t.parts for t in logical_tables(parse(blocks))] == [("a",), ("b", "b2"), ("c",)]


def test_a_first_row_mostly_flagged_as_header_names_the_columns_and_its_continuation_joins():
    head = ["Test", "Result", "Units"]
    lf = [0.1, 0.4, 0.7]
    a = tbl("a", [head, ["Haemoglobin", "135", "g/L"]], page=1, lefts=lf)
    a.cells[0].is_column_header = False  # the parse left "Test" out of the header
    b = tbl("b", [head, ["Glucose", "5.1", "mmol/L"]], page=2, lefts=lf)
    (t,) = logical_tables(parse([a, b]))
    assert t.parts == ("a", "b") and t.columns == tuple(head) and len(t.rows) == 2
    c = tbl("c", [["Test", "135", "g/L"], ["Glucose", "5.1", "mmol/L"]], page=1, lefts=lf)
    c.cells[0].is_column_header = False  # a row with digits stays data
    (u,) = logical_tables(parse([c]))
    assert u.columns == ("", "", "")


def test_header_match_needs_more_than_half_the_names_equal():
    a = lines("a", 1, [row(1)])
    b = lines("b", 2, [row(2)], head=["Other", "Thing", "Qty", "Unit price", "Amount"])  # 3 of 5
    c = lines("c", 3, [row(3)], head=["Other", "Thing", "Else", "Unit price", "Amount"], )  # 2 of 5
    assert [t.parts for t in logical_tables(parse([a, b, c]))] == [("a", "b"), ("c",)]


def test_a_data_row_flagged_as_header_on_the_next_page_joins_and_is_read():
    a = lines("a", 1, [row(1), row(2)])
    b = lines("b", 2, [row(4)], head=row(3))  # the parse flagged the page's first data row as a header
    (lt,) = logical_tables(parse([a, b]))
    assert lt.parts == ("a", "b") and lt.columns[1] == HEAD[1]
    assert [texts(r)[1] for r in lt.rows] == ["Part 1", "Part 2", "Part 3", "Part 4"]


# 4. Header repeats, empty rows, no cells


def test_header_repeated_inside_a_part_and_empty_rows_are_left_out():
    t = lines("a", 1, [row(1), HEAD, ["", "", "", "", ""], row(2)])
    (lt,) = logical_tables(parse([t]))
    assert [r.row for r in lt.rows] == [1, 4]


def test_tables_without_cells_are_ignored():
    plain = block("p", "Table", "just text", page=1)
    (lt,) = logical_tables(parse([plain, lines("a", 1, [row(1)])]))
    assert lt.id == "a"
    assert logical_tables(parse([plain])) == []


def test_identical_tables_on_one_page_are_not_repeats():
    a, b = lines("a", 1, [row(1)]), lines("b", 1, [row(1)], top=0.6)
    assert [(t.id, t.repeats) for t in logical_tables(parse([a, b]))] == [("a", ()), ("b", ())]


# 5. Totals and balances


def tall(rows: list[list[str]], id: str = "a", page: int = 1, **kw) -> Block:
    return lines(id, page, rows, **kw)


def run(rows: list[list[str]], anchors={2, 4}) -> list[list[str]]:
    (lt,) = logical_tables(parse([tall(rows)]))
    return [[texts(r)[1] for r in it] for it in items(lt, anchors)]


def test_a_foot_block_gives_no_items():
    foot = [["", "Subtotal", "", "", "9.00"], ["", "GST", "", "", "0.90"], ["", "Freight", "", "", "1.00"],
            ["", "Total", "", "", "10.90"]]
    assert run([row(1, "Bolt"), *foot]) == [["Bolt"]]


def test_a_section_subtotal_ends_the_wrap_and_fuller_rows_resume_items():
    rows = [row(1, "A"), ["", "wrapped", "", "", ""], ["", "Sub total", "", "", "5"], ["", "Tax", "", "", "1"],
            row(2, "B"), row(3, "C")]
    assert run(rows) == [["A", "wrapped"], ["B"], ["C"]]


def test_a_tax_row_after_the_subtotal_is_not_an_item_whatever_its_cells():
    rows = [row(1, "A"), ["Pay by: card", "Subtotal", "", "", "9.00"], ["", "Discount", "", "", "(1.00)"],
            ["", "GST", "10%", "", "0.80"], ["", "Total", "", "", "8.80"]]
    assert run(rows) == [["A"]]


def test_an_unflagged_header_at_the_top_of_a_part_is_not_an_item():
    rows = [["#", "Description", "Qty", "Unit price", "Amount"], row(1, "A"), row(2, "B")]
    (lt,) = logical_tables(parse([tall(rows, header=0)]))
    got = [[texts(r)[1] for r in it] for it in items(lt, {2, 3, 4}, digits={2, 3, 4})]
    assert got == [["A"], ["B"]]
    assert len(items(lt, {2, 3, 4})) == 3  # without number columns named, the row stays


def test_a_top_row_with_an_empty_number_cell_is_still_an_item():
    rows = [["", "Freight", "", "", "Included"], row(1, "A")]
    (lt,) = logical_tables(parse([tall(rows, header=0)]))
    assert [[texts(r)[1] for r in it] for it in items(lt, {2, 4}, digits={2, 4})] == [["Freight"], ["A"]]


def test_a_balance_row_is_not_an_item_and_ends_the_item_above():
    rows = [["", "Opening balance", "", "", "100"], row(1, "A"), ["", "Closing balance", "", "", "90"],
            ["", "orphan", "", "", ""]]
    assert run(rows) == [["A"]]


def test_a_continuation_right_after_a_total_is_dropped():
    rows = [row(1, "A"), ["", "Total", "", "", "5"], ["", "late note", "", "", ""], row(2, "B")]
    assert run(rows) == [["A"], ["B"]]


def test_a_wrapped_row_at_the_top_of_the_next_part_attaches_to_the_last_item():
    a = tall([row(1, "A"), row(2, "B")])
    b = tall([["", "B, continued", "", "", ""], row(3, "C")], id="b", page=2, header=0)
    (lt,) = logical_tables(parse([a, b]))
    assert [[texts(r)[1] for r in it] for it in items(lt, {2, 4})] == [["A"], ["B", "B, continued"], ["C"]]


def test_after_total_state_resets_for_each_part():
    a = tall([row(1, "A"), ["", "Total", "", "", "5"]])
    b = tall([["", "Fee", "1", "", ""], row(2, "B")], id="b", page=2, header=0)  # two cells filled: short
    (lt,) = logical_tables(parse([a, b]))
    assert [[texts(r)[1] for r in it] for it in items(lt, {2})] == [["A"], ["Fee"], ["B"]]


def test_without_anchors_every_ordinary_row_is_an_item():
    rows = [row(1, "A"), ["", "wrapped", "", "", ""], ["", "Total", "", "", "5"], ["", "x", "", "", "1"], row(2, "B")]
    assert run(rows, anchors=set()) == [["A"], ["wrapped"], ["B"]]


def test_a_total_with_items_after_it_makes_a_table_sectioned():
    rows = [["", "Expenses", "", "", ""], row(1, "Rent"), row(2, "Wages"), ["", "Total expenses", "", "", "9"],
            ["", "Income", "", "", ""], row(3, "Sales")]
    (lt,) = logical_tables(parse([tall(rows)]))
    assert sectioned(lt, {2, 4})


def test_totals_after_the_last_item_or_carried_forward_rows_are_no_sections():
    foot = [["", "Subtotal", "", "", "9.00"], ["", "GST", "10%", "", "0.90"], ["", "Total", "", "", "9.90"]]
    (lt,) = logical_tables(parse([tall([row(1, "A"), row(2, "B"), *foot])]))
    assert not sectioned(lt, {2, 4})
    carried = [row(1, "A"), ["", "Carried forward", "", "", "2.00"], row(2, "B")]
    (lt,) = logical_tables(parse([tall(carried)]))
    assert not sectioned(lt, {2, 4})
    (lt,) = logical_tables(parse([tall([["", "Total", "", "", "1"], row(1, "A")])]))
    assert not sectioned(lt, {2, 4})  # one item


# 6. Merged cells


def test_merged_cells_appear_in_every_position_they_cover():
    specs = [
        (0, 0, 1, 1, "Group"), (0, 1, 1, 1, "Item"), (0, 2, 1, 1, "Qty"),
        (1, 0, 2, 1, "Tools"), (1, 1, 1, 1, "Saw"), (1, 2, 1, 1, "3"),
        (2, 1, 1, 1, "Drill"), (2, 2, 1, 1, "4"),
        (3, 0, 1, 2, "Note across"),
    ]
    (lt,) = logical_tables(parse([merged("m", specs)]))
    r1, r2, r3 = lt.rows
    assert r1.cells[0] == r2.cells[0]
    assert r2.cells[0].row == 1 and r2.cells[0].text == "Tools"
    assert r3.cells[0] == r3.cells[1] and r3.cells[2] is None
    # each row spanned by "Tools" starts its own item; the note row has no anchor value and continues the last
    assert [len(i) for i in items(lt, {2})] == [1, 2]
    assert [len(i) for i in items(lt, set())] == [1, 1, 1]
    assert _filled(r3) == 1 and _filled(r1) == 3


# 7. No cell boxes


def test_tables_without_boxes_join_only_by_header():
    a = lines("a", 1, [row(1)], boxes=False)
    assert len(logical_tables(parse([a, lines("b", 2, [row(2)], boxes=False)]))) == 1
    assert len(logical_tables(parse([a, lines("b", 2, [row(2)], header=0, boxes=False)]))) == 2


# 8. Row and Cell fields


def test_row_and_cell_fields():
    t = lines("a", 1, [row(1, "  Bolt   M8 "), row(2)])
    (lt,) = logical_tables(parse([t]))
    assert isinstance(lt, LogicalTable) and lt.columns == tuple(HEAD)
    r = lt.rows[1]
    assert (r.block_id, r.row) == ("a", 2)
    c = lt.rows[0].cells[1]
    assert c == Cell("a", 6, 1, 1, "Bolt M8", c.bbox) and c.bbox is not None
