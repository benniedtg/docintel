"""Document view and context (M3 plan, Phase 4): exact lines on synthetic results, row ids on a real parse, the
budget, and needle blocks reached by search in a long synthetic document."""

import dataclasses
import math
import threading

import pytest
from sqlalchemy import func, inspect, select

from lexer_studio.db import ChunkSet, Job, ParseResult, new_id
from lexer_studio.extract import context
from lexer_studio.extract.context import (
    CONTEXT_TOKENS,
    DocumentView,
    Line,
    choose_strategy,
    document_context,
    document_view,
    field_query,
    find_chunk_set,
    search_context,
)
from lexer_studio.extract.schema import LeafNode
from lexer_studio.retrieval import indexing
from lexer_studio.schema import (
    BBox,
    ChartData,
    Cite,
    RetrievalConfig,
    SearchHit,
    TableCell,
    Usage,
)
from lexer_studio.storage import attempt_key, storage
from tests.conftest import add_document
from tests.test_chunking import block, response

pytestmark = pytest.mark.usefixtures("model_server")  # it counts the tokens

BOX = BBox(left=0.1, top=0.1, width=0.1, height=0.01, page=1, original_page=1)  # a cell without one can't be a cite


def pages(r, n: int):
    return r.model_copy(update={"usage": Usage(num_pages=n)})


def cell(row, col, text, *, header=False, row_span=1, col_span=1) -> TableCell:
    return TableCell(row=row, col=col, row_span=row_span, col_span=col_span, text=text, is_column_header=header,
                     is_row_header=False, bbox=BOX)


def lines_of(blocks, n_pages: int | None = None) -> list[str]:
    r = response(blocks)
    return [line.text for line in document_view(pages(r, n_pages) if n_pages else r).lines]


def leaf(path: str = "a", title=None, description=None) -> LeafNode:
    return LeafNode(segments=tuple(path.split(".")), path=path, pointer="/" + path.replace(".", "/"), type="string",
                    format=None, enum=None, required=True, nullable=True, title=title, description=description,
                    examples=None)


# --- exact lines ----------------------------------------------------------------------------------------------------


def test_every_block_type_is_one_typed_line():
    blocks = [
        block("p1-b1", "Title", "Annual Report"),
        block("p1-b2", "Section Header", "Terms"),
        block("p1-b3", "Key Value", "Invoice No: INV-001"),
        block("p1-b4", "Text", "Some text."),
        block("p1-b5", "List Item", "- first"),
        block("p1-b6", "Checkbox", "☒ Paid"),
        block("p1-b7", "Table", "| a | b |"),  # no cells: an ordinary block
        block("p1-b8", "Figure", "Figure 1: a logo"),  # not described by a model: an ordinary block
    ]
    assert lines_of(blocks) == [
        "[p1-b1] Title: Annual Report",
        "[p1-b2] Section Header: Terms",
        "[p1-b3] Key Value: Invoice No: INV-001",
        "[p1-b4] Text: Some text.",
        "[p1-b5] List Item: - first",
        "[p1-b6] Checkbox: ☒ Paid",
        "[p1-b7] Table: | a | b |",
        "[p1-b8] Figure: Figure 1: a logo",
    ]


def test_whitespace_collapses_and_empty_blocks_are_left_out():
    blocks = [block("p1-b1", "Text", "  Invoice\nNo:\t\t INV-001 \n"), block("p1-b2", "Text", " \n "),
              block("p1-b3", "Figure", "")]
    assert lines_of(blocks) == ["[p1-b1] Text: Invoice No: INV-001"]


def grid_table() -> list[TableCell]:
    return [
        cell(0, 0, "Product", header=True), cell(0, 1, "Amounts", header=True, col_span=2),
        cell(1, 0, "Name", header=True), cell(1, 1, "Qty", header=True), cell(1, 2, "Price", header=True),
        cell(2, 0, "Pens"), cell(2, 1, "2"), cell(2, 2, "3.50"),
        cell(3, 0, "Group", row_span=2), cell(3, 1, "x"), cell(3, 2, ""),
        cell(4, 1, "y"), cell(4, 2, "z"),
        cell(5, 0, " "), cell(5, 1, ""), cell(5, 2, ""),
    ]


def test_a_table_is_one_line_per_grid_row_header_rows_first():
    lines = lines_of([block("p1-b1", "Table", "ignored", cells=grid_table())])
    assert lines == [
        "[p1-b1.r0] Table header: Product | Amounts",  # merged across columns: once
        "[p1-b1.r1] Table header: Name | Qty | Price",
        "[p1-b1.r2] Table row: Pens | 2 | 3.50",
        "[p1-b1.r3] Table row: Group | x |",  # an empty cell keeps its slot
        "[p1-b1.r4] Table row: Group | y | z",  # merged across rows: on every row it spans
    ]  # row 5, all empty, is left out


def test_an_empty_cell_in_the_middle_keeps_the_columns_aligned():
    cells = [cell(0, 0, "A", header=True), cell(0, 1, "B", header=True), cell(0, 2, "C", header=True),
             cell(1, 0, "1"), cell(1, 1, ""), cell(1, 2, "3")]
    assert lines_of([block("p2-b1", "Table", "", cells=cells, page=2)], 2)[1] == "[p2-b1.r1] Table row: 1 |  | 3"


def test_model_described_figures_are_marked_and_other_figures_are_not():
    chart = ChartData(columns=["Year", "Sales"], rows=[["2020", "5"], ["2021", "7"]])
    a = block("p1-b1", "Figure", "Figure 1")
    a.description, a.figure_text, a.chart = "A bar chart.", "Sales\nby year", chart
    b = block("p1-b2", "Figure", "Figure 2")
    b.figure_text = "Logo"
    c = block("p1-b3", "Figure", "Figure 3")
    c.description = "  "  # set, but empty: an ordinary block
    marked = "Figure, described by a model (not the document's text)"
    assert lines_of([a, b, c]) == [
        f"[p1-b1] {marked}: A bar chart. | Text in the figure: Sales by year | Year: 2020; Sales: 5 | Year: 2021; Sales: 7",
        f"[p1-b2] {marked}: Text in the figure: Logo",
        "[p1-b3] Figure: Figure 3",
    ]


def furniture(n_pages: int, text_pages: dict[str, list[int]], type: str = "Footer"):
    blocks = [block(f"p{p}-b0", "Text", f"Body {p}", page=p) for p in range(1, n_pages + 1)]
    for k, (text, on) in enumerate(text_pages.items()):
        blocks += [block(f"p{p}-f{k}", type, text, page=p, top=0.95) for p in on]
    return sorted(blocks, key=lambda b: (b.bbox.page, b.bbox.top))


def test_furniture_on_half_the_pages_is_kept_once_at_its_first_occurrence():
    blocks = furniture(4, {"ACME  Ltd": [2, 4]})
    assert [line.id for line in document_view(pages(response(blocks), 4)).lines if "ACME" in line.text] == ["p2-f0"]
    r = pages(response(furniture(4, {"ACME Ltd": [1, 2, 3, 4]}, "Header")), 4)
    assert [line.id for line in document_view(r).lines if "ACME" in line.text] == ["p1-f0"]


def test_furniture_on_fewer_than_half_the_pages_is_kept_everywhere():
    r = pages(response(furniture(5, {"ACME Ltd": [2, 4]})), 5)  # 2 of 5 pages
    assert [line.id for line in document_view(r).lines if "ACME" in line.text] == ["p2-f0", "p4-f0"]


def test_furniture_is_compared_by_its_exact_collapsed_text():
    r = pages(response(furniture(4, {"Page 1": [1], "Page 2": [2], "Same": [1, 2, 3, 4]})), 4)
    texts = [line.text for line in document_view(r).lines if "] Footer: " in line.text]
    assert texts == ["[p1-f0] Footer: Page 1", "[p1-f2] Footer: Same", "[p2-f1] Footer: Page 2"]


@pytest.mark.parametrize("name", ["handbook.pdf", "digital.pdf"])
def test_page_numbers_in_a_real_footer_are_not_repeats(parsed, name):
    """None of the parsed fixtures has a header or footer repeating its text across pages (each footer reads "Page n
    of N"), so the repeat collapse is covered by the synthetic cases above."""
    r, _ = parsed(name)
    blocks = [b for c in r.result.chunks for b in c.blocks if b.type == "Footer"]
    assert blocks and len({" ".join(b.content.split()) for b in blocks}) == len(blocks)
    assert len([line for line in document_view(r).lines if "] Footer: " in line.text]) == len(blocks)


# --- row ids on a real parse ----------------------------------------------------------------------------------------


def test_row_ids_on_the_tier_a_invoice_match_the_cells(parsed):
    r, _ = parsed("extract/invoice_classic_s1.pdf")
    view = document_view(r)
    tables = [b for c in r.result.chunks for b in c.blocks if b.type == "Table" and b.cells]
    assert tables
    for table in tables:
        rows = [line for line in view.lines if line.block_id == table.id]
        assert rows and all(line.id == f"{table.id}.r{line.row}" for line in rows)
        assert [line.row for line in rows] == sorted(line.row for line in rows)
        for line in rows:
            assert line.text.startswith(f"[{line.id}] Table ")
            for c in table.cells:
                if c.row <= line.row < c.row + c.row_span and c.text.strip():
                    assert " ".join(c.text.split()) in line.text
    items = tables[0]  # the line items: a header row, then data rows
    first = next(line for line in view.lines if line.block_id == items.id)
    assert first.row == 0 and "Table header" in first.text
    assert all(line.page == items.bbox.page for line in view.lines if line.block_id == items.id)


# --- tokens and strategy --------------------------------------------------------------------------------------------


def test_every_line_has_the_tokens_the_server_counts(model_server):
    cells = [cell(0, 0, "Item", header=True), cell(0, 1, "Cost", header=True), cell(1, 0, "Pens"), cell(1, 1, "3")]
    doc = response([block("p1-b1", "Text", "x" * 100), block("p1-b2", "Table", "", cells=cells)])
    for size in (1, 4):  # as the characters of a number, and of plain words
        model_server.token_chars = size
        view = document_view(doc)
        last = view.lines[-1]
        # each line's own tokens, and the line break that ends it
        assert [x.tokens for x in view.lines] == [math.ceil(len(x.text) / size) + (x is not last) for x in view.lines]
        assert view.tokens == sum(x.tokens for x in view.lines)


def test_choose_strategy_at_under_and_over_the_budget():
    view = document_view(response([block("p1-b1", "Text", "x" * 100)]))
    assert choose_strategy(view, view.tokens) == "document"
    assert choose_strategy(view, view.tokens + 1) == "document"
    assert choose_strategy(view, view.tokens - 1) == "search"
    assert choose_strategy(view) == "document" and CONTEXT_TOKENS == 5_000


def test_document_context_is_the_whole_view():
    view = document_view(response(furniture(3, {})))
    ctx = document_context(view)
    assert (ctx.strategy, ctx.lines, ctx.tokens) == ("document", view.lines, view.tokens)
    assert ctx.ids == tuple(line.id for line in view.lines)
    assert ctx.context_blocks == ("p1-b0", "p2-b0", "p3-b0")


# --- field_query ----------------------------------------------------------------------------------------------------


def test_field_query_names_the_field_then_title_and_description():
    assert field_query(leaf("buyer.vat_id")) == "buyer vat id"
    assert field_query(leaf("buyer.vat_id", "VAT number", "The buyer's tax id.")) == (
        "buyer vat id. VAT number. The buyer's tax id."
    )
    assert field_query(leaf("total", None, "Grand total")) == "total. Grand total"


def test_field_query_leaves_out_the_list_item_segment():
    item = LeafNode(segments=("line_items", "[]", "amount"), path="line_items[].amount", pointer="", type="number",
                    format=None, enum=None, required=True, nullable=True, title=None, description="Price", examples=None)
    assert field_query(item) == "line items amount. Price"


def test_field_query_strips_search_syntax():
    query = field_query(leaf("total", None, 'The "grand" total, -excluding tax OR or Or - VAT -5'))
    assert query == "total. The grand total, excluding tax VAT 5"
    assert '"' not in query and not any(w.startswith("-") or w.lower() == "or" for w in query.split())


# --- search_context on stubbed searches -----------------------------------------------------------------------------


def hit(*cites: Cite) -> SearchHit:
    return SearchHit(chunk_id="ch_x", kind="chunk", score=1.0, content="", pages=[1], blocks=list(cites))


def cite(block_id: str, rows: list[int] | None = None) -> Cite:
    return Cite(id=block_id, type="Text", page=1, bbox=BBox(left=0, top=0, width=1, height=1, page=1, original_page=1),
                rows=rows)


def text_view(sizes: dict[str, int]) -> DocumentView:
    """One Text block per id, `size` characters long in the line (so tokens are known)."""
    lines = []
    for id, size in sizes.items():
        text = f"[{id}] Text: " + "x" * (size - len(f"[{id}] Text: "))
        lines.append(Line(id, id, None, 1, text, math.ceil(len(text) / 3)))
    return DocumentView(tuple(lines), sum(line.tokens for line in lines))


def stub(monkeypatch, hits_by_query: dict[str, list[SearchHit]]):
    monkeypatch.setattr(context, "FRONT_TOKENS", 0)  # the first-page lines are tested on their own
    calls = []

    def run(session, chunk_set, query, mode="full", limit=10):
        calls.append((query, limit))
        return hits_by_query[query]

    monkeypatch.setattr(context.search, "run", run)
    return calls


def test_search_context_runs_one_search_per_field(monkeypatch):
    calls = stub(monkeypatch, {"a": [], "b. Bee": []})
    ctx = search_context(None, None, text_view({"p1-b1": 100}), [leaf("a"), leaf("b", None, "Bee")], hits=7)
    assert calls == [("a", 7), ("b. Bee", 7)]
    assert (ctx.strategy, ctx.lines, ctx.ids, ctx.context_blocks, ctx.tokens) == ("search", (), (), (), 0)


def test_hits_are_taken_round_robin_and_put_back_in_reading_order(monkeypatch):
    view = text_view({f"p1-b{k}": 400 for k in range(1, 7)})  # 102 tokens each
    stub(monkeypatch, {
        "a": [hit(cite("p1-b6")), hit(cite("p1-b4"))],
        "b": [hit(cite("p1-b2")), hit(cite("p1-b1"))],
    })
    group = [leaf("a"), leaf("b")]
    # Three lines fit: each field's best, then field a's second; field b's second doesn't fit.
    ctx = search_context(None, None, view, group, budget=3 * view.lines[0].tokens)
    assert ctx.ids == ("p1-b2", "p1-b4", "p1-b6")
    assert ctx.context_blocks == ctx.ids and ctx.tokens == 3 * view.lines[0].tokens
    ctx = search_context(None, None, view, group, budget=10_000)
    assert ctx.ids == ("p1-b1", "p1-b2", "p1-b4", "p1-b6")


def test_the_budget_is_never_exceeded_and_a_hit_that_does_not_fit_is_skipped(monkeypatch):
    view = text_view({"p1-b1": 200, "p1-b2": 4000, "p1-b3": 200, "p1-b4": 200})
    small = view.lines[0].tokens
    stub(monkeypatch, {"a": [hit(cite("p1-b1")), hit(cite("p1-b2")), hit(cite("p1-b3")), hit(cite("p1-b4"))]})
    ctx = search_context(None, None, view, [leaf("a")], budget=2 * small)
    assert ctx.ids == ("p1-b1", "p1-b3") and ctx.tokens <= 2 * small
    assert search_context(None, None, view, [leaf("a")], budget=small - 1).lines == ()
    assert search_context(None, None, view, [leaf("a")], budget=small).ids == ("p1-b1",)


def test_a_hit_with_several_blocks_is_taken_whole_or_skipped_and_lines_are_not_counted_twice(monkeypatch):
    view = text_view({"p1-b1": 200, "p1-b2": 200, "p1-b3": 200})
    one = view.lines[0].tokens
    stub(monkeypatch, {"a": [hit(cite("p1-b1"), cite("p1-b2")), hit(cite("p1-b2"), cite("p1-b3"))]})
    # The second hit adds only p1-b3: 3 lines in all, though its two blocks would not fit beside the first hit's.
    assert search_context(None, None, view, [leaf("a")], budget=3 * one).ids == ("p1-b1", "p1-b2", "p1-b3")
    assert search_context(None, None, view, [leaf("a")], budget=2 * one).ids == ("p1-b1", "p1-b2")


def test_cites_of_blocks_missing_from_the_view_are_skipped(monkeypatch):
    view = text_view({"p1-b1": 200})
    stub(monkeypatch, {"a": [hit(cite("p1-b9"), cite("p1-b1"))]})
    assert search_context(None, None, view, [leaf("a")]).ids == ("p1-b1",)


def test_a_row_cite_brings_its_rows_and_the_header_rows(monkeypatch):
    cells = [cell(0, 0, "Item", header=True), cell(0, 1, "Cost", header=True)]
    cells += [c for r in range(1, 9) for c in (cell(r, 0, f"item{r}"), cell(r, 1, str(r)))]
    blocks = [block("p1-b1", "Text", "Intro"), block("p1-b2", "Table", "", cells=cells, top=0.2)]
    view = document_view(response(blocks))
    stub(monkeypatch, {"a": [hit(cite("p1-b2", [3, 4]))], "b": [hit(cite("p1-b2"))]})
    assert search_context(None, None, view, [leaf("a")]).ids == ("p1-b2.r0", "p1-b2.r3", "p1-b2.r4")
    whole = search_context(None, None, view, [leaf("b")])  # a cite without rows: the whole table
    assert whole.ids == tuple(f"p1-b2.r{r}" for r in range(9)) and whole.context_blocks == ("p1-b2",)


def test_the_first_page_comes_first_within_front_tokens_and_the_hits_fill_the_rest(monkeypatch):
    plain = text_view({f"p{p}-b{k}": 400 for p in (1, 2) for k in (1, 2, 3)})  # 102 tokens each
    view = DocumentView(tuple(dataclasses.replace(x, page=int(x.id[1])) for x in plain.lines), plain.tokens)
    one = view.lines[0].tokens
    stub(monkeypatch, {"a": [hit(cite("p2-b3")), hit(cite("p1-b1")), hit(cite("p2-b1"))]})
    monkeypatch.setattr(context, "FRONT_TOKENS", 2 * one + 1)  # the first page's two lines, then the hits
    ctx = search_context(None, None, view, [leaf("a")], budget=3 * one)
    assert ctx.ids == ("p1-b1", "p1-b2", "p2-b3") and ctx.tokens == 3 * one  # p1-b1 once; p2-b1 no longer fits
    monkeypatch.setattr(context, "FRONT_TOKENS", 10 * one)  # the budget caps the front lines too
    assert search_context(None, None, view, [leaf("a")], budget=2 * one).ids == ("p1-b1", "p1-b2")
    monkeypatch.setattr(context, "FRONT_TOKENS", 0)  # off: today's behaviour
    assert search_context(None, None, view, [leaf("a")], budget=2 * one).ids == ("p1-b1", "p2-b3")


def test_the_front_lines_stop_at_the_first_line_that_would_pass_the_limit(monkeypatch):
    view = text_view({"p1-b1": 400, "p1-b2": 4000, "p1-b3": 100})
    stub(monkeypatch, {"a": []})
    monkeypatch.setattr(context, "FRONT_TOKENS", 500)
    assert search_context(None, None, view, [leaf("a")]).ids == ("p1-b1",)  # p1-b3 would fit but p1-b2 stopped it


def test_a_models_description_of_a_figure_does_not_use_up_the_first_page(monkeypatch):
    figure = block("p1-b2", "Figure", "").model_copy(update={"description": "A line chart of the price. " * 40})
    view = document_view(response([block("p1-b1", "Text", "Acme"), figure, block("p1-b3", "Title", "A headline")]))
    assert view.lines[1].tokens > 300
    stub(monkeypatch, {"a": []})
    monkeypatch.setattr(context, "FRONT_TOKENS", 100)
    assert search_context(None, None, view, [leaf("a")]).ids == ("p1-b1", "p1-b3")
    stub(monkeypatch, {"a": [hit(cite("p1-b2"))]})  # a search still returns it
    monkeypatch.setattr(context, "FRONT_TOKENS", 100)
    assert search_context(None, None, view, [leaf("a")]).ids == ("p1-b1", "p1-b2", "p1-b3")


# --- needles in a long document, through the real search ------------------------------------------------------------

NOUNS = ["pangolin", "marmoset", "zeppelin", "gazebo", "trebuchet"]
FILLER = [
    "harbor", "kettle", "meadow", "lantern", "orchard", "compass", "violin", "glacier", "saddle", "ribbon", "thimble",
    "anchor", "quarry", "pebble", "meridian", "cobbler", "tundra", "bobbin", "fiddle", "timber", "hammock", "lagoon",
    "cedar", "velvet", "saffron", "granite", "warbler",
]


def haystack(n_pages: int = 60):
    blocks = []
    for p in range(1, n_pages + 1):
        for k in range(1, 4):
            words = [FILLER[(p * 7 + k * 5 + j * 3) % len(FILLER)] for j in range(40)]
            blocks.append(block(f"p{p}-b{k}", "Text", " ".join(words) + ".", page=p, top=0.1 * k))
    for i, noun in enumerate(NOUNS):
        page = 5 + 11 * i
        blocks.append(block(f"p{page}-n{i}", "Key Value", f"The {noun} identifier is CODE-{i}.", page=page, top=0.75))
    cells = [cell(0, 0, "Depot", header=True), cell(0, 1, "Manager", header=True)]
    for r in range(1, 41):
        note = " ".join(FILLER[(r + j) % len(FILLER)] for j in range(12))  # long rows: the table splits into parts
        cells += [cell(r, 0, f"depot{r} {note}"), cell(r, 1, "yggdrasil handler" if r == 23 else f"person{r}")]
    markdown = "\n".join(f"| {a.text} | {b.text} |" for a, b in zip(cells[::2], cells[1::2]))
    blocks.append(block("p30-t1", "Table", markdown, cells=cells, page=30, top=0.8, height=0.15))
    return sorted(blocks, key=lambda b: (b.bbox.page, b.bbox.top))


@pytest.fixture
def stored(session, org):
    """A document whose retrieval is off, with a stored final parse result for `r`: (document, result)."""

    def make(r, retrieval=None):
        doc = add_document(session, org[0])
        if retrieval:
            doc.retrieval = retrieval
        job = Job(id=new_id("job"), org_id=org[0], document_id=doc.id, kind="parse", status="succeeded", attempts=1)
        result = ParseResult(id=new_id("pr"), org_id=org[0], document_id=doc.id, job_id=job.id, attempt=1,
                             status="succeeded", phase="final", storage_prefix=attempt_key(org[0], doc.id, job.id, 1))
        storage.write_bytes(result.result_key, r.model_dump_json().encode())
        session.add(job)
        session.flush()
        session.add(result)
        session.commit()
        return doc, result

    return make


def test_search_finds_the_needle_blocks_in_a_long_document(session, model_server, stored):
    r = pages(response(haystack()), 60)
    doc, result = stored(r)
    assert doc.retrieval["enabled"] is False
    built = indexing.build_set(doc.org_id, doc.id, result, RetrievalConfig())
    session.add(built.chunk_set)
    session.commit()
    view = document_view(r)
    assert choose_strategy(view) == "search"

    group = [leaf(f"field_{i}", None, f"the {noun} identifier") for i, noun in enumerate(NOUNS)]
    ctx = search_context(session, built.chunk_set, view, group)

    assert ctx.strategy == "search" and 0 < ctx.tokens <= CONTEXT_TOKENS and ctx.tokens < view.tokens
    needles = {f"p{5 + 11 * i}-n{i}" for i in range(len(NOUNS))}
    assert needles <= set(ctx.ids)
    assert ctx.ids == tuple(line.id for line in ctx.lines) and ctx.tokens == sum(line.tokens for line in ctx.lines)
    order = {line.id: k for k, line in enumerate(view.lines)}
    assert [order[i] for i in ctx.ids] == sorted(order[i] for i in ctx.ids)
    assert ctx.context_blocks == tuple(dict.fromkeys(line.block_id for line in ctx.lines))
    assert set(ctx.context_blocks) >= needles
    small = search_context(session, built.chunk_set, view, group, budget=500)
    assert small.tokens <= 500


def test_a_value_only_in_a_first_page_header_is_in_every_groups_context(session, model_server, stored, monkeypatch):
    blocks = [block("p1-h1", "Header", "arXiv:2301.00001v2 [cs.CL] 3 Jan 2023", page=1, top=0.01), *haystack()]
    r = pages(response(sorted(blocks, key=lambda b: (b.bbox.page, b.bbox.top))), 60)
    doc, result = stored(r)
    built = indexing.build_set(doc.org_id, doc.id, result, RetrievalConfig())
    session.add(built.chunk_set)
    session.commit()
    view = document_view(r)
    assert "p1-h1" in [line.id for line in view.lines]
    order = {line.id: k for k, line in enumerate(view.lines)}

    for noun in (NOUNS[:2], NOUNS[2:]):
        group = [leaf(f"f{i}", None, f"the {n} identifier") for i, n in enumerate(noun)]
        ctx = search_context(session, built.chunk_set, view, group)
        assert "p1-h1" in ctx.ids and ctx.tokens <= CONTEXT_TOKENS
        assert len(set(ctx.ids)) == len(ctx.ids) and [order[i] for i in ctx.ids] == sorted(order[i] for i in ctx.ids)

    monkeypatch.setattr(context, "FRONT_TOKENS", 0)
    assert "p1-h1" not in search_context(session, built.chunk_set, view, group).ids


def test_a_table_row_hit_brings_its_row_and_the_header_row(session, model_server, stored):
    r = pages(response(haystack()), 60)
    doc, result = stored(r)
    built = indexing.build_set(doc.org_id, doc.id, result, RetrievalConfig())
    session.add(built.chunk_set)
    session.commit()
    view = document_view(r)

    ctx = search_context(session, built.chunk_set, view, [leaf("manager", None, "yggdrasil handler")], hits=1)

    assert {"p30-t1.r0", "p30-t1.r23"} <= set(ctx.ids)
    assert len([i for i in ctx.ids if i.startswith("p30-t1.")]) < 41  # not the whole table


# --- find_chunk_set and build_set -----------------------------------------------------------------------------------


def build(session, doc, result, retrieval=None):
    built = indexing.build_set(doc.org_id, doc.id, result, retrieval or RetrievalConfig())
    session.add(built.chunk_set)
    session.commit()
    return built.chunk_set


def test_find_chunk_set_prefers_the_documents_own_set_when_retrieval_is_on(session, model_server, stored):
    on = {"enabled": True, "chunking": {"mode": "variable", "size": 500}}
    doc, result = stored(response(haystack(4)), on)
    default = build(session, doc, result)
    assert find_chunk_set(session, doc, result).id == default.id  # no set of its own yet
    own = build(session, doc, result, RetrievalConfig(enabled=True, chunking={"mode": "variable", "size": 500}))
    assert find_chunk_set(session, doc, result).id == own.id


def test_find_chunk_set_uses_the_default_set_when_retrieval_is_off(session, model_server, stored):
    doc, result = stored(response(haystack(4)))
    assert find_chunk_set(session, doc, result) is None
    default = build(session, doc, result)
    other = build(session, doc, result, RetrievalConfig(chunking={"mode": "variable", "size": 500}))
    assert find_chunk_set(session, doc, result).id == default.id != other.id
    assert session.scalar(select(func.count()).select_from(Job).where(Job.kind == "index")) == 0


def test_find_chunk_set_is_none_without_a_default_or_own_set(session, model_server, stored):
    on = {"enabled": True, "chunking": {"mode": "variable", "size": 500}}
    doc, result = stored(response(haystack(4)), on)
    assert find_chunk_set(session, doc, result) is None
    build(session, doc, result, RetrievalConfig(chunking={"mode": "variable", "size": 700}))
    assert find_chunk_set(session, doc, result) is None  # a set at another size is neither
    assert session.scalar(select(func.count()).select_from(ChunkSet)) == 1  # nothing was built


def test_build_set_with_the_default_setting_writes_nothing(session, model_server, stored):
    doc, result = stored(response(haystack(4)))
    before = session.scalar(select(func.count()).select_from(Job))

    built = indexing.build_set(doc.org_id, doc.id, result, RetrievalConfig())

    chunk_set = built.chunk_set
    assert (chunk_set.chunk_size, chunk_set.mode, chunk_set.summary_model) == (1000, "variable", None)
    assert chunk_set.parse_result_id == result.id and chunk_set.org_id == doc.org_id
    assert chunk_set.embedding_model == indexing.embedding_model()
    assert len(inspect(chunk_set).attrs.chunks.loaded_value) > 0
    assert inspect(chunk_set).transient
    session.expire_all()
    assert session.scalar(select(func.count()).select_from(ChunkSet)) == 0
    assert session.scalar(select(func.count()).select_from(Job)) == before
    assert find_chunk_set(session, doc, result) is None


def test_build_set_returns_none_when_the_job_is_lost(session, model_server, stored):
    doc, result = stored(response(haystack(4)))
    lost = threading.Event()
    lost.set()
    assert indexing.build_set(doc.org_id, doc.id, result, RetrievalConfig(), lost) is None
