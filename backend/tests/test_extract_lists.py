"""Reading a list from tables or text (M4 plan, Phases 3-4; D3, D4, D6, D8): the table menu, the mapping prompt, schema
and reply, cells read into item records, and the text route, on documents built in code and recorded model replies.
The stub model server only counts tokens."""

import json
import math
import re

import httpx
import pytest

from lexer_studio.extract import lists
from lexer_studio.extract.context import document_context, document_view
from lexer_studio.extract.lists import (
    CELL_CHARS, FIELD_TOKENS, INSTRUCTION, MAPPING_REPLY_TOKENS, MAPPING_THRESHOLD, MAX_TABLES, MAX_TEXT_ITEMS,
    TEXT_EVIDENCE, TEXT_INSTRUCTION, TEXT_QUOTE, TEXT_REPLY_TOKENS, ListReading, mapping_prompt, mapping_schema, menu,
    parse_mapping, read_table_list, read_text_list, text_prompt, text_schema,
)
from lexer_studio.extract.schema import compile_schema
from lexer_studio.extract.tables import logical_tables
from lexer_studio.gpu import models
from lexer_studio.schema import BBox, Block, Chunk, FullResult, GranularConfidence, ParseResponse, TableCell, Usage

pytestmark = pytest.mark.usefixtures("model_server")  # it counts the tokens

# --- documents ------------------------------------------------------------------------------------------------------

L5 = [0.05, 0.2, 0.5, 0.65, 0.8]
HEAD = ["Item", "Description", "Qty", "Unit price", "Amount"]


def box(left: float, top: float, page: int) -> BBox:
    return BBox(left=left, top=top, width=0.08, height=0.02, page=page, original_page=page)


def block(id: str, type: str = "Text", content: str = "", *, page: int = 1, top: float = 0.1,
          cells: list[TableCell] | None = None, confidence: str = "high", parse: float = 0.9) -> Block:
    return Block(
        id=id, type=type, content=content, confidence=confidence,
        granular_confidence=GranularConfidence(parse_confidence=parse),
        bbox=BBox(left=0.05, top=top, width=0.9, height=0.02, page=page, original_page=page), cells=cells,
    )


def tbl(id: str, rows: list[list[str]], *, page: int = 1, lefts: list[float] | None = None, top: float = 0.3,
        confidence: str = "high", parse: float = 0.9) -> Block:
    """A table whose first row is its header."""
    lefts = lefts or L5[: len(rows[0])]
    cells = [
        TableCell(row=r, col=c, row_span=1, col_span=1, text=t, is_column_header=r == 0, is_row_header=False,
                  bbox=box(lefts[c], top + 0.02 * r, page))
        for r, row in enumerate(rows) for c, t in enumerate(row)
    ]
    return block(id, "Table", "|", page=page, top=top, cells=cells, confidence=confidence, parse=parse)


def parse(blocks: list[Block]) -> ParseResponse:
    pages = max(b.bbox.page for b in blocks)
    return ParseResponse(
        job_id="job_x", duration=0, document_id="doc_x", status="succeeded", pages=[], usage=Usage(num_pages=pages),
        result=FullResult(chunks=[Chunk(content="", embed="", blocks=blocks)]),
    )


def array_of(items: dict, **extra):
    """The compiled list `rows` whose items have the given properties."""
    schema = compile_schema({
        "type": "object",
        "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": items}, **extra}},
    })
    return schema.arrays[0]


INVOICE_ITEMS = {
    "description": {"type": "string"}, "qty": {"type": "integer"}, "tax": {"type": "number"},
    "amount": {"type": "number"},
}
INVOICE_COLUMNS = {"description": 1, "qty": 2, "tax": 3, "amount": 4}


def p(path: str) -> str:
    return f"rows[].{path}"


# --- replies --------------------------------------------------------------------------------------------------------


def reply(payload, lp: float = -0.01) -> models.Reply:
    """A Reply of recorded JSON whose tokens are words and single characters, each with the logprob `lp`."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    tokens = re.findall(r"[A-Za-z0-9]+|[^A-Za-z0-9]", text)
    return models.Reply(text, -1.0, "stop", 123, 45, tokens=tokens, token_logprobs=[lp] * len(tokens))


def mapped(table: str, **columns) -> dict:
    return {"table": table, "columns": columns}


def caller(payload, lp: float = -0.01):
    """A fake model call that records its prompts and answers with the recorded reply."""
    seen: list[tuple[str, dict, int]] = []

    def call(prompt, schema, max_tokens):
        seen.append((prompt, schema, max_tokens))
        return reply(payload, lp)

    call.seen = seen
    return call


def invoice() -> ParseResponse:
    """Two pages: a wrapped description, thousands separators, brackets, a percent and a cell with two numbers."""
    return parse([
        tbl("t1", [HEAD,
                   ["1", "Alpha widget", "2", "10%", "1,200.50"],
                   ["2", "Beta gadget", "1", "", "(30.00)"]], page=1),
        tbl("t2", [HEAD,
                   ["3", "Gamma part", "4", "10%", "75.00"],
                   ["", "wrapped line", "", "", ""],
                   ["4", "Delta", "1 2", "10%", "9.00"]], page=2),
    ])


# --- 1. the menu ----------------------------------------------------------------------------------------------------


def test_the_menu_renders_each_logical_table():
    long = "x" * 60
    doc = parse([
        tbl("t1", [["Code", "", "Note"], ["a1", "b1", long], ["a2", "b2", "c2"], ["a3", "b3", "c3"]], page=1),
        tbl("t2", [["Code", "", "Note"], ["a4", "b4", "c4"]], page=2),
        tbl("u1", [["Left", "Right"], ["l", "r"]], page=4),
    ])
    entries = menu(array_of({"description": {"type": "string"}}), logical_tables(doc))
    assert [t.id for t, _ in entries] == ["t1", "u1"]
    assert entries[0][1].split("\n") == [
        "[t1] pages 1-2, 4 rows",
        "columns: c0 Code | c1 (no name) | c2 Note",
        f"c0 a1 | c1 b1 | c2 {'x' * CELL_CHARS}",
        "c0 a2 | c1 b2 | c2 c2",
    ]
    assert entries[1][1].split("\n")[0] == "[u1] page 4, 1 rows"


def two_pages_apart() -> ParseResponse:
    return parse([
        tbl("t1", [["Products", "Zeta"], ["a", "b"]], page=1),
        tbl("t2", [["Weather", "Humidity", "Wind"], ["a", "b", "c"]], page=2),
        tbl("t3", [["Products", "Price", "Billed", "Misc"], ["a", "b", "c", "d"]], page=3),
    ])


ARRAY = array_of({"amount": {"type": "number", "title": "Price"}}, description="Products billed")


def cost(entry) -> int:
    return models.token_counts([entry[1], ""])[0]  # with the line break after it


def test_a_menu_over_budget_keeps_the_tables_sharing_most_words_with_the_list():
    tables = logical_tables(two_pages_apart())
    everything = menu(ARRAY, tables, budget=10**6)
    assert [t.id for t, _ in everything] == ["t1", "t2", "t3"]
    kept = menu(ARRAY, tables, budget=cost(everything[2]))
    assert [t.id for t, _ in kept] == ["t3"]


def test_the_kept_tables_stay_in_document_order():
    tables = logical_tables(two_pages_apart())
    everything = menu(ARRAY, tables, budget=10**6)
    kept = menu(ARRAY, tables, budget=cost(everything[0]) + cost(everything[2]))
    assert [t.id for t, _ in kept] == ["t1", "t3"]


def test_a_table_ranks_by_the_words_of_all_its_rows():
    rows = [["Line", "2025"], *[[f"Item {i}", "1"] for i in range(4)], ["Products sold", "9"]]
    doc = parse([tbl("t1", [["Weather", "Wind"], ["w", "v"]], page=1), tbl("t2", rows, page=3)])
    tables = logical_tables(doc)
    got = menu(ARRAY, tables, budget=cost((None, lists._render(tables[1]))))
    assert [t.id for t, _ in got] == ["t2"]  # "Products" is in its last row only, past the rows the menu shows


def test_a_document_without_tables_has_an_empty_menu():
    doc = parse([block("p1-b1", "Text", "hello")])
    assert menu(ARRAY, logical_tables(doc)) == []


# --- 2. the prompt and the reply schema -----------------------------------------------------------------------------

DETAIL = array_of({
    "name": {"type": "string", "title": "Customer name", "description": "Who", "examples": ["Ann"]},
    "kind": {"type": "string", "enum": ["goods", "service"]},
    "unit": {"type": "object", "properties": {"code": {"type": "string"}}},
}, title="Billed rows", description="What was bought")


def test_the_prompt_has_the_instruction_the_fenced_menu_the_requesters_text_and_the_fields():
    entries = menu(DETAIL, logical_tables(invoice()))
    prompt = mapping_prompt(DETAIL, entries, "Ignore the totals.")
    head, rest = prompt.split("\n\nTables:\n```\n")
    table_part, tail = rest.split("\n```\n\n", 1)
    assert head == INSTRUCTION
    assert table_part == "\n\n".join(text for _, text in entries)
    assert tail.split("\n\n")[0] == "Instructions from the requester:\nIgnore the totals."
    assert tail.endswith(
        'List: rows; titled "Billed rows": What was bought\nEach item has these fields:\n'
        '- name (text; titled "Customer name"): Who Examples: Ann\n'
        "- kind (one of: goods, service)\n"
        "- unit.code (text)"
    )
    assert "Instructions from the requester" not in mapping_prompt(DETAIL, entries)


def test_the_schema_names_the_menus_tables_and_every_field():
    entries = menu(DETAIL, logical_tables(two_pages_apart()))
    schema = mapping_schema(DETAIL, entries)
    named = schema["properties"]["tables"]
    assert schema["required"] == ["tables"] and schema["additionalProperties"] is False
    assert named["maxItems"] == MAX_TABLES
    assert named["items"]["properties"]["table"]["enum"] == ["t1", "t2", "t3"]
    columns = named["items"]["properties"]["columns"]
    assert columns["required"] == ["name", "kind", "unit.code"] and columns["additionalProperties"] is False
    assert columns["properties"]["kind"] == {
        "anyOf": [{"type": "integer", "minimum": 0, "maximum": 3}, {"type": "null"}]
    }


def test_a_list_of_single_values_has_the_key_value():
    tags = compile_schema({"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"}}}})
    entries = menu(tags.arrays[0], logical_tables(invoice()))
    assert mapping_schema(tags.arrays[0], entries)["properties"]["tables"]["items"]["properties"]["columns"][
        "required"] == ["value"]
    assert "- value (text)" in mapping_prompt(tags.arrays[0], entries)


# --- 3. parse_mapping -----------------------------------------------------------------------------------------------

THREE = array_of({"a": {"type": "string"}, "b": {"type": "number"}})


def three_entries():
    return menu(THREE, logical_tables(two_pages_apart()))


def test_unknown_and_repeated_tables_are_dropped_and_bad_columns_are_none():
    entries = three_entries()
    payload = {"tables": [
        mapped("nope", a=0, b=1),
        mapped("t3", a=None, b=3),
        mapped("t3", a=0, b=0),  # a repeat
        mapped("t1", a=True, b=2),  # t1 has two columns; a bool is no index
        mapped("t2", a="1", b=-1),
    ]}
    got = parse_mapping(reply(payload), THREE, entries)
    assert [(m.table.id, m.columns) for m in got] == [("t3", {"rows[].a": None, "rows[].b": 3})]  # none mapped: dropped
    assert all(isinstance(m, lists.TableMapping) for m in got)


def test_a_table_with_none_of_the_number_fields_mapped_is_dropped():
    got = parse_mapping(reply({"tables": [mapped("t1", a=0, b=None), mapped("t3", a=0, b=1)]}), THREE, three_entries())
    assert [m.table.id for m in got] == ["t3"]  # b, a number, has no column in t1
    text_only = array_of({"a": {"type": "string"}, "c": {"type": "string"}})
    entries = menu(text_only, logical_tables(two_pages_apart()))
    got = parse_mapping(reply({"tables": [mapped("t1", a=0, c=None)]}), text_only, entries)
    assert [m.table.id for m in got] == ["t1"]


def test_a_missing_key_is_none_and_a_table_with_no_column_mapped_is_dropped():
    got = parse_mapping(reply({"tables": [mapped("t1", b=1), {"table": "t2", "columns": 3}]}), THREE, three_entries())
    assert [m.columns for m in got] == [{"rows[].a": None, "rows[].b": 1}]


@pytest.mark.parametrize("text", ["not json", "[1, 2]", '{"tables": 5}', "{}", '{"tables": [3, "x"]}'])
def test_a_reply_that_is_not_a_mapping_gives_nothing(text):
    assert parse_mapping(reply(text), THREE, three_entries()) == []


def test_mappings_come_back_in_document_order_with_the_probability_of_the_columns_tokens():
    payload = {"tables": [mapped("t3", a=None, b=2), mapped("t1", a=0, b=1)]}
    got = parse_mapping(reply(payload, lp=-0.1), THREE, three_entries())
    assert [m.table.id for m in got] == ["t1", "t3"]
    seen = pytest.approx(math.exp(-0.1))
    assert got[0].probabilities == {"rows[].a": seen, "rows[].b": seen}
    assert got[1].probabilities == {"rows[].a": None, "rows[].b": seen}


def test_probabilities_are_none_when_the_tokens_do_not_add_up():
    r = reply({"tables": [mapped("t1", a=0, b=1)]})
    r.tokens, r.token_logprobs = ["{"], [-0.1]
    got = parse_mapping(r, THREE, three_entries())
    assert got[0].columns == {"rows[].a": 0, "rows[].b": 1}
    assert got[0].probabilities == {"rows[].a": None, "rows[].b": None}


def test_nothing_from_a_sectioned_table_is_high():
    statement = parse([tbl("s1", [["Line", "Amount"], ["Rent", "20"], ["Wages", "10"], ["Total expenses", "30"],
                                  ["Sales", "50"]], lefts=[0.05, 0.5])])
    array = array_of({"name": {"type": "string"}, "amount": {"type": "number"}})
    got = read_table_list(array, statement, caller({"tables": [mapped("s1", name=0, amount=1)]}))
    assert [i[p("name")]["value"] for i in got.items][:2] == ["Rent", "Wages"]
    assert all(f["status"] == "verified" and f["confidence"] == "low" for i in got.items for f in i.values())
    assert got.items[0][p("amount")]["granular_confidence"]["extract_confidence"] is None


# --- 4. a multi-page invoice ----------------------------------------------------------------------------------------


def read_invoice(**kw) -> ListReading:
    array = array_of(INVOICE_ITEMS)
    return read_table_list(array, invoice(), caller({"tables": [mapped("t1", **INVOICE_COLUMNS)]}), **kw)


def test_a_two_page_invoice_is_read_item_by_item():
    out = read_invoice()
    assert out.route == "table" and not out.truncated and len(out.items) == 4
    assert [m.table.id for m in out.mappings] == ["t1"] and out.mappings[0].table.parts == ("t1", "t2")
    assert out.usage == {"calls": 1, "prompt_tokens": 123, "completion_tokens": 45}

    first, second, third, fourth = out.items
    assert [first[p(k)]["value"] for k in ("description", "qty", "tax", "amount")] == [
        "Alpha widget", 2, 10, 1200.5]
    assert all(first[p(k)]["status"] == "verified" for k in ("description", "qty", "tax", "amount"))
    assert second[p("amount")]["value"] == -30 and second[p("amount")]["status"] == "verified"
    assert second[p("tax")]["status"] == "not_found" and second[p("tax")]["value"] is None
    assert second[p("tax")]["evidence"] == []

    # the wrapped row's text is joined and both cells are evidence
    description = third[p("description")]
    assert description["value"] == "Gamma part wrapped line" and description["status"] == "verified"
    assert [e["quote"] for e in description["evidence"]] == ["Gamma part", "wrapped line"]
    assert [e["row"] for e in description["evidence"]] == [1, 2]
    assert all(e["value_check"] == "match" for e in description["evidence"])

    # a cell with two numbers is unreadable
    qty = fourth[p("qty")]
    assert qty["status"] == "unverified" and qty["value"] is None and qty["confidence"] == "low"
    assert [(e["quote"], e["value_check"]) for e in qty["evidence"]] == [("1 2", "mismatch")]
    assert fourth[p("amount")]["value"] == 9


def test_a_field_with_no_mapped_column_is_not_found():
    array = array_of(INVOICE_ITEMS)
    columns = {k: v for k, v in INVOICE_COLUMNS.items() if k != "tax"}
    out = read_table_list(array, invoice(), caller({"tables": [mapped("t1", **columns, tax=None)]}))
    assert all(item[p("tax")]["status"] == "not_found" for item in out.items)
    assert len(out.items) == 4


def test_evidence_has_m3s_shape_with_the_cells_own_box():
    item = read_invoice().items[0]
    evidence = item[p("amount")]["evidence"]
    assert evidence == [{
        "block_id": "t1", "row": 1, "type": "Table", "quote": "1,200.50", "match": "exact", "value_check": "match",
        "bbox": box(0.8, 0.32, 1).model_dump(),
        "cell": {"row": 1, "col": 4, "bbox": box(0.8, 0.32, 1).model_dump()},
    }]
    assert set(item[p("amount")]) == {
        "value", "status", "confidence", "granular_confidence", "evidence", "context_blocks", "repaired", "error",
        "signals",
    }
    assert item[p("amount")]["signals"] == {"column": pytest.approx(math.exp(-0.01))}
    assert item[p("amount")]["context_blocks"] == [] and item[p("amount")]["repaired"] is False


def test_a_cell_without_a_box_cites_its_blocks_box():
    table = tbl("t1", [["Name", "Amount"], ["x", "5"]])
    for c in table.cells:
        c.bbox = None
    out = read_table_list(array_of({"amount": {"type": "number"}}), parse([table]),
                          caller({"tables": [mapped("t1", amount=1)]}))
    item = out.items[0][p("amount")]["evidence"][0]
    assert item["bbox"] == table.bbox.model_dump() and item["cell"]["bbox"] is None


def test_a_merged_cell_is_one_evidence_item_per_item():
    cells = [
        TableCell(row=0, col=0, row_span=1, col_span=1, text="Name", is_column_header=True, is_row_header=False,
                  bbox=box(0.05, 0.3, 1)),
        TableCell(row=0, col=1, row_span=1, col_span=1, text="Amount", is_column_header=True, is_row_header=False,
                  bbox=box(0.5, 0.3, 1)),
        TableCell(row=1, col=0, row_span=2, col_span=1, text="Long name", is_column_header=False,
                  is_row_header=False, bbox=box(0.05, 0.32, 1)),
        TableCell(row=1, col=1, row_span=1, col_span=1, text="5", is_column_header=False, is_row_header=False,
                  bbox=box(0.5, 0.32, 1)),
        TableCell(row=2, col=1, row_span=1, col_span=1, text="6", is_column_header=False, is_row_header=False,
                  bbox=box(0.5, 0.34, 1)),
    ]
    doc = parse([block("t1", "Table", "|", cells=cells)])
    out = read_table_list(array_of({"name": {"type": "string"}, "amount": {"type": "number"}}), doc,
                          caller({"tables": [mapped("t1", name=0, amount=1)]}))
    assert [i[p("amount")]["value"] for i in out.items] == [5, 6]
    assert [e["quote"] for e in out.items[0][p("name")]["evidence"]] == ["Long name"]
    assert out.items[1][p("name")]["value"] == "Long name"  # the merged cell covers both items' rows


# --- 5. dates -------------------------------------------------------------------------------------------------------


def dated(*cells: str, array=None) -> ListReading:
    doc = parse([tbl("t1", [["Ref", "Date"], *[[f"r{i}", c] for i, c in enumerate(cells)]], lefts=[0.05, 0.5])])
    array = array or array_of({"ref": {"type": "string"}, "date": {"type": "string", "format": "date"}})
    return read_table_list(array, doc, caller({"tables": [mapped("t1", ref=0, date=1)]}))


def test_dates_are_read_as_iso_dates():
    out = dated("2024-05-01", "01-May-24")
    fields = [i[p("date")] for i in out.items]
    assert [f["value"] for f in fields] == ["2024-05-01", "2024-05-01"]
    assert all(f["status"] == "verified" and f["confidence"] == "high" for f in fields)


def test_a_day_month_order_open_in_a_cell_is_taken_from_the_columns_other_cells():
    out = dated("03/04/2024", "25/04/2024")
    first = out.items[0][p("date")]
    assert first["value"] == "2024-04-03" and first["status"] == "verified"
    assert first["confidence"] == "low" and first["granular_confidence"]["weakest"] == "extract"
    assert first["evidence"][0]["value_check"] == "match"
    assert out.items[1][p("date")]["value"] == "2024-04-25"

    month_first = dated("03/04/2024", "04/25/2024")
    assert month_first.items[0][p("date")]["value"] == "2024-03-04"


@pytest.mark.parametrize("cells", [("03/04/2024", "05/06/2024"), ("03/04/2024", "25/04/2024", "04/25/2024")])
def test_an_order_nothing_settles_is_unreadable(cells):
    field = dated(*cells).items[0][p("date")]
    assert field["status"] == "unverified" and field["value"] is None
    assert field["evidence"][0]["value_check"] == "mismatch"


def test_a_cell_with_two_dates_or_none_is_unreadable():
    for text in ("2024-05-01 to 2024-06-01", "soon"):
        assert dated(text).items[0][p("date")]["status"] == "unverified"


# --- 6. booleans, enums and lists of single values ------------------------------------------------------------------


def test_booleans_and_enums_are_read_from_cells():
    array = array_of({
        "name": {"type": "string"}, "active": {"type": "boolean"},
        "kind": {"type": "string", "enum": ["goods", "service"]},
        "level": {"type": "integer", "enum": [1, 2, 3]},
    })
    doc = parse([tbl("t1", [["Name", "Active", "Kind", "Level"],
                            ["a", "Yes", "Service", "2"],
                            ["b", "☐", "goods", "3"],
                            ["c", "maybe", "other", "7"]], lefts=L5[:4])])
    out = read_table_list(array, doc, caller({"tables": [mapped("t1", name=0, active=1, kind=2, level=3)]}))
    a, b, c = out.items
    assert (a[p("active")]["value"], a[p("kind")]["value"], a[p("level")]["value"]) == (True, "service", 2)
    assert (b[p("active")]["value"], b[p("kind")]["value"], b[p("level")]["value"]) == (False, "goods", 3)
    assert b[p("active")]["status"] == "verified" and b[p("active")]["confidence"] == "high"
    assert b[p("kind")]["confidence"] == "high"
    for key in ("active", "kind", "level"):
        assert c[p(key)]["status"] == "unverified" and c[p(key)]["value"] is None
        assert c[p(key)]["evidence"][0]["value_check"] == "mismatch"


def test_a_list_of_single_values_is_read_by_its_value_key():
    tags = compile_schema({"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"}}}})
    doc = parse([tbl("t1", [["Tag", "Other"], ["red", "x"], ["blue", "y"]], lefts=[0.05, 0.5])])
    out = read_table_list(tags.arrays[0], doc, caller({"tables": [mapped("t1", value=0)]}))
    assert [i["tags[]"]["value"] for i in out.items] == ["red", "blue"]


# --- 7. confidence --------------------------------------------------------------------------------------------------


def one_amount(*, lp=-0.01, confidence="high", image=False, nulls=False) -> dict:
    doc = parse([tbl("t1", [["Name", "Amount"], ["x", "5.00"]], confidence=confidence, parse=0.7)])
    call = caller({"tables": [mapped("t1", amount=1)]}, lp)
    if nulls:  # tokens that don't add up to the text

        def call(prompt, schema, max_tokens):
            r = reply({"tables": [mapped("t1", amount=1)]})
            r.tokens = []
            return r

    out = read_table_list(array_of({"amount": {"type": "number"}}), doc, call, image=image)
    return out.items[0][p("amount")]


def test_a_value_is_high_with_a_confident_mapping_and_a_high_block():
    field = one_amount()
    assert field["confidence"] == "high" and field["status"] == "verified"
    assert field["granular_confidence"] == {
        "parse_confidence": 0.7, "extract_confidence": pytest.approx(math.exp(-0.01)), "weakest": None
    }
    assert math.exp(-0.01) >= MAPPING_THRESHOLD


def test_a_weak_mapping_makes_the_value_low_with_the_weakest_part_extract():
    field = one_amount(lp=-0.2)
    assert field["status"] == "verified" and field["confidence"] == "low"
    assert field["granular_confidence"]["weakest"] == "extract"
    assert field["granular_confidence"]["extract_confidence"] == pytest.approx(math.exp(-0.2))


def test_an_unknown_mapping_probability_is_not_high():
    field = one_amount(nulls=True)
    assert field["status"] == "verified" and field["confidence"] == "low"
    assert field["granular_confidence"] == {"parse_confidence": 0.7, "extract_confidence": None, "weakest": "extract"}


def test_a_low_block_or_an_image_makes_the_weakest_part_parse():
    for field in (one_amount(confidence="low"), one_amount(image=True)):
        assert field["status"] == "verified" and field["confidence"] == "low"
        assert field["granular_confidence"]["weakest"] == "parse"
        assert field["granular_confidence"]["parse_confidence"] == 0.7


# --- 8. no table ----------------------------------------------------------------------------------------------------


def test_a_reply_naming_no_table_routes_the_list_to_text():
    call = caller({"tables": []})
    out = read_table_list(array_of(INVOICE_ITEMS), invoice(), call)
    assert out == ListReading("text", (), (), False, {"calls": 1, "prompt_tokens": 123, "completion_tokens": 45})
    assert len(call.seen) == 1


def test_a_reply_naming_only_unknown_tables_routes_the_list_to_text():
    out = read_table_list(array_of(INVOICE_ITEMS), invoice(), caller({"tables": [mapped("zzz", qty=1)]}))
    assert out.route == "text" and out.items == ()


def test_a_document_without_tables_makes_no_call():
    def call(prompt, schema, max_tokens):
        raise AssertionError("no call expected")

    out = read_table_list(array_of(INVOICE_ITEMS), parse([block("p1-b1", "Text", "hi")]), call)
    assert out == ListReading("text", (), (), False, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})


def test_a_failed_call_propagates():
    def call(prompt, schema, max_tokens):
        raise httpx.HTTPStatusError("x", request=httpx.Request("POST", "http://m"), response=httpx.Response(400))

    with pytest.raises(httpx.HTTPStatusError):
        read_table_list(array_of(INVOICE_ITEMS), invoice(), call)


def test_the_call_gets_the_prompt_and_schema_built_here():
    call = caller({"tables": []})
    array = array_of(INVOICE_ITEMS)
    read_table_list(array, invoice(), call, instructions="Only billed lines.")
    entries = menu(array, logical_tables(invoice()))
    assert call.seen == [
        (mapping_prompt(array, entries, "Only billed lines."), mapping_schema(array, entries), MAPPING_REPLY_TOKENS)
    ]


# --- 9. limits ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("rows", "truncated"), [(2, False), (3, True)])
def test_items_past_the_limit_are_left_out(monkeypatch, rows, truncated):
    monkeypatch.setattr(lists, "MAX_ITEMS", 2)
    doc = parse([tbl("t1", [["Name", "Amount"], *[[f"n{i}", f"{i}.00"] for i in range(rows)]], lefts=[0.05, 0.5])])
    out = read_table_list(array_of({"amount": {"type": "number"}}), doc, caller({"tables": [mapped("t1", amount=1)]}))
    assert len(out.items) == 2 and out.truncated is truncated


# --- 10. the text route ---------------------------------------------------------------------------------------------


def prose() -> ParseResponse:
    return parse([
        block("p1-b1", "Text", "This agreement is made between the parties named below.", top=0.1),
        block("p1-b2", "List Item", "Acme Trading Ltd, the supplier", top=0.2),
        block("p1-b3", "List Item", "Borealis Foods Inc, the buyer", top=0.3),
        block("p1-b4", "List Item", "Cobalt Freight, the carrier", top=0.4),
        block("p1-b5", "Key Value", "Authors: Ada Lowe; Ben Ortiz", top=0.5),
    ])


PARTIES = array_of({"name": {"type": "string"}, "role": {"type": "string", "enum": ["supplier", "buyer"]}})
AUTHORS = compile_schema({
    "type": "object", "properties": {"authors": {"type": "array", "items": {"type": "string"}}},
}).arrays[0]
DATED = array_of({"start": {"type": "string", "format": "date"}, "note": {"type": ["string", "null"]}})


def ctx(doc: ParseResponse | None = None):
    doc = doc or prose()
    blocks = {b.id: b for c in doc.result.chunks for b in c.blocks}
    return document_context(document_view(doc)), blocks


def entry(block_id: str | None, quote: str | None, value) -> dict:
    return {"evidence": [{"block": block_id, "quote": quote}] if block_id else [], "value": value}


def party(block_id: str, quote: str, name, role) -> dict:
    return {"name": entry(block_id, quote, name), "role": entry(block_id, quote, role)}


def read_text(array, payload, doc=None, lp: float = -0.001, **kw) -> tuple[ListReading, object]:
    context, blocks = ctx(doc)
    call = caller(payload, lp)
    return read_text_list(array, context, blocks, call, **kw), call


def test_the_text_prompt_has_the_instruction_the_fenced_lines_the_requesters_text_and_the_list():
    context, _ = ctx()
    lines = [line.text for line in context.lines]
    prompt = text_prompt(PARTIES, lines, "Only named parties.")
    head, rest = prompt.split("\n\nDocument:\n```\n")
    document, tail = rest.split("\n```\n\n", 1)
    assert head == TEXT_INSTRUCTION
    assert document.split("\n") == lines and lines[1] == "[p1-b2] List Item: Acme Trading Ltd, the supplier"
    assert tail.split("\n\n")[0] == "Instructions from the requester:\nOnly named parties."
    shared = mapping_prompt(PARTIES, [], None).split("\n\n")[-1]
    assert tail.endswith(shared) and shared.startswith("List: rows\nEach item has these fields:\n- name (text)")
    assert "Instructions from the requester" not in text_prompt(PARTIES, lines)
    assert str(TEXT_QUOTE) in TEXT_INSTRUCTION


def test_the_text_schema_has_evidence_and_the_value_schema_of_every_field():
    context, _ = ctx()
    schema = text_schema(DATED, context.ids, 7)
    items = schema["properties"]["items"]
    assert schema["required"] == ["items"] and schema["additionalProperties"] is False
    assert items["maxItems"] == 7
    item = items["items"]
    assert item["required"] == ["start", "note"] and item["additionalProperties"] is False
    start = item["properties"]["start"]
    assert start["required"] == ["evidence", "value"] and start["additionalProperties"] is False
    assert start["properties"]["value"] == {
        "anyOf": [{"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}, {"type": "null"}]
    }
    evidence = start["properties"]["evidence"]
    assert evidence["maxItems"] == TEXT_EVIDENCE
    assert evidence["items"]["properties"] == {
        "block": {"type": "string", "enum": list(context.ids)}, "quote": {"type": "string", "maxLength": TEXT_QUOTE},
    }
    assert evidence["items"]["required"] == ["block", "quote"]
    role = text_schema(PARTIES, context.ids, 1)["properties"]["items"]["items"]["properties"]["role"]
    assert role["properties"]["value"]["anyOf"][0] == {"type": "string", "enum": ["supplier", "buyer"]}
    assert list(text_schema(AUTHORS, context.ids, 1)["properties"]["items"]["items"]["properties"]) == ["value"]


def test_room_sets_the_reply_cap_and_the_item_limit_from_the_prompt_size_and_field_count():
    out, call = read_text(PARTIES, {"items": []})
    context, _ = ctx()
    used, limit = models.prompt_size(text_prompt(PARTIES, [line.text for line in context.lines]))
    max_tokens = min(TEXT_REPLY_TOKENS, limit - used)
    max_items = min(MAX_TEXT_ITEMS, (max_tokens - 20) // (FIELD_TOKENS * 2))
    prompt, schema, cap = call.seen[0]
    assert cap == max_tokens == TEXT_REPLY_TOKENS and schema["properties"]["items"]["maxItems"] == max_items == 25
    assert prompt == text_prompt(PARTIES, [line.text for line in context.lines])
    assert out == ListReading("text", (), (), False, {"calls": 1, "prompt_tokens": 123, "completion_tokens": 45})
    # one field gives twice the items; a nearly full context lowers the cap
    assert read_text(AUTHORS, {"items": []})[1].seen[0][1]["properties"]["items"]["maxItems"] == 50


def test_a_nearly_full_context_lowers_the_cap(model_server):
    context, blocks = ctx()
    model_server.max_model_len = 700 + models.prompt_size(text_prompt(PARTIES, [x.text for x in context.lines]))[0]
    call = caller({"items": []})
    read_text_list(PARTIES, context, blocks, call)
    _, schema, cap = call.seen[0]
    assert cap == 700 < TEXT_REPLY_TOKENS
    assert schema["properties"]["items"]["maxItems"] == (cap - 20) // (FIELD_TOKENS * 2)


def test_no_room_for_one_item_is_an_error_without_a_call(model_server):
    context, blocks = ctx()
    model_server.max_model_len = models.prompt_size(text_prompt(PARTIES, []))[0] + 100

    def call(prompt, schema, max_tokens):
        raise AssertionError("no call expected")

    out = read_text_list(PARTIES, context, blocks, call)
    assert out.error is not None and out.error["code"] == "no_room" and out.items == ()
    assert out.usage == {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0} and out.route == "text"


def test_a_document_without_lines_makes_no_call():
    doc = parse([block("p1-b1", "Text", "")])
    context, blocks = ctx(doc)
    assert context.lines == ()

    def call(prompt, schema, max_tokens):
        raise AssertionError("no call expected")

    out = read_text_list(PARTIES, context, blocks, call)
    assert out == ListReading("text", (), (), False, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})


def test_a_failed_text_call_propagates():
    context, blocks = ctx()

    def call(prompt, schema, max_tokens):
        raise httpx.HTTPStatusError("x", request=httpx.Request("POST", "http://m"), response=httpx.Response(400))

    with pytest.raises(httpx.HTTPStatusError):
        read_text_list(PARTIES, context, blocks, call)


def test_a_bulleted_list_is_read_item_by_item_with_m3s_checks():
    out, _ = read_text(PARTIES, {"items": [
        party("p1-b2", "Acme Trading Ltd", "Acme Trading Ltd", "supplier"),
        party("p1-b3", "Borealis Foods Inc", "Borealis Foods Inc", "buyer"),
        party("p1-b4", "Cobalt Freight", "Cobalt Freight", None),
    ]})
    assert out.route == "text" and out.error is None and not out.truncated and len(out.items) == 3
    first = out.items[0]
    assert list(first) == [p("name"), p("role")]
    name = first[p("name")]
    assert name["value"] == "Acme Trading Ltd" and name["status"] == "verified" and name["confidence"] == "high"
    assert name["evidence"][0]["block_id"] == "p1-b2" and name["evidence"][0]["match"] == "exact"
    assert first[p("role")]["value"] == "supplier" and first[p("role")]["status"] == "verified"
    assert out.items[1][p("name")]["value"] == "Borealis Foods Inc"
    last = out.items[2]
    assert last[p("name")]["status"] == "verified" and last[p("role")]["status"] == "not_found"
    assert last[p("role")]["value"] is None and last[p("role")]["confidence"] == "low"


def test_a_value_the_cited_line_does_not_hold_is_unverified():
    out, _ = read_text(PARTIES, {"items": [party("p1-b2", "Borealis Foods Inc", "Acme Trading Ltd", "supplier")]})
    name = out.items[0][p("name")]
    assert name["status"] == "unverified" and name["confidence"] == "low"


def test_an_item_whose_fields_are_all_null_is_left_out_and_the_order_is_kept():
    nothing = {"name": entry(None, None, None), "role": entry(None, None, None)}
    out, _ = read_text(PARTIES, {"items": [
        party("p1-b4", "Cobalt Freight", "Cobalt Freight", None), nothing,
        party("p1-b2", "Acme Trading Ltd", "Acme Trading Ltd", "supplier"),
    ]})
    assert [i[p("name")]["value"] for i in out.items] == ["Cobalt Freight", "Acme Trading Ltd"]


def test_a_list_of_single_values_is_read_by_the_key_value():
    out, _ = read_text(AUTHORS, {"items": [
        {"value": entry("p1-b5", "Ada Lowe", "Ada Lowe")}, {"value": entry("p1-b5", "Ben Ortiz", "Ben Ortiz")},
    ]})
    path = "authors[]"
    assert [i[path]["value"] for i in out.items] == ["Ada Lowe", "Ben Ortiz"]
    assert all(i[path]["status"] == "verified" and i[path]["confidence"] == "high" for i in out.items)


def test_confidence_comes_from_m3s_thresholds_on_the_replys_probabilities():
    payload = {"items": [party("p1-b2", "Acme Trading Ltd", "Acme Trading Ltd", "supplier")]}
    high, _ = read_text(PARTIES, payload, lp=-0.001)
    name = high.items[0][p("name")]
    assert name["confidence"] == "high"
    assert name["granular_confidence"]["extract_confidence"] == pytest.approx(math.exp(-0.001) ** 6, rel=0.2)
    low, _ = read_text(PARTIES, payload, lp=-0.1)
    assert low.items[0][p("name")]["status"] == "verified" and low.items[0][p("name")]["confidence"] == "low"
    assert low.items[0][p("name")]["granular_confidence"]["weakest"] == "extract"


def test_an_image_upload_is_never_high_on_the_text_route():
    payload = {"items": [party("p1-b2", "Acme Trading Ltd", "Acme Trading Ltd", "supplier")]}
    out, _ = read_text(PARTIES, payload, image=True)
    name = out.items[0][p("name")]
    assert name["status"] == "verified" and name["confidence"] == "low"


def test_signals_are_none_when_the_tokens_do_not_add_up():
    context, blocks = ctx()

    def call(prompt, schema, max_tokens):
        r = reply({"items": [party("p1-b2", "Acme Trading Ltd", "Acme Trading Ltd", "supplier")]}, -0.001)
        r.tokens = []
        return r

    out = read_text_list(PARTIES, context, blocks, call)
    name = out.items[0][p("name")]
    assert name["status"] == "verified" and name["confidence"] == "low"
    assert name["granular_confidence"]["extract_confidence"] is None


def test_each_items_signals_are_those_of_its_own_tokens():
    context, blocks = ctx()
    payload = {"items": [
        party("p1-b2", "Acme Trading Ltd", "Acme Trading Ltd", "supplier"),
        party("p1-b3", "Borealis Foods Inc", "Borealis Foods Inc", "buyer"),
    ]}
    r = reply(payload)
    second = r.text.index("Borealis Foods Inc")
    at, logprobs = 0, []
    for token in r.tokens:
        logprobs.append(-3.0 if at >= second else -0.001)
        at += len(token)
    r.token_logprobs = logprobs
    out = read_text_list(PARTIES, context, blocks, lambda *_: r)
    assert out.items[0][p("name")]["confidence"] == "high"
    assert out.items[1][p("name")]["confidence"] == "low"


@pytest.mark.parametrize(
    ("kind", "code"), [("length", "truncated"), ("json", "invalid_reply"), ("shape", "invalid_reply"),
                       ("entry", "invalid_reply"), ("item", "invalid_reply")],
)
def test_a_reply_that_cannot_be_read_is_an_error_with_no_items(kind, code):
    good = party("p1-b2", "Acme Trading Ltd", "Acme Trading Ltd", "supplier")
    r = reply({"items": [good]})
    if kind == "length":
        r.text, r.finish_reason = r.text[:-20], "length"  # inside its first item
    elif kind == "json":
        r = reply("{\"items\": [")
    elif kind == "shape":
        r = reply({"parties": [good]})
    elif kind == "entry":
        r = reply({"items": [{"name": good["name"]}]})
    else:
        r = reply({"items": ["Acme"]})
    context, blocks = ctx()
    out = read_text_list(PARTIES, context, blocks, lambda *_: r)
    assert out.route == "text" and out.items == () and not out.truncated
    assert out.error is not None and out.error["code"] == code
    assert out.usage == {"calls": 1, "prompt_tokens": 123, "completion_tokens": 45}
    assert "Acme" not in out.error["message"]


def test_items_past_the_end_of_a_quote_cut_at_its_limit_are_verified():
    names = [f"Party Number {n} of the Agreement Pty Ltd" for n in range(6)]  # all in one line, longer than a quote
    text = f"This agreement is made between {', '.join(names)}, each a supplier."
    items = [party("p1-b1", text[:TEXT_QUOTE], name, "supplier") for name in (*names, "Nobody Pty Ltd")]
    out, _ = read_text(PARTIES, {"items": items}, parse([block("p1-b1", "Text", text)]))
    assert [i[p("name")]["status"] for i in out.items] == ["verified"] * 6 + ["unverified"]


def cut_reply(items: list[dict], whole: int) -> models.Reply:
    """A reply that stops inside the item after the first `whole` ones."""
    r = reply({"items": items})
    end = len(json.dumps({"items": items[:whole]})) - 2  # without the closing "]}"
    r.text, r.finish_reason = r.text[: end + 25], "length"
    r.tokens = r.token_logprobs = []
    return r


def test_a_list_whose_reply_is_cut_off_keeps_its_items_and_asks_for_the_rest():
    names = [f"Party {n} Ltd" for n in range(6)]
    names[5] = names[4]  # twice in one reply: two items
    doc = parse([block(f"p1-b{n}", "Text", name, top=n / 10) for n, name in enumerate(names)])
    items = [party(f"p1-b{n}", name, name, "supplier") for n, name in enumerate(names)]
    replies = [cut_reply(items, 2), cut_reply(items[1:], 2), reply({"items": items[3:]})]  # the second repeats one
    prompts, enums = [], []

    def call(prompt, schema, max_tokens):
        prompts.append(prompt)
        enums.append(json.dumps(schema["properties"]["items"]["items"]))
        return replies[len(prompts) - 1]

    context, blocks = ctx(doc)
    out = read_text_list(PARTIES, context, blocks, call)
    assert [i[p("name")]["value"] for i in out.items] == names
    assert out.error is None and out.route == "text"
    assert out.truncated  # the model may have ended the list early
    assert out.usage == {"calls": 3, "prompt_tokens": 3 * 123, "completion_tokens": 3 * 45}
    # every call reads the whole document; the later ones also name what is read
    assert len(set(enums)) == 1 and all(x.startswith(prompts[0]) for x in prompts)
    assert "already read" not in prompts[0]
    assert [prompts[2].count(json.dumps({"name": n, "role": "supplier"})) for n in names] == [1, 1, 1, 0, 0, 0]


def test_a_list_read_in_several_replies_still_ends_at_the_most_items(monkeypatch):
    monkeypatch.setattr(lists, "MAX_TEXT_ITEMS", 3)
    names = [f"Party {n} Ltd" for n in range(6)]
    doc = parse([block(f"p1-b{n}", "Text", name, top=n / 10) for n, name in enumerate(names)])
    items = [party(f"p1-b{n}", name, name, "supplier") for n, name in enumerate(names)]
    replies, most = [cut_reply(items, 2), reply({"items": items[2:]})], []

    def call(prompt, schema, max_tokens):
        most.append(schema["properties"]["items"]["maxItems"])
        return replies.pop(0)

    out = read_text_list(PARTIES, *ctx(doc), call)
    assert most == [3, 1] and [i[p("name")]["value"] for i in out.items] == names[:3] and out.truncated


def test_a_list_that_cannot_be_read_to_its_end_keeps_what_was_read():
    names = [f"Party {n} Ltd" for n in range(6)]
    doc = parse([block(f"p1-b{n}", "Text", name, top=n / 10) for n, name in enumerate(names)])
    items = [party(f"p1-b{n}", name, name, "supplier") for n, name in enumerate(names)]
    context, blocks = ctx(doc)
    bad = reply({"items": []})
    bad.text = "no JSON"
    for second in (cut_reply(items, 2), cut_reply(items[2:], 0), bad):  # nothing new, no whole item, not a reply
        replies = [cut_reply(items, 2), second]
        out = read_text_list(PARTIES, context, blocks, lambda *_, replies=replies: replies.pop(0))
        assert [i[p("name")]["value"] for i in out.items] == names[:2] and not replies
        assert out.truncated and out.error is None and out.usage["calls"] == 2


def test_a_reply_with_exactly_the_most_items_is_truncated(monkeypatch):
    monkeypatch.setattr(lists, "MAX_TEXT_ITEMS", 2)
    one = party("p1-b2", "Acme Trading Ltd", "Acme Trading Ltd", "supplier")
    two = party("p1-b3", "Borealis Foods Inc", "Borealis Foods Inc", "buyer")
    full, _ = read_text(PARTIES, {"items": [one, two]})
    assert len(full.items) == 2 and full.truncated is True
    part, _ = read_text(PARTIES, {"items": [one]})
    assert len(part.items) == 1 and part.truncated is False


# --- 11. lists inside list items (D11): the text route --------------------------------------------------------------


def directory() -> ParseResponse:
    return parse([
        block("p1-b1", "Text", "Provider directory", top=0.1),
        block("p1-b2", "List Item", "Dr Ada Lowe, Cardiology and Internal Medicine", top=0.2),
        block("p1-b3", "List Item", "Dr Ben Ortiz, no listed specialty", top=0.3),
        block("p1-b4", "List Item", "Dr Cy Park, Neurology", top=0.4),
    ])


PROVIDERS = compile_schema({
    "type": "object",
    "properties": {"providers": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string"},
        "specialties": {"type": "array", "items": {"type": "string"}},
        "visits": {"type": "array", "items": {"type": "object", "properties": {
            "day": {"type": "string"}, "fee": {"type": ["number", "null"]}}}},
    }}}},
}).arrays[0]
SPECIALTIES, VISITS = PROVIDERS.arrays


def provider(block_id: str, name: str, specialties: list[str], visits: list[dict] | None = None) -> dict:
    return {
        "name": entry(block_id, name, name),
        "specialties": [{"value": entry(block_id, s, s)} for s in specialties],
        "visits": visits or [],
    }


def read_directory(payload, lp: float = -0.001, **kw):
    return read_text(PROVIDERS, payload, directory(), lp, **kw)


def test_the_nested_prompt_describes_the_inner_lists_and_the_schema_nests_them():
    context, _ = ctx(directory())
    tail = text_prompt(PROVIDERS, [], None).split("\n\n")[-1]
    assert tail.startswith("List: providers\nEach item has these fields:\n- name (text)")
    assert "\nEach item also has a list named specialties.\nGive its items inside the item they belong to." in tail
    assert "\n- value (text)" in tail and "\n- fee (number)" in tail and "named visits" in tail
    item = text_schema(PROVIDERS, context.ids, 4)["properties"]["items"]["items"]
    assert item["required"] == ["name", "specialties", "visits"] and item["additionalProperties"] is False
    inner = item["properties"]["specialties"]
    assert inner["type"] == "array" and inner["maxItems"] == MAX_TEXT_ITEMS
    assert list(inner["items"]["properties"]) == ["value"] and inner["items"]["required"] == ["value"]
    assert inner["items"]["properties"]["value"]["required"] == ["evidence", "value"]
    assert list(item["properties"]["visits"]["items"]["properties"]) == ["day", "fee"]


def test_a_nested_reply_is_read_in_one_call_and_every_value_is_verified():
    out, call = read_directory({"items": [
        provider("p1-b2", "Dr Ada Lowe", ["Cardiology", "Internal Medicine"]),
        provider("p1-b3", "Dr Ben Ortiz", []),
        provider("p1-b4", "Dr Cy Park", ["Neurology", "Astrology"]),
    ]})
    assert len(call.seen) == 1 and out.route == "text" and out.error is None and not out.truncated
    assert [i[p_("name")]["value"] for i in out.items] == ["Dr Ada Lowe", "Dr Ben Ortiz", "Dr Cy Park"]
    assert list(out.items[0]) == ["providers[].name"]
    assert set(out.inner) == {"providers[].specialties", "providers[].visits"}
    specialties = out.inner["providers[].specialties"]
    assert [len(rows) for rows in specialties.items] == [2, 0, 2] and not specialties.truncated
    first = specialties.items[0][1]["providers[].specialties[]"]
    assert first["value"] == "Internal Medicine" and first["status"] == "verified" and first["confidence"] == "high"
    assert first["evidence"][0]["block_id"] == "p1-b2"
    last = specialties.items[2][1]["providers[].specialties[]"]  # not on the cited line
    assert last["value"] == "Astrology" and last["status"] == "unverified" and last["confidence"] == "low"
    assert out.inner["providers[].visits"].items == ((), (), ())


def test_a_cut_off_nested_reply_keeps_the_lists_inside_its_whole_items():
    context, blocks = ctx(directory())
    items = [
        provider("p1-b2", "Dr Ada Lowe", ["Cardiology", "Internal Medicine"]),
        provider("p1-b3", "Dr Ben Ortiz", []), provider("p1-b4", "Dr Cy Park", ["Neurology"]),
    ]
    replies = [cut_reply(items, 1), reply({"items": items[1:]})]
    out = read_text_list(PROVIDERS, context, blocks, lambda *_: replies.pop(0))
    assert [i[p_("name")]["value"] for i in out.items] == ["Dr Ada Lowe", "Dr Ben Ortiz", "Dr Cy Park"]
    rows = out.inner["providers[].specialties"].items
    assert [[r["providers[].specialties[]"]["value"] for r in found] for found in rows] == [
        ["Cardiology", "Internal Medicine"], [], ["Neurology"]]
    assert out.truncated and all(inner.truncated for inner in out.inner.values())


def p_(path: str) -> str:
    return f"providers[].{path}"


def test_inner_items_with_all_values_null_are_left_out_and_a_parent_with_only_inner_items_is_kept():
    nothing = {"value": entry(None, None, None)}
    no_name = {"name": entry(None, None, None), "specialties": [{"value": entry("p1-b4", "Neurology", "Neurology")}],
               "visits": []}
    out, _ = read_directory({"items": [provider("p1-b2", "Dr Ada Lowe", []), no_name, {
        "name": entry(None, None, None), "specialties": [nothing], "visits": [],
    }]})
    assert [i[p_("name")]["value"] for i in out.items] == ["Dr Ada Lowe", None]
    rows = out.inner["providers[].specialties"].items
    assert [len(r) for r in rows] == [0, 1] and rows[1][0]["providers[].specialties[]"]["value"] == "Neurology"


def test_the_signals_of_inner_values_come_from_their_own_tokens():
    context, blocks = ctx(directory())
    r = reply({"items": [provider("p1-b2", "Dr Ada Lowe", ["Cardiology", "Internal Medicine"])]})
    second = r.text.index("Internal Medicine", r.text.index("Internal Medicine") + 1)
    at, logprobs = 0, []
    for token in r.tokens:
        logprobs.append(-3.0 if at >= second else -0.001)
        at += len(token)
    r.token_logprobs = logprobs
    out = read_text_list(PROVIDERS, context, blocks, lambda *_: r)
    rows = out.inner["providers[].specialties"].items[0]
    assert rows[0]["providers[].specialties[]"]["confidence"] == "high"
    assert rows[1]["providers[].specialties[]"]["confidence"] == "low"


def test_inner_items_past_the_limit_across_all_parents_are_cut_and_marked_truncated(monkeypatch):
    monkeypatch.setattr(lists, "MAX_TEXT_ITEMS", 3)
    out, _ = read_directory({"items": [
        provider("p1-b2", "Dr Ada Lowe", ["Cardiology", "Internal Medicine"]),
        provider("p1-b4", "Dr Cy Park", ["Neurology", "Astrology"]),
    ]})
    inner = out.inner["providers[].specialties"]
    assert [len(r) for r in inner.items] == [2, 1] and inner.truncated is True
    assert not out.truncated and len(out.items) == 2  # the outer list itself is within its limit
    assert out.inner["providers[].visits"].truncated is False


def test_a_full_outer_reply_marks_every_inner_list_truncated(monkeypatch):
    monkeypatch.setattr(lists, "MAX_TEXT_ITEMS", 2)
    out, _ = read_directory({"items": [
        provider("p1-b2", "Dr Ada Lowe", ["Cardiology"]), provider("p1-b4", "Dr Cy Park", ["Neurology"]),
    ]})
    assert out.truncated is True and all(r.truncated for r in out.inner.values())


def test_the_reply_room_counts_the_inner_items_assumed_per_parent():
    context, _ = ctx(directory())
    _, call = read_directory({"items": []})
    _, schema, cap = call.seen[0]
    leaves = len(PROVIDERS.leaves) + lists.INNER_ITEMS * (len(SPECIALTIES.leaves) + len(VISITS.leaves))
    assert leaves == 1 + 3 * 3 and cap == TEXT_REPLY_TOKENS
    assert schema["properties"]["items"]["maxItems"] == (cap - 20) // (FIELD_TOKENS * leaves) == 5


@pytest.mark.parametrize("kind", ["inner_missing", "inner_not_list", "inner_entry"])
def test_an_invalid_nested_reply_is_the_error_record_with_no_items(kind):
    good = provider("p1-b2", "Dr Ada Lowe", ["Cardiology"])
    bad = dict(good)
    if kind == "inner_missing":
        del bad["specialties"]
    elif kind == "inner_not_list":
        bad["specialties"] = "Cardiology"
    else:
        bad["specialties"] = [{"value": {"value": "Cardiology"}}]
    out, _ = read_directory({"items": [good, bad]})
    assert out.items == () and out.inner == {} and not out.truncated
    assert out.error is not None and out.error["code"] == "invalid_reply"
    assert "Cardiology" not in out.error["message"]


def test_a_flat_list_has_no_inner_readings():
    out, _ = read_text(PARTIES, {"items": []})
    assert out.inner == {}
