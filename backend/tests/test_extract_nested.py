"""Reading lists inside list items from tables (M4 plan, Phase 10; D11): the mapping prompt and reply with columns for
the inner lists, a group and separators, the three table strategies (cell splits, group rows, one table per parent), the
fallbacks to the text route, the limits and the confidence, on documents built in code and recorded model replies. No
model server."""

import math

import pytest

from lexer_studio.extract import lists
from lexer_studio.extract.lists import (
    INSTRUCTION,
    NESTED_INSTRUCTION,
    NESTED_REPLY_TOKENS,
    SEPARATORS,
    mapping_prompt,
    mapping_schema,
    menu,
    parse_mapping,
    read_text_list,
)
from lexer_studio.extract.nested import (
    outer_only,
    read_by_parent,
    read_nested_table_list,
    split_cell,
    strategy,
)
from lexer_studio.extract.schema import compile_schema
from lexer_studio.extract.tables import logical_tables
from tests.test_extract_lists import (
    array_of,
    block,
    caller,
    ctx,
    entry,
    parse,
    reply,
    tbl,
)

pytestmark = pytest.mark.usefixtures("model_server")  # it counts the tokens

# --- schemas and documents ------------------------------------------------------------------------------------------


def nested_schema(name: str, outer: dict, inner_name: str, inner: dict, **extra):
    """The compiled list `name` whose items have the `outer` properties and a list `inner_name` of `inner` items (a
    scalar schema for a list of single values)."""
    item = inner if "type" in inner else {"type": "object", "properties": inner}
    items = {"type": "object", "properties": {**outer, inner_name: {"type": "array", "items": item}}}
    properties = {name: {"type": "array", "items": items}, **extra}
    return compile_schema({"type": "object", "properties": properties}).arrays[0]


PROVIDERS = nested_schema(
    "providers", {"name": {"type": "string"}, "phone": {"type": "string"}}, "specialties", {"type": "string"}
)
SPECIALTIES = PROVIDERS.arrays[0]
PANELS = nested_schema(
    "panels", {"name": {"type": "string"}}, "results",
    {"test": {"type": "string"}, "value": {"type": "number"}, "units": {"type": "string"},
     "range": {"type": "string"}, "flag": {"type": "string"}},
)
RESULTS = PANELS.arrays[0]
ACCOUNTS = nested_schema(
    "accounts", {"name": {"type": "string"}}, "transactions",
    {"date": {"type": "string"}, "description": {"type": "string"}, "amount": {"type": "number"}},
)
TRANSACTIONS = ACCOUNTS.arrays[0]

SP = "providers[].specialties[]"
AMOUNT = "accounts[].transactions[].amount"
DESCRIPTION = "accounts[].transactions[].description"


def nmapped(table: str, columns: dict, group: dict | None = None, separator: dict | None = None) -> dict:
    """A table of the nested reply: columns by key, the group (or null) and the separator of each list of values."""
    return {"table": table, "columns": columns, "group": group, "separator": separator or {}}


def weaken(r, needle: str, lp: float = -3.0):
    """The reply with the tokens over the first `needle` given the logprob `lp`."""
    at = r.text.index(needle)
    end, pos, out = at + len(needle), 0, []
    for token, old in zip(r.tokens, r.token_logprobs, strict=True):
        out.append(lp if pos < end and pos + len(token) > at else old)
        pos += len(token)
    r.token_logprobs = out
    return r


def values(rows) -> list:
    return [next(iter(r.values()))["value"] for r in rows]


# --- the provider directory: one row per provider ---------------------------------------------------------------------


def directory(cell_a: str, cell_b: str = "Neurology"):
    return parse([tbl("t1", [["Provider", "Phone", "Specialties"],
                             ["Dr Ada Lowe", "555-0100", cell_a],
                             ["Dr Ben Ortiz", "555-0101", cell_b]])])


PROVIDER_COLUMNS = {"name": 0, "phone": 1, "specialties": 2}


def read_directory(cells=("Cardiology, Internal Medicine",), separator="comma", lp=-0.01, **kw):
    payload = {"tables": [nmapped("t1", PROVIDER_COLUMNS, separator={"specialties": separator})]}
    return read_nested_table_list(PROVIDERS, directory(*cells), caller(payload, lp), **kw)


# --- 1. the prompt and the reply schema -------------------------------------------------------------------------------


def test_a_flat_lists_prompt_and_schema_have_no_group_and_no_separator():
    flat = array_of({"name": {"type": "string"}})
    entries = menu(flat, logical_tables(directory("x")))
    assert mapping_prompt(flat, entries).startswith(INSTRUCTION + "\n\nTables:")
    assert "group" not in mapping_prompt(flat, entries) and "separator" not in mapping_prompt(flat, entries)
    named = mapping_schema(flat, entries)["properties"]["tables"]["items"]
    assert list(named["properties"]) == ["table", "columns"] and named["required"] == ["table", "columns"]


def test_the_nested_prompt_names_every_column_by_its_key():
    entries = menu(PANELS, logical_tables(directory("x")))
    prompt = mapping_prompt(PANELS, entries, "Skip notes.")
    assert prompt.startswith(NESTED_INSTRUCTION + "\n\nTables:") and NESTED_INSTRUCTION.startswith(INSTRUCTION)
    tail = prompt.split("\n\n")[-1]
    assert tail.startswith("List: panels\nEach item has these fields:\n- name (text)\n")
    assert "Each item also has a list named results.\nGive the columns of its items under these keys:\n" in tail
    assert tail.endswith("- results.test (text)\n- results.value (number)\n- results.units (text)\n"
                         "- results.range (text)\n- results.flag (text)")
    assert prompt.index("Instructions from the requester") < prompt.index("List: panels")
    assert "- specialties (text)" in mapping_prompt(PROVIDERS, menu(PROVIDERS, logical_tables(directory("x"))))


def test_the_nested_schema_has_a_key_for_every_leaf_a_group_and_a_separator_per_list_of_values():
    entries = menu(PROVIDERS, logical_tables(directory("x")))
    named = mapping_schema(PROVIDERS, entries)["properties"]["tables"]["items"]
    assert list(named["properties"]) == ["table", "columns", "group", "separator"]
    assert named["required"] == ["table", "columns", "group", "separator"]
    assert named["properties"]["columns"]["required"] == ["name", "phone", "specialties"]
    group = named["properties"]["group"]["anyOf"]
    assert group[1] == {"type": "null"} and group[0]["properties"]["field"]["enum"] == ["name", "phone"]
    assert group[0]["properties"]["column"] == {"type": "integer", "minimum": 0, "maximum": 2}
    assert named["properties"]["separator"] == {
        "type": "object", "properties": {"specialties": {"type": "string", "enum": list(SEPARATORS)}},
        "required": ["specialties"], "additionalProperties": False,
    }
    panel = mapping_schema(PANELS, menu(PANELS, logical_tables(directory("x"))))["properties"]["tables"]["items"]
    assert "separator" not in panel["properties"]  # no list of single values
    assert panel["properties"]["columns"]["required"][1:] == [
        "results.test", "results.value", "results.units", "results.range", "results.flag"
    ]


# --- 2. parse_mapping -------------------------------------------------------------------------------------------------


def entries_of(array, doc):
    return menu(array, logical_tables(doc))


def test_the_group_and_separators_are_read_with_their_probabilities():
    group = {"column": 0, "field": "name"}
    payload = {"tables": [nmapped("t1", PROVIDER_COLUMNS, group, {"specialties": "semicolon"})]}
    (m,) = parse_mapping(reply(payload, lp=-0.1), PROVIDERS, entries_of(PROVIDERS, directory("x")))
    assert m.columns == {"providers[].name": 0, "providers[].phone": 1, SP: 2}
    assert m.probabilities[SP] == pytest.approx(math.exp(-0.1))
    assert (m.group.column, m.group.leaf) == (0, "providers[].name")
    assert m.group.probability == pytest.approx(math.exp(-0.1 * 2))  # its values' tokens: 0 and name
    assert m.separators == {"providers[].specialties": ("semicolon", pytest.approx(math.exp(-0.1)))}


@pytest.mark.parametrize("group", [
    {"column": 9, "field": "name"}, {"column": 0, "field": "nope"}, {"column": "0", "field": "name"}, "name", 3,
])
def test_a_group_that_is_not_a_column_and_a_field_is_none(group):
    payload = {"tables": [nmapped("t1", PROVIDER_COLUMNS, group)]}
    (m,) = parse_mapping(reply(payload), PROVIDERS, entries_of(PROVIDERS, directory("x")))
    assert m.group is None


@pytest.mark.parametrize("separator", [{}, {"specialties": "pipe"}, {"specialties": 4}, "comma"])
def test_a_separator_the_reply_does_not_give_properly_is_none_and_has_no_probability(separator):
    payload = {"tables": [nmapped("t1", PROVIDER_COLUMNS, separator=separator)]}
    (m,) = parse_mapping(reply(payload), PROVIDERS, entries_of(PROVIDERS, directory("x")))
    assert m.separators == {"providers[].specialties": ("none", None)}


def test_an_unmapped_list_of_values_has_no_separator_and_a_flat_list_has_no_group():
    columns = {"name": 0, "phone": 1, "specialties": None}
    payload = {"tables": [nmapped("t1", columns, separator={"specialties": "comma"})]}
    (m,) = parse_mapping(reply(payload), PROVIDERS, entries_of(PROVIDERS, directory("x")))
    assert m.separators == {} and m.group is None
    flat = array_of({"a": {"type": "string"}})
    grouped = {"tables": [{"table": "t1", "columns": {"a": 0}, "group": {"column": 0, "field": "a"}}]}
    (m,) = parse_mapping(reply(grouped), flat, entries_of(flat, directory("x")))
    assert m.group is None and m.separators == {}


def test_a_table_mapping_only_an_inner_list_is_kept_and_the_probability_is_per_key():
    payload = {"tables": [nmapped("t1", {"specialties": 2})]}
    (m,) = parse_mapping(reply(payload, lp=-0.1), PROVIDERS, entries_of(PROVIDERS, directory("x")))
    assert m.columns == {"providers[].name": None, "providers[].phone": None, SP: 2}
    assert m.probabilities["providers[].name"] is None


# --- 3. which strategy ------------------------------------------------------------------------------------------------


def mapping(array, columns: dict, group: dict | None = None):
    payload = {"tables": [nmapped("t1", columns, group, {"specialties": "comma"})]}
    doc = directory("x")
    return parse_mapping(reply(payload), array, entries_of(array, doc))


@pytest.mark.parametrize("columns, group, expected", [
    ({"name": 0, "specialties": 2}, None, "split"),
    ({"name": 0, "phone": 1, "specialties": 2}, None, "split"),
    ({"specialties": 2}, None, "parent"),
    ({"name": 0, "specialties": 2}, {"column": 0, "field": "name"}, "group"),
    ({"specialties": 2}, {"column": 0, "field": "name"}, "group"),
    ({"name": 0, "phone": 1}, None, None),  # no inner list mapped
    ({"name": 0, "phone": 1}, {"column": 0, "field": "name"}, None),
])
def test_the_strategy_is_chosen_from_the_columns_and_the_group(columns, group, expected):
    (m,) = mapping(PROVIDERS, columns, group)
    assert strategy(PROVIDERS, m) == expected


def test_object_fields_of_an_inner_list_in_a_row_with_outer_fields_are_not_read_from_the_table():
    payload = {"tables": [nmapped("t1", {"name": 0, "results.test": 1, "results.value": 2})]}
    (m,) = parse_mapping(reply(payload), PANELS, entries_of(PANELS, directory("x")))
    assert strategy(PANELS, m) is None
    only = {"tables": [nmapped("t1", {"results.test": 1, "results.value": 2})]}
    (m,) = parse_mapping(reply(only), PANELS, entries_of(PANELS, directory("x")))
    assert strategy(PANELS, m) == "parent"


def test_two_inner_lists_in_one_table_are_read_only_as_lists_of_values():
    both = compile_schema({"type": "object", "properties": {"providers": {"type": "array", "items": {
        "type": "object", "properties": {
            "name": {"type": "string"}, "specialties": {"type": "array", "items": {"type": "string"}},
            "languages": {"type": "array", "items": {"type": "string"}}}}}}}).arrays[0]
    sep = {"specialties": "comma", "languages": "comma"}
    columns = {"name": 0, "specialties": 1, "languages": 2}
    entries = entries_of(both, directory("x"))
    (m,) = parse_mapping(reply({"tables": [nmapped("t1", columns, separator=sep)]}), both, entries)
    assert strategy(both, m) == "split"
    (m,) = parse_mapping(reply({"tables": [nmapped("t1", {"specialties": 1, "languages": 2}, separator=sep)]}), both,
                         entries_of(both, directory("x")))
    assert strategy(both, m) is None


# --- 4. splitting a cell ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("raw, separator, parts", [
    ("Cardiology, Internal Medicine,", "comma", ["Cardiology", "Internal Medicine"]),
    ("Cardiology; Internal  Medicine ;; ", "semicolon", ["Cardiology", "Internal Medicine"]),
    ("Cardiology\nInternal\r\n\nMedicine", "line_break", ["Cardiology", "Internal", "Medicine"]),
    ("• Cardiology\n• Internal\nMedicine", "bullet", ["Cardiology", "Internal Medicine"]),
    ("· Cardiology · Internal Medicine", "bullet", ["Cardiology", "Internal Medicine"]),
    ("- Cardiology\n- Non-invasive imaging\n* Neurology", "bullet",
     ["Cardiology", "Non-invasive imaging", "Neurology"]),
    ("▪Cardiology▪Neurology", "bullet", ["Cardiology", "Neurology"]),
    ("Cardiology, Internal\nMedicine", "none", ["Cardiology, Internal Medicine"]),
    ("  ", "comma", []),
])
def test_a_cell_is_split_on_its_separator(raw, separator, parts):
    assert split_cell(raw, separator) == parts


# --- 5. one row per item, lists of values in cells --------------------------------------------------------------------


@pytest.mark.parametrize("cell, separator, parts", [
    ("Cardiology, Internal Medicine", "comma", ["Cardiology", "Internal Medicine"]),
    ("Cardiology; Internal Medicine", "semicolon", ["Cardiology", "Internal Medicine"]),
    ("Cardiology\nInternal Medicine", "line_break", ["Cardiology", "Internal Medicine"]),
    ("• Cardiology\n• Internal Medicine", "bullet", ["Cardiology", "Internal Medicine"]),
    ("Cardiology, Internal Medicine", "none", ["Cardiology, Internal Medicine"]),
])
def test_each_part_of_the_cell_is_an_inner_value_citing_the_cell(cell, separator, parts):
    out = read_directory((cell,), separator)
    assert out.route == "table" and out.truncated is False and out.error is None
    assert [i["providers[].name"]["value"] for i in out.items] == ["Dr Ada Lowe", "Dr Ben Ortiz"]
    inner = out.inner["providers[].specialties"]
    assert (inner.route, inner.truncated) == ("table", False)
    assert values(inner.items[0]) == parts and values(inner.items[1]) == ["Neurology"]
    first = inner.items[0][0][SP]
    assert first["status"] == "verified" and first["confidence"] == "high"
    evidence = first["evidence"][0]
    assert (evidence["block_id"], evidence["row"], evidence["quote"], evidence["match"]) == ("t1", 1, parts[0], "exact")
    assert (evidence["cell"]["row"], evidence["cell"]["col"]) == (1, 2) and evidence["cell"]["bbox"] is not None
    assert evidence["bbox"] == evidence["cell"]["bbox"]


def test_the_outer_fields_are_read_from_the_row_and_the_call_is_the_mapping():
    call = caller({"tables": [nmapped("t1", PROVIDER_COLUMNS, separator={"specialties": "comma"})]})
    out = read_nested_table_list(PROVIDERS, directory("Cardiology, Neurology"), call)
    (prompt, schema, cap), = call.seen
    assert prompt.startswith(NESTED_INSTRUCTION) and cap == NESTED_REPLY_TOKENS
    assert schema == mapping_schema(PROVIDERS, menu(PROVIDERS, logical_tables(directory("x"))))
    phone = out.items[0]["providers[].phone"]
    assert phone["value"] == "555-0100" and phone["evidence"][0]["cell"]["col"] == 1
    assert list(out.items[0]) == ["providers[].name", "providers[].phone"]
    assert out.usage == {"calls": 1, "prompt_tokens": 123, "completion_tokens": 45}
    assert [m.table.id for m in out.mappings] == ["t1"]


def test_an_empty_cell_has_no_values_and_a_row_is_an_item_even_with_none():
    out = read_directory(("", "Neurology"))
    assert [len(r) for r in out.inner["providers[].specialties"].items] == [0, 1]
    assert len(out.items) == 2


def test_a_cell_with_a_typed_inner_list_reads_each_part_as_its_type():
    scores = nested_schema("people", {"name": {"type": "string"}}, "scores", {"type": "integer"})
    doc = parse([tbl("t1", [["Name", "Scores"], ["Ann", "90, 85, 7 8"]], lefts=[0.05, 0.5])])
    payload = {"tables": [nmapped("t1", {"name": 0, "scores": 1}, separator={"scores": "comma"})]}
    out = read_nested_table_list(scores, doc, caller(payload))
    rows = out.inner["people[].scores"].items[0]
    assert values(rows) == [90, 85, None]
    assert rows[2]["people[].scores[]"]["status"] == "unverified"


# --- 6. group rows ----------------------------------------------------------------------------------------------------

LAB_COLUMNS = {"results.test": 0, "results.value": 1, "results.units": 2, "results.range": 3, "results.flag": 4}
GROUP = {"column": 0, "field": "name"}


def lab_report(extra: list[list[str]] | None = None):
    return parse([tbl("t1", [
        ["Test", "Result", "Units", "Reference", "Flag"],
        ["Fasting glucose", "5.1", "mmol/L", "3.0-6.0", ""],
        ["Lipid Panel", "", "", "", ""],
        ["HDL cholesterol", "1.4", "mmol/L", "> 1.0", ""],
        ["LDL cholesterol", "3.4", "mmol/L", "< 3.0", "H"],
        ["", "", "", "(optimal)", ""],
        ["Liver Function", "", "", "", ""],
        ["ALT", "22", "U/L", "0-40", ""],
        ["AST", "25", "U/L", "0-40", ""],
        ["Total", "", "", "", ""],
        *(extra or []),
    ])])


def read_lab(doc=None, lp=-0.001, **kw):
    payload = {"tables": [nmapped("t1", LAB_COLUMNS, GROUP)]}
    return read_nested_table_list(PANELS, doc or lab_report(), caller(payload, lp), **kw)


def test_each_group_row_starts_an_item_and_the_rows_below_are_its_inner_items():
    out = read_lab()
    assert out.route == "table" and len(out.items) == 3
    names = [i["panels[].name"] for i in out.items]
    assert [n["value"] for n in names] == [None, "Lipid Panel", "Liver Function"]
    results = out.inner["panels[].results"]
    assert [len(r) for r in results.items] == [1, 2, 2] and results.route == "table" and not results.truncated
    tests = [values([{"t": r["panels[].results[].test"]} for r in rows]) for rows in results.items]
    assert tests == [["Fasting glucose"], ["HDL cholesterol", "LDL cholesterol"], ["ALT", "AST"]]


def test_the_group_field_is_the_group_cell_with_its_evidence_and_a_row_before_the_first_group_has_none():
    out = read_lab()
    lipid = out.items[1]["panels[].name"]
    assert lipid["status"] == "verified" and lipid["confidence"] == "high"
    evidence = lipid["evidence"][0]
    assert (evidence["block_id"], evidence["row"], evidence["quote"]) == ("t1", 2, "Lipid Panel")
    assert (evidence["cell"]["row"], evidence["cell"]["col"]) == (2, 0)
    before = out.items[0]["panels[].name"]
    assert before["status"] == "not_found" and before["evidence"] == [] and before["confidence"] == "low"


def test_a_wrapped_row_in_a_group_joins_its_item_and_a_total_row_is_not_a_group_or_an_item():
    out = read_lab()
    ldl = out.inner["panels[].results"].items[1][1]
    assert ldl["panels[].results[].range"]["value"] == "< 3.0 (optimal)"
    assert [e["row"] for e in ldl["panels[].results[].range"]["evidence"]] == [4, 5]
    assert ldl["panels[].results[].value"]["value"] == 3.4 and ldl["panels[].results[].flag"]["value"] == "H"
    assert len(out.items) == 3 and len(out.inner["panels[].results"].items[2]) == 2  # "Total" ended the last group


def test_a_group_row_with_only_the_group_column_filled_is_never_a_wrapped_line():
    doc = parse([tbl("t1", [["Test", "Result", "Units", "Reference", "Flag"],
                            ["Lipid Panel", "", "", "", ""], ["HDL cholesterol", "1.4", "", "", ""],
                            ["wrapped name", "", "", "", ""], ["ALT", "22", "", "", ""]])])
    out = read_lab(doc)
    assert [i["panels[].name"]["value"] for i in out.items] == ["Lipid Panel", "wrapped name"]


def test_a_group_with_no_rows_below_is_an_item_with_no_inner_items():
    doc = parse([tbl("t1", [["Test", "Result", "Units", "Reference", "Flag"],
                            ["Lipid Panel", "", "", "", ""], ["Liver Function", "", "", "", ""],
                            ["ALT", "22", "U/L", "", ""]])])
    out = read_lab(doc)
    assert [i["panels[].name"]["value"] for i in out.items] == ["Lipid Panel", "Liver Function"]
    assert [len(r) for r in out.inner["panels[].results"].items] == [0, 1]


def test_other_outer_fields_come_from_a_mapped_column_of_the_group_row():
    schema = nested_schema("panels", {"name": {"type": "string"}, "ordered": {"type": "string"}}, "results",
                           {"test": {"type": "string"}, "value": {"type": "number"}})
    doc = parse([tbl("t1", [["Test", "Result", "Ordered"], ["Lipid Panel", "", "2026-03-01"], ["HDL", "1.4", ""]],
                     lefts=[0.05, 0.4, 0.7])])
    columns = {"ordered": 2, "results.test": 0, "results.value": 1}
    out = read_nested_table_list(schema, doc, caller({"tables": [nmapped("t1", columns, GROUP)]}, -0.001))
    (item,) = out.items
    assert item["panels[].ordered"]["value"] == "2026-03-01" and item["panels[].name"]["value"] == "Lipid Panel"
    assert item["panels[].ordered"]["evidence"][0]["cell"]["col"] == 2


def test_the_group_field_of_a_typed_leaf_is_read_as_its_type():
    schema = nested_schema("panels", {"year": {"type": "integer"}}, "results", {"test": {"type": "string"},
                                                                                "value": {"type": "number"}})
    doc = parse([tbl("t1", [["Test", "Result"], ["2026", ""], ["HDL", "1.4"], ["Last year", ""], ["LDL", "3.0"]],
                     lefts=[0.05, 0.5])])
    group = {"column": 0, "field": "year"}
    columns = {"results.test": 0, "results.value": 1}
    out = read_nested_table_list(schema, doc, caller({"tables": [nmapped("t1", columns, group)]}))
    assert [i["panels[].year"]["value"] for i in out.items] == [2026, None]
    assert out.items[1]["panels[].year"]["status"] == "unverified"


# --- 7. one table per parent ------------------------------------------------------------------------------------------


def statement():
    """Three accounts: the first with a table on its page, the second with one continued over a page, the third with
    none. A summary table before the first account."""
    header = ["Date", "Description", "Amount"]
    return parse([
        tbl("t0", [["Summary", "Balance"], ["Everyday", "100.00"]], page=1, top=0.05, lefts=[0.05, 0.5]),
        block("p1-b1", "Section Header", "Account: Everyday 1234", page=1, top=0.1),
        tbl("t1", [header, ["01/03", "Coffee", "4.50"], ["02/03", "Books", "(20.00)"]], page=1, top=0.2),
        block("p2-b1", "Section Header", "Account: Savings 5678", page=2, top=0.1),
        tbl("t2", [header, ["03/03", "Interest", "1.25"]], page=2, top=0.2),
        tbl("t3", [header, ["04/03", "Rent", "1,200.00"], ["", "March", ""]], page=3, top=0.1),
        block("p3-b1", "Text", "Account: Business 9999", page=3, top=0.5),
    ])


ACCOUNT_COLUMNS = {"transactions.date": 0, "transactions.description": 1, "transactions.amount": 2}
SUMMARY_COLUMNS = {"transactions.description": 0, "transactions.amount": 1}


def parent(block_id: str, quote: str, name: str) -> dict:
    return {"name": entry(block_id, quote, name)}


PARENTS = {"items": [
    parent("p1-b1", "Account: Everyday 1234", "Everyday 1234"),
    parent("p2-b1", "Account: Savings 5678", "Savings 5678"),
    parent("p3-b1", "Account: Business 9999", "Business 9999"),
]}


def read_statement(mapping_tables=None, parents=PARENTS, lp=-0.001, doc=None, **kw):
    """The two stages: the mapping call, the text route for the parents, then the tables for each."""
    doc = doc or statement()
    tables_ = mapping_tables or [nmapped("t0", SUMMARY_COLUMNS), nmapped("t1", ACCOUNT_COLUMNS),
                                 nmapped("t2", ACCOUNT_COLUMNS)]
    pending = read_nested_table_list(ACCOUNTS, doc, caller({"tables": tables_}, lp), **kw)
    context, blocks = ctx(doc)
    outer = read_text_list(outer_only(ACCOUNTS), context, blocks, caller(parents, lp))
    return pending, outer, read_by_parent(ACCOUNTS, pending, outer, doc, blocks, kw.get("image", False))


def test_tables_for_parents_leave_the_items_to_the_text_route():
    pending, _, _ = read_statement()
    assert pending.route == "text" and pending.items == () and pending.mappings == () and pending.inner == {}
    assert [m.table.id for m in pending.by_parent] == ["t0", "t1", "t2"]
    assert pending.usage == {"calls": 1, "prompt_tokens": 123, "completion_tokens": 45}
    assert outer_only(ACCOUNTS).arrays == () and outer_only(ACCOUNTS).leaves == ACCOUNTS.leaves


def test_each_parent_gets_the_first_table_after_its_evidence_and_a_parent_without_one_gets_none():
    _, outer, final = read_statement()
    assert final.route == "text" and final.mappings == () and final.items == outer.items and final.error is None
    inner = final.inner["accounts[].transactions"]
    assert (inner.route, inner.truncated) == ("table", False)
    assert [len(rows) for rows in inner.items] == [2, 2, 0]
    assert [m.table.id for m in inner.mappings] == ["t1", "t2"]  # t0 comes before the first parent: not read
    assert values([{"d": r[DESCRIPTION]} for r in inner.items[0]]) == ["Coffee", "Books"]
    assert values([{"a": r[AMOUNT]} for r in inner.items[0]]) == [4.5, -20]


def test_a_table_continued_over_pages_is_all_of_the_parents_and_a_wrapped_row_joins_its_item():
    _, _, final = read_statement()
    rows = final.inner["accounts[].transactions"].items[1]
    assert [r[DESCRIPTION]["value"] for r in rows] == ["Interest", "Rent March"]
    assert [e["block_id"] for e in rows[1][DESCRIPTION]["evidence"]] == ["t3", "t3"]
    assert rows[1][AMOUNT]["value"] == 1200 and rows[1][AMOUNT]["confidence"] == "high"
    assert rows[0][AMOUNT]["evidence"][0]["block_id"] == "t2"


def test_a_table_is_used_for_one_parent_only():
    tables_ = [nmapped("t1", ACCOUNT_COLUMNS)]
    parents = {"items": [parent("p1-b1", "Account: Everyday 1234", "Everyday"),
                         parent("p2-b1", "Account: Savings 5678", "Savings")]}
    _, _, final = read_statement(tables_, parents)
    assert [len(r) for r in final.inner["accounts[].transactions"].items] == [2, 0]
    parents = {"items": [parent("p1-b1", "Account: Everyday 1234", "Everyday"),
                         parent("p1-b1", "Account: Everyday 1234", "Everyday again")]}
    _, _, final = read_statement(tables_, parents)  # both parents start before t1
    assert [len(r) for r in final.inner["accounts[].transactions"].items] == [2, 0]


def test_a_parent_with_no_table_takes_none_from_the_parent_below_it():
    tables_ = [nmapped("t2", ACCOUNT_COLUMNS)]  # only the second account's table is named
    _, _, final = read_statement(tables_)
    assert [len(r) for r in final.inner["accounts[].transactions"].items] == [0, 2, 0]


def test_a_parent_with_no_evidence_gets_no_inner_items():
    parents = {"items": [{"name": {"evidence": [], "value": "Nameless"}},
                         parent("p1-b1", "Account: Everyday 1234", "Everyday")]}
    _, outer, final = read_statement(parents=parents)
    # the one parent with a place owns both tables below it
    assert [len(r) for r in final.inner["accounts[].transactions"].items] == [0, 4] and len(outer.items) == 2


def test_inner_items_are_cut_across_parents_at_the_limit(monkeypatch):
    monkeypatch.setattr(lists, "MAX_ITEMS", 3)
    _, _, final = read_statement()
    inner = final.inner["accounts[].transactions"]
    assert [len(r) for r in inner.items] == [2, 1, 0] and inner.truncated is True


def test_a_failed_parents_reading_leaves_the_error_and_no_inner_items():
    doc = statement()
    pending = read_nested_table_list(ACCOUNTS, doc, caller({"tables": [nmapped("t1", ACCOUNT_COLUMNS)]}))
    context, blocks = ctx(doc)
    outer = read_text_list(outer_only(ACCOUNTS), context, blocks, caller("not json"))
    final = read_by_parent(ACCOUNTS, pending, outer, doc, blocks, False)
    assert final.items == () and final.error["code"] == "invalid_reply"
    assert final.inner["accounts[].transactions"].items == ()


# --- 8. the text route as the fallback --------------------------------------------------------------------------------


def test_a_reply_naming_no_usable_table_leaves_the_list_to_the_text_route():
    for payload in ({"tables": []}, {"tables": [nmapped("zzz", PROVIDER_COLUMNS)]}, "not json",
                    {"tables": [nmapped("t1", {"name": 0, "phone": 1})]}):  # no inner list mapped
        out = read_nested_table_list(PROVIDERS, directory("x"), caller(payload))
        usage = {"calls": 1, "prompt_tokens": 123, "completion_tokens": 45}
        assert out == lists.ListReading("text", (), (), False, usage)


def test_a_table_that_is_none_of_the_strategies_is_dropped_and_a_usable_one_is_kept():
    doc = parse([
        tbl("t1", [["Name", "Test", "Value"], ["Lipid", "HDL", "1.4"]], page=1),
        tbl("t2", [["Test", "Result", "Units", "Reference", "Flag"], ["HDL", "1.4", "", "", ""]], page=2,
            lefts=[0.05, 0.2, 0.5, 0.65, 0.8]),
    ])
    payload = {"tables": [nmapped("t1", {"name": 0, "results.test": 1, "results.value": 2}),
                          nmapped("t2", {"results.test": 0, "results.value": 1})]}
    out = read_nested_table_list(PANELS, doc, caller(payload))
    assert out.route == "text" and [m.table.id for m in out.by_parent] == ["t2"]  # only t2 is read, by parent


def test_tables_for_parents_are_ignored_when_others_give_the_items():
    doc = parse([
        tbl("t1", [["Provider", "Specialties"], ["Dr Ada Lowe", "Cardiology, Neurology"]], lefts=[0.05, 0.5]),
        tbl("t2", [["Specialties"], ["Surgery"]], page=2, lefts=[0.05]),
    ])
    payload = {"tables": [nmapped("t1", {"name": 0, "specialties": 1}, separator={"specialties": "comma"}),
                          nmapped("t2", {"specialties": 0}, separator={"specialties": "none"})]}
    out = read_nested_table_list(PROVIDERS, doc, caller(payload))
    assert out.route == "table" and out.by_parent == () and [m.table.id for m in out.mappings] == ["t1"]
    assert values(out.inner["providers[].specialties"].items[0]) == ["Cardiology", "Neurology"]


def test_a_document_without_tables_makes_no_call():
    call = caller({"tables": []})
    out = read_nested_table_list(PROVIDERS, parse([block("p1-b1", "Text", "Providers")]), call)
    assert call.seen == [] and out.route == "text" and out.usage["calls"] == 0


def test_a_failed_call_propagates():
    def call(*_):
        raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        read_nested_table_list(PROVIDERS, directory("x"), call)


# --- 9. records -------------------------------------------------------------------------------------------------------


def test_the_inner_readings_name_the_tables_that_held_each_list():
    out = read_directory()
    inner = out.inner["providers[].specialties"]
    assert [m.table.id for m in inner.mappings] == ["t1"] and inner.route == "table"
    assert [m.columns["providers[].phone"] for m in out.mappings] == [1]


def test_a_list_the_table_does_not_hold_has_no_items_for_every_item():
    two = compile_schema({"type": "object", "properties": {"providers": {"type": "array", "items": {
        "type": "object", "properties": {
            "name": {"type": "string"}, "specialties": {"type": "array", "items": {"type": "string"}},
            "visits": {"type": "array", "items": {"type": "object", "properties": {"day": {"type": "string"}}}}}}}}}
    ).arrays[0]
    payload = {"tables": [nmapped("t1", {"name": 0, "specialties": 2}, separator={"specialties": "comma"})]}
    out = read_nested_table_list(two, directory("a, b"), caller(payload))
    visits = out.inner["providers[].visits"]
    assert visits.items == ((), ()) and visits.mappings == () and visits.route == "table"


# --- 10. limits -------------------------------------------------------------------------------------------------------


def test_inner_items_are_cut_across_items_at_the_limit_and_the_list_says_so(monkeypatch):
    monkeypatch.setattr(lists, "MAX_ITEMS", 3)
    out = read_directory(("Cardiology, Internal Medicine, Surgery", "Neurology"))
    inner = out.inner["providers[].specialties"]
    assert [len(r) for r in inner.items] == [3, 0] and inner.truncated is True
    assert len(out.items) == 2 and out.truncated is False


def test_outer_items_past_the_limit_are_cut_and_every_inner_list_says_so(monkeypatch):
    monkeypatch.setattr(lists, "MAX_ITEMS", 1)
    out = read_directory(("Cardiology",))
    assert len(out.items) == 1 and out.truncated is True
    inner = out.inner["providers[].specialties"]
    assert len(inner.items) == 1 and inner.truncated is True


def test_group_items_are_cut_at_the_limit(monkeypatch):
    monkeypatch.setattr(lists, "MAX_ITEMS", 2)
    out = read_lab()
    assert len(out.items) == 2 and out.truncated is True
    assert [len(r) for r in out.inner["panels[].results"].items] == [1, 1]  # inner items count toward the limit too


# --- 11. confidence ---------------------------------------------------------------------------------------------------


def part_record(out, at=0):
    return out.inner["providers[].specialties"].items[0][at][SP]


def test_a_part_is_high_when_the_column_and_the_separator_are_confident_and_its_probability_is_their_product():
    record = part_record(read_directory())
    assert record["confidence"] == "high"
    # the column is one token ("2"), the separator one ("comma")
    assert record["granular_confidence"]["extract_confidence"] == pytest.approx(math.exp(-0.01) ** 2)
    assert record["signals"] == {"column": pytest.approx(math.exp(-0.01) ** 2)}


def test_a_low_separator_probability_makes_every_part_low_and_the_other_fields_stay_high():
    payload = {"tables": [nmapped("t1", PROVIDER_COLUMNS, separator={"specialties": "comma"})]}
    r = weaken(reply(payload, -0.001), "comma")
    out = read_nested_table_list(PROVIDERS, directory("Cardiology, Internal Medicine"), lambda *_: r)
    parts = out.inner["providers[].specialties"].items[0]
    assert [p[SP]["confidence"] for p in parts] == ["low", "low"]
    assert parts[0][SP]["status"] == "verified" and parts[0][SP]["granular_confidence"]["weakest"] == "extract"
    assert out.items[0]["providers[].name"]["confidence"] == "high"


def test_a_part_with_an_unknown_separator_probability_is_not_high():
    out = read_directory(separator="pipe")  # not a separator: the cell is kept whole, with no probability
    record = part_record(out)
    assert record["value"] == "Cardiology, Internal Medicine" and record["confidence"] == "low"


def test_a_weak_group_key_changes_nothing_and_a_weak_group_value_is_low():
    payload = {"tables": [nmapped("t1", LAB_COLUMNS, GROUP)]}
    r = weaken(reply(payload, -0.001), '"field"')
    out = read_nested_table_list(PANELS, lab_report(), lambda *_: r)
    assert out.items[1]["panels[].name"]["confidence"] == "high"
    r = weaken(reply(payload, -0.001), '"field": "name"')
    out = read_nested_table_list(PANELS, lab_report(), lambda *_: r)
    assert out.items[1]["panels[].name"]["confidence"] == "low"
    assert out.items[1]["panels[].name"]["granular_confidence"]["weakest"] == "extract"
    assert out.inner["panels[].results"].items[1][0]["panels[].results[].value"]["confidence"] == "high"


def test_a_mapping_of_only_the_inner_columns_over_group_rows_reads_as_groups_whose_names_are_never_high():
    doc = parse([tbl("t1", [
        ["Test", "Result", "Units", "Reference", "Flag"],
        ["Lipid Panel", "", "", "", ""],
        ["HDL cholesterol", "1.4", "mmol/L", "> 1.0", ""],
        ["Liver Function", "", "", "", ""],
        ["ALT", "22", "U/L", "0-40", ""],
        ["AST", "25", "U/L", "0-40", ""],
    ])])
    out = read_nested_table_list(PANELS, doc, caller({"tables": [nmapped("t1", LAB_COLUMNS)]}, -0.001))
    assert out.route == "table" and [i["panels[].name"]["value"] for i in out.items] == ["Lipid Panel", "Liver Function"]
    assert {i["panels[].name"]["confidence"] for i in out.items} == {"low"}
    assert [len(r) for r in out.inner["panels[].results"].items] == [1, 2]


def test_a_mapping_of_only_the_inner_columns_that_starts_with_a_data_row_stays_one_table_per_parent():
    out = read_nested_table_list(PANELS, lab_report(), caller({"tables": [nmapped("t1", LAB_COLUMNS)]}, -0.001))
    assert out.route == "text" and [m.table.id for m in out.by_parent] == ["t1"]


def test_a_group_with_no_probability_is_not_high_and_the_group_cell_still_verifies():
    payload = {"tables": [nmapped("t1", LAB_COLUMNS, GROUP)]}
    r = reply(payload)
    r.tokens = []
    out = read_nested_table_list(PANELS, lab_report(), lambda *_: r)
    record = out.items[1]["panels[].name"]
    assert record["status"] == "verified" and record["confidence"] == "low"


def test_an_image_upload_is_never_high():
    out = read_directory(image=True)
    assert part_record(out)["confidence"] == "low" and part_record(out)["granular_confidence"]["weakest"] == "parse"
    assert out.items[0]["providers[].name"]["confidence"] == "low"


def test_a_low_parse_block_makes_the_parts_low():
    doc = parse([tbl("t1", [["Provider", "Phone", "Specialties"], ["Dr Ada Lowe", "555", "Cardiology"]],
                     confidence="low")])
    payload = {"tables": [nmapped("t1", PROVIDER_COLUMNS, separator={"specialties": "comma"})]}
    out = read_nested_table_list(PROVIDERS, doc, caller(payload))
    assert part_record(out)["confidence"] == "low"


def test_nothing_from_a_table_with_sections_is_high():
    out = read_lab(parse([tbl("t1", [
        ["Test", "Result", "Units", "Reference", "Flag"],
        ["Lipid Panel", "", "", "", ""], ["HDL", "1.4", "", "", ""], ["Total expenses", "9", "", "", ""],
        ["Liver Function", "", "", "", ""], ["ALT", "22", "", "", ""],
    ])]))
    records = [r for rows in out.inner["panels[].results"].items for row in rows for r in row.values()]
    assert records and all(r["confidence"] == "low" for r in records)
    assert all(i["panels[].name"]["confidence"] == "low" for i in out.items)


def test_a_by_parent_tables_values_are_high_with_a_confident_mapping_and_low_when_weak():
    _, _, final = read_statement()
    assert final.inner["accounts[].transactions"].items[0][0][AMOUNT]["confidence"] == "high"
    _, _, weak = read_statement(lp=-0.2)
    assert weak.inner["accounts[].transactions"].items[0][0][AMOUNT]["confidence"] == "low"
    _, _, image = read_statement(image=True)
    assert image.inner["accounts[].transactions"].items[0][0][AMOUNT]["confidence"] == "low"

