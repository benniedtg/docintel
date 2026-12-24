"""Schema compiler: D4's contract, normalization, limits and hash (M3 Phase 3a). No database or models."""

import copy
import json
from datetime import date
from enum import Enum
from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from lexer_studio.extract import schema as schema_mod
from lexer_studio.extract.schema import (
    COMPILER_VERSION,
    ITEM,
    MAX_DESCRIPTION_CHARACTERS,
    MAX_LEAF_FIELDS,
    MAX_RAW_SCHEMA_BYTES,
    MAX_STRING_CHARACTERS,
    LeafNode,
    ObjectNode,
    SchemaError,
    compile_schema,
    join_path,
    load_schema_json,
    matches_type,
    schema_from_model,
)

GOLDEN = Path(__file__).parent / "fixtures" / "extract_golden"


def obj(properties, required=None, **extra):
    out = {"type": "object", "properties": properties, **extra}
    if required is not None:
        out["required"] = required
    return out


def s(**kw):
    return {"type": "string", **kw}


def rejected(schema):
    with pytest.raises(SchemaError) as exc:
        compile_schema(schema)
    return exc.value


def keys(err):
    return {(i.path, i.keyword) for i in err.issues}


def leaf(compiled, path):
    return next(x for x in compiled.leaves if x.path == path)


class InvoiceFields(BaseModel):
    invoice_number: str = Field(description="Invoice identifier, not the purchase order number.")
    total_amount: float | None = Field(description="Final payable total including tax, or null if absent.")
    start_date: date | None = Field(default=None, description="Explicit service start date; null if absent.")
    paid: bool | None = Field(default=None, description="Explicit payment state; null if the document is silent.")


class Color(Enum):
    red = "red"
    blue = "blue"


class Party(BaseModel):
    name: str
    vat_id: str | None = None


class OptionalInner(BaseModel):
    x: int | None = None
    y: str | None = None


class AllOptional(BaseModel):
    a: str | None = None
    party: Party | None = None
    nested: OptionalInner


class Everything(BaseModel):
    buyer: Party
    seller: Party | None = None
    color: Color
    note: str = Field(default="n/a", description="Free note.")


def test_pydantic_required_nullable():
    c = compile_schema(InvoiceFields)
    assert {x.path: (x.required, x.nullable) for x in c.leaves} == {
        "invoice_number": (True, False),
        "total_amount": (True, True),  # required and nullable
        "start_date": (False, True),  # optional and nullable
        "paid": (False, True),
    }
    assert [x.type for x in c.leaves] == ["string", "number", "string", "boolean"]
    assert leaf(c, "start_date").format == "date"
    assert c.normalized["required"] == ["invoice_number", "total_amount"]
    assert c.normalized["title"] == "InvoiceFields"  # the root's title is kept
    assert "title" not in c.normalized["properties"]["invoice_number"]
    assert "default" not in json.dumps(c.normalized) and c.warnings == ()
    assert c.schema_hash == compile_schema(schema_from_model(InvoiceFields)).schema_hash

    # the plan's four combinations, as plain JSON
    four = compile_schema(obj({
        "invoice_number": s(),
        "total_amount": {"type": ["number", "null"]},
        "purchase_order": s(),
        "start_date": {"anyOf": [s(format="date"), {"type": "null"}]},
    }, ["invoice_number", "total_amount"]))
    assert {x.path: (x.required, x.nullable) for x in four.leaves} == {
        "invoice_number": (True, False), "total_amount": (True, True),
        "purchase_order": (False, False), "start_date": (False, True),
    }


def test_all_optional_models_get_empty_required_lists():
    raw = AllOptional.model_json_schema(mode="validation")
    assert "required" not in raw["$defs"]["OptionalInner"]  # Pydantic omits it when everything is optional
    raw_nested = compile_schema(raw).normalized["properties"]["nested"]
    assert raw_nested["required"] == ["x", "y"]  # the raw dict compiles as required-all

    exported = schema_from_model(AllOptional)
    assert exported["required"] == ["nested"]
    assert exported["$defs"]["OptionalInner"]["required"] == []
    assert exported["$defs"]["Party"]["required"] == ["name"]
    c = compile_schema(AllOptional)
    assert c.normalized["required"] == ["nested"]
    assert c.normalized["properties"]["nested"]["required"] == []
    assert {x.path: x.required for x in c.leaves} == {
        "a": False, "party.name": True, "party.vat_id": False, "nested.x": False, "nested.y": False}
    party = next(n for n in c.root.children if n.path == "party")
    assert (party.required, party.nullable) == (False, True)

    class OnlyOptional(BaseModel):
        a: str | None = None

    assert schema_from_model(OnlyOptional)["required"] == []
    assert compile_schema(OnlyOptional).normalized["required"] == []
    assert compile_schema(OnlyOptional.model_json_schema()).normalized["required"] == ["a"]
    with pytest.raises(TypeError):
        schema_from_model({"type": "object"})  # type: ignore[arg-type]
    assert compile_schema(Everything).schema_hash == compile_schema(schema_from_model(Everything)).schema_hash


def test_explicit_list_parity_with_hand_written_json():
    party = {"type": "object", "properties": {"name": s(), "vat_id": {"anyOf": [s(), {"type": "null"}]}},
             "required": ["name"], "additionalProperties": False}
    zod_style = {
        "type": "object",
        "title": "Everything",
        "properties": {
            "buyer": party,
            "seller": {"anyOf": [party, {"type": "null"}]},
            "color": {"type": "string", "enum": ["red", "blue"]},
            "note": {**s(), "description": "Free note.", "default": "n/a"},
        },
        "required": ["buyer", "color"],
        "additionalProperties": False,
    }
    a, b = compile_schema(Everything), compile_schema(zod_style)
    assert a.normalized == b.normalized
    assert a.schema_hash == b.schema_hash
    assert a.warnings == b.warnings and a.warnings[0].path == "/properties/note/default"


def test_reference_expansion_counts():
    addr = obj({"city": s(title="Town", description="City."), "zip": s()}, title="Addr")
    schema = {
        "type": "object",
        "properties": {
            "home": {"$ref": "#/$defs/Addr"},
            "work": {"$ref": "#/$defs/Addr", "description": "Work address."},
            "post": {"anyOf": [{"$ref": "#/$defs/Addr"}, {"type": "null"}]},
        },
        "$defs": {"Addr": addr, "Unused": {"type": "bogus"}},
    }
    c = compile_schema(schema)
    assert c.size.leaf_fields == 6
    assert c.size.properties == 3 + 6
    assert c.size.object_depth == 2
    # names 12 + 3 x (city 4 + zip 3) + 3 x "Town" + 3 x "City." + "Work address."
    assert c.size.string_characters == 12 + 21 + 12 + 15 + 13
    assert "$defs" not in c.normalized and "$ref" not in json.dumps(c.normalized)
    assert [x.path for x in c.leaves] == ["home.city", "home.zip", "work.city", "work.zip", "post.city", "post.zip"]
    assert next(n for n in c.root.children if n.path == "work").description == "Work address."
    assert next(n for n in c.root.children if n.path == "home").title is None  # "Addr" is the definition's name
    assert next(n for n in c.root.children if n.path == "post").nullable
    assert c.normalized["properties"]["post"]["type"] == ["object", "null"]
    assert c.leaves[-1].pointer == "/properties/post/properties/zip"


def test_rejects_cycles_and_unsupported_keywords():
    cyc = {"type": "object", "properties": {"a": {"$ref": "#/$defs/N"}},
           "$defs": {"N": obj({"x": s(), "next": {"$ref": "#/$defs/N"}})}}
    assert ("/$defs/N/properties/next", "$ref") in keys(rejected(cyc))
    mutual = {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}},
              "$defs": {"A": obj({"b": {"$ref": "#/$defs/B"}, "x": s()}), "B": obj({"a": {"$ref": "#/$defs/A"}})}}
    assert any(k == "$ref" for _, k in keys(rejected(mutual)))

    base = obj({"a": s()})
    for kw, val in [("oneOf", []), ("allOf", []), ("not", {}), ("const", 1), ("if", {}), ("definitions", {}),
                    ("patternProperties", {}), ("nullable", True), ("minimum", 1)]:
        assert ("", kw) in keys(rejected({**base, kw: val}))
    for kw, val in [("pattern", "x"), ("minLength", 1), ("const", "a"), ("maxLength", 3), ("nullable", True)]:
        err = rejected(obj({"a": s(**{kw: val})}))
        assert err.code == "invalid_schema" and ("/properties/a", kw) in keys(err)
    assert ("/properties/a", "format") in keys(rejected(obj({"a": s(format="email")})))
    assert ("/properties/a", "format") in keys(rejected(obj({"a": {"type": "number", "format": "date"}})))
    assert ("", "additionalProperties") in keys(rejected({**base, "additionalProperties": True}))
    assert ("", "additionalProperties") in keys(rejected({**base, "additionalProperties": {"type": "string"}}))
    assert compile_schema({**base, "additionalProperties": False}).normalized["additionalProperties"] is False
    assert compile_schema(base).normalized["additionalProperties"] is False

    defs = {"A": obj({"x": s()})}
    for ref in ["http://x/y", "#/definitions/A", "#/$defs/Missing", "#/$defs/A/properties/x", "A"]:
        assert ("/properties/a", "$ref") in keys(rejected({**obj({"a": {"$ref": ref}}), "$defs": defs}))
    sib = {**obj({"a": {"$ref": "#/$defs/A", "type": "object", "enum": [1]}}), "$defs": defs}
    assert {("/properties/a", "type"), ("/properties/a", "enum")} <= keys(rejected(sib))

    for bad in [{"anyOf": [s(), {"type": "integer"}]}, {"anyOf": [s()]}, {"anyOf": [{"type": "null"}, {"type": "null"}]},
                {"anyOf": [s(), {"type": "null"}, {"type": "integer"}]}, {"anyOf": [s(), {"type": "null", "title": "x"}]},
                {"anyOf": [{"type": ["string", "null"]}, {"type": "null"}]},
                {"anyOf": [{"anyOf": [s(), {"type": "null"}]}, {"type": "null"}]}]:
        assert "anyOf" in {k for _, k in keys(rejected(obj({"a": bad})))}, bad
    assert ("/properties/a", "type") in keys(rejected(obj({"a": {"anyOf": [s(), {"type": "null"}], "type": "string"}})))
    assert ("/properties/a", "format") in keys(
        rejected(obj({"a": {"anyOf": [s(), {"type": "null"}], "format": "date"}})))

    assert ("/properties/a", "type") in keys(rejected(obj({"a": {"description": "no type"}})))
    assert ("/properties/a", "properties") in keys(rejected(obj({"a": obj({})})))
    assert ("", "properties") in keys(rejected({"type": "object"}))
    assert ("/properties/", "properties") in keys(rejected(obj({"": s()})))
    assert ("/properties/a", "type") in keys(rejected(obj({"a": {"type": "null"}})))
    assert ("", "$schema") in keys(rejected({**base, "$schema": 3}))
    assert ("/properties/a", "$defs") in keys(rejected(obj({"a": {**s(), "$defs": {}}})))
    assert ("", "required") in keys(rejected(obj({"a": s()}, ["b"])))
    assert ("", "required") in keys(rejected(obj({"a": s()}, ["a", "a"])))
    assert ("", "required") in keys(rejected(obj({"a": s()}, "a")))
    # every discoverable problem comes back in one pass
    many = rejected(obj({"a": {"type": "bogus"}, "b": s(pattern="x"), "c": {"$ref": "#/$defs/Nope"}}, ["zz"]))
    assert keys(many) == {("/properties/a", "type"), ("/properties/b", "pattern"), ("/properties/c", "$ref"),
                          ("", "required")}
    # an error inside a definition used three times is reported once, at the definition
    shared = {**obj({"p": {"$ref": "#/$defs/X"}, "q": {"$ref": "#/$defs/X"}, "r": {"$ref": "#/$defs/X"}}),
              "$defs": {"X": obj({"v": s(pattern="x")})}}
    assert [(i.path, i.keyword) for i in rejected(shared).issues] == [("/$defs/X/properties/v", "pattern")]


def test_arrays_accepted_shapes():
    node = {"type": "array", "items": obj({"amount": {"type": "number"}})}
    ref = {**obj({"x": {"$ref": "#/$defs/L"}, "y": {"type": "array", "items": {"$ref": "#/$defs/Row"}}}),
           "$defs": {"L": {"type": "array", "items": s()}, "Row": obj({"v": s()})}}
    for schema in [
        obj({"rows": node}),
        obj({"tags": {"type": "array", "items": s()}}),
        obj({"rows": {**node, "type": ["array", "null"]}}),
        obj({"rows": {"anyOf": [node, {"type": "null"}]}}),
        ref,
        obj({"a": obj({"rows": node})}),
    ]:
        assert compile_schema(schema).arrays
    c = compile_schema(obj({"rows": {**node, "type": ["array", "null"], "title": "Line rows"}}))
    assert c.normalized["properties"]["rows"] == {
        "type": ["array", "null"], "title": "Line rows",
        "items": {"type": "object", "properties": {"amount": {"type": "number"}}, "required": ["amount"],
                  "additionalProperties": False},
    }
    assert compile_schema(ref).arrays[0].path == "x"


def test_join_path():
    assert join_path(("line_items", ITEM, "amount")) == "line_items[].amount"
    assert join_path(("tags", ITEM)) == "tags[]"
    assert join_path(("a", "b")) == "a.b" and join_path(()) == ""


def test_array_nodes_and_leaves():
    c = compile_schema({**obj({
        "id": s(),
        "line_items": {"type": ["array", "null"], "description": "Rows.", "items": {"$ref": "#/$defs/Row"}},
        "tags": {"type": "array", "items": s(enum=["a", "b"])},
        "a": obj({"rows": {"type": "array", "items": obj({"v": {"type": ["integer", "null"]}, "w": s()}, ["w"])}}),
    }, ["id", "tags"]), "$defs": {"Row": obj({"amount": {"type": "number"}, "note": s()}, ["amount"])}})
    assert [x.path for x in c.leaves] == ["id"]
    assert [x.path for x in c.arrays] == ["line_items", "tags", "a.rows"]
    items, tags, rows = c.arrays
    assert items.pointer == "/properties/line_items" and items.segments == ("line_items",)
    assert (items.required, items.nullable, items.description) == (False, True, "Rows.")
    assert (tags.required, tags.nullable) == (True, False)
    assert isinstance(items.item, ObjectNode) and items.item.segments == ("line_items", ITEM)
    assert items.item.path == "line_items[]" and items.item.pointer == "/properties/line_items/items"
    assert (items.item.required, items.item.nullable) == (True, False)
    assert [x.path for x in items.leaves] == ["line_items[].amount", "line_items[].note"]
    assert items.leaves[0].pointer == "/properties/line_items/items/properties/amount"
    assert [x.required for x in items.leaves] == [True, False]
    assert items.item.children == items.leaves
    assert isinstance(tags.item, LeafNode) and tags.leaves == (tags.item,)
    assert (tags.item.path, tags.item.pointer, tags.item.enum) == ("tags[]", "/properties/tags/items", ("a", "b"))
    assert (tags.item.required, tags.item.nullable) == (True, False)
    assert [(x.path, x.required, x.nullable) for x in rows.leaves] == [("a.rows[].v", False, True),
                                                                      ("a.rows[].w", True, False)]
    assert c.root.children[1] is items and c.root.children[3].children[0] is rows


def test_array_size_accounting():
    item = obj({f"f{i}": s() for i in range(10)})
    c = compile_schema(obj({**{f"s{i}": s() for i in range(30)}, "rows": {"type": "array", "items": item}}))
    assert (c.size.leaf_fields, c.size.properties, c.size.object_depth) == (40, 41, 2)
    scalar = compile_schema(obj({"tags": {"type": "array", "items": s(description="abc")}}))
    assert (scalar.size.leaf_fields, scalar.size.properties) == (1, 1)
    assert scalar.size.string_characters == len("tags") + len("abc")
    annotated = compile_schema(obj({"rows": {"type": "array", "description": "xx", "items": obj({"a": s()},
                                                                                                title="Row")}}))
    assert annotated.size.string_characters == len("rows") + 2 + len("Row") + len("a")
    # 91 leaves outside + 10 in the item pass the 100-leaf limit: the item counts once, however many rows come back
    err = rejected(obj({**{f"s{i}": s() for i in range(91)}, "rows": {"type": "array", "items": item}}))
    assert any(i.keyword == "leaf_fields" for i in err.issues)
    deep = obj({"a": obj({"b": {"type": "array", "items": obj({"c": s()})}})})
    assert compile_schema(deep).size.object_depth == 3
    assert ("/properties/a/properties/b/items/properties/c", "object_depth") in keys(
        rejected(obj({"a": obj({"b": {"type": "array", "items": obj({"c": obj({"d": s()})})}})})))
    # root -> rows[] -> item object is depth 2; a nested object in the item is depth 3: allowed
    assert compile_schema(obj({"rows": {"type": "array", "items": obj({"c": obj({"d": s()})})}})).size.object_depth == 3


def test_array_rejections():
    arr = {"type": "array", "items": s()}
    for root in (arr, {**arr, "type": ["array", "null"]}):
        err = rejected(root)
        assert err.code == "unsupported_schema" and keys(err) == {("", "type")}
        assert "M4" not in err.issues[0].message and "never forms the root" in err.issues[0].message
    # items missing or not one object
    for bad in ({"type": "array"}, {"type": "array", "items": [s()]}, {"type": "array", "items": "string"}):
        err = rejected(obj({"a": bad}))
        assert err.code == "invalid_schema" and keys(err) == {("/properties/a", "items")}
    # keywords on an array, and items / array keywords on other types
    for kw in ("prefixItems", "contains", "minItems", "maxItems", "uniqueItems"):
        err = rejected(obj({"a": {**arr, kw: 1}}))
        assert err.code == "invalid_schema" and keys(err) == {("/properties/a", kw)}
        assert err.issues[0].message == "keyword is not supported on type array"
        err = rejected(obj({"a": s(**{kw: 1})}))
        assert err.code == "invalid_schema" and keys(err) == {("/properties/a", kw)}
    err = rejected(obj({"a": s(items=s())}))
    assert err.code == "invalid_schema" and err.issues[0].message == "keyword is not supported on type string"
    # items can't be null
    for item in ({"type": ["string", "null"]}, {"anyOf": [s(), {"type": "null"}]}, {"$ref": "#/$defs/N"}):
        err = rejected({**obj({"a": {"type": "array", "items": item}}), "$defs": {"N": {"type": ["string", "null"]}}})
        assert err.code == "unsupported_schema" and err.issues[0].message == "list items cannot be null"
        assert err.issues[0].path in ("/properties/a/items",), item
    # a list inside a list inside a list item, and a list whose items are a list
    inner = {"type": "array", "items": s()}
    deep = "lists more than two levels deep are not supported"
    for schema, path in [
        (obj({"a": {"type": "array", "items": obj({"b": {"type": "array", "items": obj({"c": inner})}})}}),
         "/properties/a/items/properties/b/items/properties/c"),
        (obj({"a": {"type": "array", "items": obj({"b": {"type": "array", "items": obj({"x": s(), "c": inner})}})}}),
         "/properties/a/items/properties/b/items/properties/c"),
    ]:
        err = rejected(schema)
        assert err.code == "unsupported_schema" and keys(err) == {(path, "type")}
        assert err.issues[0].message == deep
    err = rejected(obj({"a": {"type": "array", "items": inner}}))
    assert err.code == "unsupported_schema" and keys(err) == {("/properties/a/items", "type")}
    assert err.issues[0].message == "a list's items cannot be a list: put the inner list in a property of the item"
    # brackets in names
    for name in ("a[0]", "a[", "]b"):
        err = rejected(obj({name: s()}))
        assert err.code == "invalid_schema" and keys(err) == {(f"/properties/{name}", "properties")}
        assert err.issues[0].message == ("property names cannot contain [ or ], "
                                         "which field paths use for list positions")
    # an array's own path collides with a scalar of the same dotted path
    err = rejected(obj({"a.b": s(), "a": obj({"b": {"type": "array", "items": s()}})}))
    assert err.code == "invalid_schema" and err.issues[0].keyword == "properties"
    assert "collides" in err.issues[0].message
    mixed = rejected(obj({"a": s(pattern="x"), "b": {"type": "bogus"}}))
    assert [i.code for i in mixed.issues] == ["invalid_schema", "invalid_schema"]


def test_pydantic_lists_compile():
    class LineItem(BaseModel):
        description: str
        amount: float | None = None

    class Doc(BaseModel):
        rows: list[LineItem]
        names: list[str]
        maybe: list[LineItem] | None = None

    c = compile_schema(Doc)
    assert [a.path for a in c.arrays] == ["rows", "names", "maybe"]
    assert [a.nullable for a in c.arrays] == [False, False, True]
    assert [x.path for x in c.arrays[0].leaves] == ["rows[].description", "rows[].amount"]
    assert c.arrays[1].leaves[0].path == "names[]"
    assert c.leaves == ()


PROVIDERS = obj({"providers": {"type": "array", "items": obj({
    "name": s(), "address": {"type": ["string", "null"]}, "specialties": {"type": "array", "items": s()},
}, ["name"])}})
LAB_REPORT = obj({"panels": {"type": "array", "items": obj({
    "name": s(),
    "results": {"type": "array", "items": obj({
        "test": s(), "value": {"type": "number"}, "units": {"type": ["string", "null"]},
        "reference_range": {"type": ["string", "null"]}, "flag": s(enum=["low", "normal", "high"]),
    }, ["test", "value"])},
})}})
STATEMENT = obj({"accounts": {"type": "array", "items": obj({
    "number": s(), "name": s(),
    "transactions": {"type": "array", "items": obj({
        "date": s(format="date"), "description": s(), "amount": {"type": "number"},
    })},
    "details": obj({"notes": {"type": "array", "items": s()}}),
})}})


def test_a_list_inside_a_list_item_compiles_for_the_shapes_of_the_plan():
    c = compile_schema(PROVIDERS)
    (providers,) = c.arrays
    assert [x.path for x in providers.leaves] == ["providers[].name", "providers[].address"]
    (specialties,) = providers.arrays
    assert (specialties.path, specialties.segments) == ("providers[].specialties", ("providers", ITEM, "specialties"))
    assert specialties.pointer == "/properties/providers/items/properties/specialties"
    assert isinstance(specialties.item, LeafNode) and specialties.item.path == "providers[].specialties[]"
    assert specialties.leaves == (specialties.item,) and specialties.arrays == ()
    assert providers.item.children[-1] is specialties
    assert [a.path for a in c.arrays] == ["providers"]  # only the top-level lists
    assert (c.size.leaf_fields, c.size.properties, c.size.object_depth) == (3, 4, 2)

    panels = compile_schema(LAB_REPORT).arrays[0]
    results = panels.arrays[0]
    assert [x.path for x in panels.leaves] == ["panels[].name"]
    assert [x.path for x in results.leaves] == [
        f"panels[].results[].{k}" for k in ("test", "value", "units", "reference_range", "flag")
    ]
    assert results.leaves[4].enum == ("low", "normal", "high")

    accounts = compile_schema(STATEMENT).arrays[0]
    transactions, notes = accounts.arrays  # the second one sits in an object of the item
    assert transactions.path == "accounts[].transactions"
    assert [x.path for x in transactions.leaves][-1] == "accounts[].transactions[].amount"
    assert notes.path == "accounts[].details.notes" and notes.leaves[0].path == "accounts[].details.notes[]"
    assert [x.path for x in accounts.leaves] == ["accounts[].number", "accounts[].name"]


def test_inner_lists_count_their_item_schema_once_and_keep_the_limits():
    c = compile_schema(PROVIDERS)
    assert c.size.string_characters == sum(len(n) for n in ("providers", "name", "address", "specialties"))
    wide = obj({f"f{i}": s() for i in range(49)})
    two = obj({**{f"s{i}": s() for i in range(2)}, "rows": {"type": "array", "items": obj({
        **{f"g{i}": s() for i in range(48)}, "inner": {"type": "array", "items": wide}})}})
    assert compile_schema(two).size.leaf_fields == 2 + 48 + 49  # 99: no more for any number of rows
    err = rejected(obj({**{f"s{i}": s() for i in range(4)}, "rows": two["properties"]["rows"]}))
    assert any(i.keyword == "leaf_fields" for i in err.issues)


def test_inner_list_paths_collide_like_other_paths():
    err = rejected(obj({"rows": {"type": "array", "items": obj({"a.b": s(), "a": obj({"b": {"type": "array",
                                                                                           "items": s()}})})}}))
    assert err.code == "invalid_schema" and "collides" in err.issues[0].message


def test_one_level_schemas_have_no_inner_lists_and_hash_as_before():
    plain = obj({"rows": {"type": "array", "items": obj({"amount": {"type": "number"}})}})
    assert compile_schema(plain).arrays[0].arrays == ()
    assert compile_schema(plain).normalized == {
        "type": "object", "properties": {"rows": {"type": "array", "items": {
            "type": "object", "properties": {"amount": {"type": "number"}}, "required": ["amount"],
            "additionalProperties": False}}},
        "required": ["rows"], "additionalProperties": False,
    }
    assert COMPILER_VERSION == 1


def test_array_free_schemas_hash_as_before():
    # Hashes from the compiler before lists were added (golden fixtures, which never change in place).
    golden = json.loads((GOLDEN / "annual_report_cover_s1.json").read_text())["schema"]
    invoice = json.loads((GOLDEN / "invoice_classic_s1.json").read_text())["schema"]
    assert compile_schema(golden).schema_hash == (
        "sha256:500d9108bc2ca2a97cfa966d944d4a027d01f414afa21d7db9cd79cfdc52b829")
    assert compile_schema(invoice).schema_hash == (
        "sha256:16ef1af1956d3f245b87bff6b24d6960e4c6e05344db828ab3c9d55b4e06cab4")
    assert compile_schema(InvoiceFields).schema_hash == (
        "sha256:cc80ed9e0a27b12f8877aeee38b1b27ff471e7e00bc652dead07db590a842d46")


def test_enums_and_types():
    bad = [
        s(enum=[]), s(enum="a"), s(enum=["a", "a"]), s(enum=["a", 1]), s(enum=["a", None]),
        {"type": "integer", "enum": [1, True]}, {"type": "integer", "enum": [1, 1.5]},
        {"type": "number", "enum": ["1"]}, {"type": "boolean", "enum": [0]},
        s(format="date", enum=["2026-02-30"]),
        {"type": ["integer", "null"], "enum": [1, 1.0]},
    ]
    for node in bad:
        assert ("/properties/a", "enum") in keys(rejected(obj({"a": node}))), node
    ok = compile_schema(obj({
        "i": {"type": "integer", "enum": [1, 2.0]},
        "n": {"type": "number", "enum": [1, 2.5]},
        "b": {"type": "boolean", "enum": [True]},
        "d": s(format="date", enum=["2026-01-31"]),
    }))
    assert leaf(ok, "i").enum == (1, 2.0)
    for node in [{"type": ["string", "null", "integer"]}, {"type": ["string", "string"]}, {"type": "str"},
                 {"type": 3}, {"type": ["null"]}, {"type": ["string", "integer"]}]:
        assert ("/properties/a", "type") in keys(rejected(obj({"a": node}))), node
    for root in [s(), {"type": ["object", "null"], "properties": {"a": s()}}, {"properties": {"a": s()}},
                 {"anyOf": [obj({"a": s()}), {"type": "null"}]}, {"$ref": "#/$defs/A"}]:
        assert ("", "type") in keys(rejected(root))
    assert keys(rejected([1])) == {("", "type")} and keys(rejected("x")) == {("", "type")}


@pytest.mark.parametrize("enum_schema", [
    {"type": ["string", "null"], "enum": [None]},
    {"anyOf": [{"type": "string"}, {"type": "null"}], "enum": [None]},
])
def test_enum_of_only_null_is_rejected(enum_schema):
    err = rejected(obj({"e": enum_schema}))
    assert keys(err) == {("/properties/e", "enum")}
    assert err.code == "invalid_schema"


def test_nullable_enum_forms():
    a = compile_schema(obj({"x": {"type": ["string", "null"], "enum": ["a", None]}}))
    assert (leaf(a, "x").nullable, leaf(a, "x").enum) == (True, ("a", None))
    # the type allows null but the enum does not: effectively non-nullable
    b = compile_schema(obj({"x": {"type": ["string", "null"], "enum": ["a"]}}))
    assert not leaf(b, "x").nullable and b.normalized["properties"]["x"] == {"type": "string", "enum": ["a"]}
    # an enum inside the anyOf branch: null stays allowed
    c = compile_schema(obj({"x": {"anyOf": [s(enum=["a", "b"]), {"type": "null"}]}}))
    assert (leaf(c, "x").nullable, leaf(c, "x").enum) == (True, ("a", "b", None))
    assert c.normalized["properties"]["x"]["type"] == ["string", "null"]
    # an enum beside the anyOf constrains the union
    d1 = compile_schema(obj({"x": {"anyOf": [s(), {"type": "null"}], "enum": ["a", None]}}))
    d2 = compile_schema(obj({"x": {"anyOf": [s(), {"type": "null"}], "enum": ["a"]}}))
    assert leaf(d1, "x").nullable and leaf(d1, "x").enum == ("a", None)
    assert not leaf(d2, "x").nullable and d2.normalized["properties"]["x"]["type"] == "string"
    assert d1.normalized == a.normalized
    both = {"anyOf": [s(enum=["a"]), {"type": "null"}], "enum": ["a"]}
    assert ("/properties/x", "enum") in keys(rejected(obj({"x": both})))
    on_object = {"anyOf": [obj({"q": s()}), {"type": "null"}], "enum": [None]}
    assert ("/properties/x", "enum") in keys(rejected(obj({"x": on_object})))
    assert ("/properties/x", "enum") in keys(rejected(obj({"x": {"anyOf": [s(), {"type": "null"}], "enum": [1]}})))
    r = compile_schema({**obj({"c": {"anyOf": [{"$ref": "#/$defs/Color"}, {"type": "null"}]}}),
                        "$defs": {"Color": {"type": "string", "enum": ["red", "blue"], "title": "Color"}}})
    assert leaf(r, "c").enum == ("red", "blue", None) and leaf(r, "c").title is None


def test_nullable_objects():
    inner = {"name": s(), "age": {"type": "integer"}}
    a = compile_schema(obj({"p": {"type": ["object", "null"], "properties": inner}}))
    b = compile_schema({**obj({"p": {"anyOf": [{"$ref": "#/$defs/P"}, {"type": "null"}]}}),
                        "$defs": {"P": obj(inner, title="P")}})
    for c in (a, b):
        node = c.root.children[0]
        assert node.nullable and node.required and [x.path for x in c.leaves] == ["p.name", "p.age"]
        assert c.normalized["properties"]["p"]["type"] == ["object", "null"]
        assert c.normalized["properties"]["p"]["required"] == ["name", "age"]
        assert not c.root.nullable and c.root.required and c.root.path == "" and c.root.pointer == ""
    assert a.normalized == b.normalized and a.schema_hash == b.schema_hash
    inline = compile_schema(obj({"p": {"anyOf": [obj(inner), {"type": "null"}], "description": "Person."}}))
    assert inline.root.children[0].description == "Person."


def test_literal_property_names_and_alias_collisions():
    c = compile_schema(obj({"title": s(), "type": s(), "properties": s(), "a.b": s(), "required": {"type": "integer"}}))
    assert [x.path for x in c.leaves] == ["title", "type", "properties", "a.b", "required"]
    assert c.leaves[3].segments == ("a.b",)
    assert c.normalized["properties"]["title"] == {"type": "string"}  # the property called title is an ordinary field
    slash = compile_schema(obj({"a/b": s(), "c~d": s()}))
    assert [x.pointer for x in slash.leaves] == ["/properties/a~1b", "/properties/c~0d"]

    clash = rejected(obj({"a.b": s(), "a": obj({"b": s()})}))
    assert clash.code == "invalid_schema" and keys(clash) == {("/properties/a/properties/b", "properties")}
    assert "a.b" in clash.issues[0].message
    deep = rejected(obj({"x": obj({"y.z": s()}), "x.y": obj({"z": s()})}))
    assert ("/properties/x.y/properties/z", "properties") in keys(deep)
    assert ("/properties/a~1b", "type") in keys(rejected(obj({"a/b": {"description": "x"}})))


def test_repeated_titles_dropped():
    class Inner(BaseModel):
        vat_id: str

    class Outer(BaseModel):
        invoice_number: str
        seller: Inner
        kept: str = Field(title="Kept Title")

    c = compile_schema(Outer)
    assert c.root.title == "Outer"
    assert leaf(c, "invoice_number").title is None
    assert leaf(c, "seller.vat_id").title is None
    assert leaf(c, "kept").title == "Kept Title"
    assert next(n for n in c.root.children if n.path == "seller").title is None
    props = compile_schema(obj({"vat_id": s(title="Vat Id"), "my_field": s(title="my_field"),
                                "two_words": s(title="Two Words")})).normalized["properties"]
    assert props == {"vat_id": {"type": "string"}, "my_field": {"type": "string", "title": "my_field"},
                     "two_words": {"type": "string"}}
    named = {**obj({"p": {"$ref": "#/$defs/Party"}, "q": {"$ref": "#/$defs/Party", "title": "Counterparty"}}),
             "$defs": {"Party": obj({"n": s()}, title="Party")}}
    nn = compile_schema(named).normalized["properties"]
    assert "title" not in nn["p"] and nn["q"]["title"] == "Counterparty"
    custom = compile_schema({**obj({"p": {"$ref": "#/$defs/Party"}}), "$defs": {"Party": obj({"n": s()}, title="Custom")}})
    assert custom.normalized["properties"]["p"]["title"] == "Custom"
    # a dropped title adds no characters
    assert compile_schema(obj({"vat_id": s(title="Vat Id")})).size.string_characters == len("vat_id")


def test_default_warnings():
    schema = obj({
        "a": s(default="x"),
        "b": {"anyOf": [{"type": "integer", "default": 0}, {"type": "null"}], "default": None},
        "c": {"type": ["boolean", "null"], "default": None},
        "d": {"$ref": "#/$defs/D", "default": False},
        "e": obj({"f": s()}, default={"f": "z"}),
    }, default=None)
    schema["$defs"] = {"D": {"type": "boolean", "default": True}, "Unused": s(default="u")}
    c = compile_schema(schema)
    assert [(w.path, w.keyword, w.code) for w in c.warnings] == [
        ("/properties/a/default", "default", "default_not_applied"),
        ("/properties/b/anyOf/0/default", "default", "default_not_applied"),
        ("/properties/d/default", "default", "default_not_applied"),
        ("/$defs/D/default", "default", "default_not_applied"),
        ("/properties/e/default", "default", "default_not_applied"),
    ]
    assert "default" not in json.dumps(c.normalized) and "$comment" not in json.dumps(c.normalized)
    assert c.submitted["properties"]["a"]["default"] == "x"
    assert compile_schema(obj({"a": {"type": ["string", "null"], "default": None}})).warnings == ()
    assert compile_schema(InvoiceFields).warnings == ()  # Pydantic's default null is silent


def test_input_is_never_mutated():
    schema = {**obj({"a": {"$ref": "#/$defs/A", "description": "d"}, "b": {"anyOf": [s(), {"type": "null"}]}}),
              "$defs": {"A": obj({"x": s(title="X")})}, "$comment": "c",
              "$schema": "http://json-schema.org/draft-07/schema#"}
    before = copy.deepcopy(schema)
    c = compile_schema(schema)
    assert schema == before and c.submitted == before and c.submitted is not schema
    c.submitted["$comment"] = "changed"
    assert schema == before
    assert "$comment" not in c.normalized and "$schema" not in c.normalized
    with pytest.raises(SchemaError):
        compile_schema({**schema, "properties": {"a": {"type": "bogus"}}})
    assert schema == before


def test_normalized_shape_and_key_order():
    c = compile_schema({
        "additionalProperties": False, "required": ["b"], "properties": {
            "b": {"format": "date", "enum": ["2026-01-01"], "examples": ["2026-01-01"], "description": "d",
                  "title": "T", "type": ["string", "null"]},
            "a": {"description": "x", "type": "integer"}},
        "description": "root", "type": "object"})
    assert list(c.normalized) == ["type", "description", "properties", "required", "additionalProperties"]
    assert list(c.normalized["properties"]["b"]) == ["type", "title", "description", "examples", "enum", "format"]
    assert c.normalized["required"] == ["b"] and list(c.normalized["properties"]) == ["b", "a"]
    assert c.normalized["properties"]["b"]["type"] == "string"  # the enum has no null
    assert leaf(c, "b").examples == ("2026-01-01",) and leaf(c, "a").examples is None
    assert c.compiler_version == COMPILER_VERSION and c.schema_hash.startswith("sha256:")
    assert len(c.schema_hash) == len("sha256:") + 64


def test_schema_size_boundaries():
    def wide(n):
        return obj({f"f{i}": s() for i in range(n)})

    ok = compile_schema(wide(MAX_LEAF_FIELDS))
    assert (ok.size.leaf_fields, ok.size.properties, ok.size.object_depth) == (100, 100, 1)
    err = rejected(wide(MAX_LEAF_FIELDS + 1))
    assert keys(err) == {("/properties/f100", "leaf_fields")} and err.code == "invalid_schema"

    def tree(count):  # three properties and one leaf each
        return obj({f"g{i}": obj({"h": obj({"x": s()})}) for i in range(count)})

    ok = compile_schema(tree(100))
    assert (ok.size.properties, ok.size.leaf_fields, ok.size.object_depth) == (300, 100, 3)
    err = rejected(tree(101))  # g100's own property is the 301st; its leaf would be the 101st
    assert keys(err) == {("/properties/g100", "properties")} and "300" in err.issues[0].message

    d3 = obj({"a": obj({"b": s(), "c": obj({"d": s()})})})
    assert compile_schema(d3).size.object_depth == 3
    d4 = obj({"a": obj({"b": obj({"c": obj({"d": s()})})})})
    assert keys(rejected(d4)) == {("/properties/a/properties/b/properties/c", "object_depth")}
    wrapped = obj({"a": {"anyOf": [obj({"b": {"type": ["object", "null"], "properties": {"c": s()}}}),
                                   {"type": "null"}]}})
    assert compile_schema(wrapped).size.object_depth == 3  # nullable wrappers add nothing

    # 24,000 / 24,001 characters: 21 properties of 1,103 and a last one that fills the rest
    props = {f"f{i:02d}": s(description="x" * 1000, examples=["y" * 100]) for i in range(21)}
    rest = MAX_STRING_CHARACTERS - 21 * 1103 - 1  # the last property's name is one character
    props["g"] = s(enum=["z" * rest])
    assert compile_schema(obj(props)).size.string_characters == MAX_STRING_CHARACTERS
    props["g"] = s(enum=["z" * (rest + 1)])
    assert keys(rejected(obj(props))) == {("/properties/g", "string_characters")}

    # 32,768 / 32,769 bytes: $comment adds bytes and no characters
    def padded(n):
        schema = obj({"a": s()})
        base = len(json.dumps({**schema, "$comment": ""}, separators=(",", ":")).encode())
        return {**schema, "$comment": "c" * (n - base)}

    ok = compile_schema(padded(MAX_RAW_SCHEMA_BYTES))
    assert ok.size.raw_schema_bytes == MAX_RAW_SCHEMA_BYTES and ok.size.string_characters == 1
    assert keys(rejected(padded(MAX_RAW_SCHEMA_BYTES + 1))) == {("", "raw_schema_bytes")}
    accented = compile_schema(obj({"a": s(description="é" * 10)}))
    compact = json.dumps(accented.submitted, separators=(",", ":"), ensure_ascii=False)
    assert accented.size.raw_schema_bytes == len(compact) + 10  # UTF-8 bytes, not characters
    plain = obj({"a": s()})
    assert compile_schema(json.loads(json.dumps(plain, indent=4))).size.raw_schema_bytes == len(
        json.dumps(plain, separators=(",", ":")))

    # 1,000 / 1,001 characters in one description
    assert compile_schema(obj({"a": s(description="d" * MAX_DESCRIPTION_CHARACTERS)})).size.string_characters == 1001
    err = rejected(obj({"a": s(description="d" * (MAX_DESCRIPTION_CHARACTERS + 1))}))
    assert keys(err) == {("/properties/a", "description")}
    assert ("", "description") in keys(rejected(obj({"a": s()}, description="d" * 1001)))
    assert ("/properties/a", "description") in keys(rejected(obj({"a": s(description=5)})))

    # a definition used five times stops expanding at the limit, and the limit is reported once
    big = {"type": "object", "properties": {f"u{i}": {"$ref": "#/$defs/Big"} for i in range(5)},
           "$defs": {"Big": obj({f"x{i}": s() for i in range(30)})}}
    err = rejected(big)
    assert [i.keyword for i in err.issues] == ["leaf_fields"]
    assert err.issues[0].path == "/$defs/Big/properties/x10"


def test_hash_tracks_schema_contract(monkeypatch):
    base = obj({"a": s(description="First."), "b": {"type": ["integer", "null"]}, "c": s()}, ["a", "b"])
    h = compile_schema(base).schema_hash

    def changed(mutate):
        schema = copy.deepcopy(base)
        mutate(schema)
        return compile_schema(schema).schema_hash

    assert changed(lambda x: x["properties"]["a"].update(description="Second.")) != h
    assert changed(lambda x: x.update(required=["a"])) != h
    assert changed(lambda x: x.update(required=["a", "b", "c"])) != h
    assert changed(lambda x: x["properties"]["b"].update(type="integer")) != h
    assert changed(lambda x: x["properties"]["a"].update(title="Custom")) != h
    assert changed(lambda x: x["properties"]["a"].update(examples=["e"])) != h
    assert changed(lambda x: x["properties"]["c"].update(enum=["q"])) != h
    assert changed(lambda x: x.update(properties=dict(reversed(list(x["properties"].items()))))) != h
    monkeypatch.setattr(schema_mod, "COMPILER_VERSION", COMPILER_VERSION + 1)
    bumped = compile_schema(base)
    assert bumped.schema_hash != h and bumped.compiler_version == COMPILER_VERSION + 1
    monkeypatch.undo()

    assert changed(lambda x: x["properties"]["a"].update(default="zzz")) == h
    assert changed(lambda x: x.update({"$comment": "note", "$schema": "https://json-schema.org/draft/2020-12/schema"})) == h
    assert changed(lambda x: x.update(required=["b", "a"])) == h
    assert changed(lambda x: x.update(additionalProperties=False)) == h
    assert changed(lambda x: x["properties"]["a"].update(title="A")) == h  # the key's default title is dropped
    reordered = {"required": ["b", "a"], "additionalProperties": False, "properties": {
        "a": {"description": "First.", "type": "string"}, "b": {"type": ["null", "integer"]}, "c": {"type": "string"}},
        "type": "object"}
    assert compile_schema(reordered).schema_hash == h
    assert compile_schema(json.loads(json.dumps(base, indent=8))).schema_hash == h
    via_ref = {**obj({"a": {"$ref": "#/$defs/A"}, "b": {"type": ["integer", "null"]}, "c": s()}, ["a", "b"]),
               "$defs": {"A": s(description="First.")}}
    assert compile_schema(via_ref).schema_hash == h


def test_duplicate_keys_rejected():
    err = pytest.raises(SchemaError, load_schema_json,
                        '{"type":"object","type":"object","properties":{"a":{"type":"string"}}}')
    assert [(i.path, i.keyword, i.code) for i in err.value.issues] == [("", "type", "invalid_schema")]
    err = pytest.raises(SchemaError, load_schema_json,
                        '{"type":"object","properties":{"a":{"type":"string","type":"integer"}}}')
    assert [(i.path, i.keyword) for i in err.value.issues] == [("/properties/a", "type")]
    err = pytest.raises(SchemaError, load_schema_json,
                        '{"type":"object","properties":{"a":{"type":"string"},"a":{"type":"string"}}}')
    assert [(i.path, i.keyword) for i in err.value.issues] == [("/properties", "a")] and err.value.code == "invalid_schema"
    inside = pytest.raises(SchemaError, load_schema_json,
                           b'{"properties":{"a/b":{"x":1,"x":2}},"$defs":{"a":{"y":1,"y":2}}}')
    assert {(i.path, i.keyword) for i in inside.value.issues} == {("/properties/a~1b", "x"), ("/$defs/a", "y")}
    ok = load_schema_json(b'{"type":"object","properties":{"a":{"type":"string"}}}')
    assert ok == {"type": "object", "properties": {"a": {"type": "string"}}}
    assert type(ok) is dict and type(ok["properties"]) is dict
    for raw in ["", "{", "[1]", '"x"', "null", '{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}', b"\xff\xfe"]:
        e = pytest.raises(SchemaError, load_schema_json, raw)
        assert e.value.code == "invalid_schema" and {i.path for i in e.value.issues} == {""}


def test_matches_type():
    assert matches_type("x", "string") and not matches_type(1, "string")
    assert matches_type(1, "integer") and matches_type(2.0, "integer") and not matches_type(2.5, "integer")
    assert not matches_type(True, "integer") and not matches_type(True, "number") and not matches_type(False, "number")
    assert matches_type(True, "boolean") and not matches_type(1, "boolean")
    assert matches_type(1, "number") and matches_type(1.5, "number") and not matches_type("1", "number")
    assert not matches_type(float("nan"), "number") and not matches_type(float("inf"), "integer")
    assert not any(matches_type(None, t) for t in ("string", "number", "integer", "boolean"))
    assert matches_type("2024-02-29", "string", "date") and not matches_type("2023-02-29", "string", "date")
    for bad in ["2024-2-9", "2024-13-01", "20240101", "2024-01-01T00:00", " 2024-01-01", "٢٠٢٤-٠١-٠١", "0000-01-01"]:
        assert not matches_type(bad, "string", "date"), bad
    assert matches_type("anything", "string", None)
    assert not matches_type("x", "object")


def golden_files():
    return sorted(GOLDEN.glob("*.json"))


@pytest.mark.parametrize("path", golden_files(), ids=lambda p: p.stem)
def test_tier_a_golden_schemas_compile(path):
    gold = json.loads(path.read_text())
    c = compile_schema(gold["schema"])
    assert {x.path for x in c.leaves} == set(gold["fields"]) | set(gold["absent"])
    assert c.size.leaf_fields == len(c.leaves) <= MAX_LEAF_FIELDS


def test_tier_a_is_complete():
    assert len(golden_files()) == 89


def test_deep_nesting_never_raises_recursion_error():
    n = 1000
    defs = {f"D{i}": {"$ref": f"#/$defs/D{i + 1}"} for i in range(n)}
    defs[f"D{n}"] = s()
    with pytest.raises(SchemaError):
        compile_schema({**obj({"a": {"$ref": "#/$defs/D0"}}), "$defs": defs})

    def nested(depth):
        value: list = []
        for _ in range(depth):
            value = [value]
        return obj({"a": s(examples=value)})

    for depth in range(400, 521, 10):
        try:
            compile_schema(nested(depth))
        except SchemaError:
            pass
    assert compile_schema(nested(50)).leaves[0].examples is not None


# --- x-lexer-studio-sum (M4 plan, D7) -----------------------------------------------------------------------------------


def with_sum(value, leaf_schema=None, amount=None):
    return {
        "type": "object",
        "properties": {
            "total": {**(leaf_schema or {"type": "number"}), "x-lexer-studio-sum": value},
            "rows": {"type": "array", "items": {"type": "object", "properties": {
                "amount": amount or {"type": "number"}, "name": s(),
            }}},
        },
    }


def test_a_sum_names_a_number_leaf_of_a_list_and_is_kept_in_the_normalized_schema():
    c = compile_schema(with_sum("rows[].amount"))
    assert leaf(c, "total").sum_of == "rows[].amount"
    assert c.normalized["properties"]["total"] == {"type": "number", "x-lexer-studio-sum": "rows[].amount"}
    other = with_sum("rows[].amount")
    del other["properties"]["total"]["x-lexer-studio-sum"]
    assert compile_schema(other).schema_hash != c.schema_hash
    assert compile_schema(other).leaves[0].sum_of is None
    nullable = compile_schema(with_sum("rows[].amount", {"type": ["integer", "null"]}))
    assert leaf(nullable, "total").sum_of == "rows[].amount"


@pytest.mark.parametrize("value", [5, None, ["rows[].amount"], "rows[].missing", "total", "rows[].name", "rows",
                                   "rows[]", "amount"])
def test_a_sum_must_name_a_number_leaf_of_a_list(value):
    err = rejected(with_sum(value))
    assert keys(err) == {("/properties/total", "x-lexer-studio-sum")} and err.code == "invalid_schema"


def test_a_sum_names_an_integer_leaf_but_not_a_string_one():
    ok = compile_schema(with_sum("rows[].amount", amount={"type": "integer"}))
    assert leaf(ok, "total").sum_of == "rows[].amount"
    assert "not a number or integer" in rejected(with_sum("rows[].name")).issues[0].message


@pytest.mark.parametrize("leaf_schema", [s(), {"type": "boolean"}, {"type": "object", "properties": {"a": s()}}])
def test_a_sum_is_only_allowed_on_a_number_or_integer_leaf(leaf_schema):
    err = rejected(with_sum("rows[].amount", leaf_schema))
    assert keys(err) == {("/properties/total", "x-lexer-studio-sum")} and "number or integer" in err.issues[0].message


def test_a_sum_inside_a_list_item_is_refused():
    schema = {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {
        "amount": {"type": "number"}, "part": {"type": "number", "x-lexer-studio-sum": "rows[].amount"},
    }}}}}
    err = rejected(schema)
    assert keys(err) == {("/properties/rows/items/properties/part", "x-lexer-studio-sum")}
    assert "inside a list item" in err.issues[0].message


def test_a_schema_saved_before_the_rename_reads_the_same():
    new = {"type": "object", "properties": {
        "total": {"type": "number", "x-lexer-studio-sum": "rows[].amount"},
        "currency": {"type": "string", "x-lexer-studio-infer": "from the symbol"},
        "rows": {"type": "array", "items": {"type": "object", "properties": {"amount": {"type": "number"}}}},
    }}
    old = json.loads(json.dumps(new).replace("x-lexer-studio-", "x-docintel-"))
    assert old != new and compile_schema(old).normalized == compile_schema(new).normalized
    assert compile_schema(old).schema_hash == compile_schema(new).schema_hash == (  # as computed before the rename
        "sha256:8bb284e248ee110cbeb358a9e943c9038571584af3641accf6c1640e08f7e4a9")


# --- x-lexer-studio-infer -------------------------------------------------------------------------------------------------


def with_infer(hint, leaf_schema=None):
    return {"type": "object", "properties": {
        "currency": {**(leaf_schema or {"type": ["string", "null"]}), "x-lexer-studio-infer": hint},
        "rows": {"type": "array", "items": {"type": "object", "properties": {"name": s()}}},
    }}


def test_an_inference_hint_is_kept_on_the_leaf_and_in_the_normalized_schema():
    c = compile_schema(with_infer("  from the currency symbol and the issuer's country "))
    assert leaf(c, "currency").infer == "from the currency symbol and the issuer's country"
    assert c.normalized["properties"]["currency"]["x-lexer-studio-infer"] == leaf(c, "currency").infer
    plain = with_infer("x")
    del plain["properties"]["currency"]["x-lexer-studio-infer"]
    assert compile_schema(plain).schema_hash != c.schema_hash and leaf(compile_schema(plain), "currency").infer is None
    for scalar in ({"type": "number"}, {"type": "boolean"}, {"type": "string", "format": "date"}):
        assert leaf(compile_schema(with_infer("from the text", scalar)), "currency").infer == "from the text"


@pytest.mark.parametrize("hint", [None, "", "   ", 5, ["a"], "x" * (schema_mod.MAX_INFER_CHARACTERS + 1)])
def test_an_inference_hint_is_a_short_non_empty_string(hint):
    err = rejected(with_infer(hint))
    assert keys(err) == {("/properties/currency", "x-lexer-studio-infer")} and err.code == "invalid_schema"


@pytest.mark.parametrize("leaf_schema", [{"type": "object", "properties": {"a": s()}}, {"type": "array", "items": s()}])
def test_an_inference_hint_is_only_allowed_on_a_scalar_field(leaf_schema):
    err = rejected(with_infer("from the text", leaf_schema))
    assert keys(err) == {("/properties/currency", "x-lexer-studio-infer")} and "only allowed on" in err.issues[0].message


def test_an_inference_hint_inside_a_list_item_is_refused():
    schema = {"type": "object", "properties": {"rows": {"type": "array", "items": {"type": "object", "properties": {
        "unit": {"type": "string", "x-lexer-studio-infer": "from the column header"},
    }}}}}
    err = rejected(schema)
    assert keys(err) == {("/properties/rows/items/properties/unit", "x-lexer-studio-infer")}
    assert "inside a list item" in err.issues[0].message
