"""Groups and reply schemas (M3 Phase 3b). No database or models."""

import copy
import json
from pathlib import Path

import pytest

from lexer_studio.extract.groups import (
    DATE_PATTERN,
    GROUP_SIZE,
    MAX_EVIDENCE,
    MAX_QUOTE,
    group_leaves,
    reply_schema,
)
from lexer_studio.extract.schema import compile_schema

GOLDEN = Path(__file__).parent / "fixtures" / "extract_golden"


def scalars(prefix, n):
    return {f"{prefix}{i}": {"type": "string"} for i in range(n)}


def obj(properties):
    return {"type": "object", "properties": properties}


def paths(groups):
    return [[leaf.path for leaf in g] for g in groups]


def compiled_of(properties):
    return compile_schema(obj(properties))


def one(leaf_schema, ids=("b1", "b2")):
    c = compiled_of({"f": leaf_schema})
    return c, reply_schema(c.leaves, ids)


def test_group_packing():
    assert paths(group_leaves(compiled_of(scalars("a", 8)))) == [[f"a{i}" for i in range(8)]]
    nine = paths(group_leaves(compiled_of(scalars("a", 9))))
    assert [len(g) for g in nine] == [8, 1]
    assert GROUP_SIZE == 8


def test_small_objects_share_a_group_and_a_misfit_starts_the_next():
    c = compiled_of({"a": obj(scalars("x", 3)), "b": obj(scalars("y", 3)), "c": obj(scalars("z", 3))})
    assert paths(group_leaves(c)) == [
        ["a.x0", "a.x1", "a.x2", "b.y0", "b.y1", "b.y2"],
        ["c.z0", "c.z1", "c.z2"],
    ]


def test_object_of_exactly_size_leaves():
    c = compiled_of({"s": {"type": "string"}, "o": obj(scalars("x", 8)), "t": {"type": "string"}})
    assert paths(group_leaves(c)) == [["s"], [f"o.x{i}" for i in range(8)], ["t"]]


def test_oversized_object_makes_its_own_runs_and_next_unit_starts_fresh():
    c = compiled_of({"s": {"type": "string"}, "big": obj(scalars("x", 11)), "t": {"type": "string"},
                     "u": {"type": "string"}})
    assert paths(group_leaves(c)) == [
        ["s"],
        [f"big.x{i}" for i in range(8)],
        ["big.x8", "big.x9", "big.x10"],
        ["t", "u"],
    ]


def test_nested_objects_count_all_their_leaves():
    inner = obj(scalars("i", 3))
    c = compiled_of({"o": obj({"a": {"type": "string"}, "in": inner, "b": {"type": "string"}}),
                     "p": obj(scalars("p", 4))})
    assert paths(group_leaves(c)) == [["o.a", "o.in.i0", "o.in.i1", "o.in.i2", "o.b"], ["p.p0", "p.p1", "p.p2", "p.p3"]]
    assert paths(group_leaves(c, size=4)) == [
        ["o.a", "o.in.i0", "o.in.i1", "o.in.i2"], ["o.b"], ["p.p0", "p.p1", "p.p2", "p.p3"]]


def test_custom_size():
    c = compiled_of(scalars("a", 5))
    assert [len(g) for g in group_leaves(c, size=2)] == [2, 2, 1]
    assert [len(g) for g in group_leaves(c, size=1)] == [1] * 5
    assert [len(g) for g in group_leaves(c, size=100)] == [5]


@pytest.mark.parametrize("size", [0, -1])
def test_size_below_one_is_rejected(size):
    with pytest.raises(ValueError):
        group_leaves(compiled_of(scalars("a", 2)), size=size)


def test_tier_a_invoice_groups():
    gold = json.loads((GOLDEN / "invoice_classic_s1.json").read_text())
    groups = paths(group_leaves(compile_schema(gold["schema"])))
    assert groups == [
        ["invoice_number", "invoice_date", "due_date", "purchase_order_number", "payment_terms_days",
         "seller.name", "seller.abn", "seller.address"],
        ["buyer.name", "buyer.address", "buyer.phone", "currency", "payment_method", "subtotal", "discount",
         "gst_rate"],
        ["gst_amount", "total"],
    ]


@pytest.mark.parametrize("path", sorted(GOLDEN.glob("*.json")), ids=lambda p: p.stem)
def test_tier_a_groups_cover_every_leaf_once_in_order(path):
    c = compile_schema(json.loads(path.read_text())["schema"])
    groups = group_leaves(c)
    assert [leaf for g in groups for leaf in g] == list(c.leaves)
    assert all(g for g in groups)
    for g in groups:
        if len(g) > GROUP_SIZE:
            raise AssertionError(f"group of {len(g)} in {path.stem}")


def test_reply_schema_shape():
    c = compiled_of({"name": {"type": "string"}, "n": {"type": "number"}})
    ids = ["p1-b1", "p1-b2"]
    got = reply_schema(c.leaves, ids)
    evidence = {
        "type": "array",
        "maxItems": 3,
        "items": {
            "type": "object",
            "properties": {
                "block": {"type": "string", "enum": ["p1-b1", "p1-b2"]},
                "quote": {"type": "string", "maxLength": 200},
            },
            "required": ["block", "quote"],
            "additionalProperties": False,
        },
    }

    def field(value):
        return {"type": "object", "properties": {"evidence": evidence, "value": value},
                "required": ["evidence", "value"], "additionalProperties": False}

    assert got == {
        "type": "object",
        "properties": {
            "name": field({"anyOf": [{"type": "string"}, {"type": "null"}]}),
            "n": field({"anyOf": [{"type": "number"}, {"type": "null"}]}),
        },
        "required": ["name", "n"],
        "additionalProperties": False,
    }
    assert (MAX_EVIDENCE, MAX_QUOTE) == (3, 200)


@pytest.mark.parametrize("type_name", ["string", "number", "integer", "boolean"])
def test_reply_value_per_type(type_name):
    _, got = one({"type": type_name})
    assert got["properties"]["f"]["properties"]["value"] == {"anyOf": [{"type": type_name}, {"type": "null"}]}


def test_reply_value_for_date():
    _, got = one({"type": "string", "format": "date"})
    assert got["properties"]["f"]["properties"]["value"] == {
        "anyOf": [{"type": "string", "pattern": DATE_PATTERN}, {"type": "null"}]}
    assert DATE_PATTERN == r"^\d{4}-\d{2}-\d{2}$"


def test_reply_value_for_enums():
    _, got = one({"type": "string", "enum": ["a", "b"]})
    assert got["properties"]["f"]["properties"]["value"] == {
        "anyOf": [{"type": "string", "enum": ["a", "b"]}, {"type": "null"}]}
    _, got = one({"type": "integer", "enum": [1, 2]})
    assert got["properties"]["f"]["properties"]["value"] == {
        "anyOf": [{"type": "integer", "enum": [1, 2]}, {"type": "null"}]}


@pytest.mark.parametrize("nullable", [
    {"type": ["string", "null"], "enum": ["a", "b", None]},
    {"anyOf": [{"type": "string", "enum": ["a", "b"]}, {"type": "null"}]},
])
def test_nullable_enum_has_no_duplicate_null(nullable):
    c, got = one(nullable)
    assert c.leaves[0].enum == ("a", "b", None)
    assert got["properties"]["f"]["properties"]["value"] == {
        "anyOf": [{"type": "string", "enum": ["a", "b"]}, {"type": "null"}]}


def test_reply_schema_keeps_order_and_requires_every_field():
    c = compiled_of({"z": {"type": "string"}, "a": obj({"m": {"type": "integer"}, "b": {"type": "boolean"}})})
    group = (c.leaves[2], c.leaves[0])
    got = reply_schema(group, ["x"])
    assert list(got["properties"]) == ["a.b", "z"] == got["required"]
    for fld in got["properties"].values():
        assert list(fld["properties"]) == ["evidence", "value"]
        assert fld["required"] == ["evidence", "value"]
        assert fld["additionalProperties"] is False
    assert got["additionalProperties"] is False


def test_reply_schema_leaves_the_result_contract_alone():
    c = compiled_of({"f": {"type": "string"}})
    assert c.leaves[0].nullable is False and c.leaves[0].required is True
    reply_schema(c.leaves, ["x"])
    assert c.leaves[0].nullable is False and c.leaves[0].required is True


@pytest.mark.parametrize("ids", [[], ["a", "a"], ["a", ""], ["a", 1], [None]])
def test_reply_schema_rejects_bad_ids(ids):
    c = compiled_of({"f": {"type": "string"}})
    with pytest.raises(ValueError):
        reply_schema(c.leaves, ids)


def test_reply_schema_rejects_an_empty_group():
    with pytest.raises(ValueError):
        reply_schema((), ["a"])


def test_compiled_schema_is_unchanged():
    c = compile_schema({"type": "object", "properties": {
        "a": {"type": "string", "enum": ["x", "y"]}, "d": {"type": ["string", "null"], "format": "date"},
        "o": obj(scalars("k", 10))}})
    normalized, leaves, root, submitted = (copy.deepcopy(x) for x in (c.normalized, c.leaves, c.root, c.submitted))
    ids = ["i1"]
    for group in group_leaves(c):
        reply_schema(group, ids)
    assert (c.normalized, c.leaves, c.root, c.submitted) == (normalized, leaves, root, submitted)


def test_lists_are_not_scalar_groups():
    c = compile_schema(obj({
        "a": {"type": "string"},
        "rows": {"type": "array", "items": obj({"x": {"type": "string"}, "y": {"type": "number"}})},
        "box": obj({"b": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}}),
    }))
    assert paths(group_leaves(c)) == [["a", "box.b"]]
    only = compile_schema(obj({"rows": {"type": "array", "items": {"type": "string"}}}))
    assert group_leaves(only) == []
