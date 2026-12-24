"""Result assembly and validation (M3 Phase 3b). No database or models."""

import copy

import pytest

from lexer_studio.extract.result import (
    INVALID_VALUE,
    MISSING_REQUIRED_VALUE,
    UNEXPECTED_KEY,
    assemble_result,
    validate_result,
)
from lexer_studio.extract.schema import compile_schema


def obj(properties, required=None, **extra):
    out = {"type": "object", "properties": properties, **extra}
    if required is not None:
        out["required"] = required
    return out


def verified(value):
    return {"value": value, "status": "verified", "evidence": [{"block_id": "b1", "quote": "q"}]}


def triples(issues):
    return [(i.path, i.keyword, i.code) for i in issues]


# The four leaf cases: req/non-null "rn", req/nullable "rl", opt/non-null "on", opt/nullable "ol".
MATRIX = compile_schema(obj({
    "rn": {"type": "string"},
    "rl": {"type": ["string", "null"]},
    "on": {"type": "string"},
    "ol": {"type": ["string", "null"]},
}, required=["rn", "rl"]))


def test_required_nullable_matrix():
    got = assemble_result(MATRIX, {k: verified(k.upper()) for k in ("rn", "rl", "on", "ol")})
    assert got == {"rn": "RN", "rl": "RL", "on": "ON", "ol": "OL"}
    assert validate_result(MATRIX, got) == []

    got = assemble_result(MATRIX, {})
    assert got == {"rn": None, "rl": None, "ol": None}
    assert list(got) == ["rn", "rl", "ol"]
    assert "on" not in got
    assert triples(validate_result(MATRIX, got)) == [("/rn", "type", MISSING_REQUIRED_VALUE)]


@pytest.mark.parametrize("record", [
    {"value": "x", "status": "unverified"},
    {"value": "x", "status": "not_found"},
    {"value": "x", "status": "error"},
    {"value": None, "status": "verified"},
    {"status": "verified"},
    None,
])
def test_anything_but_a_verified_value_counts_as_no_value(record):
    fields = {} if record is None else {"rn": record, "rl": record, "on": record, "ol": record}
    assert assemble_result(MATRIX, fields) == {"rn": None, "rl": None, "ol": None}


def test_missing_record_counts_as_no_value():
    assert assemble_result(MATRIX, {"rn": verified("a")}) == {"rn": "a", "rl": None, "ol": None}


@pytest.mark.parametrize("value", [0, 0.0, False, ""])
def test_falsy_verified_values_survive(value):
    c = compile_schema(obj({"f": {"type": ["string", "null"]}}, required=[]))
    assert assemble_result(c, {"f": verified(value)}) == {"f": value}
    c = compile_schema(obj({"f": {"type": "string"}}, required=[]))
    assert assemble_result(c, {"f": verified(value)}) == {"f": value}


def test_falsy_values_in_a_nested_optional_object():
    c = compile_schema(obj({"o": obj({"n": {"type": "integer"}, "b": {"type": "boolean"}}, required=[])},
                           required=[]))
    assert assemble_result(c, {"o.n": verified(0), "o.b": verified(False)}) == {"o": {"n": 0, "b": False}}


def nested(parent_type="object", required_parent=False):
    return compile_schema(obj({
        "id": {"type": "string"},
        "o": obj({"a": {"type": "string"}, "b": {"type": ["string", "null"]}, "c": {"type": "string"}},
                 required=["a", "b"]) | {"type": parent_type},
    }, required=["id", "o"] if required_parent else ["id"]))


def test_nested_optional_parent():
    c = nested()
    assert assemble_result(c, {"id": verified("1")}) == {"id": "1"}
    assert validate_result(c, assemble_result(c, {"id": verified("1")})) == []

    got = assemble_result(c, {"id": verified("1"), "o.b": verified("B")})
    assert got == {"id": "1", "o": {"a": None, "b": "B"}}
    assert triples(validate_result(c, got)) == [("/o/a", "type", MISSING_REQUIRED_VALUE)]


def test_nested_nullable_parent_is_null_without_issues():
    c = nested(parent_type=["object", "null"])
    got = assemble_result(c, {"id": verified("1")})
    assert got == {"id": "1", "o": None}
    assert validate_result(c, got) == []
    got = assemble_result(c, {"id": verified("1"), "o.a": verified("A")})
    assert got == {"id": "1", "o": {"a": "A", "b": None}}
    assert validate_result(c, got) == []


def test_nullable_object_via_any_of():
    c = compile_schema(obj({"o": {"anyOf": [obj({"a": {"type": "string"}}), {"type": "null"}]}}))
    assert assemble_result(c, {}) == {"o": None}
    assert validate_result(c, {"o": None}) == []
    assert triples(validate_result(c, {"o": {}})) == [("/o/a", "required", MISSING_REQUIRED_VALUE)]


def test_required_non_nullable_object_is_assembled_without_verified_values():
    c = nested(required_parent=True)
    got = assemble_result(c, {"id": verified("1")})
    assert got == {"id": "1", "o": {"a": None, "b": None}}
    assert triples(validate_result(c, got)) == [("/o/a", "type", MISSING_REQUIRED_VALUE)]


def test_required_nullable_object_without_values_is_null():
    c = compile_schema(obj({"o": obj({"a": {"type": "string"}}) | {"type": ["object", "null"]}}))
    assert assemble_result(c, {}) == {"o": None}


def test_optional_nullable_object_without_values_is_null_not_omitted():
    c = compile_schema(obj({"o": obj({"a": {"type": "string"}}) | {"type": ["object", "null"]}}, required=[]))
    assert assemble_result(c, {}) == {"o": None}


def test_root_is_always_assembled():
    c = compile_schema(obj({"a": {"type": "string"}}, required=[]))
    assert assemble_result(c, {}) == {}
    assert validate_result(c, {}) == []


def test_nullable_enum_leaf():
    for enum_schema in ({"type": ["string", "null"], "enum": ["a", None]},
                        {"anyOf": [{"type": "string", "enum": ["a"]}, {"type": "null"}]}):
        c = compile_schema(obj({"e": enum_schema}))
        assert assemble_result(c, {}) == {"e": None}
        assert validate_result(c, {"e": None}) == []
        assert validate_result(c, {"e": "a"}) == []
        assert triples(validate_result(c, {"e": "b"})) == [("/e", "enum", INVALID_VALUE)]


def test_missing_required_default():
    c = compile_schema(obj({"s": {"type": "string", "default": "fallback"}, "n": {"type": "integer", "default": 7}}))
    got = assemble_result(c, {})
    assert got == {"s": None, "n": None}
    assert triples(validate_result(c, got)) == [
        ("/s", "type", MISSING_REQUIRED_VALUE), ("/n", "type", MISSING_REQUIRED_VALUE)]


def test_defaults_never_fill_evidence():
    c = compile_schema(obj({
        "a": {"type": "string", "default": "d"},
        "b": {"type": "boolean", "default": False},
        "o": obj({"x": {"type": "integer", "default": 3}}, required=[]) | {"default": {"x": 3}},
    }, required=["a"]))
    fields = {"a": {"value": None, "status": "not_found", "evidence": []},
              "b": {"value": None, "status": "unverified", "evidence": [{"quote": "q"}]}}
    before = copy.deepcopy(fields)
    got = assemble_result(c, fields)
    assert got == {"a": None}
    assert fields == before
    assert "d" not in str(got) and 3 not in got.values()


def test_assemble_does_not_mutate_compiled_schema():
    c = nested()
    before = (copy.deepcopy(c.normalized), copy.deepcopy(c.leaves), copy.deepcopy(c.root))
    assemble_result(c, {"id": verified("1")})
    validate_result(c, {"id": "1", "zzz": 1})
    assert (c.normalized, c.leaves, c.root) == before


def test_assembled_result_is_in_property_order():
    c = compile_schema(obj({"z": {"type": "string"}, "a": {"type": "string"}, "m": {"type": "string"}}))
    assert list(assemble_result(c, {"m": verified("1"), "z": verified("2"), "a": verified("3")})) == ["z", "a", "m"]


# validate_result on hand-built results

V = compile_schema(obj({
    "d": {"type": "string", "format": "date"},
    "n": {"type": "number"},
    "i": {"type": "integer"},
    "b": {"type": "boolean"},
    "e": {"type": "string", "enum": ["x", "y"]},
    "o": obj({"k": {"type": "string"}}),
}))
GOOD = {"d": "2024-02-29", "n": 1.5, "i": 3, "b": True, "e": "x", "o": {"k": "v"}}


def with_(**kw):
    return {**GOOD, **kw}


def test_good_result_is_valid():
    assert validate_result(V, GOOD) == []


@pytest.mark.parametrize("value", ["2024-02-30", "2024-2-3", "20240203", "2023-02-29", ""])
def test_invalid_dates_are_format_issues(value):
    assert triples(validate_result(V, with_(d=value))) == [("/d", "format", INVALID_VALUE)]


def test_non_string_date_is_a_type_issue():
    assert triples(validate_result(V, with_(d=20240203))) == [("/d", "type", INVALID_VALUE)]


def test_wrong_types():
    assert triples(validate_result(V, with_(n=True))) == [("/n", "type", INVALID_VALUE)]
    assert triples(validate_result(V, with_(i="1"))) == [("/i", "type", INVALID_VALUE)]
    assert triples(validate_result(V, with_(i=1.5))) == [("/i", "type", INVALID_VALUE)]
    assert triples(validate_result(V, with_(b=1))) == [("/b", "type", INVALID_VALUE)]
    assert validate_result(V, with_(i=2.0, n=4)) == []


def test_enum_miss():
    assert triples(validate_result(V, with_(e="z"))) == [("/e", "enum", INVALID_VALUE)]


def test_enum_does_not_confuse_booleans_and_numbers():
    c = compile_schema(obj({"e": {"type": "integer", "enum": [0, 1]}}))
    assert triples(validate_result(c, {"e": True})) == [("/e", "type", INVALID_VALUE)]
    assert validate_result(c, {"e": 1}) == []


def test_unexpected_key():
    assert triples(validate_result(V, with_(extra=1))) == [("/extra", "additionalProperties", UNEXPECTED_KEY)]
    got = with_(o={"k": "v", "w": 1})
    assert triples(validate_result(V, got)) == [("/o/w", "additionalProperties", UNEXPECTED_KEY)]


def test_non_dict_root_and_object():
    assert triples(validate_result(V, [])) == [("", "type", INVALID_VALUE)]
    assert triples(validate_result(V, "x")) == [("", "type", INVALID_VALUE)]
    assert triples(validate_result(V, None)) == [("", "type", MISSING_REQUIRED_VALUE)]
    assert triples(validate_result(V, with_(o=[1]))) == [("/o", "type", INVALID_VALUE)]
    assert triples(validate_result(V, with_(o="k"))) == [("/o", "type", INVALID_VALUE)]


def test_absent_required_key():
    got = dict(GOOD)
    del got["n"]
    assert triples(validate_result(V, got)) == [("/n", "required", MISSING_REQUIRED_VALUE)]


def test_null_in_optional_non_nullable_key_is_invalid():
    c = compile_schema(obj({"a": {"type": "string"}}, required=[]))
    assert triples(validate_result(c, {"a": None})) == [("/a", "type", INVALID_VALUE)]
    assert validate_result(c, {}) == []


def test_null_in_required_non_nullable_key_is_missing():
    assert triples(validate_result(V, with_(n=None))) == [("/n", "type", MISSING_REQUIRED_VALUE)]


def test_absent_or_null_object_is_not_descended_into():
    c = compile_schema(obj({"o": obj({"k": {"type": "string"}}) | {"type": ["object", "null"]}}, required=[]))
    assert validate_result(c, {}) == []
    assert validate_result(c, {"o": None}) == []
    assert triples(validate_result(c, {"o": {}})) == [("/o/k", "required", MISSING_REQUIRED_VALUE)]


def test_pointer_escaping():
    c = compile_schema(obj({"a/b": {"type": "string"}, "c~d": obj({"e/f~": {"type": "integer"}})}))
    got = validate_result(c, {"a/b": 1, "c~d": {"e/f~": "x"}, "x~/y": 0})
    assert triples(got) == [
        ("/a~1b", "type", INVALID_VALUE),
        ("/c~0d/e~1f~0", "type", INVALID_VALUE),
        ("/x~0~1y", "additionalProperties", UNEXPECTED_KEY),
    ]
    assert triples(validate_result(c, {"c~d": {}})) == [
        ("/a~1b", "required", MISSING_REQUIRED_VALUE), ("/c~0d/e~1f~0", "required", MISSING_REQUIRED_VALUE)]


def test_issue_order_is_tree_order_then_unexpected_keys():
    got = {"zz": 1, "o": {"yy": 1, "k": 5}, "e": "q", "d": "bad", "aa": 2}
    assert triples(validate_result(V, got)) == [
        ("/d", "format", INVALID_VALUE),
        ("/n", "required", MISSING_REQUIRED_VALUE),
        ("/i", "required", MISSING_REQUIRED_VALUE),
        ("/b", "required", MISSING_REQUIRED_VALUE),
        ("/e", "enum", INVALID_VALUE),
        ("/o/k", "type", INVALID_VALUE),
        ("/o/yy", "additionalProperties", UNEXPECTED_KEY),
        ("/zz", "additionalProperties", UNEXPECTED_KEY),
        ("/aa", "additionalProperties", UNEXPECTED_KEY),
    ]


def test_messages_do_not_quote_values():
    got = validate_result(V, with_(d="SECRET-DATE", e="SECRET-ENUM", n="SECRET-NUM"))
    assert got and not any("SECRET" in i.message for i in got)


def test_agrees_with_a_standard_validator():
    jsonschema = pytest.importorskip("jsonschema")
    schemas = [
        V,
        MATRIX,
        nested(),
        nested(parent_type=["object", "null"], required_parent=True),
        compile_schema(obj({"e": {"anyOf": [{"type": "string", "enum": ["a"]}, {"type": "null"}]},
                            "o": {"anyOf": [obj({"a": {"type": "integer"}}), {"type": "null"}]}}, required=["e"])),
    ]
    values = [None, 0, 1, 1.0, 1.5, True, False, "", "a", "x", [], {}, {"k": "v"}, {"k": 1}, {"a": 1}, {"a": "s"}]
    checked = 0
    for compiled in schemas:
        validator = jsonschema.Draft202012Validator(compiled.normalized)
        results = [{}, GOOD, *[dict.fromkeys(["x"], v) for v in values], *values]
        names = [c.segments[0] for c in compiled.root.children]
        for name in names:
            for v in values:
                results.append({name: v})
                results.append({**{n: "x" for n in names}, name: v})
                results.append({"id": "1", name: v})
        results.append({"extra": 1})
        results.append({"e": "a", "o": None})
        results.append({"e": "a", "o": {}})
        results.append({"e": "a", "o": {"a": 2}})
        for r in results:
            issues = validate_result(compiled, r)
            if any(i.keyword == "format" for i in issues):
                continue
            assert (issues == []) == validator.is_valid(r), (compiled.normalized, r, issues)
            checked += 1
    assert checked > 500


ROWS = compile_schema(obj({
    "rows": {"type": ["array", "null"], "items": obj({"amount": {"type": "number"}, "note": {"type": "string"}},
                                                      ["amount"])},
    "tags": {"type": "array", "items": {"type": "string"}},
}, required=["tags"]))


def test_arrays_in_validate_result():
    assert validate_result(ROWS, {"rows": [{"amount": 1, "note": "a"}, {"amount": 2.5}], "tags": ["x", "y"]}) == []
    assert validate_result(ROWS, {"rows": [], "tags": []}) == []  # an empty list is valid
    assert validate_result(ROWS, {"rows": None, "tags": []}) == []  # a nullable list may be null
    assert triples(validate_result(ROWS, {"rows": {}, "tags": []})) == [("/rows", "type", INVALID_VALUE)]
    assert triples(validate_result(ROWS, {"rows": [], "tags": None})) == [("/tags", "type", MISSING_REQUIRED_VALUE)]
    assert triples(validate_result(ROWS, {"rows": [], "tags": "x"})) == [("/tags", "type", INVALID_VALUE)]
    got = validate_result(ROWS, {"rows": [{"amount": 1}, {"amount": 1}, {"amount": 1}, {"amount": "9"}], "tags": []})
    assert triples(got) == [("/rows/3/amount", "type", INVALID_VALUE)]
    got = validate_result(ROWS, {"rows": [{"amount": 1, "extra": 2}], "tags": []})
    assert triples(got) == [("/rows/0/extra", "additionalProperties", "unexpected_key")]
    got = validate_result(ROWS, {"rows": [{"note": "n"}], "tags": []})
    assert triples(got) == [("/rows/0/amount", "required", MISSING_REQUIRED_VALUE)]
    got = validate_result(ROWS, {"rows": [None], "tags": []})
    assert triples(got) == [("/rows/0", "type", MISSING_REQUIRED_VALUE)]
    got = validate_result(ROWS, {"rows": [], "tags": ["a", 2, "c"]})
    assert triples(got) == [("/tags/1", "type", INVALID_VALUE)]


# --- lists (M4 plan, D2) --------------------------------------------------------------------------------------------

LISTED = compile_schema(obj({
    "rows": {
        "type": "array",
        "items": obj({
            "name": {"type": "string"},
            "qty": {"type": ["integer", "null"]},
            "unit": obj({"code": {"type": "string"}}, required=[]),
        }, required=["name", "qty"]),
    },
    "tags": {"type": "array", "items": {"type": "string"}},
}))


def counts(rows=0, tags=0, rows_error=None):
    return {"rows": {"items": rows, "error": rows_error}, "tags": {"items": tags, "error": None}}


def test_a_list_assembles_item_by_item_from_the_records_at_concrete_paths():
    fields = {
        "rows[0].name": verified("A"), "rows[0].qty": verified(2), "rows[0].unit.code": verified("kg"),
        "rows[1].name": verified("B"),
        "tags[0]": verified("x"), "tags[1]": {"value": "y", "status": "unverified"}, "tags[2]": verified("z"),
    }
    got = assemble_result(LISTED, fields, counts(rows=2, tags=3))
    assert got == {
        "rows": [{"name": "A", "qty": 2, "unit": {"code": "kg"}}, {"name": "B", "qty": None}],
        "tags": ["x", None, "z"],
    }
    assert triples(validate_result(LISTED, got)) == [("/tags/1", "type", MISSING_REQUIRED_VALUE)]


def test_an_item_object_is_always_there_even_with_nothing_verified():
    got = assemble_result(LISTED, {}, counts(rows=2))
    assert got["rows"] == [{"name": None, "qty": None}, {"name": None, "qty": None}]  # the optional unit is omitted


def test_a_list_with_no_items_or_an_error_is_empty():
    assert assemble_result(LISTED, {}) == {"rows": [], "tags": []}
    assert assemble_result(LISTED, {}, counts()) == {"rows": [], "tags": []}
    fields = {"rows[0].name": verified("A")}
    assert assemble_result(LISTED, fields, counts(rows=1, rows_error={"code": "invalid_reply"}))["rows"] == []


def test_a_list_counts_as_verified_content_when_any_item_value_is():
    schema = compile_schema(obj({
        "box": {"type": ["object", "null"], "properties": {"tags": {"type": "array", "items": {"type": "string"}}}},
        "keep": obj({"tags": {"type": "array", "items": {"type": "string"}}}, required=[]),
    }, required=["box"]))
    none = assemble_result(schema, {"box.tags[0]": {"value": "x", "status": "unverified"}},
                           {"box.tags": {"items": 1, "error": None}, "keep.tags": {"items": 0, "error": None}})
    assert none == {"box": None}  # nothing verified: M3's rules for the enclosing objects
    some = assemble_result(schema, {"box.tags[0]": verified("x")},
                           {"box.tags": {"items": 1, "error": None}, "keep.tags": {"items": 0, "error": None}})
    assert some == {"box": {"tags": ["x"]}}


# --- lists inside list items (M4 plan, D11) ---------------------------------------------------------------------------

NESTED = compile_schema(obj({
    "providers": {
        "type": "array",
        "items": obj({
            "name": {"type": "string"},
            "specialties": {"type": "array", "items": {"type": "string"}},
            "visits": {"type": "array", "items": obj({"day": {"type": "string"}, "fee": {"type": ["number", "null"]}})},
        }),
    },
}))


def test_an_inner_list_nests_in_its_item_and_is_empty_when_the_parent_has_none():
    fields = {
        "providers[0].name": verified("Dr Ada"), "providers[0].specialties[0]": verified("Cardiology"),
        "providers[0].specialties[1]": verified("Internal Medicine"),
        "providers[0].visits[0].day": verified("Mon"), "providers[0].visits[0].fee": verified(40),
        "providers[1].name": verified("Dr Ben"),
        "providers[2].name": verified("Dr Cy"), "providers[2].specialties[0]": verified("Neurology"),
        "providers[2].visits[0].day": verified("Tue"),
        "providers[2].visits[0].fee": {"value": None, "status": "not_found"},
        "providers[2].visits[1].day": verified("Wed"), "providers[2].visits[1].fee": verified(55.5),
    }
    got = assemble_result(NESTED, fields, {"providers": {"items": 3, "error": None}})
    assert got == {"providers": [
        {"name": "Dr Ada", "specialties": ["Cardiology", "Internal Medicine"], "visits": [{"day": "Mon", "fee": 40}]},
        {"name": "Dr Ben", "specialties": [], "visits": []},
        {"name": "Dr Cy", "specialties": ["Neurology"],
         "visits": [{"day": "Tue", "fee": None}, {"day": "Wed", "fee": 55.5}]},
    ]}
    assert validate_result(NESTED, got) == []


def test_an_unverified_inner_value_is_null_and_validation_reaches_the_inner_items():
    fields = {
        "providers[0].name": verified("Dr Ada"), "providers[0].specialties[0]": verified("Cardiology"),
        "providers[0].specialties[1]": {"value": "Surgery", "status": "unverified"},
        "providers[0].visits[0].day": {"value": "Mon", "status": "unverified"},
        "providers[0].visits[0].fee": verified(40),
    }
    got = assemble_result(NESTED, fields, {"providers": {"items": 1, "error": None}})
    assert got == {"providers": [
        {"name": "Dr Ada", "specialties": ["Cardiology", None], "visits": [{"day": None, "fee": 40}]},
    ]}
    assert triples(validate_result(NESTED, got)) == [
        ("/providers/0/specialties/1", "type", MISSING_REQUIRED_VALUE),
        ("/providers/0/visits/0/day", "type", MISSING_REQUIRED_VALUE),
    ]


def test_a_failed_outer_list_builds_no_inner_items_and_validation_checks_inner_shapes():
    fields = {"providers[0].name": verified("Dr Ada"), "providers[0].specialties[0]": verified("x")}
    assert assemble_result(NESTED, fields, {"providers": {"items": 1, "error": {"code": "invalid_reply"}}}) == {
        "providers": [],
    }
    bad = {"providers": [{"name": "A", "specialties": "x", "visits": [{"day": "d", "fee": 1, "extra": 2}]}]}
    assert triples(validate_result(NESTED, bad)) == [
        ("/providers/0/specialties", "type", INVALID_VALUE),
        ("/providers/0/visits/0/extra", "additionalProperties", UNEXPECTED_KEY),
    ]
    assert triples(validate_result(NESTED, {"providers": [{"name": "A", "visits": []}]})) == [
        ("/providers/0/specialties", "required", MISSING_REQUIRED_VALUE),
    ]
