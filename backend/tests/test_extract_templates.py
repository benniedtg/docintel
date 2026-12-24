"""The Studio's schema templates and manual skeleton (web/lib/extract-templates.json) against the compiler."""

import json
from pathlib import Path

import pytest

from lexer_studio.extract.schema import MAX_LEAF_FIELDS, SchemaError, compile_schema

TEMPLATES = json.loads((Path(__file__).resolve().parents[2] / "web" / "lib" / "extract-templates.json").read_text())
CATEGORIES = {"Finance & Accounting", "Legal", "Insurance", "Healthcare"}

# Same JSON as MANUAL_SCHEMA_TEXT in web/lib/extractTemplates.ts.
MANUAL_SKELETON = {
    "additionalProperties": False,
    "properties": {"": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
    "required": [""],
    "type": "object",
}


def test_ids_are_unique():
    ids = [t["id"] for t in TEMPLATES]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("t", TEMPLATES, ids=[t["id"] for t in TEMPLATES])
def test_template_compiles_clean(t):
    assert t["category"] in CATEGORIES
    compiled = compile_schema(t["schema"])
    assert compiled.warnings == ()
    assert len(compiled.leaves) <= MAX_LEAF_FIELDS


def test_manual_skeleton_reports_the_empty_property_name():
    with pytest.raises(SchemaError) as e:
        compile_schema(MANUAL_SKELETON)
    assert any(i.message == "property names must be non-empty strings" for i in e.value.issues)
