"""Pack a compiled schema's leaves into model calls and build each call's reply schema (M3 plan, Phase 3b)."""

import json
from collections.abc import Sequence
from typing import Any

from lexer_studio.extract.schema import ArrayNode, CompiledSchema, LeafNode, ObjectNode

GROUP_SIZE = 8  # G: leaves per model call; measured against 4 and 16 (docs/m3-eval.md, "G")
MAX_EVIDENCE = 3  # evidence items per field in a reply
MAX_QUOTE = 200  # characters per evidence quote
DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


def _kind(leaf: LeafNode) -> str:
    if leaf.enum is not None:
        return "one of: " + ", ".join(_example(m) for m in leaf.enum if m is not None)
    if leaf.type == "string":
        return "date YYYY-MM-DD" if leaf.format == "date" else "text"
    return {"number": "number", "integer": "whole number", "boolean": "true or false"}[leaf.type]


def _example(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _leaves_under(node: ObjectNode | LeafNode | ArrayNode) -> list[LeafNode]:
    """The scalar leaves under a node; a list's leaves belong to the list, not to a group."""
    if isinstance(node, LeafNode):
        return [node]
    if isinstance(node, ArrayNode):
        return []
    return [leaf for child in node.children for leaf in _leaves_under(child)]


def group_leaves(compiled: CompiledSchema, size: int = GROUP_SIZE) -> list[tuple[LeafNode, ...]]:
    """Pack the root's units (a scalar, or a top-level object with all it holds) into groups of at most `size`."""
    if size < 1:
        raise ValueError("size must be at least 1")
    groups: list[tuple[LeafNode, ...]] = []
    current: list[LeafNode] = []
    for child in compiled.root.children:
        unit = _leaves_under(child)
        if len(unit) > size:
            if current:
                groups.append(tuple(current))
                current = []
            groups.extend(tuple(unit[i:i + size]) for i in range(0, len(unit), size))
        elif len(current) + len(unit) <= size:
            current.extend(unit)
        else:
            groups.append(tuple(current))
            current = list(unit)
    if current:
        groups.append(tuple(current))
    return groups


def _value_schema(leaf: LeafNode) -> dict:
    if leaf.enum is not None:
        concrete = {"type": leaf.type, "enum": [m for m in leaf.enum if m is not None]}
    elif leaf.format == "date":
        concrete = {"type": "string", "pattern": DATE_PATTERN}
    else:
        concrete = {"type": leaf.type}
    return {"anyOf": [concrete, {"type": "null"}]}


def reply_schema(group: Sequence[LeafNode], ids: Sequence[str]) -> dict:
    """The JSON Schema for one group's reply: per field, evidence first, then a value that may always be null."""
    if not group:
        raise ValueError("a group needs at least one leaf")
    if not ids or not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("ids must be a non-empty list of unique, non-empty strings")
    evidence = {
        "type": "array",
        "maxItems": MAX_EVIDENCE,
        "items": {
            "type": "object",
            "properties": {
                "block": {"type": "string", "enum": list(ids)},
                "quote": {"type": "string", "maxLength": MAX_QUOTE},
            },
            "required": ["block", "quote"],
            "additionalProperties": False,
        },
    }
    properties = {
        leaf.path: {
            "type": "object",
            "properties": {"evidence": evidence, "value": _value_schema(leaf)},
            "required": ["evidence", "value"],
            "additionalProperties": False,
        }
        for leaf in group
    }
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
