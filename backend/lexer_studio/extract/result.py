"""Assemble the extraction `result` from verified values and validate any result against the schema (M3 Phase 3b)."""

import re
from dataclasses import replace
from typing import Any

from lexer_studio.extract.schema import (
    ITEM,
    ArrayNode,
    CompiledSchema,
    LeafNode,
    ObjectNode,
    SchemaIssue,
    matches_type,
)

MISSING_REQUIRED_VALUE = "missing_required_value"
INVALID_VALUE = "invalid_value"
UNEXPECTED_KEY = "unexpected_key"

_OMIT = object()


def _esc(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _verified(fields: dict[str, dict], leaf: LeafNode, path: str | None = None) -> bool:
    record = fields.get(leaf.path if path is None else path)
    return isinstance(record, dict) and record.get("status") == "verified" and record.get("value") is not None


def _at(path: str, template: str, index: int) -> str:
    """`path` with the first `[]` of the list at `template` replaced by `[index]`."""
    return path.replace(f"{template}{ITEM}", f"{template}[{index}]", 1)


def _count(fields: dict[str, dict], lists: dict[str, dict], array: ArrayNode) -> int:
    """How many items to build. A top-level list says in its record. A list inside an item (its path already has the
    parent's index) is counted from the fields: every item read writes all its leaves, null or not."""
    if "[" in array.path:
        pattern = re.compile(re.escape(array.path) + r"\[(\d+)\]")
        return len({m[1] for key in fields if (m := pattern.match(key))})
    record = lists.get(array.path)
    return record["items"] if isinstance(record, dict) and not record.get("error") else 0


def _has_verified(fields: dict[str, dict], lists: dict[str, dict], node: ObjectNode | LeafNode | ArrayNode) -> bool:
    if isinstance(node, LeafNode):
        return _verified(fields, node)
    if isinstance(node, ArrayNode):
        return any(_has_verified(fields, lists, _item_at(node, i)) for i in range(_count(fields, lists, node)))
    return any(_has_verified(fields, lists, child) for child in node.children)


def _item_at(array: ArrayNode, index: int) -> ObjectNode | LeafNode:
    """The array's item node with every path made concrete: the records of item `index` are keyed by them."""

    def concrete(node: Any) -> Any:
        changes: dict[str, Any] = {"path": _at(node.path, array.path, index)}
        if isinstance(node, ObjectNode):
            changes["children"] = tuple(concrete(c) for c in node.children)
        elif isinstance(node, ArrayNode):  # a list inside the item: its item and leaves take the parent's index too
            changes.update(
                item=concrete(node.item), leaves=tuple(concrete(c) for c in node.leaves),
                arrays=tuple(concrete(c) for c in node.arrays),
            )
        return replace(node, **changes)

    return concrete(array.item)


def _assemble(
    fields: dict[str, dict], lists: dict[str, dict], node: ObjectNode | LeafNode | ArrayNode, root: bool = False
) -> Any:
    if isinstance(node, LeafNode):
        if _verified(fields, node):
            return fields[node.path]["value"]
        return None if node.nullable or node.required else _OMIT
    if isinstance(node, ArrayNode):
        return [_assemble(fields, lists, _item_at(node, i), root=True) for i in range(_count(fields, lists, node))]
    if not root and not _has_verified(fields, lists, node):
        if node.nullable:
            return None
        if not node.required:
            return _OMIT
    out = {}
    for child in node.children:
        value = _assemble(fields, lists, child)
        if value is not _OMIT:
            out[child.segments[-1]] = value
    return out


def assemble_result(compiled: CompiledSchema, fields: dict[str, dict], lists: dict[str, dict] | None = None) -> dict:
    """The result from verified values only; see the plan's "Required and optional are separate from nullable".
    `lists` holds each list's record by path: its `items` count and `error` say how many items to build, each from
    the records at the concrete paths (`line_items[0].amount`); the items of a list inside an item are counted from
    those paths (`providers[2].specialties[0]`)."""
    return _assemble(fields, lists or {}, compiled.root, root=True)


def _in_enum(value: Any, members: tuple) -> bool:
    return any(m is not None and m == value and isinstance(m, bool) == isinstance(value, bool) for m in members)


def _check_value(node: ObjectNode | LeafNode | ArrayNode, value: Any, pointer: str, issues: list[SchemaIssue]) -> None:
    where = pointer or "the root"
    if value is None:
        if node.nullable:
            return
        if node.required:
            issues.append(SchemaIssue(pointer, "type", MISSING_REQUIRED_VALUE, f"{where} is required and cannot be null"))
        else:
            issues.append(SchemaIssue(pointer, "type", INVALID_VALUE, f"{where} cannot be null; omit the key instead"))
        return
    if isinstance(node, ArrayNode):
        if not isinstance(value, list):
            issues.append(SchemaIssue(pointer, "type", INVALID_VALUE, f"{where} must be a list"))
            return
        for index, element in enumerate(value):
            _check_value(node.item, element, f"{pointer}/{index}", issues)
        return
    if isinstance(node, ObjectNode):
        if not isinstance(value, dict):
            issues.append(SchemaIssue(pointer, "type", INVALID_VALUE, f"{where} must be an object"))
            return
        names = set()
        for child in node.children:
            name = child.segments[-1]
            names.add(name)
            child_pointer = f"{pointer}/{_esc(name)}"
            if name in value:
                _check_value(child, value[name], child_pointer, issues)
            elif child.required:
                issues.append(SchemaIssue(child_pointer, "required", MISSING_REQUIRED_VALUE,
                                          f"required key {name!r} is missing"))
        for key in value:
            if key not in names:
                issues.append(SchemaIssue(f"{pointer}/{_esc(str(key))}", "additionalProperties", UNEXPECTED_KEY,
                                          f"key {str(key)!r} is not in the schema"))
        return
    if not matches_type(value, node.type):
        issues.append(SchemaIssue(pointer, "type", INVALID_VALUE, f"{where} must be of type {node.type}"))
    elif node.format == "date" and not matches_type(value, node.type, node.format):
        issues.append(SchemaIssue(pointer, "format", INVALID_VALUE, f"{where} must be a valid YYYY-MM-DD date"))
    elif node.enum is not None and not _in_enum(value, node.enum):
        issues.append(SchemaIssue(pointer, "enum", INVALID_VALUE, f"{where} is not one of the allowed values"))


def validate_result(compiled: CompiledSchema, result: Any) -> list[SchemaIssue]:
    """Check `result` against the compiled tree, the same contract as `compiled.normalized`."""
    issues: list[SchemaIssue] = []
    _check_value(compiled.root, result, "", issues)
    return issues
