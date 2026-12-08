"""Assemble the extraction `result` from verified values and validate any result against the schema (M3 Phase 3b)."""

from typing import Any

from docintel.extract.schema import (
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


def _verified(fields: dict[str, dict], leaf: LeafNode) -> bool:
    record = fields.get(leaf.path)
    return isinstance(record, dict) and record.get("status") == "verified" and record.get("value") is not None


def _has_verified(fields: dict[str, dict], node: ObjectNode | LeafNode) -> bool:
    if isinstance(node, LeafNode):
        return _verified(fields, node)
    return any(_has_verified(fields, child) for child in node.children)


def _assemble(fields: dict[str, dict], node: ObjectNode | LeafNode, root: bool = False) -> Any:
    if isinstance(node, LeafNode):
        if _verified(fields, node):
            return fields[node.path]["value"]
        return None if node.nullable or node.required else _OMIT
    if not root and not _has_verified(fields, node):
        if node.nullable:
            return None
        if not node.required:
            return _OMIT
    out = {}
    for child in node.children:
        value = _assemble(fields, child)
        if value is not _OMIT:
            out[child.segments[-1]] = value
    return out


def assemble_result(compiled: CompiledSchema, fields: dict[str, dict]) -> dict:
    """The result from verified values only; see the plan's "Required and optional are separate from nullable"."""
    return _assemble(fields, compiled.root, root=True)


def _in_enum(value: Any, members: tuple) -> bool:
    return any(m is not None and m == value and isinstance(m, bool) == isinstance(value, bool) for m in members)


def _check_value(node: ObjectNode | LeafNode, value: Any, pointer: str, issues: list[SchemaIssue]) -> None:
    where = pointer or "the root"
    if value is None:
        if node.nullable:
            return
        if node.required:
            issues.append(SchemaIssue(pointer, "type", MISSING_REQUIRED_VALUE, f"{where} is required and cannot be null"))
        else:
            issues.append(SchemaIssue(pointer, "type", INVALID_VALUE, f"{where} cannot be null; omit the key instead"))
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
