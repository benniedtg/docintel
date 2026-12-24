"""Compile and validate an extraction schema (M3 plan D4, "Data schema").

The compiler turns a submitted JSON Schema (or a Pydantic model class) into a closed, fully expanded `normalized`
schema plus a tree of leaves that later phases group, prompt and validate against. It reads no settings and opens
nothing, so routes, tools and tests share it.
"""

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from pydantic import BaseModel

COMPILER_VERSION = 1  # bumped when normalization, the schema's prompt rendering or reply schemas change

MAX_LEAF_FIELDS = 100
MAX_PROPERTIES = 300
MAX_OBJECT_DEPTH = 3
MAX_STRING_CHARACTERS = 24_000
MAX_DESCRIPTION_CHARACTERS = 1_000
MAX_RAW_SCHEMA_BYTES = 32_768

_ANNOTATIONS = ("title", "description", "examples", "default", "$comment")
_SCALAR_TYPES = ("string", "number", "integer", "boolean")
_REF_PREFIX = "#/$defs/"
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")

_INVALID = "invalid_schema"
_UNSUPPORTED = "unsupported_schema"

MAX_LIST_LEVELS = 2  # D1: a list inside a list item, not inside that one

ITEM = "[]"  # the path segment for "one item of a list"
SUM_KEYWORD = "x-lexer-studio-sum"  # D7: on a number field, the list field whose items' values it should total
# On a field outside lists: how to infer its value when the document does not print it (the only fields the model
# may infer; for every other field the instruction forbids it). The value is then not verified against a quote.
INFER_KEYWORD = "x-lexer-studio-infer"
MAX_INFER_CHARACTERS = 300


def join_path(segments: tuple[str, ...] | list[str]) -> str:
    """Dotted path of `segments`, with the list-item segment glued to the one before it: line_items[].amount."""
    out = ""
    for seg in segments:
        out += seg if seg == ITEM or not out else f".{seg}"
    return out


@dataclass(frozen=True)
class SchemaIssue:
    path: str  # RFC 6901 JSON Pointer into the submitted schema
    keyword: str
    code: str
    message: str


@dataclass(frozen=True)
class SchemaSize:
    leaf_fields: int
    properties: int
    object_depth: int
    string_characters: int
    raw_schema_bytes: int


class SchemaError(Exception):
    def __init__(self, issues: list[SchemaIssue]):
        self.issues = issues
        self.code = _UNSUPPORTED if issues and all(i.code == _UNSUPPORTED for i in issues) else _INVALID
        super().__init__("; ".join(f"{i.path or '/'} {i.keyword}: {i.message}" for i in issues))


@dataclass(frozen=True)
class LeafNode:
    segments: tuple[str, ...]
    path: str
    pointer: str
    type: str
    format: str | None
    enum: tuple | None
    required: bool
    nullable: bool
    title: str | None
    description: str | None
    examples: tuple | None
    sum_of: str | None = None  # D7: the template path of a list leaf whose items' values this field should total
    infer: str | None = None  # x-lexer-studio-infer: how to infer the value when it is not printed


@dataclass(frozen=True)
class ObjectNode:
    segments: tuple[str, ...]
    path: str
    pointer: str
    required: bool
    nullable: bool
    title: str | None
    description: str | None
    examples: tuple | None
    children: tuple["ObjectNode | LeafNode | ArrayNode", ...]


@dataclass(frozen=True)
class ArrayNode:
    segments: tuple[str, ...]
    path: str
    pointer: str
    required: bool
    nullable: bool
    title: str | None
    description: str | None
    examples: tuple | None
    item: "ObjectNode | LeafNode"  # built with segments (*segments, ITEM)
    leaves: tuple[LeafNode, ...]  # the scalar leaves of one item (not those of its inner lists), in schema order
    arrays: tuple["ArrayNode", ...] = ()  # the lists inside one item, in schema order (D1: one level)


@dataclass(frozen=True)
class CompiledSchema:
    submitted: dict
    normalized: dict
    root: ObjectNode
    leaves: tuple[LeafNode, ...]  # scalar leaves outside any list, in schema order
    arrays: tuple[ArrayNode, ...]  # the lists not inside another list, in schema order
    size: SchemaSize
    warnings: tuple[SchemaIssue, ...]
    schema_hash: str
    compiler_version: int


def _esc(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _unesc(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def _canonical(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def matches_type(value: Any, type_name: str, fmt: str | None = None) -> bool:
    """Whether `value` is a valid non-null instance of a scalar type; callers handle nullability."""
    if value is None:
        return False
    if type_name == "boolean":
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    if type_name == "string":
        if not isinstance(value, str):
            return False
        return _is_date(value) if fmt == "date" else True
    if type_name == "integer":
        return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value) and value.is_integer())
    if type_name == "number":
        return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))
    return False


def _is_date(value: str) -> bool:
    if not _DATE_RE.fullmatch(value):
        return False
    try:
        date(int(value[:4]), int(value[5:7]), int(value[8:]))
    except ValueError:
        return False
    return True


class _Obj(dict):
    dups: list


def load_schema_json(raw: bytes | str) -> dict:
    """Parse a schema document, rejecting malformed JSON, NaN/Infinity and duplicate keys at any depth."""

    def hook(pairs):
        obj = _Obj()
        obj.dups = []
        for key, value in pairs:
            if key in obj and key not in obj.dups:
                obj.dups.append(key)
            obj[key] = value
        return obj

    def reject(token):
        raise ValueError(f"{token} is not valid JSON")

    try:
        parsed = json.loads(raw, object_pairs_hook=hook, parse_constant=reject)
    except (ValueError, RecursionError) as exc:
        raise SchemaError([SchemaIssue("", "json", _INVALID, f"not valid JSON: {exc}")]) from None
    if not isinstance(parsed, dict):
        raise SchemaError([SchemaIssue("", "type", _INVALID, "the schema must be a JSON object")])

    issues: list[SchemaIssue] = []

    def plain(node, pointer):
        if isinstance(node, _Obj):
            for key in node.dups:
                issues.append(SchemaIssue(pointer, key, _INVALID, f"duplicate key {key!r}"))
            return {k: plain(v, f"{pointer}/{_esc(k)}") for k, v in node.items()}
        if isinstance(node, list):
            return [plain(v, f"{pointer}/{i}") for i, v in enumerate(node)]
        return node

    try:
        result = plain(parsed, "")
    except RecursionError:
        raise SchemaError([SchemaIssue("", "json", _INVALID, "the schema is nested too deeply")]) from None
    if issues:
        raise SchemaError(issues)
    return result


def schema_from_model(model: type[BaseModel]) -> dict:
    """Export a Pydantic model with every object's `required` list explicit, `[]` where Pydantic omits it."""
    if not (isinstance(model, type) and issubclass(model, BaseModel)):
        raise TypeError("schema_from_model needs a Pydantic BaseModel subclass")
    schema = model.model_json_schema(mode="validation")
    objects = [schema, *schema.get("$defs", {}).values()]
    for obj in objects:
        if obj.get("type") == "object" and "required" not in obj:
            obj["required"] = []
    return schema


@dataclass
class _Spec:
    """A resolved node before normalization."""

    kind: str  # "object" | "scalar" | "array"
    nullable_type: bool = False  # the type (or its anyOf) allows null
    type: str = ""
    format: str | None = None
    enum: list | None = None
    children: list[tuple[str, "_Spec"]] = field(default_factory=list)
    required: list[str] = field(default_factory=list)
    item: "_Spec | None" = None
    title: str | None = None
    description: str | None = None
    examples: list | None = None
    sum_of: str | None = None
    infer: str | None = None

    @property
    def nullable(self) -> bool:
        return self.nullable_type and (self.enum is None or None in self.enum)


class _Halt(Exception):
    """A count limit was crossed: stop expanding."""


class _Compiler:
    def __init__(self, defs: dict):
        self.defs = defs
        self.issues: list[SchemaIssue] = []
        self.warnings: list[SchemaIssue] = []
        self._seen: set[tuple] = set()
        self.counts = {"leaf_fields": 0, "properties": 0, "string_characters": 0}
        self.max_depth = 1
        self.depth_reported = False
        self.paths: set[str] = set()
        self.in_array = 0  # how many lists enclose the schema being compiled
        self.sums: list[tuple[str, str]] = []  # (pointer, list leaf path) of every x-lexer-studio-sum, checked at the end

    def err(self, path: str, keyword: str, message: str, code: str = _INVALID) -> None:
        issue = SchemaIssue(path, keyword, code, message)
        if (path, keyword, code, message) not in self._seen:
            self._seen.add((path, keyword, code, message))
            self.issues.append(issue)

    def bump(self, name: str, amount: int, path: str) -> None:
        limit = {"leaf_fields": MAX_LEAF_FIELDS, "properties": MAX_PROPERTIES, "string_characters": MAX_STRING_CHARACTERS}
        self.counts[name] += amount
        if self.counts[name] > limit[name]:
            self.err(path, name, f"the schema expands past {limit[name]} {name.replace('_', ' ')}")
            raise _Halt

    def check_keys(self, s: dict, ptr: str, allowed: set[str], where: str) -> None:
        for key in s:
            if key not in allowed:
                self.err(ptr, key, f"keyword is not supported {where}")

    def annotations(self, s: dict, ptr: str) -> dict:
        out: dict = {}
        for key in ("title", "description", "$comment"):
            if key in s and not isinstance(s[key], str):
                self.err(ptr, key, f"{key} must be a string")
            elif key == "description" and key in s and len(s[key]) > MAX_DESCRIPTION_CHARACTERS:
                self.err(ptr, key, f"description is longer than {MAX_DESCRIPTION_CHARACTERS} characters")
            elif key in ("title", "description") and key in s:
                out[key] = s[key]
        if "examples" in s:
            if isinstance(s["examples"], list):
                out["examples"] = copy.deepcopy(s["examples"])
            else:
                self.err(ptr, "examples", "examples must be an array")
        if s.get("default") is not None:
            warning = SchemaIssue(f"{ptr}/default", "default", "default_not_applied",
                                  "a default is metadata and is never inserted into extraction results")
            if warning not in self.warnings:
                self.warnings.append(warning)
        return out

    @staticmethod
    def apply(spec: _Spec, ann: dict) -> None:
        for key in ("title", "description", "examples"):
            if key in ann:
                setattr(spec, key, ann[key])

    def node(self, s: Any, ptr: str, depth: int, segs: tuple[str, ...], stack: tuple[str, ...],
             branch: bool = False, root: bool = False) -> _Spec | None:
        if not isinstance(s, dict):
            self.err(ptr, "type", "a schema must be a JSON object")
            return None
        if not root and "$ref" in s:
            return self.ref(s, ptr, depth, segs, stack, branch)
        if not root and "anyOf" in s:
            if branch:
                self.err(ptr, "anyOf", "a nullable branch must be a scalar, an object or a $ref, not another anyOf")
                return None
            return self.any_of(s, ptr, depth, segs, stack)
        return self.typed(s, ptr, depth, segs, stack, root)

    def parse_type(self, s: dict, ptr: str) -> tuple[str, bool] | None:
        if "type" not in s:
            self.err(ptr, "type", "every schema needs a type (or a $ref, or a nullable anyOf)")
            return None
        t = s["type"]
        names = t if isinstance(t, list) else [t]
        if not all(isinstance(n, str) for n in names):
            self.err(ptr, "type", "type must be a string or an array of strings")
            return None
        valid = ("object", "array", *_SCALAR_TYPES)
        if isinstance(t, str):
            if t in valid:
                return t, False
        elif len(t) == 2 and "null" in t and (other := next((n for n in t if n != "null"), None)) in valid:
            return other, True
        self.err(ptr, "type", "type must be object, array, string, number, integer or boolean, or that type with null")
        return None

    def typed(self, s: dict, ptr: str, depth: int, segs: tuple[str, ...], stack: tuple[str, ...],
              root: bool) -> _Spec | None:
        s = {k.replace("x-docintel-", "x-lexer-studio-"): v for k, v in s.items()}  # as schemas from before the rename say it
        parsed = self.parse_type(s, ptr)
        if parsed is None:
            return None
        type_name, nullable = parsed
        allowed = {"type", *_ANNOTATIONS} | ({"$schema", "$defs"} if root else set())
        if type_name == "object":
            if depth > MAX_OBJECT_DEPTH:
                if not self.depth_reported:
                    self.depth_reported = True
                    self.err(ptr, "object_depth", f"objects nest deeper than {MAX_OBJECT_DEPTH} levels")
                return None
            self.max_depth = max(self.max_depth, depth)
            allowed |= {"properties", "required", "additionalProperties"}
        elif type_name == "array":
            allowed |= {"items"}
        else:
            allowed |= {"enum", "format"}
        allowed |= {SUM_KEYWORD, INFER_KEYWORD}  # checked by `sum_of` and `infer`, with their own messages
        self.check_keys(s, ptr, allowed, f"on type {type_name}")
        ann = self.annotations(s, ptr)
        if type_name == "object":
            spec = self.object(s, ptr, depth, segs, stack, nullable)
        elif type_name == "array":
            spec = self.array(s, ptr, depth, segs, stack, nullable)
        else:
            spec = self.scalar(s, ptr, type_name, nullable)
        if SUM_KEYWORD in s and not self.sum_of(s[SUM_KEYWORD], ptr, type_name, spec):
            return None
        if INFER_KEYWORD in s and not self.infer(s[INFER_KEYWORD], ptr, type_name, spec):
            return None
        if spec is not None:
            self.apply(spec, ann)
        return spec

    def sum_of(self, target: Any, ptr: str, type_name: str, spec: _Spec | None) -> bool:
        """Checks the keyword's place and form (the list leaf it names is checked once the tree is built) and puts
        it on the leaf's spec."""
        if type_name not in ("number", "integer"):
            self.err(ptr, SUM_KEYWORD, f"{SUM_KEYWORD} is only allowed on a number or integer field, not {type_name}")
        elif self.in_array:
            self.err(ptr, SUM_KEYWORD, f"{SUM_KEYWORD} is not allowed inside a list item")
        elif not isinstance(target, str):
            self.err(ptr, SUM_KEYWORD, f"{SUM_KEYWORD} must be a string naming a list field, like \"items[].amount\"")
        else:
            self.sums.append((ptr, target))
            if spec is not None:
                spec.sum_of = target
            return True
        return False

    def infer(self, hint: Any, ptr: str, type_name: str, spec: _Spec | None) -> bool:
        """Checks the keyword's place and form and puts the hint on the leaf's spec."""
        if type_name in ("object", "array"):
            self.err(ptr, INFER_KEYWORD, f"{INFER_KEYWORD} is only allowed on a string, number, integer or boolean field, not {type_name}")
        elif self.in_array:
            self.err(ptr, INFER_KEYWORD, f"{INFER_KEYWORD} is not allowed inside a list item")
        elif not isinstance(hint, str) or not hint.strip():
            self.err(ptr, INFER_KEYWORD, f"{INFER_KEYWORD} must be a non-empty string saying how to infer the value")
        elif len(hint) > MAX_INFER_CHARACTERS:
            self.err(ptr, INFER_KEYWORD, f"{INFER_KEYWORD} is longer than {MAX_INFER_CHARACTERS} characters")
        else:
            if spec is not None:
                spec.infer = hint.strip()
            return True
        return False

    def array(self, s: dict, ptr: str, depth: int, segs: tuple[str, ...], stack: tuple[str, ...],
              nullable: bool) -> _Spec | None:
        """A list adds no object depth: its item object sits one level below the list's parent, like a sibling."""
        if self.in_array >= MAX_LIST_LEVELS:
            self.err(ptr, "type", "lists more than two levels deep are not supported", _UNSUPPORTED)
            return None
        if not isinstance(s.get("items"), dict):
            self.err(ptr, "items", "a list needs items: one schema object")
            return None
        iptr = f"{ptr}/items"
        self.in_array += 1
        try:
            item = self.node(s["items"], iptr, depth, (*segs, ITEM), stack)
        finally:
            self.in_array -= 1
        if item is None:
            return None
        if item.nullable_type:
            self.err(iptr, "type", "list items cannot be null", _UNSUPPORTED)
            return None
        if item.kind == "array":
            self.err(iptr, "type", "a list's items cannot be a list: put the inner list in a property of the item",
                     _UNSUPPORTED)
            return None
        if item.kind == "scalar":
            self.bump("leaf_fields", 1, iptr)
            self.add_path(join_path((*segs, ITEM)), iptr)
        self.count_characters("", item, iptr)
        return _Spec("array", nullable_type=nullable, type="array", item=item)

    def add_path(self, dotted: str, ptr: str) -> bool:
        """Record an output path; False (with an issue) when another field already has it."""
        if dotted in self.paths:
            self.err(ptr, "properties", f"output path {dotted!r} collides with another field")
            return False
        self.paths.add(dotted)
        return True

    def object(self, s: dict, ptr: str, depth: int, segs: tuple[str, ...], stack: tuple[str, ...],
               nullable: bool) -> _Spec | None:
        ok = True
        if s.get("additionalProperties", False) is not False:
            self.err(ptr, "additionalProperties", "objects are closed: omit additionalProperties or set it to false")
            ok = False
        props = s.get("properties")
        if not isinstance(props, dict) or not props:
            self.err(ptr, "properties", "an object needs at least one property")
            return None
        spec = _Spec("object", nullable_type=nullable, type="object")
        for name, sub in props.items():
            sptr = f"{ptr}/properties/{_esc(str(name))}"
            if not isinstance(name, str) or name == "":
                self.err(sptr, "properties", "property names must be non-empty strings")
                ok = False
                continue
            if "[" in name or "]" in name:
                self.err(sptr, "properties",
                         "property names cannot contain [ or ], which field paths use for list positions")
                ok = False
                continue
            self.bump("properties", 1, sptr)
            csegs = (*segs, name)
            child = self.node(sub, sptr, depth + 1, csegs, stack)
            if child is None:
                ok = False
                continue
            if child.title == name.title().replace("_", " ").strip():
                child.title = None
            if child.kind != "object":
                if child.kind == "scalar":
                    self.bump("leaf_fields", 1, sptr)
                if not self.add_path(join_path(csegs), sptr):
                    ok = False
            self.count_characters(name, child, sptr)
            spec.children.append((name, child))
        required = self.required(s, ptr, [name for name, _ in spec.children] if ok else list(props))
        if required is None:
            ok = False
        else:
            spec.required = required
        return spec if ok else None

    def required(self, s: dict, ptr: str, names: list[str]) -> list[str] | None:
        if "required" not in s:
            return names
        req = s["required"]
        if not isinstance(req, list) or not all(isinstance(r, str) for r in req):
            self.err(ptr, "required", "required must be an array of property names")
            return None
        good = True
        if len(set(req)) != len(req):
            self.err(ptr, "required", "required names must be unique")
            good = False
        for name in dict.fromkeys(req):
            if name not in s["properties"]:
                self.err(ptr, "required", f"{name!r} in required is not a property")
                good = False
        return [n for n in names if n in set(req)] if good else None

    def scalar(self, s: dict, ptr: str, type_name: str, nullable: bool) -> _Spec | None:
        ok = True
        spec = _Spec("scalar", nullable_type=nullable, type=type_name)
        if "format" in s:
            if s["format"] != "date" or type_name != "string":
                self.err(ptr, "format", 'only format "date" on a string is supported')
                ok = False
            else:
                spec.format = "date"
        if "enum" in s:
            members = self.enum_members(s["enum"], ptr, type_name, spec.format, nullable)
            if members is None:
                ok = False
            else:
                spec.enum = members
        return spec if ok else None

    def enum_members(self, enum: Any, ptr: str, type_name: str, fmt: str | None, null_ok: bool) -> list | None:
        if not isinstance(enum, list) or not enum:
            self.err(ptr, "enum", "enum must be a non-empty array")
            return None
        good = True
        keys = set()
        for i, member in enumerate(enum):
            if member is None:
                if not null_ok:
                    self.err(ptr, "enum", f"enum member {i} is null but the type does not allow null")
                    good = False
            elif not matches_type(member, type_name, fmt):
                self.err(ptr, "enum", f"enum member {i} ({_canonical(member)}) is not a valid {type_name}")
                good = False
            key = (isinstance(member, bool), member if not isinstance(member, (list, dict)) else _canonical(member))
            if key in keys:
                self.err(ptr, "enum", f"enum member {i} duplicates an earlier member")
                good = False
            keys.add(key)
        if good and all(m is None for m in enum):
            self.err(ptr, "enum", "an enum needs at least one non-null member")
            return None
        return list(enum) if good else None

    def ref(self, s: dict, ptr: str, depth: int, segs: tuple[str, ...], stack: tuple[str, ...],
            branch: bool) -> _Spec | None:
        self.check_keys(s, ptr, {"$ref", *_ANNOTATIONS}, "beside $ref (only annotations may sit beside it)")
        ann = self.annotations(s, ptr)
        ref = s["$ref"]
        if not isinstance(ref, str) or not ref.startswith(_REF_PREFIX) or "/" in ref[len(_REF_PREFIX):]:
            self.err(ptr, "$ref", "only local references of the form #/$defs/<name> are supported")
            return None
        name = _unesc(ref[len(_REF_PREFIX):])
        if name not in self.defs:
            self.err(ptr, "$ref", f"{ref} does not exist")
            return None
        if name in stack:
            self.err(ptr, "$ref", f"{ref} is a reference cycle")
            return None
        spec = self.node(self.defs[name], f"/$defs/{_esc(name)}", depth, segs, (*stack, name), branch)
        if spec is None:
            return None
        if spec.title == name:
            spec.title = None
        self.apply(spec, ann)
        return spec

    def any_of(self, s: dict, ptr: str, depth: int, segs: tuple[str, ...], stack: tuple[str, ...]) -> _Spec | None:
        self.check_keys(s, ptr, {"anyOf", "enum", *_ANNOTATIONS}, "beside a nullable anyOf")
        ann = self.annotations(s, ptr)
        branches = s["anyOf"]
        null = {"type": "null"}
        if not (isinstance(branches, list) and len(branches) == 2
                and sum(isinstance(b, dict) and b == null for b in branches) == 1):
            self.err(ptr, "anyOf", 'anyOf must have exactly two branches: {"type": "null"} and one concrete schema')
            return None
        index = next(i for i, b in enumerate(branches) if not (isinstance(b, dict) and b == null))
        spec = self.node(branches[index], f"{ptr}/anyOf/{index}", depth, segs, stack, branch=True)
        if spec is None:
            return None
        if spec.nullable_type:
            self.err(ptr, "anyOf", "the concrete branch is already nullable")
            return None
        spec.nullable_type = True
        if "enum" in s:
            if spec.kind != "scalar":
                self.err(ptr, "enum", "enum is only allowed on scalars")
                return None
            if spec.enum is not None:
                self.err(ptr, "enum", "enum beside anyOf conflicts with an enum inside the branch")
                return None
            members = self.enum_members(s["enum"], ptr, spec.type, spec.format, True)
            if members is None:
                return None
            spec.enum = members
        elif spec.enum is not None:
            spec.enum = [*spec.enum, None]
        self.apply(spec, ann)
        return spec

    def count_characters(self, name: str, spec: _Spec, ptr: str) -> None:
        total = len(name)
        for text in (spec.title, spec.description):
            total += len(text or "")
        total += _string_length(spec.examples)
        if spec.kind == "scalar":
            total += sum(len(m) for m in spec.enum or [] if isinstance(m, str))
        self.bump("string_characters", total, ptr)


def _string_length(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, list):
        return sum(_string_length(v) for v in value)
    if isinstance(value, dict):
        return sum(len(str(k)) + _string_length(v) for k, v in value.items())
    return 0


def _norm(spec: _Spec) -> dict:
    out: dict = {"type": [spec.type, "null"] if spec.nullable else spec.type}
    for key in ("title", "description", "examples"):
        if getattr(spec, key) is not None:
            out[key] = copy.deepcopy(getattr(spec, key))
    if spec.kind == "scalar":
        if spec.enum is not None:
            out["enum"] = list(spec.enum)
        if spec.format:
            out["format"] = spec.format
        if spec.sum_of is not None:
            out[SUM_KEYWORD] = spec.sum_of
        if spec.infer is not None:
            out[INFER_KEYWORD] = spec.infer
    elif spec.kind == "array":
        out["items"] = _norm(spec.item)
    else:
        out["properties"] = {name: _norm(child) for name, child in spec.children}
        out["required"] = list(spec.required)
        out["additionalProperties"] = False
    return out


def _build(spec: _Spec, segs: tuple[str, ...], required: bool, leaves: list[LeafNode],
           arrays: list[ArrayNode]) -> "ObjectNode | LeafNode | ArrayNode":
    pointer = "".join("/items" if s == ITEM else f"/properties/{_esc(s)}" for s in segs)
    common = {
        "segments": segs, "path": join_path(segs), "pointer": pointer, "required": required,
        "nullable": spec.nullable, "title": spec.title, "description": spec.description,
        "examples": None if spec.examples is None else tuple(spec.examples),
    }
    if spec.kind == "scalar":
        leaf = LeafNode(**common, type=spec.type, format=spec.format,
                        enum=None if spec.enum is None else tuple(spec.enum), sum_of=spec.sum_of,
                        infer=spec.infer)
        leaves.append(leaf)
        return leaf
    if spec.kind == "array":
        item_leaves: list[LeafNode] = []
        inner: list[ArrayNode] = []
        item = _build(spec.item, (*segs, ITEM), True, item_leaves, inner)
        array = ArrayNode(**common, item=item, leaves=tuple(item_leaves), arrays=tuple(inner))
        arrays.append(array)
        return array
    children = tuple(
        _build(child, (*segs, name), name in spec.required, leaves, arrays) for name, child in spec.children
    )
    return ObjectNode(**common, children=children)


def _raw_bytes(schema: dict) -> int | None:
    try:
        return len(json.dumps(schema, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError, RecursionError):
        return None


def compile_schema(schema: Any) -> CompiledSchema:
    """Validate and normalize a schema (any JSON value, or a Pydantic model class); raise SchemaError if invalid."""
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        schema = schema_from_model(schema)
    if not isinstance(schema, dict):
        raise SchemaError([SchemaIssue("", "type", _INVALID, "the schema must be a JSON object")])
    try:
        submitted = copy.deepcopy(schema)
    except RecursionError:
        raise SchemaError([SchemaIssue("", "type", _INVALID, "the schema is nested too deeply")]) from None
    raw_bytes = _raw_bytes(submitted)
    if raw_bytes is None:
        raise SchemaError([SchemaIssue("", "type", _INVALID, "the schema must be plain JSON values")])

    try:
        return _compile(submitted, raw_bytes)
    except RecursionError:
        raise SchemaError([SchemaIssue("", "type", _INVALID, "the schema is nested too deeply")]) from None


def _compile(submitted: dict, raw_bytes: int) -> CompiledSchema:
    defs = submitted.get("$defs", {})
    comp = _Compiler(defs if isinstance(defs, dict) else {})
    if raw_bytes > MAX_RAW_SCHEMA_BYTES:
        comp.err("", "raw_schema_bytes", f"the schema is longer than {MAX_RAW_SCHEMA_BYTES} bytes as compact JSON")
    if "$defs" in submitted and not isinstance(defs, dict):
        comp.err("", "$defs", "$defs must be an object")
    if "$schema" in submitted and not isinstance(submitted["$schema"], str):
        comp.err("", "$schema", "$schema must be a string")

    spec = None
    root_type = submitted.get("type")
    if root_type == "object":
        try:
            spec = comp.typed(submitted, "", 1, (), (), root=True)
            if spec is not None:
                comp.count_characters("", spec, "")
        except _Halt:
            spec = None
    elif root_type == "array" or (isinstance(root_type, list) and "array" in root_type):
        comp.err("", "type", "the root must be an object: a list never forms the root", _UNSUPPORTED)
    else:
        comp.err("", "type", 'the root must have type "object"')
    if comp.issues or spec is None:
        raise SchemaError(comp.issues or [SchemaIssue("", "type", _INVALID, "the schema is invalid")])

    leaves: list[LeafNode] = []
    arrays: list[ArrayNode] = []
    root = _build(spec, (), True, leaves, arrays)
    listed = {leaf.path: leaf for array in arrays for leaf in array.leaves}
    for pointer, target in comp.sums:
        if target not in listed:
            comp.err(pointer, SUM_KEYWORD,
                     f"{target!r} is not a field of a list item: use a path like \"items[].amount\"")
        elif listed[target].type not in ("number", "integer"):
            comp.err(pointer, SUM_KEYWORD, f"{target!r} is not a number or integer field")
    if comp.issues:
        raise SchemaError(comp.issues)
    normalized = _norm(spec)
    payload = {"compiler_version": COMPILER_VERSION, "schema": normalized}
    # Over the keywords' earlier spelling, so the hash of a schema stored before the rename still holds.
    digest = hashlib.sha256(_canonical(payload).replace("x-lexer-studio-", "x-docintel-").encode()).hexdigest()
    size = SchemaSize(
        leaf_fields=comp.counts["leaf_fields"],
        properties=comp.counts["properties"],
        object_depth=comp.max_depth,
        string_characters=comp.counts["string_characters"],
        raw_schema_bytes=raw_bytes,
    )
    return CompiledSchema(
        submitted=submitted,
        normalized=normalized,
        root=root,
        leaves=tuple(leaves),
        arrays=tuple(arrays),
        size=size,
        warnings=tuple(comp.warnings),
        schema_hash=f"sha256:{digest}",
        compiler_version=COMPILER_VERSION,
    )
