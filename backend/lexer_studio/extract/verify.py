"""Checks a model's reply for one field against the prompt's context and turns it into the field's record (M3 plan,
Phase 5a; N1, N2, N3, D6, D7). Pure: no model, no database, no settings."""

import math
import re
import unicodedata
from datetime import date
from typing import Any, Literal

from rapidfuzz import fuzz

from lexer_studio.extract.context import GroupContext, Line
from lexer_studio.extract.schema import LeafNode, matches_type

# _confidence is private: M2c's rule for a cited block (a figure the VLM described counts as low)
from lexer_studio.retrieval.answer import QUOTE_MIN, _confidence, match, normalize
from lexer_studio.schema import Block, TableCell

# Copied from lexer_studio.parse.adapter.BOXES, which pulls in Docling: the checkbox characters and whether each is ticked.
BOXES = {"☒": True, "☑": True, "☐": False}

MAX_EVIDENCE = 3
# extract_confidence a field needs for `high`, by leaf type ("date", "enum", else the JSON type): the lowest cut that
# leaves at most 2% of `high` fields wrong on Tier A and Tier B dev; integer and boolean had no wrong `high` field
# (docs/m3-eval.md, "Confidence").
TYPE_THRESHOLDS: dict[str, float] = {"date": 0.5, "enum": 0.9, "number": 0.9, "string": 0.95}

ValueCheck = Literal["match", "mismatch", "n/a"]

# --- numbers --------------------------------------------------------------------------------------------------------

_NUMBER = re.compile(r"(?<!\d)(\d{1,3}(?:[,    ]\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?)(\s?%)?")
_CURRENCY_END = re.compile(r"(?:\b[A-Za-z]{3}|[A-Za-z]?[$€£¥])\s*$")
_GROUP_SEPARATORS = dict.fromkeys(map(ord, ",    "))


def _numbers(text: str) -> list[float]:
    """Every number the text could mean: brackets and a leading minus make it negative, a percent reads both as
    written and as a fraction."""
    out: list[float] = []
    for m in _NUMBER.finditer(text):
        raw = m.group(1)
        # a plain space is ambiguous ("Items 12 345"): the grouped number and each part
        parts = [raw, *raw.split(" ")] if " " in raw else [raw]
        before = _CURRENCY_END.sub("", text[: m.start()].rstrip()).rstrip()
        negative = False
        if before.endswith(("-", "−")):
            negative = not before[:-1][-1:].isalnum()
        elif before.endswith("(") and text[m.end() :].lstrip().startswith(")"):
            negative = True
        for part in parts:
            n = float(part.translate(_GROUP_SEPARATORS))
            n = -n if negative else n
            out += [n, n / 100] if m.group(2) else [n]
    return out


def _check_number(value: float, text: str) -> ValueCheck:
    return "match" if any(math.isclose(value, n, rel_tol=1e-9, abs_tol=1e-9) for n in _numbers(text)) else "mismatch"


# --- dates ----------------------------------------------------------------------------------------------------------

_MONTHS = {
    name: i
    for i, names in enumerate(
        ["jan january", "feb february", "mar march", "apr april", "may", "jun june", "jul july", "aug august",
         "sep sept september", "oct october", "nov november", "dec december"], 1)
    for name in names.split()
}
_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))
_ORDINAL = r"(?:st|nd|rd|th)?"
_ISO = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_NUMERIC = re.compile(r"(?<!\d)(\d{1,2})([/.-])(\d{1,2})\2(\d{4}|\d{2})(?!\d)")
_DAY_FIRST = re.compile(  # "4 March 2026", "04-Mar-26": invoices often print the year in two digits
    rf"(?<!\d)(\d{{1,2}}){_ORDINAL}(?:\s+of)?[\s./-]*({_MON})\b\.?[\s,./-]*(\d{{4}}|\d{{2}})(?!\d)", re.IGNORECASE
)
_MONTH_FIRST = re.compile(rf"\b({_MON})\b\.?\s*(\d{{1,2}}){_ORDINAL}\b,?\s*(\d{{4}})(?!\d)", re.IGNORECASE)


def _year(digits: str) -> int:
    """A printed year; two digits pivot at 70: 69 is 2069, 70 is 1970."""
    y = int(digits)
    if len(digits) == 2:
        y += 2000 if y < 70 else 1900
    return y


def _date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _readings(*candidates: date | None) -> set[date]:
    return {c for c in candidates if c is not None}


def _date_expressions(text: str) -> list[set[date]]:
    """Each date expression in the text, as the valid dates it can read as."""
    out: list[set[date]] = []
    for m in _ISO.finditer(text):
        out.append(_readings(_date(int(m[1]), int(m[2]), int(m[3]))))
    for m in _NUMERIC.finditer(text):
        a, b, y = int(m[1]), int(m[3]), _year(m[4])
        out.append(_readings(_date(y, b, a), _date(y, a, b)))
    for m in _DAY_FIRST.finditer(text):
        out.append(_readings(_date(_year(m[3]), _MONTHS[m[2].lower()], int(m[1]))))
    for m in _MONTH_FIRST.finditer(text):
        out.append(_readings(_date(int(m[3]), _MONTHS[m[1].lower()], int(m[2]))))
    return out


def _check_date(value: str, text: str) -> tuple[ValueCheck, bool]:
    target = date.fromisoformat(value)
    held = [r for r in _date_expressions(text) if target in r]
    if not held:
        return "mismatch", False
    return "match", all(len(r) > 1 for r in held)


# --- the other types ------------------------------------------------------------------------------------------------


def _check_boolean(value: bool, text: str) -> ValueCheck:
    states = [BOXES[c] for c in text if c in BOXES]
    if len(states) != 1:
        return "n/a"
    return "match" if states[0] == value else "mismatch"


def _bare(text: str) -> str:
    """The text without punctuation (symbols such as currency signs stay), spaces collapsed."""
    return " ".join("".join(c for c in text if not unicodedata.category(c).startswith("P")).split())


def _holds(a: str, b: str) -> bool:
    return bool(a) and (a in b or (len(a) <= len(b) and fuzz.partial_ratio(a, b) >= QUOTE_MIN))


def _check_string(value: str, text: str) -> ValueCheck:
    v, t = normalize(value), normalize(text)
    if not v:
        return "mismatch"
    # digit runs must stay whole, found or fuzzy: letters may be misread, numbers may not
    digits = set(re.findall(r"\d+", t))
    if not all(d in digits for d in re.findall(r"\d+", v)):
        return "mismatch"
    return "match" if _holds(v, t) or _holds(_bare(v), _bare(t)) else "mismatch"


def check_value(leaf: LeafNode, value: Any, text: str) -> tuple[ValueCheck, bool]:
    """Whether `text` (a quote, a cell or a block) holds `value` for the leaf's type, and whether the date it matched
    on has two valid readings. A value of the wrong type is a mismatch."""
    is_date = leaf.type == "string" and leaf.format == "date"
    if not matches_type(value, leaf.type, "date" if is_date else None):
        return "mismatch", False
    if leaf.infer is not None:
        # A value the schema lets the model infer (x-lexer-studio-infer): its quote is the line it was inferred from, so a
        # quote that doesn't print it is "n/a", not a mismatch. Printed means word for word: a short code such as
        # AUD would fuzzily "match" many lines.
        if leaf.type == "string" and not is_date:
            printed = re.search(rf"(?<!\w){re.escape(normalize(value))}(?!\w)", normalize(text)) is not None
            return ("match" if printed and normalize(value) else "n/a"), False
        check, ambiguous = _check_value(leaf, value, text, is_date)
        return ("n/a" if check == "mismatch" else check), ambiguous
    return _check_value(leaf, value, text, is_date)


def _check_value(leaf: LeafNode, value: Any, text: str, is_date: bool) -> tuple[ValueCheck, bool]:
    if leaf.enum is not None:
        return ("match" if normalize(str(value)) in normalize(text) else "n/a"), False
    if leaf.type in ("number", "integer"):
        return _check_number(float(value), text), False
    if is_date:
        return _check_date(value, text)
    if leaf.type == "boolean":
        return _check_boolean(value, text), False
    return _check_string(value, text), False


# --- verifying a field ----------------------------------------------------------------------------------------------

_ROW_ID = re.compile(r"^(.*)\.r(\d+)$")


def _content(line: Line) -> str:
    """A line's text after its `[id] Label: ` prefix."""
    rest = line.text[len(line.id) + 3 :]
    return rest.split(": ", 1)[1] if ": " in rest else rest


_LINE_ID = re.compile(r"\[[^\]]*\] *")


def _unprefixed(quote: str, context: GroupContext) -> str:
    """The quote without a copied line prefix: a leading `[id] ` and then a `Label: ` of one of the context's lines.
    Labels and ids are not the document's text. A quote that would be left empty stays as it is."""
    labels = {x.text[len(x.id) + 3 :].split(": ", 1)[0] for x in context.lines if ": " in x.text[len(x.id) + 3 :]}
    out = _LINE_ID.sub("", quote, count=1) if quote.startswith("[") else quote
    for label in sorted(labels, key=len, reverse=True):
        if out.startswith(f"{label}: "):
            out = out[len(label) + 2 :]
            break
    return out if out.strip() else quote


_NEXT_WORD = re.compile(r"\s*\S*")


def _find(quote: str, cited: str, context: GroupContext) -> tuple[Line | None, Literal["exact", "fuzzy"] | None]:
    """The line a quote comes from: the cited one when the quote matches it, else the first other line it matches
    exactly, then the first it matches fuzzily (as M2c's `_find`)."""
    by_id = {line.id: line for line in context.lines}
    if (line := by_id.get(cited)) is not None and (kind := match(quote, _content(line))):
        return line, kind
    found = [(line, match(quote, _content(line))) for line in context.lines if line.id != cited]
    for want in ("exact", "fuzzy"):
        for line, kind in found:
            if kind == want:
                return line, kind
    return None, None


def _spanning(block: Block | None, row: int) -> list[TableCell]:
    """The block's cells that cover a row, in column order, a cell spanning rows included."""
    cells = (block.cells or []) if block is not None else []
    return sorted((c for c in cells if c.row <= row < c.row + c.row_span), key=lambda c: c.col)


def _item(
    leaf: LeafNode, value: Any, raw: dict, context: GroupContext, blocks: dict[str, Block], quote_limit: int | None,
) -> dict:
    """The evidence item for one cited quote, placed and value-checked; its `quote` is the one placed, a copied line
    prefix removed. A quote that `quote_limit` cut short is read on to the end of its line."""
    cited, given = str(raw.get("block", "")), str(raw.get("quote", ""))
    quote = _unprefixed(given, context)
    line, kind = _find(quote, cited, context)
    if line is not None:
        block_id, row = line.block_id, line.row
    elif (known := next((x for x in context.lines if x.id == cited), None)) is not None:
        block_id, row = known.block_id, known.row
    elif m := _ROW_ID.match(cited):
        block_id, row = m[1], int(m[2])
    else:
        block_id, row = cited, None
    block = blocks.get(block_id)

    read, sought = quote, normalize(quote)
    content = normalize(_content(line)) if line is not None else ""
    start = content.find(sought)
    end = start + len(sought)
    if kind == "fuzzy":  # the quote is only near the line: read the value from the line
        al = fuzz.partial_ratio_alignment(sought, content)
        start, end = al.dest_start, al.dest_end
        while start > 0 and content[start - 1] != " ":  # the alignment may cut a word: take it whole
            start -= 1
        while end < len(content) and content[end] != " ":
            end += 1
        read = content[start:end]
    check, ambiguous = check_value(leaf, value, read)
    if check == "mismatch" and quote_limit is not None and line is not None and start >= 0:
        following = _NEXT_WORD.match(content, end)[0]
        if following and len(given) + len(following) > quote_limit:  # no room for the line's next word: cut short
            check, ambiguous = check_value(leaf, value, content[start:])
    plain = leaf.type == "string" and leaf.format != "date" and leaf.enum is None
    if plain and check != "match" and line is not None and len(str(value)) > len(quote):
        if row is None:
            held = block.content if block is not None else _content(line)
        else:
            held = " ".join(c.text for c in _spanning(block, row))
        check, ambiguous = check_value(leaf, value, held)

    cell = None
    if line is not None and row is not None:
        cell = next((c for c in _spanning(block, row) if check_value(leaf, value, c.text)[0] == "match"), None)
    box = (cell.bbox if cell is not None and cell.bbox is not None else block.bbox if block is not None else None)
    return {
        "block_id": block_id,
        "row": row,
        "type": block.type if block is not None else None,
        "quote": quote,
        "match": kind,
        "value_check": check,
        "bbox": box.model_dump() if box is not None else None,
        "cell": {"row": cell.row, "col": cell.col, "bbox": cell.bbox.model_dump() if cell.bbox else None}
        if cell is not None
        else None,
        "_ambiguous": ambiguous,
    }


def _type_key(leaf: LeafNode) -> str:
    if leaf.enum is not None:
        return "enum"
    return "date" if leaf.type == "string" and leaf.format == "date" else leaf.type


def _record(
    value: Any, status: str, confidence: str, granular: dict, evidence: list[dict],
    context: GroupContext | None, repaired: bool, error: dict | None, signals: dict | None,
) -> dict:
    return {
        "value": value,
        "status": status,
        "confidence": confidence,
        "granular_confidence": granular,
        "evidence": evidence,
        "context_blocks": list(context.context_blocks) if context is not None else [],
        "repaired": repaired,
        "error": error,
        "signals": dict(signals) if signals is not None else None,
    }


_NO_GRANULAR = {"parse_confidence": None, "extract_confidence": None, "weakest": None}


def verify_field(
    leaf: LeafNode, reply: dict, context: GroupContext, blocks: dict[str, Block], *,
    signals: dict[str, float | None] | None = None, repaired: bool = False, image: bool = False,
    quote_limit: int | None = None,
) -> dict:
    """The field's record from the model's reply: status (D6), confidence (D7) and the evidence, checked by code.
    `quote_limit`: the most characters the reply allowed a quote.
    `high` needs verified evidence that matches unambiguously, no low-confidence block, no repair, the type's
    extract_confidence threshold, and a document that was not uploaded as an image."""
    value = reply.get("value")
    if value is None:
        return _record(None, "not_found", "low", dict(_NO_GRANULAR), [], context, repaired, None, signals)

    raws = [r for r in (reply.get("evidence") or [])[:MAX_EVIDENCE] if isinstance(r, dict)]
    items = [_item(leaf, value, raw, context, blocks, quote_limit) for raw in raws]
    verified = [i for i in items if i["match"] is not None and i["value_check"] in ("match", "n/a")]
    status = "verified" if verified else "unverified"

    parse = [
        p for i in verified
        if (b := blocks.get(i["block_id"])) is not None and (p := b.granular_confidence.parse_confidence) is not None
    ]
    present = [p for p in (signals or {}).values() if p is not None]
    extract = math.prod(present) if present else None
    low_block = any(_confidence(blocks.get(i["block_id"])) == "low" for i in verified)

    threshold = TYPE_THRESHOLDS.get(_type_key(leaf), 0)
    high = (
        bool(verified)
        and all(i["value_check"] == "match" and not i["_ambiguous"] for i in verified)
        and not low_block
        and not repaired
        # An image upload (photo, scan, converted to an image-only PDF) never gets `high`: on 13 phone photos of
        # invoices 4 of 15 `high` fields were wrong, and nothing in the parse separates them from the golden scans,
        # whose OCR `high` fields were all right (docs/m3-eval.md, "Backend trial").
        and not image
        and (threshold <= 0 or (extract is not None and extract >= threshold))
    )
    weakest = None
    if not high:
        cited_low = any(
            (b := blocks.get(i["block_id"])) is not None and _confidence(b) == "low" for i in items
        )
        weakest = "parse" if cited_low or image else "extract"
    granular = {"parse_confidence": min(parse) if parse else None, "extract_confidence": extract, "weakest": weakest}
    for i in items:
        del i["_ambiguous"]
    record = _record(value, status, "high" if high else "low", granular, items, context, repaired, None, signals)
    if leaf.infer is not None and verified and not any(i["value_check"] == "match" for i in verified):
        record["inferred"] = True  # not printed: inferred from the cited lines, as the schema allows (never `high`)
    return record


def error_field(
    leaf: LeafNode, context: GroupContext | None, code: Literal["truncated", "invalid_reply"], message: str
) -> dict:
    """The record of a field whose group's reply was cut off or invalid. The message must not quote the document."""
    error = {"code": code, "message": message}
    return _record(None, "error", "low", dict(_NO_GRANULAR), [], context, False, error, None)
