"""OvisOCR3's reply (the document_structured prompt) as regions, and its word_spotting reply as words.

document_structured: a JSON array in reading order of {bbox: [x_min, y_min, x_max, y_max] in [0, 1000) of the image,
category, content}; titles come as Markdown, tables as HTML, formulas as LaTeX. word_spotting: [{bbox, text}]."""

import json
import re

from lexer_studio.vlmparse import tables
from lexer_studio.vlmparse.regions import PageFailed, Region, heading_marks, region_box
from lexer_studio.vlmparse.words import Word, spotted_words

GRID = 1000  # the model's box grid
_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*|\s*```\s*$")


def _array(raw: str | None, finish_reason: str | None) -> list:
    """The reply's JSON array. Tolerant of a Markdown code fence and prose around the array; anything else fails."""
    if finish_reason != "stop":
        raise PageFailed(f"the model stopped with finish_reason {finish_reason!r}, not 'stop'")
    text = _FENCE.sub("", raw or "")
    try:
        found = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("["), text.rfind("]")
        try:
            found = json.loads(text[start:end + 1]) if 0 <= start < end else None
        except json.JSONDecodeError:
            found = None
    if not isinstance(found, list):
        raise PageFailed("the model's reply is not a JSON array")
    return found


def _box(value) -> tuple[float, float, float, float] | None:
    if not isinstance(value, list) or len(value) != 4 or not all(isinstance(v, (int, float)) for v in value):
        return None
    left, top, right, bottom = (v / GRID for v in value)
    return left, top, right, bottom


def read_regions(record: dict, page: int) -> list[Region]:
    """Regions of a document_structured record, in the model's order. Raises PageFailed for a reply that cannot be
    used; an item without a usable box or text is skipped."""
    regions = []
    for item in _array(record.get("raw"), record.get("finish_reason")):
        if not isinstance(item, dict) or (corners := _box(item.get("bbox"))) is None:
            continue
        kind = item.get("category") if isinstance(item.get("category"), str) else "text"
        content = item.get("content") if isinstance(item.get("content"), str) else ""
        marks, text = heading_marks(content) if kind in ("doc_title", "paragraph_title") else (0, content)
        table = None
        if kind == "table":
            table, text = tables.html_grid(content), tables.plain_text(content)
        regions.append(Region(
            page=page, box=region_box(*corners), kind=kind, text=text.strip(), table=table, order=len(regions),
            score=None, level=max(marks - 1, 1) if marks and kind == "paragraph_title" else None,
        ))
    return regions


def read_words(record: dict) -> list[Word]:
    """Words of a word_spotting record, in reading order. A reply that cannot be used gives no words."""
    try:
        items = _array(record.get("raw"), record.get("finish_reason"))
    except PageFailed:
        return []
    spotted = []
    for item in items:
        if isinstance(item, dict) and (corners := _box(item.get("bbox"))) and isinstance(item.get("text"), str):
            left, top, width, height = region_box(*corners)
            spotted.append((item["text"], (left, top, left + width, top + height)))
    return spotted_words(spotted)
