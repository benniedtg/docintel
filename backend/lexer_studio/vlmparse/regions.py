"""What a reader returns: a page's regions in reading order, and the failure a reader raises."""

import re
from dataclasses import dataclass

from docling_core.types.doc import TableData

Box = tuple[float, float, float, float]  # left, top, right, bottom, as fractions of the page, top-left origin


class PageFailed(Exception):
    """The model's reply for the page cannot be used; the message says why (the fallback parser takes the page)."""


@dataclass
class Region:
    page: int
    box: tuple[float, float, float, float]  # left, top, width, height, as fractions of the page
    kind: str  # the layout category both models share (PP-DocLayoutV3's 24 labels)
    text: str  # Markdown heading marks removed; a table without a decoded grid: its plain text
    table: TableData | None
    order: int  # position in the model's reading order, from 0
    score: float | None  # the model's own confidence in the region, when it gives one
    level: int | None = None  # section header depth from Markdown's marks, None when the model gave none


_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+")


def heading_marks(text: str) -> tuple[int, str]:
    """(number of leading Markdown heading marks, the text without them)."""
    match = _HEADING.match(text)
    return (len(match[1]), text[match.end():]) if match else (0, text)


def clamp(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def region_box(left: float, top: float, right: float, bottom: float) -> tuple[float, float, float, float]:
    """(left, top, width, height) from corners given as fractions; clamped to the page, corners in either order."""
    left, right = sorted((clamp(left), clamp(right)))
    top, bottom = sorted((clamp(top), clamp(bottom)))
    return left, top, right - left, bottom - top
