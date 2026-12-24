"""Words with positions: from a page's own text layer (born-digital) or from a model's word spotting (scans), and the
page's text inside a box."""

from dataclasses import dataclass
from statistics import median

import pypdfium2 as pdfium
from docling.utils.locks import pypdfium2_lock
from docling_core.types.doc import BoundingBox, CoordOrigin

from lexer_studio.parse import ingest, sideways
from lexer_studio.vlmparse.regions import Box

# Words the model's boxes and the PDF's characters may differ by, as a fraction of the page: the models' boxes are on a
# 1000-step grid (0.6 pt on a Letter page).
BOX_PAD = 0.002


@dataclass
class Word:
    text: str
    box: Box  # display frame, fractions of the page
    group: int = 0  # words read in the same direction share one
    line: int = 0  # line number inside the group, top to bottom
    up: Box | None = None  # the box where the group's text runs left to right (as `box` when it does)


@dataclass
class NativePage:
    """A page's characters with boxes in points, display frame (rotation applied), by the direction they run in."""

    width: float
    height: float
    chars: dict[int, sideways.Chars]


def native_page(pdf: pdfium.PdfDocument, page_no: int) -> NativePage | None:
    """The page's text layer, or None when it has too little text to be one (a scan: ingest.MIN_NATIVE_CHARS)."""
    chars = sideways._page_chars(pdf, page_no)
    if sum(len(c) for c in chars.values()) < ingest.MIN_NATIVE_CHARS:
        return None
    with pypdfium2_lock:
        page = pdf[page_no - 1]
        width, height = page.get_size()
        page.close()
    return NativePage(width, height, dict(chars))


def _points(page: NativePage, box: Box, pad: float = BOX_PAD) -> BoundingBox:
    left, top, right, bottom = box
    return BoundingBox(
        l=(left - pad) * page.width, t=(top - pad) * page.height, r=(right + pad) * page.width,
        b=(bottom + pad) * page.height, coord_origin=CoordOrigin.TOPLEFT,
    )


def _upright(page: NativePage, direction: int, chars: sideways.Chars) -> sideways.Chars:
    turn = (360 - direction) % 360
    return [(sideways._rotate(b, turn, page.width, page.height), t) for b, t in chars]


def _back(page: NativePage, direction: int, box: BoundingBox) -> BoundingBox:
    """A box from the frame where direction's text runs left to right, back onto the display frame."""
    turn = (360 - direction) % 360
    width, height = (page.height, page.width) if turn in (90, 270) else (page.width, page.height)
    return sideways._rotate(box, (360 - turn) % 360, width, height)


def _lines(chars: sideways.Chars) -> list[sideways.Chars]:
    """Characters in lines (a character joins the line it overlaps by half its height), top to bottom, each line
    left to right; sideways._text's rule."""
    lines: list[tuple[float, float, sideways.Chars]] = []
    for b, t in sorted(chars, key=lambda c: (c[0].t + c[0].b) / 2):
        for i, (top, bottom, members) in enumerate(lines):
            if min(bottom, b.b) - max(top, b.t) >= 0.5 * min(bottom - top, b.b - b.t):
                members.append((b, t))
                lines[i] = (min(top, b.t), max(bottom, b.b), members)
                break
        else:
            lines.append((b.t, b.b, [(b, t)]))
    return [sorted(m, key=lambda c: c[0].l) for _, _, m in sorted(lines, key=lambda line: line[0])]


def _split_words(line: sideways.Chars, height: float) -> list[sideways.Chars]:
    words: list[sideways.Chars] = []
    previous = None
    for b, t in line:
        if previous is None or b.l - previous.r > sideways.WORD_GAP * height:
            words.append([])
        words[-1].append((b, t))
        previous = b
    return words


def _union(boxes: list[BoundingBox]) -> BoundingBox:
    return BoundingBox.enclosing_bbox(boxes)


def _fractions(page: NativePage, box: BoundingBox) -> Box:
    return box.l / page.width, box.t / page.height, box.r / page.width, box.b / page.height


def _in_box(page: NativePage, box: Box, pad: float) -> dict[int, sideways.Chars]:
    area = _points(page, box, pad)
    return {d: inside for d, chars in page.chars.items() if (inside := sideways._inside(chars, area))}


def words_in(page: NativePage, box: Box, pad: float = BOX_PAD) -> list[Word]:
    """The text layer's words whose characters lie inside the box, in reading order (the direction with most
    characters first; each direction's text read where it runs left to right)."""
    found = _in_box(page, box, pad)
    out: list[Word] = []
    for group, direction in enumerate(sorted(found, key=lambda d: -len(found[d]))):
        upright = _upright(page, direction, found[direction])
        height = median(b.b - b.t for b, _ in upright) or 1.0
        for number, line in enumerate(_lines(upright)):
            for chars in _split_words(line, height):
                up = _union([b for b, _ in chars])
                out.append(Word(
                    "".join(t for _, t in chars), _fractions(page, _back(page, direction, up)),
                    group, number, (up.l, up.t, up.r, up.b),
                ))
    return out


def lines_in(page: NativePage, box: Box, pad: float = BOX_PAD) -> list[str]:
    """The text layer's lines inside the box: [] when nothing is there or text runs in more than one direction
    (the caller reads such a box from its words)."""
    found = _in_box(page, box, pad)
    if len(found) != 1:
        return []
    (direction, chars), = found.items()
    if sideways._right_to_left(chars):  # positions do not give a right-to-left script's reading order
        return []
    upright = _upright(page, direction, chars)
    height = median(b.b - b.t for b, _ in upright) or 1.0
    return [" ".join("".join(t for _, t in w) for w in _split_words(line, height)) for line in _lines(upright)]


def chars_box(page: NativePage, box: Box, pad: float = BOX_PAD) -> Box | None:
    """The box around the characters inside `box` (display frame), None when there are none."""
    found = [b for chars in _in_box(page, box, pad).values() for b, _ in chars]
    return _fractions(page, _union(found)) if found else None


def join_lines(lines: list[str], separator: str = " ") -> str:
    """Lines as one text. With a space between them, a line ending in a hyphen joins the next one as it is."""
    out = ""
    for line in lines:
        out += line if not out or (separator == " " and out.endswith("-")) else separator + line
    return out


def spotted_words(items: list[tuple[str, Box]]) -> list[Word]:
    """Words a model spotted (text, box as fractions of the page), in reading order, lines numbered as the page's."""
    if not items:
        return []
    boxes = [(BoundingBox(l=b[0], t=b[1], r=b[2], b=b[3], coord_origin=CoordOrigin.TOPLEFT), t) for t, b in items]
    out: list[Word] = []
    for number, line in enumerate(_lines(boxes)):
        for b, t in line:
            out.append(Word(t, (b.l, b.t, b.r, b.b), 0, number, (b.l, b.t, b.r, b.b)))
    return out


def words_text(words: list[Word]) -> str:
    return " ".join(w.text for w in words)


def spotted_in(words: list[Word], box: Box, pad: float = BOX_PAD) -> list[Word]:
    """Spotted words whose centre lies inside the box."""
    left, top, right, bottom = box
    return [
        w for w in words
        if left - pad <= (w.box[0] + w.box[2]) / 2 <= right + pad and top - pad <= (w.box[1] + w.box[3]) / 2 <= bottom + pad
    ]
