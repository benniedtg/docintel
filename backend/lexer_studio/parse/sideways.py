"""Tables whose text Docling cannot read in order: printed sideways on an upright page, or stored out of reading
order.

Orientation turns a whole page to its dominant text direction, so a wide table rotated onto a portrait page among
upright paragraphs stays sideways: TableFormer then reads it rotated (rows as columns). Such tables are recognized
again on a copy of the page turned to face them, and the cells mapped back onto the original page.

Separately, some PDFs store a line's glyphs as short runs, last run first ("ngiongO" for "Ongoing"). Docling makes
words of runs that follow each other left to right, and TableFormer joins a cell's words in stored order, so cell
text comes out scrambled ("ng i o ng O"), though every glyph is where it is printed. Where most of a table's cells
read differently from their glyphs in position order, and for every turned table, each cell's text is rebuilt from
the PDF's own characters, by position (never by reversing strings: runs keep their own order).

Each table checked gets a score, the share of its text read in reading order and direction, which caps its block's
confidence: layout and page-text scores cannot tell a scrambled table from a good one.

The check runs on each chunk where it was converted, right after (engine.convert): in the converter processes and
the helpers' (fanout.py) side by side, rather than on the whole document once every chunk is in, when it held back
the result (docs/parse-plan.md, Phase 4). A turned page is recognized in that same process.
"""

import logging
import math
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from docling.utils.locks import pypdfium2_lock
from docling_core.types.doc import BoundingBox, CoordOrigin, TableData
from docling_core.types.doc.items.table.table import TableItem

from lexer_studio.parse import engine
from lexer_studio.parse.adapter import _elements_by_page, _iou, _region
from lexer_studio.parse.budget import Deadline, chunk_timeout

log = logging.getLogger(__name__)

# A table is sideways when at least this share of the text cells in its region run in one direction other than
# left-to-right (with at least MIN_CELLS text cells); its text is out of reading order when at least this share of
# its cells read differently from their characters in position order.
MAJORITY = 0.6
MIN_CELLS = 10
# Characters closer than this (times the character height) belong to one word.
WORD_GAP = 0.2

Chars = list[tuple[BoundingBox, str]]  # display frame, top-left origin


def _direction(cell, page_height: float) -> int:
    """Where the text runs, in degrees clockwise from left-to-right in the page's display (0, 90, 180, 270)."""
    r = cell.rect.to_top_left_origin(page_height)
    return round(math.degrees(math.atan2(r.r_y1 - r.r_y0, r.r_x1 - r.r_x0)) / 90) * 90 % 360


def _rotate(box: BoundingBox, turn: int, width: float, height: float) -> BoundingBox:
    """A top-left-origin box on a width x height display, on that display turned clockwise by `turn` degrees."""

    def point(x: float, y: float) -> tuple[float, float]:
        if turn == 90:
            return height - y, x
        if turn == 180:
            return width - x, height - y
        if turn == 270:
            return y, width - x
        return x, y

    (x0, y0), (x1, y1) = point(box.l, box.t), point(box.r, box.b)
    return BoundingBox(l=min(x0, x1), t=min(y0, y1), r=max(x0, x1), b=max(y0, y1), coord_origin=CoordOrigin.TOPLEFT)


def _page_chars(pdf: pdfium.PdfDocument, page_no: int) -> dict[int, Chars]:
    """The page's characters with their boxes, in its display frame (the visible box, /Rotate applied), by the
    direction they run in that frame (as _direction); a character drawn twice at the same place (overprinted, see
    engine._without_overprints) once."""
    with pypdfium2_lock:  # pdfium is not thread-safe; page images may still be rendering
        page = pdf[page_no - 1]
        # The crop box within the media box, as the page is rendered and sized. Not get_cropbox(): pdfium reads only the
        # page's own boxes there and falls back to Letter when the page inherits them from the page tree.
        x0, y0, x1, y1 = page.get_bbox()
        rotation = page.get_rotation()
        textpage = page.get_textpage()
        raw = []
        for i in range(textpage.count_chars()):
            text = textpage.get_text_range(i, 1).replace("\ufffe", "-")  # pdfium marks a hyphen ending a line
            if text.strip():
                angle = math.degrees(pdfium_c.FPDFText_GetCharAngle(textpage.raw, i))  # clockwise, in the page's frame
                raw.append((textpage.get_charbox(i, loose=True), text, (round(angle / 90) * 90 + rotation) % 360))
        textpage.close()
        page.close()
    w, h = x1 - x0, y1 - y0
    out: dict[int, Chars] = defaultdict(list)
    placed: dict[str, list[BoundingBox]] = defaultdict(list)
    for (left, bottom, right, top), text, direction in raw:
        if not (x0 <= (left + right) / 2 <= x1 and y0 <= (bottom + top) / 2 <= y1):
            continue  # pdfium's text API ignores the crop box: another page's, on a spread cut in two (ingest)
        box = BoundingBox(l=left - x0, t=y1 - top, r=right - x0, b=y1 - bottom, coord_origin=CoordOrigin.TOPLEFT)
        if any(
            max(abs(box.l - b.l), abs(box.t - b.t), abs(box.r - b.r), abs(box.b - b.b)) <= engine.OVERPRINT_PT
            for b in placed[text]
        ):
            continue
        placed[text].append(box)
        out[direction].append((_rotate(box, rotation, w, h), text))
    return out


def _text(chars: Chars) -> str:
    """Text of characters by position: lines top to bottom (a character joins the line it overlaps by half its
    height), left to right within a line, a space where the gap is wider than a letter's spacing."""
    if not chars:
        return ""
    height = median(b.b - b.t for b, _ in chars) or 1.0
    lines: list[tuple[float, float, Chars]] = []  # top, bottom, characters
    for b, t in sorted(chars, key=lambda c: (c[0].t + c[0].b) / 2):
        for i, (top, bottom, members) in enumerate(lines):
            if min(bottom, b.b) - max(top, b.t) >= 0.5 * min(bottom - top, b.b - b.t):
                members.append((b, t))
                lines[i] = (min(top, b.t), max(bottom, b.b), members)
                break
        else:
            lines.append((b.t, b.b, [(b, t)]))
    out = ""
    for _, _, members in sorted(lines, key=lambda line: line[0]):
        words, previous = "", None
        for b, t in sorted(members, key=lambda c: c[0].l):
            if previous is not None and b.l - previous.r > WORD_GAP * height:
                words += " "
            words += t
            previous = b
        out += words if not out or out.endswith("-") else " " + words
    return out.strip()


def _inside(chars: Chars, box: BoundingBox) -> Chars:
    return [
        (b, t) for b, t in chars
        if box.l - 1 <= (b.l + b.r) / 2 <= box.r + 1 and box.t - 1 <= (b.t + b.b) / 2 <= box.b + 1
    ]


def _key(text: str) -> str:
    """Text as compared with a positional reading: NFKC, without whitespace or control characters, every dash a
    hyphen and every quote mark a straight one (Docling writes them so)."""
    out = []
    for ch in unicodedata.normalize("NFKC", text):
        category = unicodedata.category(ch)
        if ch.isspace() or category == "Cc":
            continue
        out.append("-" if category == "Pd" or ch == "\u2212" else "'" if category in ("Pi", "Pf") or ch in "'\"" else ch)
    return "".join(out)


def _agreement(table: TableItem, chars: Chars, page_height: float) -> float | None:
    """Share of the table's cells (of two characters or more, with characters inside) whose text reads as their
    characters do in position order; None if there are none."""
    compared = agreed = 0
    for cell in table.data.table_cells:
        key = _key(cell.text)
        if cell.bbox is None or len(key) < 2:
            continue
        read = _key(_text(_inside(chars, cell.bbox.to_top_left_origin(page_height))))
        if read:
            compared += 1
            agreed += read == key
    return agreed / compared if compared else None


def _right_to_left(chars: Chars) -> bool:
    """Whether any character is from a right-to-left script, whose reading order positions do not give."""
    return any(unicodedata.bidirectional(t[0]) in ("R", "AL") for _, t in chars)


def _rebuilt(table: TableItem, chars: Chars, page_height: float, place=None) -> TableData:
    """The table's data with each cell's text read from `chars` (in the frame of the cells' boxes); `place` maps a
    cell box onto the original page, when the cells come from a turned copy."""
    cells = []
    for cell in table.data.table_cells:
        update = {}
        if cell.bbox is not None:
            box = cell.bbox.to_top_left_origin(page_height)
            update["text"] = _text(_inside(chars, box)) or cell.text
            if place is not None:
                update["bbox"] = place(box)
        cells.append(cell.model_copy(update=update))
    return TableData(num_rows=table.data.num_rows, num_cols=table.data.num_cols, table_cells=cells)


def _turned(pdf: pdfium.PdfDocument, page_no: int, turn: int, full_page_ocr: bool, deadline: Deadline):
    """Recognize the page turned clockwise by `turn`, in this process; the conversion, or None if out of time."""
    timeout = chunk_timeout(1, deadline)
    if timeout <= 0:
        return None
    with tempfile.TemporaryDirectory(prefix="lexer-studio-turned-") as tmp:
        path = Path(tmp) / "turned.pdf"
        with pypdfium2_lock:
            out = pdfium.PdfDocument.new()
            out.import_pages(pdf, [page_no - 1])
            out[0].set_rotation((pdf[page_no - 1].get_rotation() + turn) % 360)
            out.save(path)
            out.close()
        return engine.convert_pages(path, None, None, full_page_ocr, timeout)[0]


def upright_tables(runs: list[engine.Run], pdf_path: Path, deadline: Deadline) -> tuple[int, int]:
    """Fix, in place, the tables of passes that read native text, and score each one checked (run.table_checks).
    Returns (tables recognized again turned, tables whose cell text was rebuilt from character positions)."""
    turned_count = rebuilt_count = 0
    with pypdfium2_lock:
        pdf = pdfium.PdfDocument(pdf_path)
    chars_by_page: dict[int, dict[int, Chars]] = {}
    try:
        for run in runs:
            if run.full_page_ocr:  # OCR'd text: the PDF's characters are not what was read
                continue
            completed = {p.page_no for p in run.result.pages}
            elements = _elements_by_page(run.result)
            for table in run.result.document.tables:
                page_no = table.prov[0].page_no
                if page_no not in completed:
                    continue
                size = run.result.document.pages[page_no].size
                box = table.prov[0].bbox.to_top_left_origin(size.height)
                region = _region(elements[page_no], box)
                if region is None or len(region.cells) < MIN_CELLS:
                    continue
                if page_no not in chars_by_page:
                    chars_by_page[page_no] = _page_chars(pdf, page_no)
                # Only characters running the way the structure was recognized read by position; cells of others
                # (such as vertical headings in an upright table) keep Docling's text.
                chars = {d: _inside(c, box) for d, c in chars_by_page[page_no].items()}
                if not any(chars.values()) or any(_right_to_left(c) for c in chars.values()):
                    continue  # an image region (OCR'd), or right-to-left text, whose order positions do not give
                directions = Counter(_direction(c, size.height) for c in region.cells)
                direction, count = directions.most_common(1)[0]
                sideways = direction != 0 and count >= MAJORITY * len(region.cells)
                if sideways and _turn(table, run, pdf, page_no, direction, size, box, chars.get(direction, []), deadline):
                    turned_count += 1
                    run.table_checks[table.self_ref] = round(count / len(region.cells), 3)
                    continue
                aligned = directions[0] / len(region.cells)
                agreement = _agreement(table, chars.get(0, []), size.height)
                if agreement is not None and agreement <= 1 - MAJORITY:
                    table.data = _rebuilt(table, chars.get(0, []), size.height)
                    rebuilt_count += 1
                    agreement = 1.0
                    log.info("page %d: table text out of reading order, read by position", page_no)
                run.table_checks[table.self_ref] = round(min(aligned, 1.0 if agreement is None else agreement), 3)
    finally:
        with pypdfium2_lock:
            pdf.close()
    return turned_count, rebuilt_count


def _turn(table: TableItem, run: engine.Run, pdf: pdfium.PdfDocument, page_no: int, direction: int, size, box,
          chars: Chars, deadline: Deadline) -> bool:
    """Recognize a sideways table again on its page turned so that its text reads left to right, and replace its
    data with the cells found there, text read by position and boxes mapped back; False if out of time or the
    table is not found again."""
    turn = (360 - direction) % 360  # clockwise
    result = _turned(pdf, page_no, turn, run.full_page_ocr, deadline)
    if result is None or not result.document.tables:
        return False
    turned_size = result.document.pages[1].size
    back = (360 - turn) % 360

    def place(b: BoundingBox) -> BoundingBox:
        return _rotate(b, back, turned_size.width, turned_size.height)

    best = max(result.document.tables, key=lambda t: _iou(place(t.prov[0].bbox.to_top_left_origin(turned_size.height)), box))
    if _iou(place(best.prov[0].bbox.to_top_left_origin(turned_size.height)), box) < 0.5:
        return False
    turned_chars = [(_rotate(b, turn, size.width, size.height), t) for b, t in chars]
    table.data = _rebuilt(best, turned_chars, turned_size.height, place)
    log.info("page %d: sideways table recognized again, turned %d degrees", page_no, turn)
    return True
