"""Generate the M1 fixture set with ground truth.

Run: uv run python -m tests.fixtures.make_fixtures [--overlay]

Ground-truth boxes are normalized (0-1), top-left origin, in each page's display
frame (after /Rotate), matching the ParseResult bbox convention.
"""

import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import getAscentDescent, stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Table, TableStyle

OUT = Path(__file__).parent / "generated"
W, H = letter
SCAN_DPI = 200
BODY = ("Helvetica", 10.5, 14)  # font, size, leading

TEXT = {
    "summary": (
        "Northwind moved 18.4 million parcels this year, up 9 percent on 2025, while cutting the average "
        "cost per parcel by 4 percent. Growth came mainly from same-day metro delivery and from two new "
        "cross-dock facilities. On-time delivery reached 96.2 percent across all regions."
    ),
    "left": (
        "The northern and eastern regions led volume growth. Northern depots absorbed the new grocery "
        "contract without adding night shifts, and eastern routes were re-planned around the new ring "
        "road, saving roughly 11 minutes per route."
    ),
    "right": (
        "Southern and western regions grew more slowly. Driver shortages in the west delayed the launch "
        "of weekend collections until the third quarter, and the southern hub spent six weeks on a "
        "sorter upgrade that is now complete."
    ),
    "outlook": (
        "For 2027 we expect volumes to grow between 6 and 8 percent. Capital spending will focus on "
        "electric vans for metro routes and on automating returns processing at the two largest hubs."
    ),
    "risks": (
        "The main risks are fuel and electricity prices, continued driver shortages, and the renewal of "
        "the grocery contract, which accounts for 14 percent of revenue and expires in September."
    ),
    "conclusion": (
        "The network is larger, faster and cheaper to run than a year ago. The priority for 2027 is "
        "to hold service levels while the fleet transition gets under way."
    ),
}

BULLETS = [
    "Opened cross-dock facilities in Melbourne and Perth.",
    "Rolled out route optimisation to all 412 metro vans.",
    "Cut damaged-parcel claims by 22 percent.",
]


# --- ground-truth recording -------------------------------------------------


def _norm(x0: float, y0: float, x1: float, y1: float) -> list[float]:
    """PDF points (bottom-left origin) -> normalized top-left [left, top, right, bottom]."""
    return [round(x0 / W, 4), round((H - y1) / H, 4), round(x1 / W, 4), round((H - y0) / H, 4)]


class Recorder:
    """Draws onto a reportlab canvas and records a ground-truth box for everything drawn."""

    def __init__(self, path: Path, overprint: bool = False, **canvas_kwargs):
        self.c = Canvas(str(path), pagesize=letter, **canvas_kwargs)
        self.pages: list[list[dict]] = [[]]
        # overprint: draw every string a second time on the same spot through another resource name for the
        # same font, as some publishing tools do (PDF readers merge a repeat that uses the same font resource).
        self.overprint = overprint

    def _draw(self, x: float, y: float, text: str, font: str, size: float) -> None:
        self.c.setFont(font, size)
        self.c.drawString(x, y, text)
        if self.overprint:
            alias = f"{font}-Overprint"
            if alias not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(pdfmetrics.Font(alias, font, "WinAnsiEncoding"))
            self.c.setFont(alias, size)
            self.c.drawString(x, y, text)

    def _add(self, text: str, kind: str, box: tuple[float, float, float, float], **extra) -> None:
        self.pages[-1].append({"text": text, "kind": kind, "bbox": _norm(*box), **extra})

    def line(self, text: str, x: float, y: float, font: str = "Helvetica", size: float = 10.5, center: bool = False):
        width = stringWidth(text, font, size)
        if center:
            x -= width / 2
        self._draw(x, y, text, font, size)
        ascent, descent = getAscentDescent(font, size)
        self._add(text, "line", (x, y + descent, x + width, y + ascent))

    def paragraph(self, text: str, x: float, y: float, width: float) -> float:
        """Draw wrapped text with its first baseline at y. Returns the y below the paragraph."""
        font, size, leading = BODY
        lines = simpleSplit(text, font, size, width)
        ascent, descent = getAscentDescent(font, size)
        for i, ln in enumerate(lines):
            self._draw(x, y - i * leading, ln, font, size)
        last = y - (len(lines) - 1) * leading
        right = x + max(stringWidth(ln, font, size) for ln in lines)
        self._add(text, "block", (x, last + descent, right, y + ascent))
        return last - leading * 1.6

    def table(self, data: list[list[str]], style: TableStyle, x: float, top: float, col_widths, **extra) -> float:
        t = Table(data, colWidths=col_widths)
        t.setStyle(style)
        w, h = t.wrapOn(self.c, W, H)
        t.drawOn(self.c, x, top - h)
        cells = " ".join(c for row in data for c in row if c)
        self._add(cells, "table", (x, top - h, x + w, top), n_rows=len(data), n_cols=len(data[0]), **extra)
        return top - h - 24

    def image(self, img: Image.Image, x: float, y: float, w: float, h: float, text: str) -> None:
        """A raster region; its text must be found by OCR somewhere inside it (no single-block IoU)."""
        self.c.drawImage(ImageReader(img), x, y, w, h)
        self._add(text, "region", (x, y, x + w, y + h))

    def show_page(self) -> None:
        self.c.showPage()
        self.pages.append([])

    def save(self) -> list[list[dict]]:
        self.c.save()
        return [p for p in self.pages if p]


# --- page images -------------------------------------------------------------


def render(pdf_path: Path, index: int, dpi: int = SCAN_DPI) -> Image.Image:
    pdf = pdfium.PdfDocument(pdf_path)
    img = pdf[index].render(scale=dpi / 72).to_pil().convert("L")
    pdf.close()
    return img


def scanify(img: Image.Image, seed: int) -> Image.Image:
    """Make a clean render look scanned: grey speckle noise and a slightly lifted black level."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(img, dtype=np.float32)
    arr = arr * 0.92 + 12 + rng.normal(0, 9, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def image_pdf(images: list[Image.Image], path: Path) -> None:
    images[0].save(path, "PDF", resolution=SCAN_DPI, save_all=True, append_images=images[1:])


# --- fixtures ----------------------------------------------------------------


def digital(path: Path, overprint: bool = False) -> list[list[dict]]:
    r = Recorder(path, overprint=overprint)
    font, _, _ = BODY
    r.line("Northwind Logistics Annual Operations Report 2026", 72, 728, "Helvetica-Bold", 18)
    r.line("1. Executive Summary", 72, 690, "Helvetica-Bold", 13)
    y = r.paragraph(TEXT["summary"], 72, 668, 468)
    r.line("2. Regional Performance", 72, y, "Helvetica-Bold", 13)
    y -= 22
    y_left = r.paragraph(TEXT["left"], 72, y, 222)
    y_right = r.paragraph(TEXT["right"], 318, y, 222)
    y = min(y_left, y_right)
    r.line("2.1 Key Initiatives", 72, y, "Helvetica-Bold", 11.5)
    y -= 20
    for b in BULLETS:
        r.line(f"• {b}", 84, y, font, 10.5)
        y -= 16
    r.line("Page 1 of 2", W / 2, 40, font, 9, center=True)
    r.show_page()

    r.line("3. Outlook", 72, 728, "Helvetica-Bold", 13)
    y = r.paragraph(TEXT["outlook"], 72, 706, 468)
    r.line("3.1 Risks", 72, y, "Helvetica-Bold", 11.5)
    y = r.paragraph(TEXT["risks"], 72, y - 22, 468)
    r.line("4. Conclusion", 72, y, "Helvetica-Bold", 13)
    r.paragraph(TEXT["conclusion"], 72, y - 22, 468)
    r.line("Page 2 of 2", W / 2, 40, font, 9, center=True)
    return r.save()


def stamp_image() -> Image.Image:
    """A scanned approval stamp, embedded as an image region on a digital page."""
    tmp = OUT / "_stamp.pdf"
    c = Canvas(str(tmp), pagesize=(300, 90))
    c.setStrokeColor(colors.black)
    c.setLineWidth(2)
    c.rect(4, 4, 292, 82)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(16, 58, "APPROVED FOR RELEASE")
    c.setFont("Helvetica", 11)
    c.drawString(16, 36, "Signed: J. Smith, Operations Director")
    c.drawString(16, 18, "Date: 1 October 2026")
    c.save()
    img = scanify(render(tmp, 0), seed=7)
    tmp.unlink()
    return img


def mixed_page3(path: Path) -> list[list[dict]]:
    r = Recorder(path)
    r.line("5. Approval", 72, 728, "Helvetica-Bold", 13)
    y = r.paragraph(TEXT["conclusion"], 72, 706, 468)
    r.image(stamp_image(), 72, y - 150, 300, 90, "APPROVED FOR RELEASE Signed: J. Smith, Operations Director")
    return r.save()


def tables(path: Path) -> list[list[dict]]:
    r = Recorder(path)
    r.line("Quarterly Results", 72, 728, "Helvetica-Bold", 16)

    merged = [
        ["Region", "2025", "", "2026", ""],
        ["", "Q1", "Q2", "Q1", "Q2"],
        ["North", "1,204", "1,310", "1,422", "1,501"],
        ["South", "982", "1,045", "1,101", "1,187"],
        ["East", "1,560", "1,602", "1,688", "1,742"],
        ["West", "870", "901", "955", "1,010"],
        ["Total", "4,616", "4,858", "5,166", "5,440"],
    ]
    style = TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.6, colors.black),
        ("SPAN", (0, 0), (0, 1)),
        ("SPAN", (1, 0), (2, 0)),
        ("SPAN", (3, 0), (4, 0)),
        ("FONTNAME", (0, 0), (-1, 1), "Helvetica-Bold"),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ])
    spans = [{"text": "Region", "row_span": 2, "col_span": 1}, {"text": "2025", "row_span": 1, "col_span": 2},
             {"text": "2026", "row_span": 1, "col_span": 2}]
    y = r.table(merged, style, 72, 700, [110, 70, 70, 70, 70], name="merged_header", spans=spans, header_rows=2)

    r.line("Purchase order 4471", 72, y, "Helvetica-Bold", 12)
    borderless = [["Item", "Qty", "Unit price", "Amount"]] + [
        [name, str(q), f"{p:.2f}", f"{q * p:,.2f}"]
        for name, q, p in [("Pallet wrap", 40, 18.5), ("Barcode labels", 12, 42.0), ("Hand scanner", 3, 389.0),
                           ("Safety vests", 25, 14.9), ("Tape dispensers", 10, 22.75), ("Cable ties", 200, 0.35)]
    ]
    style = TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
    ])
    r.table(borderless, style, 72, y - 14, [170, 60, 90, 100], name="borderless")
    r.show_page()

    r.line("Staffing by department", 72, 728, "Helvetica-Bold", 12)
    row_headers = [["", "Headcount", "Turnover %", "Training hrs"]] + [
        [d, str(n), f"{t:.1f}", str(h)]
        for d, n, t, h in [("Warehouse", 812, 14.2, 18), ("Transport", 655, 11.8, 22), ("Office", 143, 6.1, 12),
                           ("Customer service", 97, 17.5, 26), ("Management", 58, 4.3, 30)]
    ]
    style = TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
    ])
    y = r.table(row_headers, style, 72, 710, [150, 90, 90, 90], name="row_headers")

    header = ["Date", "Reference", "Description", "Amount"]
    rng = random.Random(3)
    rows = [
        [f"2026-09-{d:02d}", f"TX-{10400 + d}", rng.choice(["Fuel card", "Tolls", "Depot rent", "Van lease", "Parts"]),
         f"{rng.uniform(80, 4000):,.2f}"]
        for d in range(1, 31)
    ]
    style = TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (-1, 0), (-1, -1), "RIGHT"),
    ])
    r.line("Transactions, September 2026", 72, y, "Helvetica-Bold", 12)
    r.table([header] + rows[:16], style, 72, y - 14, [90, 90, 160, 90], name="continued_part1")
    r.show_page()
    r.table([header] + rows[16:], style, 72, 740, [90, 90, 160, 90], name="continued_part2")
    return r.save()


def broken_text(path: Path, source: Path, boxes: list[dict]) -> None:
    """Page image with an invisible, garbage text layer: what a PDF with broken font encoding looks like."""
    c = Canvas(str(path), pagesize=letter)
    c.drawImage(ImageReader(render(source, 0)), 0, 0, W, H)
    rng = random.Random(5)
    for b in boxes:
        left, top, _, bottom = b["bbox"]
        garbage = "".join(f"/G{rng.randint(10, 99)}" for _ in range(max(2, len(b["text"]) // 3)))
        t = c.beginText(left * W, H - bottom * H + 2)
        t.setTextRenderMode(3)  # invisible
        t.setFont("Helvetica", 9)
        t.textLine(garbage[:400])
        c.drawText(t)
    c.save()


def merge(parts: list[tuple[Path, list[int]]], path: Path, rotations: list[int] | None = None) -> None:
    out = pdfium.PdfDocument.new()
    for src, pages in parts:
        doc = pdfium.PdfDocument(src)
        out.import_pages(doc, pages)
        doc.close()
    for i, rot in enumerate(rotations or []):
        out[i].set_rotation(rot)
    out.save(path)
    out.close()


def sideways(source: Path, path: Path) -> None:
    """source's first page drawn sideways on a landscape page with no /Rotate, as publishing tools lay out wide
    tables: page 1 turned counter-clockwise (text runs upward), page 2 clockwise (text runs downward)."""
    src = pdfium.PdfDocument(source)
    w, h = src[0].get_size()
    out = pdfium.PdfDocument.new()
    for matrix in (pdfium.PdfMatrix(0, 1, -1, 0, h, 0), pdfium.PdfMatrix(0, -1, 1, 0, 0, w)):
        page = out.new_page(h, w)
        content = src.page_as_xobject(0, out).as_pageobject()
        content.transform(matrix)
        page.insert_obj(content)
        page.gen_content()
    out.save(path)
    out.close()
    src.close()


COLUMN_TEXT = (
    "Depot teams log every van check before the first route of the day. A missed check is reported to the shift "
    "lead, who holds the van until it is done. Checks cover tyres, lights, brakes, mirrors and the load restraint "
    "straps, and take about ten minutes per van. Results are kept for twelve months and reviewed each quarter."
)


def _columns(c: Canvas, gap: float, heading: str | None) -> None:
    """A landscape page set in two columns `gap` points apart, centred, under an optional heading across both."""
    width, height = c._pagesize
    column = (width - 2 * 54 - gap) / 2
    top = height - 72
    if heading:
        c.setFont("Helvetica-Bold", 16)
        c.drawCentredString(width / 2, top, heading)
        top -= 36
    c.setFont(*BODY[:2])
    for x in (54, 54 + column + gap):
        for i, line in enumerate(simpleSplit(" ".join([COLUMN_TEXT] * 3), BODY[0], BODY[1], column)):
            c.drawString(x, top - i * BODY[2], line)
    c.showPage()


def spread(path: Path, sheets: list[tuple[tuple[Path, int], tuple[Path, int]]], scratch: Path) -> None:
    """Two-page spreads: each pair of (PDF, page index) drawn side by side on one landscape sheet, as a print
    layout exports facing pages. Then two landscape pages in two columns that are not spreads: one under a heading
    across the centre, one with a 20 pt column gap and nothing across it."""
    out = pdfium.PdfDocument.new()
    for left, right in sheets:
        docs = [pdfium.PdfDocument(src) for src, _ in (left, right)]
        w, h = docs[0][left[1]].get_size()
        page = out.new_page(2 * w, h)
        for x, doc, (_, index) in ((0, docs[0], left), (w, docs[1], right)):
            content = doc.page_as_xobject(index, out).as_pageobject()
            content.transform(pdfium.PdfMatrix(1, 0, 0, 1, x, 0))
            page.insert_obj(content)
        page.gen_content()
        for doc in docs:
            doc.close()
    c = Canvas(str(scratch), pagesize=(H, W))
    _columns(c, gap=36, heading="Daily vehicle checks")
    _columns(c, gap=20, heading=None)
    c.save()
    columns = pdfium.PdfDocument(scratch)
    out.import_pages(columns, [0, 1])
    columns.close()
    out.save(path)
    out.close()


# A workforce table as annual reports print them (Table B1 of one, cut down): group headings over three columns
# each, two-line column headings, and wide, so often laid sideways on a portrait page. That report's PDF stores each
# line of text as short glyph runs, last run first ("ngiongO" for "Ongoing"): the glyphs' positions are right, their
# order in the content stream is not.
TABLE_GROUPS = ["Ongoing", "Casual"]  # each over three columns
TABLE_HEADINGS = ["Classification"] + ["Male", "Female", "Non-|binary"] * 2 + ["Grand|total"]  # "|" breaks a line
TABLE_BODY = [
    ["SES1", "22", "36", "–", "–", "–", "–", "58"],
    ["EL2", "114", "152", "1", "–", "1", "–", "268"],
    ["APS2", "11", "13", "1", "1,252", "44", "–", "1,321"],
    ["TOTAL", "147", "201", "2", "1,252", "45", "–", "1,647"],
]
TABLE_COLS = [72, 40, 42, 46, 40, 42, 46, 44]  # column widths, points
TABLE_ROWS = [18, 26] + [18] * len(TABLE_BODY)  # row heights: group headings, headings, body
GLYPH_RUNS = (1, 2, 3)  # lengths of the glyph runs a line is stored as, in turn


def _glyph_runs(text: str) -> list[tuple[int, str]]:
    """text split into glyph runs: (offset, run)."""
    out, i, k = [], 0, 0
    while i < len(text):
        n = GLYPH_RUNS[k % len(GLYPH_RUNS)]
        out.append((i, text[i : i + n]))
        i, k = i + n, k + 1
    return out


def _workforce_table(c: Canvas, reverse: bool) -> list[dict]:
    """Draw the workforce table with its top-left corner at the canvas's origin, y growing down; `reverse`: each
    line's glyph runs drawn last to first. Returns the cells as they should be read: row, col, row_span, col_span,
    text and box (x0, y0, x1, y1) in that frame."""
    font, size = "Helvetica", 8
    lefts = [sum(TABLE_COLS[:k]) for k in range(len(TABLE_COLS) + 1)]
    tops = [sum(TABLE_ROWS[:r]) for r in range(len(TABLE_ROWS) + 1)]
    width, height = lefts[-1], tops[-1]
    c.setLineWidth(0.6)
    c.rect(0, -height, width, height)
    for t in tops[1:-1]:
        c.line(0, -t, width, -t)
    for k, x in enumerate(lefts[1:-1], start=1):
        c.line(x, -(tops[0] if (k - 1) % 3 == 0 else tops[1]), x, -height)  # group headings span three columns
    c.setFont(font, size)

    def write(text: str, x: float, baseline: float) -> None:
        runs = _glyph_runs(text)
        for i, run in reversed(runs) if reverse else runs:
            c.drawString(x + stringWidth(text[:i], font, size), -baseline, run)

    def cell(row: int, col: int, span: int, text: str, align: str) -> dict:
        lines = text.split("|")
        left, right, top = lefts[col], lefts[col + span], tops[row]
        for i, line in enumerate(lines):
            w = stringWidth(line, font, size)
            x = {"left": left + 4, "right": right - 4 - w, "center": (left + right - w) / 2}[align]
            write(line, x, top + (12.5 if len(lines) == 1 else 10.5 + 10 * i))
        joined = "".join(line if line.endswith("-") else line + " " for line in lines).strip()
        return {"row": row, "col": col, "row_span": 1, "col_span": span, "text": joined,
                "box": (left, top, right, tops[row + 1])}

    cells = [cell(0, 1 + 3 * g, 3, name, "center") for g, name in enumerate(TABLE_GROUPS)]
    for r, row in enumerate([TABLE_HEADINGS, *TABLE_BODY], start=1):
        cells += [cell(r, k, 1, text, "left" if k == 0 else "right") for k, text in enumerate(row)]
    return cells


def rotated_tables(path: Path) -> list[dict]:
    """The workforce table drawn as its source PDF draws it, under a heading and paragraphs, on eight portrait pages:
    1. upright, glyph runs in reading order (the control);
    2. upright, runs last first;
    3-5. on a page that is otherwise upright, the table's text running up, down, and upside down;
    6-8. the whole page drawn turned, its text running up (as that report's next page is), down, and upside down,
       with no /Rotate: orientation turns it upright with /Rotate 90, 270 and 180.
    Pages 2-8 store runs last first. Returns each page's expected /Rotate and the table's cells, boxes normalized in
    the page's display frame."""
    w, h = letter
    c = Canvas(str(path), pagesize=letter)
    prose = [
        "Tables B1 to B3 show workforce statistics for 2025-26, including staffing numbers and",
        "employment type (ongoing, non-ongoing or casual), substantive classification, gender,",
        "location and diversity information. Please note: workforce data tables exclude the",
        "Secretary and statutory office holders, whose positions were occupied by public office",
        "holders. Figures are headcounts at 30 June and include staff on leave.",
    ]
    # Each page's layout turned counter-clockwise by this many degrees: (where its origin goes on the page, the /Rotate
    # that shows it upright, whether it is landscape)
    layouts = {0: ((0, 0), 0, False), 90: ((w, 0), 90, True), -90: ((0, h), 270, True), 180: ((w, h), 180, False)}
    out = []
    # (the page's layout turned, the table turned counter-clockwise by this many degrees about its top-left corner,
    # that corner in the layout, runs last first)
    for layout, turn, (tx, ty), reverse in [
        (0, 0, (120, 560), False),
        (0, 0, (120, 560), True),
        (0, 90, (240, 160), True),
        (0, -90, (356, 532), True),
        (0, 180, (492, 300), True),
        (90, 0, (120, 430), True),
        (-90, 0, (120, 430), True),
        (180, 0, (120, 560), True),
    ]:
        origin, rotation, landscape = layouts[layout]
        lw, lh = (h, w) if landscape else (w, h)
        c.saveState()
        c.translate(*origin)
        c.rotate(layout)
        c.setFont("Helvetica-Bold", 14)
        c.drawString(72, lh - 72, "Appendix B: Workforce statistics")
        c.setFont("Helvetica", 10.5)
        for i, line in enumerate(prose):  # more text than the table has, so the table is what is sideways
            c.drawString(72, lh - 96 - 14 * i, line)
        c.translate(tx, ty)
        c.rotate(turn)
        cells = _workforce_table(c, reverse)
        c.restoreState()
        c.showPage()
        cos, sin = round(math.cos(math.radians(turn))), round(math.sin(math.radians(turn)))
        for cell in cells:
            x0, y0, x1, y1 = cell.pop("box")
            # table frame (x, y down) -> canvas (x, -y) -> layout (y up), which /Rotate displays upright
            xs, ys = zip(*((tx + cos * x + sin * y, ty + sin * x - cos * y) for x in (x0, x1) for y in (y0, y1)))
            cell["box"] = [round(min(xs) / lw, 4), round(1 - max(ys) / lh, 4), round(max(xs) / lw, 4), round(1 - min(ys) / lh, 4)]
        out.append({"rotation": rotation, "cells": cells})
    c.save()
    return out


# --- handbook: a longer, fictional document for chunking and search (M2a) ----------------------------------------

HANDBOOK_INTRO = (
    "This handbook sets out how Northwind runs its depots, vans and parcel network. It applies to every employee "
    "and contractor working at a Northwind site. Where a local procedure conflicts with this handbook, the handbook "
    "wins unless the regional director has approved the exception in writing."
)

# (heading, paragraphs, bullet items)
HANDBOOK_SECTIONS: list[tuple[str, list[str], list[str]]] = [
    ("Returns processing", [
        "Customers can return a parcel within 30 days of delivery. Drivers collect returns on their normal route and "
        "scan each one with the code RET at the doorstep. At the depot, returns go to the yellow cages beside dock 1 "
        "and are sorted before 10 am the next working day.",
        "Items that arrive damaged are photographed on the inspection bench before anyone opens the outer packaging.",
    ], []),
    ("Damaged parcel claims", [
        "A customer claim for a damaged parcel must be logged within 48 hours in the claims system. The depot manager "
        "can approve claims up to 250 dollars; larger claims go to the regional claims team, which answers within five "
        "working days. Keep the packaging for 14 days, because insurers may ask to inspect it.",
    ], []),
    ("Fuel cards", [
        "Every diesel van carries one fuel card linked to its registration. Cards work only at approved stations and "
        "are limited to 120 litres per day. A lost card must be reported to the fleet desk on extension 4410 straight "
        "away, so it can be blocked before anyone else uses it.",
    ], []),
    ("Driver hours and rest", [
        "Drivers may work at most 10 hours of driving time in a day and must take a 30-minute break after five and a "
        "half hours behind the wheel. Between two shifts there must be at least 11 hours of rest.",
        "The telematics unit records driving time automatically, and supervisors review the weekly report every Monday.",
    ], []),
    ("Daily vehicle checks", [
        "Before the first run of the day, the driver walks around the van and completes the checklist on the handheld. "
        "A van that fails any check stays in the yard until the workshop clears it.",
    ], [
        "Tyre tread depth of at least 3 mm on every tyre.",
        "Headlights, indicators and brake lights working.",
        "Mirrors clean and correctly adjusted.",
        "Load restraints and the roller door lock in place.",
        "Fire extinguisher sealed and within its service date.",
    ]),
    ("Cold-chain deliveries", [
        "Chilled parcels travel in insulated boxes with a data logger that records the temperature every five minutes. "
        "Medicines must stay between 2 and 8 degrees Celsius for the whole journey.",
        "If the logger shows an excursion longer than 20 minutes, the parcel is quarantined and the pharmacy is told "
        "before the end of the shift.",
    ], []),
    ("Dangerous goods", [
        "Only drivers with a current dangerous goods certificate may carry lithium batteries above 100 watt-hours, "
        "aerosols in bulk or flammable liquids. Such parcels carry an orange diamond label and ride in the locked "
        "compartment behind the bulkhead. Never accept a dangerous goods parcel without its signed declaration.",
    ], []),
    ("Electric van charging", [
        "Electric vans charge overnight on the depot chargers, which are scheduled to start after 10 pm when power is "
        "cheapest. A van should leave the yard with at least 90 percent charge.",
        "Drivers who need a top-up during the day use the rapid chargers at the Perth and Melbourne hubs, which take "
        "about 40 minutes.",
    ], []),
    ("Depot security", [
        "Staff enter depots with their photo badge; visitors sign in at reception and wear a red lanyard. CCTV covers "
        "every dock and the yard, and recordings are kept for 30 days unless the police ask for them. The last person "
        "to leave sets the alarm and logs the time in the security book.",
    ], []),
    ("Customer complaints", [
        "A complaint is acknowledged within one working day. The customer service team owns it until it is closed, and "
        "may refund delivery charges up to 50 dollars without approval.",
        "Complaints that mention injury, discrimination or the media are escalated to the regional director at once.",
    ], []),
    ("Weekend collections", [
        "Weekend collections run on Saturdays from 8 am to 2 pm in metro areas. Customers book them online by Thursday "
        "midnight. Drivers on weekend shifts receive a 25 percent allowance on top of their base rate.",
    ], []),
    ("Lost property", [
        "Items found in vans or at depots are logged and kept for 90 days. After that, valuables go to the police and "
        "other items are donated to charity.",
    ], []),
    ("Overtime", [
        "Overtime needs the shift supervisor's approval before it is worked. It is paid at time and a half on weekdays "
        "and double time on public holidays.",
    ], []),
    ("Training", [
        "New drivers complete a five-day induction, including two days riding with a mentor. Forklift operators renew "
        "their licence every three years, and first-aid officers every two years.",
    ], []),
    ("Parcel size limits", [
        "A standard parcel may weigh up to 25 kilograms and measure up to 120 centimetres on its longest side. Heavier "
        "items up to 70 kilograms travel as bulky freight, which needs two people to lift.",
    ], []),
]

HANDBOOK_SORTER = (
    "The parcel sorter at each hub is serviced every 500 running hours, or monthly if that comes first. The belt "
    "tension and the photo-eyes are checked at every service.",
    "Inbound parcels enter at the induction belt, pass the scanning arch, and leave by one of twelve chutes, one per "
    "route group.",
)

HANDBOOK_INCIDENTS = [
    ["Code", "Incident", "Report to"],
    ["INC-01", "Slip, trip or fall", "Depot manager"],
    ["INC-02", "Vehicle collision", "Fleet desk, and police if anyone is hurt"],
    ["INC-03", "Theft from vehicle", "Security team"],
    ["INC-04", "Dog bite", "Depot manager"],
    ["INC-05", "Near miss", "Safety team"],
    ["INC-06", "Spill of dangerous goods", "Safety team and fire service"],
]

# (depot, code, manager, loading docks, electric vans)
HANDBOOK_DEPOTS = [
    ("Perth Central", "DEP-PER-01", "Alice Moreno", 14, 22), ("Perth Airport", "DEP-PER-02", "Ben Okafor", 9, 6),
    ("Fremantle Docks", "DEP-FRE-01", "Chloe Nguyen", 11, 4), ("Melbourne North", "DEP-MEL-01", "Daniel Price", 18, 31),
    ("Melbourne West", "DEP-MEL-02", "Erin Walsh", 12, 15), ("Geelong", "DEP-GEE-01", "Farid Haddad", 7, 3),
    ("Sydney Olympic Park", "DEP-SYD-01", "Grace Liu", 20, 28), ("Sydney Botany", "DEP-SYD-02", "Hamish Reid", 16, 12),
    ("Newcastle", "DEP-NEW-01", "Isla Carter", 8, 5), ("Wollongong", "DEP-WOL-01", "Jonah Silva", 6, 2),
    ("Brisbane Eagle Farm", "DEP-BNE-01", "Kira Patel", 17, 19), ("Gold Coast", "DEP-GLD-01", "Liam Foster", 9, 7),
    ("Sunshine Coast", "DEP-SUN-01", "Maya Brooks", 6, 4), ("Townsville", "DEP-TSV-01", "Noah Kim", 5, 1),
    ("Cairns", "DEP-CNS-01", "Olivia Grant", 5, 2), ("Darwin Port", "DEP-DRW-01", "Priya Shah", 4, 0),
    ("Adelaide Wingfield", "DEP-ADL-01", "Quinn Murphy", 13, 10), ("Mount Gambier", "DEP-MGB-01", "Ruby Evans", 3, 1),
    ("Hobart", "DEP-HBA-01", "Sam Turner", 6, 5), ("Launceston", "DEP-LST-01", "Tara Hughes", 4, 2),
    ("Canberra Fyshwick", "DEP-CBR-01", "Uma Rossi", 8, 9), ("Albury", "DEP-ALB-01", "Victor Chen", 4, 1),
    ("Ballarat", "DEP-BAL-01", "Wendy Stone", 4, 2), ("Bendigo", "DEP-BEN-01", "Xavier Lopez", 4, 2),
    ("Toowoomba", "DEP-TWB-01", "Yasmin Ali", 5, 1), ("Mackay", "DEP-MKY-01", "Zane Cooper", 3, 0),
    ("Bunbury", "DEP-BUN-01", "Amelia Ward", 3, 1), ("Kalgoorlie", "DEP-KAL-01", "Blake Morgan", 2, 0),
    ("Alice Springs", "DEP-ASP-01", "Caitlin Shaw", 2, 0), ("Broome", "DEP-BME-01", "Dylan Fraser", 2, 0),
]

# (depot, opened, staff, what it does, busiest day)
HANDBOOK_PROFILES = [
    ("Perth Central", 2009, 210, "handles pharmaceutical cold-chain deliveries for the city's hospitals", "Monday"),
    ("Perth Airport", 2015, 120, "serves the airport freight terminal and its overnight cargo flights", "Tuesday"),
    ("Melbourne North", 2004, 340, "specialises in bulky furniture and white goods for home delivery", "Saturday"),
    ("Melbourne West", 2018, 160, "operates the network's only cargo-bike fleet for inner-city streets", "Thursday"),
    ("Sydney Olympic Park", 2011, 380, "processes customs-cleared international parcels from the seaport", "Wednesday"),
    ("Sydney Botany", 2007, 260, "runs the overnight returns consolidation for the eastern states", "Monday"),
    ("Brisbane Eagle Farm", 2013, 230, "stores spare parts for the northern van fleet", "Friday"),
    ("Adelaide Wingfield", 2010, 150, "trains new drivers for the southern region in its own driving yard", "Tuesday"),
    ("Hobart", 2016, 70, "loads the overnight ferry to the mainland six nights a week", "Sunday"),
    ("Darwin Port", 2020, 45, "keeps an emergency stock of water and generators for the wet season", "Thursday"),
    ("Canberra Fyshwick", 2012, 90, "delivers secure government mail under a separate contract", "Wednesday"),
    ("Cairns", 2019, 55, "runs boat deliveries to the reef islands twice a week", "Friday"),
]

HANDBOOK_GLOSSARY = [
    ("Cage", "a wheeled metal container that holds sorted parcels for one route."),
    ("Consignment", "one or more parcels sent by one customer to one address on the same day."),
    ("Cross-dock", "a depot where parcels move straight from inbound to outbound vans without storage."),
    ("Induction belt", "the conveyor where parcels are placed onto the sorter one at a time."),
    ("Manifest", "the list of parcels loaded onto a van, printed before departure."),
    ("Proof of delivery", "the photo or signature that shows a parcel reached its address."),
    ("Route group", "the set of routes that share one sorter chute."),
    ("Telematics", "the unit in each van that records location, speed and driving time."),
    ("Trunking", "moving parcels between depots in large trucks overnight."),
    ("Yard", "the fenced area where vans park and charge outside the depot."),
]


class _Flow:
    """Top-to-bottom layout over as many pages as needed, with a page-number footer on each."""

    TOP, BOTTOM = 728, 80

    def __init__(self, r: Recorder, footer: str):
        self.r, self.footer, self.page, self.y = r, footer, 1, self.TOP

    def need(self, height: float) -> None:
        if self.y - height < self.BOTTOM:
            self.new_page()

    def new_page(self) -> None:
        self.r.line(f"{self.footer} · page {self.page}", W / 2, 40, BODY[0], 9, center=True)
        self.r.show_page()
        self.page += 1
        self.y = self.TOP

    def heading(self, text: str, size: float = 13) -> None:
        self.need(70)
        self.r.line(text, 72, self.y, "Helvetica-Bold", size)
        self.y -= 22

    def para(self, text: str) -> None:
        font, size, leading = BODY
        self.need(len(simpleSplit(text, font, size, 468)) * leading + 6)
        self.y = self.r.paragraph(text, 72, self.y, 468)

    def bullets(self, items: list[str]) -> None:
        for item in items:
            self.need(16)
            self.r.line(f"• {item}", 84, self.y, BODY[0], 10.5)
            self.y -= 16
        self.y -= 8

    def table(self, data: list[list[str]], widths: list[float]) -> None:
        """Rows that don't fit continue on the next page under a repeated header row."""
        style = TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ])
        header, rows = data[0], data[1:]
        while rows:
            fit = len(rows)
            while fit > 1 and Table([header] + rows[:fit], colWidths=widths).wrap(W, H)[1] > self.y - self.BOTTOM:
                fit -= 1
            if Table([header] + rows[:fit], colWidths=widths).wrap(W, H)[1] > self.y - self.BOTTOM:
                self.new_page()
                continue
            self.y = self.r.table([header] + rows[:fit], style, 72, self.y, widths) - 4
            rows = rows[fit:]
            if rows:
                self.new_page()

    def figure(self, img: Image.Image, caption: str, width: float, height: float) -> None:
        self.need(height + 40)
        self.r.image(img, 72, self.y - height, width, height, "")
        self.y -= height + 18
        self.r.line(caption, 72, self.y, BODY[0], 9.5)
        self.y -= 26

    def columns(self, entries: list[str]) -> None:
        """Short paragraphs in two columns, filled left then right."""
        half = (len(entries) + 1) // 2
        font, size, leading = BODY
        height = max(sum(len(simpleSplit(e, font, size, 222)) * leading * 1.6 for e in part)
                     for part in (entries[:half], entries[half:]))
        self.need(height)
        top, bottom = self.y, self.y
        for x, part in ((72, entries[:half]), (318, entries[half:])):
            y = top
            for e in part:
                y = self.r.paragraph(e, x, y, 222)
            bottom = min(bottom, y)
        self.y = bottom

    def finish(self) -> list[list[dict]]:
        self.r.line(f"{self.footer} · page {self.page}", W / 2, 40, BODY[0], 9, center=True)
        return self.r.save()


def sorter_diagram() -> Image.Image:
    """A plain line drawing (no text) of a sorter: induction belt, scanning arch, twelve chutes."""
    img = Image.new("RGB", (900, 360), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([40, 160, 300, 200], outline="black", width=4)  # induction belt
    d.rectangle([320, 120, 380, 240], outline="black", width=4)  # scanning arch
    d.line([380, 180, 860, 180], fill="black", width=4)  # main line
    for i in range(12):
        x = 410 + i * 38
        d.line([x, 180, x + (20 if i % 2 else -20), 300 if i % 2 else 60], fill="black", width=3)
    return img


def handbook(path: Path) -> list[list[dict]]:
    """A fictional operations handbook, about a dozen pages: sections of prose, a bulleted checklist, a captioned
    table, a directory table running over a page break, a figure with its caption, short depot profiles, a two-column
    glossary and page-number footers. Search golden queries (tests/fixtures/search_golden.json) refer to its text."""
    flow = _Flow(Recorder(path), "Northwind Operations Handbook")
    flow.r.line("Northwind Operations Handbook", 72, flow.y, "Helvetica-Bold", 20)
    flow.y -= 30
    flow.para(HANDBOOK_INTRO)
    for heading, paragraphs, items in HANDBOOK_SECTIONS[:8]:
        flow.heading(heading)
        for p in paragraphs:
            flow.para(p)
        flow.bullets(items)

    flow.heading("Incident reporting")
    flow.para("Every incident, however small, is reported on the same day. Use the code that best describes it; the "
              "safety team reviews all reports each Friday.")
    flow.need(150)
    flow.r.line("Table 4: Incident codes", 72, flow.y, BODY[0], 9.5)
    flow.y -= 14
    flow.table(HANDBOOK_INCIDENTS, [70, 170, 228])

    flow.heading("Sorter maintenance")
    flow.para(HANDBOOK_SORTER[0])
    flow.figure(sorter_diagram(), "Figure 1: Sorter layout at the Perth hub", 360, 144)
    flow.para(HANDBOOK_SORTER[1])

    for heading, paragraphs, items in HANDBOOK_SECTIONS[8:]:
        flow.heading(heading)
        for p in paragraphs:
            flow.para(p)
        flow.bullets(items)

    flow.heading("Depot directory")
    flow.para("Every depot, its code, its manager, its loading docks and the electric vans based there.")
    flow.need(120)
    flow.r.line("Table 2: Depot directory", 72, flow.y, BODY[0], 9.5)
    flow.y -= 14
    flow.table([["Depot", "Code", "Manager", "Docks", "Electric vans"]]
               + [[n, c, m, str(d), str(e)] for n, c, m, d, e in HANDBOOK_DEPOTS], [130, 90, 110, 60, 80])

    flow.heading("Depot profiles")
    for name, opened, staff, does, day in HANDBOOK_PROFILES:
        flow.heading(name, 11.5)
        flow.para(f"{name} opened in {opened} and employs about {staff} people across two shifts. It {does}. "
                  f"Its busiest day is usually {day}.")

    flow.heading("Glossary")
    flow.columns([f"{term}: {meaning}" for term, meaning in HANDBOOK_GLOSSARY])
    return flow.finish()


# --- ledger: a table continued over two more pages with no header row or caption (M2c) ----------------------------

LEDGER_INTRO = (
    "This ledger records the maintenance work carried out on Northwind's delivery vans in September 2026, as billed "
    "by the fleet workshop. Each row gives the date the work was finished, the van's fleet number, the work done and "
    "its cost in dollars, including parts and labour.",
    "Routine services follow the van maintenance plan; the other rows are repairs that drivers reported during their "
    "daily checks. The ledger is closed on the last business day of the month and sent to finance with the "
    "workshop's invoices.",
)
LEDGER_CLOSING = (
    "September's total stayed within the monthly maintenance budget. Work covered by a manufacturer's warranty is not "
    "listed, and costs exclude GST. The October ledger opens on 1 October 2026."
)
LEDGER_VANS = ["NW-108", "NW-117", "NW-123", "NW-142", "NW-156", "NW-171", "NW-188", "NW-203", "NW-214", "NW-229",
               "NW-236", "NW-251", "NW-267", "NW-275", "NW-290", "NW-305"]
LEDGER_WORK = {  # work: cost range, dollars
    "Brake service": (280, 520), "Oil change": (120, 190), "Tyre replacement": (380, 760),
    "Windscreen repair": (150, 420), "Battery replacement": (210, 340), "Wiper blades": (40, 75),
    "Clutch repair": (900, 1600), "Headlight bulb": (25, 60), "Wheel alignment": (90, 140), "Air filter": (45, 95),
    "Door lock repair": (130, 260), "Mirror replacement": (110, 290), "Coolant flush": (95, 170),
    "Suspension repair": (600, 1300),
}


def ledger_rows(n: int = 46) -> list[list[str]]:
    """Date, Van, Work, Cost: each van and work pair once, each cost once, dates in order."""
    rng = random.Random(46)
    rows, seen = [], set()
    while len(rows) < n:
        van, work = rng.choice(LEDGER_VANS), rng.choice(list(LEDGER_WORK))
        cost = f"{rng.uniform(*LEDGER_WORK[work]):,.2f}"
        if (van, work) not in seen and cost not in {r[2] for r in rows}:
            seen.add((van, work))
            rows.append([van, work, cost])
    days = sorted(rng.randint(1, 30) for _ in range(n))
    return [[f"2026-09-{d:02d}", *row] for d, row in zip(days, rows)]


def ledger(path: Path) -> list[list[dict]]:
    """Three pages: an intro, then Table 1 drawn as tables.pdf draws its continued table, but with its header row and
    caption on the first part only; the other parts fill pages 2 and 3, before a closing note. Search golden queries
    (tests/fixtures/ledger_golden.json) refer to its rows. Ground truth names the parts ledger_part1 to 3."""
    flow = _Flow(Recorder(path), "Northwind fleet ledger")
    flow.r.line("Northwind Fleet Ledger, September 2026", 72, flow.y, "Helvetica-Bold", 20)
    flow.y -= 30
    for p in LEDGER_INTRO:
        flow.para(p)
    flow.r.line("Table 1: Van maintenance, September 2026", 72, flow.y, BODY[0], 9.5)
    flow.y -= 14
    header, rows, widths = ["Date", "Van", "Work", "Cost"], ledger_rows(), [100, 80, 190, 80]
    grid = [("GRID", (0, 0), (-1, -1), 0.5, colors.black), ("ALIGN", (-1, 0), (-1, -1), "RIGHT"),
            ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]
    part = 1
    while rows:
        head = [header] if part == 1 else []
        style = TableStyle(grid + ([("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")] if head else []))
        fit = len(rows)
        while fit > 1 and Table(head + rows[:fit], colWidths=widths, style=style).wrap(W, H)[1] > flow.y - flow.BOTTOM:
            fit -= 1
        flow.y = flow.r.table(head + rows[:fit], style, 72, flow.y, widths, name=f"ledger_part{part}")
        rows, part = rows[fit:], part + 1
        if rows:
            flow.new_page()
    flow.heading("Notes")
    flow.para(LEDGER_CLOSING)
    return flow.finish()


# --- filler: the rest of a 200-page manual around the handbook (M2c haystack) -------------------------------------

# Subjects the handbook doesn't cover. No filler text may answer or contradict a golden question
# (tests/test_chunking.py checks the golden strings): no places, people, depots, vans, pay, leave, safety, parcels.
# (title, what it covers, things handled, roles, team, system, committee, register items, register code)
FILLER_CHAPTERS = [
    ("Procurement", "buying goods and services",
     ["purchase orders", "supplier quotes", "tender packs", "supplier onboarding forms", "catalogue requests",
      "framework agreements"],
     ["procurement officer", "category manager", "budget holder", "head of procurement"],
     "procurement team", "purchasing portal", "procurement board",
     ["Pallet racking", "Label printers", "Stretch film", "Office cleaning", "Packing tape", "Warehouse lighting",
      "Courier satchels", "Printer toner", "Water coolers", "Pest control", "Waste collection", "Office furniture"],
     "PRC"),
    ("IT equipment", "computers, software and other IT equipment",
     ["laptop requests", "monitor orders", "software licences", "password resets", "printer faults",
      "equipment loans"],
     ["service desk analyst", "IT asset manager", "line manager", "head of IT"],
     "IT service desk", "IT request portal", "technology committee",
     ["Laptop, 14 inch", "Docking station", "Monitor, 27 inch", "Headset", "Keyboard and mouse", "Spreadsheet licence",
      "Design software licence", "VPN token", "Network switch", "Wireless access point", "Backup drive", "Webcam"],
     "ITE"),
    ("Finance and expenses", "budgets, spending and expenses",
     ["expense reports", "corporate card statements", "petty cash requests", "budget transfers",
      "cost centre changes", "month-end accruals"],
     ["finance officer", "management accountant", "cost centre owner", "chief financial officer"],
     "finance team", "expenses system", "finance committee",
     ["Client lunch", "Conference fee", "Taxi fare", "Stationery", "Courier account", "Course fee", "Bank fees",
      "Software subscription", "Postage", "Catering", "Printing", "Membership fee"],
     "FIN"),
    ("Facilities", "offices, meeting rooms and building services",
     ["maintenance requests", "room bookings", "cleaning schedules", "office moves", "lighting repairs",
      "air-conditioning faults"],
     ["facilities coordinator", "building manager", "office manager", "head of property"],
     "facilities team", "facilities helpdesk", "property committee",
     ["Meeting room 2", "Kitchen dishwasher", "Lift service", "Air-conditioning unit", "Roof gutters", "Hand dryers",
      "Office blinds", "Boardroom screen", "Carpet cleaning", "Window cleaning", "Water heater", "Desk booking"],
     "FAC"),
    ("Sustainability reporting", "how energy, waste and emissions are measured and reported",
     ["emissions figures", "energy meter readings", "waste reports", "recycling records", "solar output figures",
      "water usage figures"],
     ["sustainability analyst", "site energy champion", "reporting lead", "head of sustainability"],
     "sustainability team", "carbon reporting tool", "sustainability committee",
     ["Head office electricity", "Cardboard recycling", "Plastic film recycling", "Rooftop solar output",
      "Office gas use", "General waste", "Water meter", "Paper use", "Business travel emissions", "LED retrofit",
      "Compost collection", "Green power contract"],
     "SUS"),
    ("Marketing", "campaigns, the brand and communication with the public",
     ["campaign briefs", "brand requests", "social media posts", "press releases", "event bookings",
      "customer surveys"],
     ["marketing coordinator", "brand manager", "communications lead", "head of marketing"],
     "marketing team", "campaign planner", "brand council",
     ["Spring campaign", "Trade show stand", "Website banner", "Customer newsletter", "Brand guidelines",
      "Product brochure", "Sponsorship request", "Video shoot", "Case study", "Award entry", "Survey invitation",
      "Logo refresh"],
     "MKT"),
    ("Contracts", "agreements with suppliers and partners",
     ["supplier contracts", "contract variations", "non-disclosure agreements", "renewal reviews",
      "service level reports", "contract summaries"],
     ["contracts manager", "legal counsel", "contract owner", "general counsel"],
     "legal team", "contract register", "risk committee",
     ["Cleaning services agreement", "Software licence agreement", "Office suite lease", "Equipment hire agreement",
      "Consulting agreement", "Data processing agreement", "Insurance broker agreement", "Printing agreement",
      "Waste services agreement", "Maintenance agreement", "Catering agreement", "Recruitment agency agreement"],
     "CON"),
    ("Records", "business records, archives and their retention",
     ["archive boxes", "retention schedules", "file plans", "scanning batches", "destruction certificates",
      "records requests"],
     ["records officer", "information manager", "business unit lead", "head of information"],
     "records team", "records system", "information governance group",
     ["Board minutes", "Payroll files", "Supplier invoices", "Signed contracts", "Project files", "Policy documents",
      "Audit working papers", "Insurance certificates", "Tax records", "Lease documents", "Asset registers",
      "Meeting notes"],
     "REC"),
    ("Business travel", "travel for meetings, conferences and site visits",
     ["travel bookings", "flight requests", "hotel bookings", "car hire bookings", "travel advances",
      "itinerary changes"],
     ["travel coordinator", "line manager", "travel booker", "chief operating officer"],
     "travel desk", "travel booking tool", "executive team",
     ["Flight to head office", "Hotel, two nights", "Car hire, compact", "Rail fare", "Conference travel",
      "Airport transfer", "Visa application", "Travel insurance", "Client visit", "Regional office visit",
      "Team offsite", "Supplier audit trip"],
     "TRV"),
    ("Internal audit", "independent checks of how the business is run",
     ["audit plans", "audit findings", "management actions", "control tests", "audit reports", "follow-up reviews"],
     ["internal auditor", "audit manager", "action owner", "chief audit executive"],
     "internal audit team", "audit tracker", "audit and risk committee",
     ["Accounts payable controls", "Payroll changes", "IT access reviews", "Stock counts", "Supplier master data",
      "Credit card use", "Contract approvals", "Asset disposals", "Bank reconciliations", "Pricing changes",
      "Journal entries", "System backups"],
     "AUD"),
    ("Data privacy", "personal information about customers, staff and suppliers",
     ["data access requests", "consent records", "privacy impact assessments", "data sharing agreements",
      "retention reviews", "privacy training records"],
     ["privacy officer", "data protection lead", "system owner", "chief privacy officer"],
     "privacy team", "privacy register", "data governance board",
     ["Customer address data", "Marketing consent list", "Employee files", "Website analytics", "Supplier contacts",
      "Survey responses", "Account passwords", "Payment details", "Archived emails", "Recruitment files",
      "Newsletter list", "Customer portal logins"],
     "PRV"),
    ("Customer billing", "invoices, payments and customer accounts",
     ["invoices", "credit notes", "account statements", "payment plans", "direct debit forms", "credit limit reviews"],
     ["billing officer", "credit controller", "account manager", "head of billing"],
     "billing team", "billing system", "credit committee",
     ["Monthly invoice run", "Overdue accounts", "Credit note batch", "New account setup", "Price list update",
      "Statement run", "Direct debit file", "Disputed invoice", "Account closure", "Credit check",
      "Bank transfer match", "Payment reminder"],
     "BIL"),
]
FILLER_SENTENCES = (
    "Every request for {thing} starts in the {system}, where the {role} records the business reason and the budget "
    "code.",
    "The {role} checks each request for {thing} against this chapter and sends incomplete ones back with a note.",
    "Requests above {amount} dollars also need sign-off from the {role2}.",
    "The {team} aims to process {thing} within {n} business days of receiving them.",
    "The {team} reviews open {thing} every {period} and follows up on any that are overdue.",
    "Records of {thing} are kept in the {system} for {years} years and then archived.",
    "In the {fy} financial year the {team} handled about {count:,} {thing}, {pct} percent more than the year before.",
    "Changes to {thing} are agreed in writing with the {role} and logged with the date and the reason.",
    "The {committee} sets the targets for {thing} at the start of each financial year and reviews them in {month}.",
    "Staff who are unsure how to handle {thing} should ask the {role} before going ahead.",
    "A summary of {thing} goes to the {committee} each quarter, with any exceptions explained.",
    "Where {thing} involve another business unit, both budget holders approve them in the {system}.",
    "The {system} sends a reminder {n} business days before {thing} fall due.",
    "Templates for {thing} are on the intranet, and the {team} updates them every {period}.",
    "Late {thing} are flagged in red on the {system} dashboard until the {role} closes them.",
    "From {month} {year}, {thing} must quote the cost centre as well as the project code.",
    "The {team} runs a short course on {thing} for new office staff every {period}.",
    "Exceptions to this process need a written reason and approval from the {role2}.",
    "Duplicates are the most common error in {thing}, and the {system} warns when it finds one.",
    "The {role} keeps a register of {thing} that are waiting for information from another team.",
    "Each region nominates one contact for {thing}, listed on the {team} intranet page.",
    "Spot checks of {thing} are done by the {role2}, who samples {k} records each {period}.",
    "Questions about {thing} go to the {team} mailbox, which is answered on business days.",
    "Paper copies of {thing} are scanned into the {system} and destroyed after {weeks} weeks.",
)
FILLER_BULLETS = (
    "Check that {thing} carry a valid cost centre.",
    "Attach the supporting documents before submitting.",
    "Record the {role}'s approval in the {system}.",
    "Keep the reference number for later questions.",
    "Close {thing} in the {system} once complete.",
    "Tell the {team} about any change of supplier details.",
    "Use the current template from the intranet.",
    "Copy the {role2} on anything above {amount} dollars.",
)
FILLER_ASPECTS = ("who does what", "approvals", "timelines", "record keeping", "reporting", "exceptions",
                  "regular reviews", "common errors", "checklist", "systems and templates")
FILLER_STATUS = ("Open", "Closed", "In review", "On hold", "Waiting on supplier")


def filler(path: Path, first_page: int = 7, pages: int = 194) -> list[list[dict]]:
    """About `pages` pages from a seeded generator, numbered on from `first_page` and laid out as the handbook is: a
    chapter per FILLER_CHAPTERS subject, each with sections of templated paragraphs, bullet lists and captioned tables
    (numbered from Table 101), some running over a page break."""
    rng = random.Random(194)
    flow = _Flow(Recorder(path), "Northwind Operations Handbook")
    flow.page = first_page
    number, captions = 101, set()
    for k, (title, subject, things, roles, team, system, committee, items, code) in enumerate(FILLER_CHAPTERS):
        names = {"team": team, "system": system, "committee": committee}

        def fill(template: str, thing: str, roles=roles, names=names) -> str:
            role, role2 = rng.sample(roles, 2)
            return template.format(
                thing=thing, role=role, role2=role2, **names,
                amount=rng.choice(["750", "1,500", "3,000", "7,500", "15,000", "40,000"]), n=rng.choice([2, 3, 5, 7]),
                period=rng.choice(["month", "quarter", "six months", "year"]), years=rng.choice([3, 5, 6, 7]),
                fy=rng.choice(["2024-25", "2025-26"]), count=rng.randint(200, 3999), pct=rng.randint(3, 19),
                month=rng.choice(["February", "March", "May", "August", "October", "November"]),
                year=rng.choice([2026, 2027]), k=rng.choice([20, 40, 50, 80]), weeks=rng.choice([2, 4, 6, 8]),
            )

        flow.heading(title, 15)
        flow.para(f"This chapter sets out how Northwind manages {subject}. It applies to office staff and to the "
                  f"managers who approve {things[0]} and {things[1]}.")
        sections = [(t, a) for t in things for a in FILLER_ASPECTS]
        rng.shuffle(sections)
        end = first_page - 1 + (k + 1) * pages // len(FILLER_CHAPTERS)
        while flow.page < end and sections:
            thing, aspect = sections.pop()
            flow.heading(f"{thing[0].upper()}{thing[1:]}: {aspect}", 12)
            for _ in range(rng.randint(2, 4)):
                flow.para(" ".join(fill(s, thing) for s in rng.sample(FILLER_SENTENCES, rng.randint(3, 5))))
            if rng.random() < 0.35:
                flow.bullets([fill(b, thing) for b in rng.sample(FILLER_BULLETS, rng.randint(3, 5))])
            kind = rng.choice(["register", "limits", "schedule"])
            caption = {"register": f"{title} register, {thing}", "limits": f"Approval limits for {thing}",
                       "schedule": f"Review schedule for {thing}"}[kind]
            if rng.random() < 0.3 and caption not in captions:  # each table once: no two disagree
                captions.add(caption)
                if kind == "register":
                    widths = [90, 170, 130, 78]
                    data = [["Reference", "Item", "Owner", "Status"]] + [
                        [f"{code}-{rng.randint(1000, 3999)}", rng.choice(items), rng.choice(roles).capitalize(),
                         rng.choice(FILLER_STATUS)] for _ in range(rng.randint(6, 30))]
                elif kind == "limits":
                    widths = [60, 260, 148]
                    limits = sorted(rng.sample([750, 1500, 3000, 7500, 15000, 40000], len(roles)))
                    data = [["Level", "Role", "Limit (dollars)"]] + [
                        [str(i + 1), r.capitalize(), f"{x:,}"] for i, (r, x) in enumerate(zip(roles, limits))]
                else:
                    widths = [250, 100, 118]
                    data = [["Activity", "Frequency", "Owner"]] + [
                        [f"Review of {t}", rng.choice(["Monthly", "Quarterly", "Twice a year", "Yearly"]),
                         rng.choice(roles).capitalize()] for t in things]
                flow.need(150)
                flow.r.line(f"Table {number}: {caption}", 72, flow.y, BODY[0], 9.5)
                flow.y -= 14
                flow.table(data, widths)
                number += 1
    return flow.finish()


# A contents page as some annual reports print it: the dot leaders between each entry and its page number are
# drawn in a font with no Unicode mapping, so PDF readers get U+FFFD for every dot.
CONTENTS = [
    ("Message from the chair", "4"),
    ("The year at a glance", "7"),
    ("Our network", "12"),
    ("Depots and hubs", "18"),
    ("Fleet and drivers", "26"),
    ("Safety and wellbeing", "35"),
    ("Customers and service", "44"),
    ("Financial statements", "58"),
    ("Appendices", "96"),
    ("Glossary", "121"),
    ("Index", "128"),
]


def contents(path: Path) -> None:
    """One page: a heading over CONTENTS, page numbers right-aligned, leaders filling the gap."""
    pdfmetrics.registerFont(TTFont("Leaders", "Vera.ttf"))  # bundled with reportlab
    c = Canvas(str(path), pagesize=letter)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(72, 680, "Contents")
    font, size = "Helvetica", 11
    numbers_right = 470
    for i, (entry, page_no) in enumerate(CONTENTS):
        y = 630 - i * 24
        c.setFont(font, size)
        c.drawString(72, y, entry)
        start = 72 + stringWidth(entry, font, size) + 6
        end = numbers_right - stringWidth(page_no, font, size) - 6
        dot = stringWidth("·", "Leaders", size)
        c.setFont("Leaders", size)
        c.drawString(start, y, "·" * int((end - start) / dot))
        c.setFont(font, size)
        c.drawRightString(numbers_right, y, page_no)  # after the leaders, as they are read: one text line
    c.save()
    # The only TrueType font is the leaders'; without its ToUnicode map, its glyphs have no text.
    data = path.read_bytes()
    path.write_bytes(re.sub(rb"/ToUnicode \d+ 0 R", lambda m: b" " * len(m[0]), data))  # same length: xref stays valid


# Fonts with the ballot-box characters ☒ and ☐, as a filing's cover page uses them; the first one found draws them.
BOX_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Apple Symbols.ttf",
]
COVER_TITLE = "FORM 7-Q"
COVER_KEY_VALUES = ["For the fiscal year ended March 31, 2026", "Registry File Number: 000-12345"]
COVER_CHECKBOXES = [
    "☒ ANNUAL STATEMENT UNDER SECTION 9 OF THE COMPANIES STATUTE",
    "☐ TRANSITION STATEMENT UNDER SECTION 9 OF THE COMPANIES STATUTE",
    "Yes ☒ No ☐",
    "Yes ☐ No ☒",
]


def cover_form(path: Path) -> None:
    """One page: a fictional registry filing's cover. An agency heading over the form's name (the title), then a
    form: statements ticked or not, label-value lines, blanks drawn as rules, and Yes/No questions."""
    font = next((f for f in BOX_FONTS if Path(f).exists()), None)
    if font is None:
        raise SystemExit(f"cover_form.pdf needs a font with ☒ and ☐; none of these exist: {BOX_FONTS}")
    pdfmetrics.registerFont(TTFont("Boxes", font))
    c = Canvas(str(path), pagesize=letter)
    y = H - 60

    def line(text: str, size: float = 9, font: str = "Helvetica", x: float | None = None, gap: float = 14) -> None:
        nonlocal y
        c.setFont(font, size)
        c.drawString((W - stringWidth(text, font, size)) / 2 if x is None else x, y, text)
        y -= gap

    def statement(text: str) -> None:  # "☒ ANNUAL STATEMENT ...": the box in its own font, the words in bold
        nonlocal y
        box, words = text.split(" ", 1)
        c.setFont("Boxes", 11)
        c.drawString(72, y, box)
        c.setFont("Helvetica-Bold", 9)
        c.drawString(88, y, words)
        y -= 14

    def answer(text: str) -> None:  # "Yes ☒ No ☐"
        nonlocal y
        x = 260
        for word in text.split():
            c.setFont("Boxes", 11) if word in "☒☐" else c.setFont("Helvetica", 9)
            c.drawString(x, y, word)
            x += stringWidth(word, "Helvetica", 9) + 8
        y -= 24

    line("NORTHWIND REGISTRY OFFICE", 13, "Helvetica-Bold", gap=16)
    line("Riverton, Ostland 10442", gap=30)
    line(COVER_TITLE, 18, "Helvetica-Bold", gap=26)
    line("(Mark One)", x=54)
    statement(COVER_CHECKBOXES[0])
    line(COVER_KEY_VALUES[0])
    line("or")
    statement(COVER_CHECKBOXES[1])
    blank = "For the transition period from"
    left = (W - stringWidth(blank + " " * 30 + "to" + " " * 30, "Helvetica", 9)) / 2
    c.setFont("Helvetica", 9)
    c.drawString(left, y, blank)
    x = left + stringWidth(blank, "Helvetica", 9) + 4
    c.line(x, y - 2, x + 60, y - 2)
    c.drawString(x + 66, y, "to")
    c.line(x + 80, y - 2, x + 140, y - 2)
    y -= 14
    line(COVER_KEY_VALUES[1], gap=34)
    line("Northwind Logistics Ltd.", 20, "Helvetica-Bold")
    line("(Exact name of registrant as given in its charter)", 8, gap=26)
    for x, text, size in [(140, "Ostland", 9), (400, "12-3456789", 9)]:
        c.setFont("Helvetica", size)
        c.drawString(x, y, text)
    y -= 12
    for x, text in [(90, "(State of incorporation)"), (360, "(Registry identification no.)")]:
        c.setFont("Helvetica", 8)
        c.drawString(x, y, text)
    y -= 26
    line("14 Harbour Road, Riverton, Ostland 10442", gap=12)
    line("(Address of principal office)", 8, gap=26)
    line("Indicate by check mark whether the registrant is a large filer under Rule 12 of the Statute.", x=54)
    answer(COVER_CHECKBOXES[2])
    line("Indicate by check mark whether the registrant filed every statement due in the past year.", x=54)
    answer(COVER_CHECKBOXES[3])
    c.save()


def spread_truth(out: Path, gt: dict) -> dict:
    """Builds spread.pdf from the fixtures already built, and returns its ground truth: each half of a spread is
    one of those pages, so their truth holds on it (boxes are normalized to the page)."""
    spread(
        out / "spread.pdf",
        [((out / "digital.pdf", 0), (out / "digital.pdf", 1)), ((out / "mixed.pdf", 2), (out / "broken_text.pdf", 0))],
        out / "_columns.pdf",
    )
    (out / "_columns.pdf").unlink()
    return {
        "pages": [
            *gt["digital.pdf"]["pages"],
            gt["mixed.pdf"]["pages"][2],
            gt["broken_text.pdf"]["pages"][0],
            {"rotation": 0, "boxes": []},
            {"rotation": 0, "boxes": []},
        ],
        "text_source": ["native", "native", "mixed", "ocr", "native", "native"],
        "original_pages": [1, 1, 2, 2, 3, 4],
    }


def build(out: Path = OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    gt: dict[str, dict] = {}

    def page(boxes, rotation=0):
        return {"rotation": rotation, "boxes": boxes}

    d = digital(out / "digital.pdf")
    gt["digital.pdf"] = {"pages": [page(d[0]), page(d[1])]}
    o = digital(out / "overprint.pdf", overprint=True)
    gt["overprint.pdf"] = {"pages": [page(o[0]), page(o[1])]}

    scans = [scanify(render(out / "digital.pdf", i), seed=i) for i in range(2)]
    image_pdf([scans[0]], out / "scanned.pdf")
    for name in ("scanned.pdf", "scanned.png", "scanned.jpg", "scanned.tiff"):
        gt.setdefault(name, {})["all_text_source"] = "ocr"
    scans[0].save(out / "scanned.png", dpi=(SCAN_DPI, SCAN_DPI))
    scans[0].save(out / "scanned.jpg", quality=80, dpi=(SCAN_DPI, SCAN_DPI))
    scans[0].save(out / "scanned.tiff", save_all=True, append_images=[scans[1], scans[0]], dpi=(SCAN_DPI, SCAN_DPI))
    for name in ("scanned.pdf", "scanned.png", "scanned.jpg"):
        gt[name]["pages"] = [page(d[0])]
    gt["scanned.tiff"]["pages"] = [page(d[0]), page(d[1]), page(d[0])]

    image_pdf([scans[1]], out / "_scan_p2.pdf")
    p3 = mixed_page3(out / "_mixed_p3.pdf")
    merge([(out / "digital.pdf", [0]), (out / "_scan_p2.pdf", [0]), (out / "_mixed_p3.pdf", [0])], out / "mixed.pdf")
    gt["mixed.pdf"] = {"pages": [page(d[0]), page(d[1]), page(p3[0])], "text_source": ["native", "ocr", "mixed"]}

    # Upright content shown sideways by /Rotate 90 and 270; auto-orientation restores /Rotate 0.
    merge([(out / "digital.pdf", [0, 0])], out / "rotated.pdf", rotations=[90, 270])
    gt["rotated.pdf"] = {"pages": [page(d[0], 0), page(d[0], 0)]}

    # Content drawn sideways with no /Rotate: /Rotate 90 (clockwise) turns upward text upright, 270 downward text.
    sideways(out / "digital.pdf", out / "sideways.pdf")
    gt["sideways.pdf"] = {"pages": [page(d[0], 90), page(d[0], 270)]}

    # PIL rotates counter-clockwise; displaying with /Rotate of the same angle (clockwise) restores the page.
    image_pdf([scans[0].rotate(a, expand=True, fillcolor=255) for a in (90, 180, 270)], out / "rotated_scans.pdf")
    gt["rotated_scans.pdf"] = {"pages": [page(d[0], 90), page(d[0], 180), page(d[0], 270)]}

    image_pdf([scans[0].rotate(3, expand=False, fillcolor=255)], out / "skewed.pdf")
    gt["skewed.pdf"] = {"pages": [page([])], "contains": ["Executive Summary", "Regional Performance"]}

    rotated_tables(out / "rotated_tables.pdf")  # checked by test_sideways_tables (its own truth)
    t = tables(out / "tables.pdf")
    gt["tables.pdf"] = {"pages": [page(t[0]), page(t[1]), page(t[2])]}

    hb = handbook(out / "handbook.pdf")  # chunking and search (M2a); its text is checked through search_golden.json
    gt["ledger.pdf"] = {"pages": [page(p) for p in ledger(out / "ledger.pdf")]}  # and ledger_golden.json
    # The search eval's haystack (M2c): the handbook, then the filler, so search_golden.json's pages hold for it.
    f = filler(out / "_filler.pdf", first_page=len(hb) + 1)
    merge([(out / "handbook.pdf", list(range(len(hb)))), (out / "_filler.pdf", list(range(len(f))))], out / "manual.pdf")
    contents(out / "contents.pdf")  # checked by test_contents_page (its own truth: CONTENTS)
    cover_form(out / "cover_form.pdf")  # checked by test_cover_form (its own truth: COVER_*)

    broken_text(out / "broken_text.pdf", out / "digital.pdf", d[0])
    gt["broken_text.pdf"] = {
        "pages": [page(d[0])],
        "text_source": ["ocr"],
        "contains": ["Executive Summary", "Northwind moved 18.4 million parcels"],
    }

    gt["spread.pdf"] = spread_truth(out, gt)

    merge([(out / "digital.pdf", [0, 1] * 6)], out / "long.pdf")
    gt["long.pdf"] = {"pages": [page(d[i % 2]) for i in range(12)]}

    c = Canvas(str(out / "encrypted.pdf"), pagesize=letter, encrypt="secret")
    c.drawString(72, 720, "Confidential")
    c.save()
    data = (out / "digital.pdf").read_bytes()
    (out / "truncated.pdf").write_bytes(data[: len(data) // 3])
    (out / "notpdf.pdf").write_bytes(b"This is plain text, not a PDF.\n" * 20)

    for tmp in out.glob("_*.pdf"):
        tmp.unlink()
    (out / "ground_truth.json").write_text(json.dumps(gt, indent=1))
    return gt


def ground_truth() -> dict:
    """Ground truth for the generated set, generating the fixtures first if needed."""
    path = OUT / "ground_truth.json"
    needed = ("contents.pdf", "cover_form.pdf", "spread.pdf", "ledger.pdf", "manual.pdf")
    if not path.exists() or not all((OUT / name).exists() for name in needed):
        build()
    return json.loads(path.read_text())


def draw_overlays(gt: dict, out: Path = OUT) -> None:
    """Debug aid: render each PDF fixture with its ground-truth boxes drawn in red."""
    folder = out / "overlays"
    folder.mkdir(exist_ok=True)
    for name, spec in gt.items():
        if not name.endswith(".pdf"):
            continue
        pdf = pdfium.PdfDocument(out / name)
        for i, pg in enumerate(spec["pages"]):
            img = pdf[i].render(scale=1).to_pil().convert("RGB")
            draw = ImageDraw.Draw(img)
            for b in pg["boxes"]:
                l, t, r_, btm = b["bbox"]
                draw.rectangle([l * img.width, t * img.height, r_ * img.width, btm * img.height], outline="red")
            img.save(folder / f"{Path(name).stem}_p{i + 1}.png")
        pdf.close()


if __name__ == "__main__":
    truth = build()
    if "--overlay" in sys.argv:
        draw_overlays(truth)
    print(f"Wrote {len(truth)} fixtures to {OUT}")
