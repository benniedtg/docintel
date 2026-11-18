"""Generated sets for tools/table_bench.py: tables with real PDF text and known answers, and pages whose figures are
not tables.

usage (from backend/):
  uv run python tools/make_table_set.py OUT_DIR

Writes OUT_DIR/tables/{pdfs,groundtruth}: one table per page (ruled, borderless, financial statement, merged
headers, long, between paragraphs) and its reference HTML. And OUT_DIR/figures/{pdfs,groundtruth}: bar, line and
pie charts, flowcharts, pictures with words in them, boxed notes of prose (some bulleted) and pictures of a
document page in two columns, each page also scanned (an image-only PDF); their references hold no table, so any
table found there is a false one. Everything is generated and fictional, and the
same OUT_DIR is rebuilt identically.
"""

import argparse
import html
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import reportlab
from PIL import Image, ImageDraw, ImageFont
from reportlab.graphics import renderPDF
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.legends import Legend
from reportlab.graphics.charts.linecharts import HorizontalLineChart
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Table, TableStyle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.fixtures.make_fixtures import image_pdf, render, scanify  # noqa: E402

WIDTH, HEIGHT = letter
MARGIN = 72
TOP = HEIGHT - MARGIN
PER_KIND = 15  # tables per kind; figures: PER_KIND // 2 per kind, each native and scanned
VERA = Path(reportlab.__file__).parent / "fonts" / "Vera.ttf"

PLACES = ["Northwind", "Easthaven", "Marlow Bay", "Redfern Hill", "Kestrel Point", "Ashby Vale", "Corran Ford",
          "Linden Cross", "Harrow Mead", "Orford Reach", "Pellam Wick", "Sedge Hollow"]
ITEMS = ["Valve housing", "Pump seal", "Drive belt", "Filter cartridge", "Bearing kit", "Gasket set", "Hose clamp",
         "Pressure gauge", "Relief valve", "Coupling", "Impeller", "Motor mount", "Sensor lead", "Cable gland"]
EXPENSES = ["Employee benefits", "Suppliers", "Grants", "Depreciation and amortisation", "Finance costs",
            "Write-down of assets", "Insurance", "Travel", "Property operating costs", "Contractors"]
INCOME = ["Sale of goods", "Rendering of services", "Interest", "Rental income", "Royalties", "Other revenue",
          "Gains from sale of assets", "Resources received free of charge"]
STEPS = ["Intake", "Triage", "Review", "Approve", "Schedule", "Dispatch", "Inspect", "Invoice", "Archive", "Notify"]
WORDS = ["harbour", "survey", "depot", "route", "freight", "season", "network", "ledger", "quarter", "station",
         "schedule", "service", "region", "transfer", "capacity", "storage", "permit", "renewal"]
NOTES = ["Key points", "What changed", "At a glance", "Note", "How to read this report", "Outlook"]
SIGNS = ["NO ENTRY", "DEPOT 4", "LOADING BAY", "EXIT", "GATE B", "STAFF ONLY", "PLATFORM 2", "KEEP CLEAR"]


@dataclass
class Cell:
    text: str
    colspan: int = 1
    rowspan: int = 1
    header: bool = False


Grid = list[list[Cell | None]]  # None: a position covered by a span


def money(rng: random.Random, low: int = 100, high: int = 90_000, negative: float = 0.1) -> str:
    value = f"{rng.randint(low, high):,}"
    return f"({value})" if rng.random() < negative else value


def sentence(rng: random.Random) -> str:
    words = rng.sample(WORDS, rng.randint(6, 10))
    return " ".join(words).capitalize() + "."


def paragraph(c: Canvas, rng: random.Random, y: float, sentences: int) -> float:
    """Draws a paragraph of filler text from y down; returns the y below it."""
    lines = simpleSplit(" ".join(sentence(rng) for _ in range(sentences)), "Helvetica", 10.5, WIDTH - 2 * MARGIN)
    c.setFont("Helvetica", 10.5)
    for line in lines:
        c.drawString(MARGIN, y, line)
        y -= 14
    return y - 10


def to_html(grid: Grid) -> str:
    rows = []
    for row in grid:
        cells = []
        for cell in row:
            if cell is None:
                continue
            tag = "th" if cell.header else "td"
            spans = (f' colspan="{cell.colspan}"' if cell.colspan > 1 else "") + (
                f' rowspan="{cell.rowspan}"' if cell.rowspan > 1 else "")
            cells.append(f"<{tag}{spans}>{html.escape(cell.text)}</{tag}>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return "<table>\n" + "\n".join(rows) + "\n</table>\n"


def draw_table(c: Canvas, grid: Grid, style: list, y: float, font_size: float) -> float:
    """Draws grid as a platypus table with its top at y, shrinking the font until it fits the page width; returns
    the y below it."""
    data = [[cell.text if cell else "" for cell in row] for row in grid]
    spans = [("SPAN", (j, i), (j + cell.colspan - 1, i + cell.rowspan - 1))
             for i, row in enumerate(grid) for j, cell in enumerate(row)
             if cell and (cell.colspan > 1 or cell.rowspan > 1)]
    headers = [("FONTNAME", (j, i), (j, i), "Helvetica-Bold")
               for i, row in enumerate(grid) for j, cell in enumerate(row) if cell and cell.header]
    while True:
        table = Table(data)
        table.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), font_size), ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
                                  + style + spans + headers))
        w, h = table.wrap(WIDTH - 2 * MARGIN, y - MARGIN)
        if w <= WIDTH - 2 * MARGIN or font_size <= 6:
            break
        font_size -= 0.5
    table.drawOn(c, MARGIN, y - h)
    return y - h


def body(rng: random.Random, rows: int, cols: int) -> Grid:
    heads = ["Item", "Code", "Units", "Unit price", "Total", "Region"][:cols] if rng.random() < 0.5 else \
        ["Site"] + [str(2020 + k) for k in range(cols - 1)]
    grid: Grid = [[Cell(h, header=True) for h in heads]]
    labels = rng.sample(ITEMS if heads[0] == "Item" else PLACES, min(rows, 12))
    for i in range(rows):
        label = labels[i % len(labels)] + ("" if i < len(labels) else f" {i // len(labels) + 1}")
        cells = [Cell(label)]
        for h in heads[1:]:
            if h == "Code":
                cells.append(Cell(f"{rng.choice('ABCKMR')}{rng.randint(100, 999)}"))
            elif h == "Region":
                cells.append(Cell(rng.choice(PLACES)))
            elif h == "Units":
                cells.append(Cell(str(rng.randint(1, 400))))
            else:
                cells.append(Cell(money(rng, negative=0)))
        grid.append(cells)
    return grid


def ruled(c: Canvas, rng: random.Random, y: float) -> Grid:
    grid = body(rng, rng.randint(4, 12), rng.randint(3, 6))
    draw_table(c, grid, [("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                         ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)], y, 10)
    return grid


def borderless(c: Canvas, rng: random.Random, y: float) -> Grid:
    grid = body(rng, rng.randint(4, 12), rng.randint(3, 6))
    draw_table(c, grid, [("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black),
                         ("ALIGN", (1, 0), (-1, -1), "RIGHT")], y, 10)
    return grid


def statement(c: Canvas, rng: random.Random, y: float) -> Grid:
    year = rng.randint(2022, 2027)
    grid: Grid = [[Cell("", header=True), Cell("Note", header=True), Cell(f"{year} $'000", header=True),
                   Cell(f"{year - 1} $'000", header=True)]]
    style = [("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black), ("ALIGN", (1, 0), (-1, -1), "RIGHT")]
    for section, labels in (("Expenses", EXPENSES), ("Own-source income", INCOME)):
        grid.append([Cell(section), Cell(""), Cell(""), Cell("")])
        style.append(("FONTNAME", (0, len(grid) - 1), (0, len(grid) - 1), "Helvetica-Bold"))
        for label in rng.sample(labels, rng.randint(3, 7)):
            note = f"{rng.randint(2, 9)}.{rng.randint(1, 4)}" if rng.random() < 0.6 else ""
            grid.append([Cell(label), Cell(note), Cell(money(rng)), Cell(money(rng))])
        grid.append([Cell(f"Total {section.lower()}"), Cell(""), Cell(money(rng, 50_000, 900_000, 0)),
                     Cell(money(rng, 50_000, 900_000, 0))])
        style.append(("LINEABOVE", (2, len(grid) - 1), (-1, len(grid) - 1), 0.6, colors.black))
    grid.append([Cell("Net cost of services"), Cell(""), Cell(money(rng, 1000, 400_000, 0.5)),
                 Cell(money(rng, 1000, 400_000, 0.5))])
    draw_table(c, grid, style, y, 10)
    return grid


def merged(c: Canvas, rng: random.Random, y: float) -> Grid:
    groups = rng.choice([["2025", "2026"], ["Ongoing", "Casual"], ["Inbound", "Outbound", "Transfer"]])
    subs = rng.choice([["Q1", "Q2"], ["Full-time", "Part-time"], ["Units", "Value", "Share"]])
    width = 1 + len(groups) * len(subs)
    top: list[Cell | None] = [Cell("Region", rowspan=2, header=True)]
    for g in groups:
        top += [Cell(g, colspan=len(subs), header=True)] + [None] * (len(subs) - 1)
    grid: Grid = [top, [None] + [Cell(s, header=True) for _ in groups for s in subs]]
    for place in rng.sample(PLACES, rng.randint(4, 8)):
        grid.append([Cell(place)] + [Cell(money(rng, 10, 9_000, 0)) for _ in range(width - 1)])
    draw_table(c, grid, [("GRID", (0, 0), (-1, -1), 0.5, colors.black), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                         ("VALIGN", (0, 0), (-1, -1), "MIDDLE")], y, 10)
    return grid


def long(c: Canvas, rng: random.Random, y: float) -> Grid:
    grid = body(rng, rng.randint(30, 42), rng.randint(4, 6))
    draw_table(c, grid, [("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black),
                         ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.whitesmoke])], y, 8)
    return grid


def between_paragraphs(c: Canvas, rng: random.Random, y: float) -> Grid:
    y = paragraph(c, rng, y, rng.randint(3, 6))
    grid = body(rng, rng.randint(4, 9), rng.randint(3, 5))
    style = [("GRID", (0, 0), (-1, -1), 0.5, colors.black)] if rng.random() < 0.5 else \
        [("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black)]
    y = draw_table(c, grid, style, y, 10) - 24
    paragraph(c, rng, y, rng.randint(3, 6))
    return grid


TABLES = {"ruled": ruled, "borderless": borderless, "statement": statement, "merged": merged, "long": long,
          "between-paragraphs": between_paragraphs}


def bar_chart(rng: random.Random) -> Drawing:
    d = Drawing(420, 260)
    chart = VerticalBarChart()
    chart.x, chart.y, chart.width, chart.height = 50, 50, 260, 170
    series = rng.randint(2, 3)
    names = rng.sample(PLACES, rng.randint(4, 7))
    chart.data = [[rng.randint(10, 100) for _ in names] for _ in range(series)]
    chart.categoryAxis.categoryNames = names
    chart.categoryAxis.labels.angle = 30
    chart.categoryAxis.labels.boxAnchor = "ne"
    chart.valueAxis.valueMin = 0
    palette = [colors.steelblue, colors.darkorange, colors.seagreen]
    for i in range(series):
        chart.bars[i].fillColor = palette[i]
    legend = Legend()
    legend.x, legend.y = 330, 200
    legend.colorNamePairs = [(palette[i], str(2024 + i)) for i in range(series)]
    d.add(chart)
    d.add(legend)
    d.add(String(50, 240, "Shipments by site", fontName="Helvetica-Bold", fontSize=11))
    return d


def line_chart(rng: random.Random) -> Drawing:
    d = Drawing(420, 260)
    chart = HorizontalLineChart()
    chart.x, chart.y, chart.width, chart.height = 50, 50, 280, 170
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][: rng.randint(6, 12)]
    series = rng.randint(2, 3)
    chart.data = [[rng.randint(20, 90) for _ in months] for _ in range(series)]
    chart.categoryAxis.categoryNames = months
    palette = [colors.steelblue, colors.darkorange, colors.seagreen]
    for i in range(series):
        chart.lines[i].strokeColor = palette[i]
    legend = Legend()
    legend.x, legend.y = 345, 200
    legend.colorNamePairs = [(palette[i], rng.choice(PLACES)) for i in range(series)]
    d.add(chart)
    d.add(legend)
    d.add(String(50, 240, "Monthly arrivals", fontName="Helvetica-Bold", fontSize=11))
    return d


def pie_chart(rng: random.Random) -> Drawing:
    d = Drawing(420, 260)
    pie = Pie()
    pie.x, pie.y, pie.width, pie.height = 60, 30, 180, 180
    names = rng.sample(EXPENSES, rng.randint(4, 6))
    values = [rng.randint(5, 40) for _ in names]
    pie.data = values
    pie.labels = [f"{round(100 * v / sum(values))}%" for v in values]
    palette = [colors.steelblue, colors.darkorange, colors.seagreen, colors.firebrick, colors.slategray, colors.gold]
    for i in range(len(values)):
        pie.slices[i].fillColor = palette[i]
    legend = Legend()
    legend.x, legend.y = 270, 200
    legend.colorNamePairs = list(zip(palette, names))
    d.add(pie)
    d.add(legend)
    d.add(String(60, 240, "Expenses by type", fontName="Helvetica-Bold", fontSize=11))
    return d


def flowchart(rng: random.Random) -> Drawing:
    rows, cols = rng.choice([(2, 3), (3, 2), (3, 3), (2, 4)])
    d = Drawing(420, 260)
    steps = rng.sample(STEPS, rows * cols)
    w, h = 300 / cols * 0.7, 200 / rows * 0.5
    centers = [(60 + (j + 0.5) * 300 / cols, 230 - (i + 0.5) * 200 / rows) for i in range(rows) for j in range(cols)]
    for (x, y), step in zip(centers, steps):
        d.add(Rect(x - w / 2, y - h / 2, w, h, rx=6, ry=6, fillColor=colors.whitesmoke, strokeColor=colors.black))
        d.add(String(x, y - 4, step, fontName="Helvetica", fontSize=10, textAnchor="middle"))
    for (x0, y0), (x1, y1) in zip(centers, centers[1:]):
        if y0 == y1:
            d.add(Line(x0 + w / 2, y0, x1 - w / 2, y1))
        else:
            d.add(Line(x0, y0 - h / 2, x1, y1 + h / 2))
    return d


def picture(rng: random.Random) -> Image.Image:
    """A photo-like picture with a sign in it: shapes on a gradient, words only inside the image."""
    img = Image.new("RGB", (900, 560))
    draw = ImageDraw.Draw(img)
    top, bottom = [rng.randint(40, 200) for _ in range(3)], [rng.randint(40, 200) for _ in range(3)]
    for yy in range(560):
        t = yy / 559
        draw.line([(0, yy), (900, yy)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))
    for _ in range(rng.randint(4, 9)):
        x, yy, size = rng.randint(0, 850), rng.randint(0, 520), rng.randint(40, 220)
        draw.ellipse([x, yy, x + size, yy + size * 0.6], fill=tuple(rng.randint(30, 220) for _ in range(3)))
    font = ImageFont.truetype(str(VERA), rng.randint(40, 64))
    sign = rng.choice(SIGNS)
    x, yy = rng.randint(80, 360), rng.randint(120, 330)
    box = draw.textbbox((x, yy), sign, font=font)
    draw.rectangle([box[0] - 20, box[1] - 16, box[2] + 20, box[3] + 16], fill=(250, 250, 240), outline=(20, 20, 20), width=4)
    draw.text((x, yy), sign, font=font, fill=(160, 20, 20))
    return img


def callout(rng: random.Random) -> Drawing:
    """A boxed note of prose, as printed beside a chart: a title and sentences in a frame, half of them as a bulleted
    list (a column of bullets beside the text)."""
    d = Drawing(420, 260)
    d.add(Rect(10, 10, 400, 240, rx=10, ry=10, fillColor=colors.HexColor("#eef3f8"),
               strokeColor=colors.HexColor("#4a6a8a")))
    d.add(String(30, 222, rng.choice(NOTES), fontName="Helvetica-Bold", fontSize=13))
    y = 198
    if rng.random() < 0.5:
        for text in (sentence(rng) for _ in range(rng.randint(4, 6))):
            for j, line in enumerate(simpleSplit(text, "Helvetica", 10.5, 340)):
                if j == 0:
                    d.add(String(30, y, "\u2022", fontName="Helvetica", fontSize=10.5))
                d.add(String(44, y, line, fontName="Helvetica", fontSize=10.5))
                y -= 14
    else:
        for line in simpleSplit(" ".join(sentence(rng) for _ in range(rng.randint(5, 8))), "Helvetica", 10.5, 360)[:12]:
            d.add(String(30, y, line, fontName="Helvetica", fontSize=10.5))
            y -= 14
    return d


def screenshot(rng: random.Random) -> Image.Image:
    """A picture of a document page: a heading over two columns of prose, words only inside the image."""
    img = Image.new("RGB", (900, 560), (252, 252, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 899, 559], outline=(150, 150, 150), width=3)
    draw.text((50, 34), f"{rng.choice(WORDS).title()} {rng.choice(['review', 'update', 'notes'])}",
              font=ImageFont.truetype(str(VERA), 30), fill=(20, 20, 20))
    font = ImageFont.truetype(str(VERA), 17)
    for x in (50, 470):
        y, line = 96, ""
        for word in " ".join(sentence(rng) for _ in range(10)).split():
            if draw.textlength(f"{line} {word}".strip(), font=font) > 380:
                draw.text((x, y), line, font=font, fill=(40, 40, 40))
                y, line = y + 26, word
                if y > 510:
                    break
            else:
                line = f"{line} {word}".strip()
    return img


FIGURES = {"bar-chart": bar_chart, "line-chart": line_chart, "pie-chart": pie_chart, "flowchart": flowchart,
           "picture": picture, "callout": callout, "screenshot": screenshot}


def build(out: Path) -> None:
    for sub in ("tables/pdfs", "tables/groundtruth", "figures/pdfs", "figures/groundtruth"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for k, (kind, make) in enumerate(TABLES.items()):
        for i in range(PER_KIND):
            rng = random.Random(1000 * k + i)
            name = f"{kind}-{i:02d}"
            c = Canvas(str(out / "tables" / "pdfs" / f"{name}.pdf"), pagesize=letter, invariant=1)
            c.setFont("Helvetica-Bold", 12)
            c.drawString(MARGIN, TOP, f"Table {i + 1}: {rng.choice(['Summary', 'Schedule', 'Statement', 'Register'])}"
                                      f" of {rng.choice(WORDS)}s")
            grid = make(c, rng, TOP - 20)
            c.save()
            (out / "tables" / "groundtruth" / f"{name}.html").write_text(to_html(grid))
    for k, (kind, make) in enumerate(FIGURES.items()):
        for i in range(PER_KIND // 2):
            rng = random.Random(5000 + 1000 * k + i)
            name = f"{kind}-{i:02d}"
            native = out / "figures" / "pdfs" / f"{name}-native.pdf"
            c = Canvas(str(native), pagesize=letter, invariant=1)
            y = paragraph(c, rng, TOP, rng.randint(2, 4))
            figure = make(rng)
            if isinstance(figure, Image.Image):
                c.drawImage(ImageReader(figure), MARGIN, y - 270, width=420, height=260)
            else:
                renderPDF.draw(figure, c, MARGIN, y - 270)
            c.setFont("Helvetica-Oblique", 9.5)
            c.drawString(MARGIN, y - 290, f"Figure {i + 1}. {sentence(rng)}")
            paragraph(c, rng, y - 320, rng.randint(2, 4))
            c.save()
            image_pdf([scanify(render(native, 0), seed=i)], out / "figures" / "pdfs" / f"{name}-scanned.pdf")
            for form in ("native", "scanned"):
                (out / "figures" / "groundtruth" / f"{name}-{form}.html").write_text("<p>No table on this page.</p>\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)


if __name__ == "__main__":
    main()
