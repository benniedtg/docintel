"""Inline math rebuilt as LaTeX from a PDF's characters (inline_math.py), on synthetic lines and generated PDFs."""

import io
from types import SimpleNamespace

import pypdfium2 as pdfium
import pytest
from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
)
from reportlab.pdfgen.canvas import Canvas

from lexer_studio.parse.inline_math import (
    _Char,
    _page_chars,
    _Rules,
    line_spans,
    rewrite,
    splice,
)
from tests.inherited_box import page_tree_sized_pdf

BASELINE = 700.0


def _line(*parts) -> list[_Char]:
    """Characters laid out left to right. A part is " " (a space), or (text, font, size, rise[, "stacked"]): a stacked
    character starts where the one before it did, as a subscript under a superscript does."""
    out, x, last_left = [], 72.0, 72.0
    for part in parts:
        if part == " ":
            out.append(_Char(" ", "", 0, x, x, BASELINE))
            x += 3
            continue
        text, font, size, rise, *flags = part
        left = last_left if "stacked" in flags else x
        out.append(_Char(text, font, size, left, left + 0.5 * size, BASELINE + rise))
        last_left, x = left, max(x, left + 0.5 * size)
    return out


def _word(text: str, font: str = "CMR10", size: float = 10.0) -> list[tuple]:
    return [(ch, font, size, 0.0) for ch in text]


def _latex(*parts, rules=()) -> list[str]:
    return [s.latex for s in line_spans(_line(*parts), True, _Rules(None, list(rules)))]


def test_scripts_are_read_from_size_and_baseline():
    """θ with a superscript 2 and a subscript t under it (TeX draws the superscript first), and a subscript of a
    subscript."""
    theta = [("θ", "CMMI10", 10, 0), ("2", "CMR7", 7, 3.6), ("t", "CMMI7", 7, -2.5, "stacked")]
    assert _latex(*_word("with"), " ", *theta, " ", *_word("and")) == [r"\theta_{t}^{2}"]
    assert _latex(("f", "CMMI10", 10, 0), ("L", "CMMI7", 7, -1.5), ("t", "CMMI5", 5, -3.0)) == [r"f_{L_{t}}"]


def test_a_run_ends_at_a_word_and_at_text_punctuation():
    """Words in a text font end a run; so do a text font's comma and period where math has its own."""
    parts = [*_word("where"), " ", ("x", "CMMI10", 10, 0), " ", ("=", "CMR10", 10, 0), " ", ("5", "CMR10", 10, 0),
             (",", "CMR10", 10, 0), " ", *_word("and"), " ", ("y", "CMMI10", 10, 0), (",", "CMMI10", 10, 0), " ",
             ("z", "CMMI10", 10, 0), (".", "CMR10", 10, 0)]
    assert _latex(*parts) == ["x=5", "y,z"]


def test_scripts_on_words_are_text_and_on_numbers_math():
    """Footnote marks on words stay text, even when drawn in TeX's symbol font."""
    assert _latex(*_word("shown"), ("1", "CMR7", 7, 3.6)) == []
    for mark in ("∗", "†", "‡", "\x03"):
        assert _latex(*_word("Surname", "NimbusRomNo9L-Medi"), (mark, "CMSY7", 7, 3.6)) == []
    assert _latex(("x", "CMMI10", 10, 0), ("∗", "CMSY7", 7, 3.6)) == [r"x^{\ast}"]
    power = [("1", "CMR10", 10, 0), ("0", "CMR10", 10, 0), ("5", "CMR7", 7, 3.6)]
    assert _latex(*_word("about"), " ", *power) == ["10^{5}"]


def test_letters_and_symbols_by_font_and_code():
    """Operator names, TeX symbol font codes pdfium reads as ASCII (0 is a prime, k is ‖), calligraphic and blackboard
    capitals."""
    assert _latex(*_word("exp"), ("(", "CMR10", 10, 0), ("−", "CMSY10", 10, 0), ("x", "CMMI10", 10, 0),
                  ("0", "CMSY7", 7, 3.6), (")", "CMR10", 10, 0)) == [r"\exp(-x')"]
    assert _latex(("k", "CMSY10", 10, 0), ("W", "CMMI10", 10, 0), ("k", "CMSY10", 10, 0), ("∈", "CMSY10", 10, 0),
                  ("L", "CMSY10", 10, 0), ("R", "MSBM10", 10, 0)) == [r"\|W\|\in\mathcal{L}\mathbb{R}"]


def test_a_fraction_needs_its_bar():
    """A raised group over a lowered one is a fraction when a rule lies between them, otherwise a base's scripts."""
    parts = [("a", "CMMI10", 10, 0), ("b", "CMMI7", 7, 3.9), ("c", "CMMI7", 7, -3.4, "stacked")]
    assert _latex(*parts) == ["a_{c}^{b}"]
    bar = (76.0, 80.0, BASELINE + 2.5)  # left, right, y
    assert _latex(*parts, rules=[bar]) == [r"a\frac{b}{c}"]


@pytest.mark.parametrize(("text", "parts", "spliced"), [
    # docling-parse writes a character outside the BMP by its glyph name
    ("Let (u1D44Eu1D45B)u1D45B≥0 be", [("(", "LinLibertineT", 10, 0), ("𝑎", "LibertineMathMI", 10, 0),
                                       ("𝑛", "LibertineMathMI", 7, -1.5), (")", "LinLibertineT", 10, 0),
                                       ("𝑛", "LibertineMathMI", 7, -1.5), ("≥", "LibertineMathMI", 7, -1.5),
                                       ("0", "LinLibertineT", 7, -1.5)],
     r"Let \((a_{n})_{n\ge0}\) be"),
    # ...a superscript digit as one
    ("the L² norm", [("L", "CMMI10", 10, 0), ("2", "CMR7", 7, 3.6)], r"the \(L^{2}\) norm"),
    # ...an accent before its letter, apart
    ("where ˆ d is", [("d", "CMMI10", 10, 0), ("ˆ", "CMR10", 10, 2.0, "stacked")], r"where \(\hat{d}\) is"),
    # not inside a word
    ("for example x is", [("x", "CMMI10", 10, 0)], r"for example \(x\) is"),
    # a math glyph docling-parse read as another: found by the letters and digits around it
    ("is ≤ 2€2 for", [("2", "CMR10", 10, 0), ("ϵ", "CMMI10", 10, 0), ("2", "CMR7", 7, 3.6)],
     r"is ≤ \(2\epsilon^{2}\) for"),
])
def test_a_run_is_found_in_doclings_text_as_docling_wrote_it(text, parts, spliced):
    spans = line_spans(_line(*parts), True, _Rules(None, []))
    assert splice(text, spans)[0] == spliced


def test_rewrite_puts_latex_in_the_blocks_text(tmp_path):
    """A generated page: a power of ten written with a raised, smaller 5. Docling reads it as "105"."""
    buf = io.BytesIO()
    canvas = Canvas(buf, pagesize=(612, 792))
    canvas.setFont("Helvetica", 10)
    canvas.drawString(72, 700, "Rates rose to 10")
    width = canvas.stringWidth("Rates rose to 10", "Helvetica", 10)
    canvas.setFont("Helvetica", 7)
    canvas.drawString(72 + width, 703.6, "5")
    canvas.setFont("Helvetica", 10)
    canvas.drawString(72 + width + canvas.stringWidth("5", "Helvetica", 7), 700, " per year.")
    canvas.save()
    doc = DoclingDocument(name="t")
    doc.add_page(page_no=1, size=Size(width=612, height=792))
    text = "Rates rose to 105 per year."
    box = BoundingBox(l=70, t=712, r=300, b=696, coord_origin=CoordOrigin.BOTTOMLEFT)
    prov = ProvenanceItem(page_no=1, bbox=box, charspan=(0, len(text)))
    item = doc.add_text(label=DocItemLabel.TEXT, text=text, prov=prov)
    path = tmp_path / "page.pdf"
    path.write_bytes(buf.getvalue())

    assert rewrite(SimpleNamespace(document=doc), path) == 1
    assert item.text == r"Rates rose to \(10^{5}\) per year."
    assert item.orig == text


def _draw_power(canvas, x, y, exponent):
    canvas.setFont("Helvetica", 10)
    canvas.drawString(x, y, "10")
    canvas.setFont("Helvetica", 7)
    canvas.drawString(x + canvas.stringWidth("10", "Helvetica", 10), y + 3.6, exponent)


def test_rewrite_keeps_math_in_its_provenance_region(tmp_path):
    """Only the middle region prints a power, though Docling reads the same digits in all three."""
    path = tmp_path / "regions.pdf"
    canvas = Canvas(str(path), pagesize=(612, 792))
    canvas.setFont("Helvetica", 10)
    canvas.drawString(72, BASELINE, "105")
    _draw_power(canvas, 240, BASELINE, "5")
    canvas.setFont("Helvetica", 10)
    canvas.drawString(420, BASELINE, "105")
    canvas.save()

    doc = DoclingDocument(name="regions")
    doc.add_page(page_no=1, size=Size(width=612, height=792))
    provenance = [ProvenanceItem(
        page_no=1, charspan=(4 * i, 4 * i + 3),
        bbox=BoundingBox(l=x - 2, t=712, r=x + 30, b=696, coord_origin=CoordOrigin.BOTTOMLEFT),
    ) for i, x in enumerate((72, 240, 420))]
    text = "105 105 105"
    item = doc.add_text(label=DocItemLabel.TEXT, text=text, prov=provenance[0])
    item.prov.extend(provenance[1:])

    assert rewrite(SimpleNamespace(document=doc), path) == 1
    assert [item.text[start:end] for start, end in (p.charspan for p in item.prov)] == ["105", r"\(10^{5}\)", "105"]
    assert item.orig == text


def test_inline_math_survives_the_table_reading_order_check(tmp_path):
    from lexer_studio.parse.pipeline import parse_document

    buf = io.BytesIO()
    canvas = Canvas(buf, pagesize=(612, 792))
    columns = (72, 200, 310, 420, 540)
    for x in columns:
        canvas.line(x, 590, x, 710)
    for y in range(590, 711, 24):
        canvas.line(columns[0], y, columns[-1], y)
    canvas.setFont("Helvetica-Bold", 10)
    for x, header in zip(columns, ("Model", "Runtime", "Memory", "Operations")):
        canvas.drawString(x + 8, 695, header)
    for row, y in enumerate(range(671, 598, -24), start=1):
        canvas.setFont("Helvetica", 10)
        canvas.drawString(columns[0] + 8, y, f"Variant {row}")
        for col, x in enumerate(columns[1:-1], start=1):
            _draw_power(canvas, x + 8, y, str(row + col))
    canvas.save()

    response = parse_document(buf.getvalue(), "application/pdf", tmp_path, document_id="d", job_id="j")

    chunk = response.result.chunks[0]
    table, = (block for block in chunk.blocks if block.type == "Table")
    cells = {(cell.row, cell.col): cell.text for cell in table.cells}
    assert cells[1, 1] == r"\(10^{2}\)"
    assert cells[4, 3] == r"\(10^{7}\)"
    assert cells[1, 1] in chunk.content and cells[4, 3] in chunk.content
    assert response.processing.table_text_rebuilt == 0


def test_positions_are_from_the_corner_of_a_box_the_page_inherits():
    """Docling frames a page by its box, inherited or not; characters and rules are measured from the same corner."""
    data = page_tree_sized_pdf([(72, 1000, "x")], box=(10, 200, 622, 1322), draw="72 990 50 0.5 re f")
    page = pdfium.PdfDocument(data)[0]

    [[char]] = _page_chars(page)
    assert (round(char.left), round(char.y)) == (62, 800)
    [(left, right, y)] = _Rules(page).get()
    assert (round(left), round(right), round(y)) == (62, 112, 790)
