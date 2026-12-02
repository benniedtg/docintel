"""Inline math rebuilt as LaTeX from a PDF's characters (inline_math.py), on synthetic lines and one generated PDF."""

import io
from types import SimpleNamespace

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

from docintel.parse.inline_math import _Char, _Rules, line_spans, rewrite, splice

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
    """A footnote mark on a word stays text; a power of ten is math."""
    assert _latex(*_word("shown"), ("1", "CMR7", 7, 3.6)) == []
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
