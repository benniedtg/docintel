"""Affiliation and footnote marks the model writes as inline math ($^{1,2,*}$) are the characters the page prints."""

import pytest

from lexer_studio.vlmparse import words
from lexer_studio.vlmparse.agree import agreement, fold
from lexer_studio.vlmparse.blocks import TEXT_AGREE, Reader
from lexer_studio.vlmparse.regions import Region
from lexer_studio.vlmparse.tables import html_grid, otsl_grid, plain_marks


def region(kind: str, text: str) -> Region:
    return Region(page=1, box=(0.1, 0.1, 0.5, 0.05), kind=kind, text=text, table=None, order=0, score=None, level=None)


@pytest.mark.parametrize(
    ("model", "page"),
    [
        ("Li,$^{3}$ Fu", "Li,3 Fu"),
        ("Li,$^{1,2,*}$ Fu", "Li,1,2,* Fu"),
        ("Li,$^{1, 2}$ Fu", "Li,1, 2 Fu"),
        ("FU $^{\\dagger}$, CHUNG $^{\\ddagger}$, LI $^{\\S}$", "FU †, CHUNG ‡, LI §"),
        ("EQUATIONS $^{*}$", "EQUATIONS *"),
        ("$^{1}$Dipartimento", "1Dipartimento"),
        ("Note$^{a}$ and$^2$ and$_{b}$", "Notea and2 andb"),
        ("x$^{\\P,\\ast,\\star,\\#}$", "x¶,*,⋆,#"),
        ("Li,\\(^{1,2,*}\\) Fu", "Li,1,2,* Fu"),
        ("Fu \\(^{\\dagger}\\)", "Fu †"),
    ],
)
def test_a_mark_is_the_characters_the_page_prints(model, page):
    assert plain_marks(model) == page


@pytest.mark.parametrize("text", ["$x^{2}+y$", "$\\alpha_{i}$", "$E=mc^{2}$", "$^{\\alpha}$", "$^{1/2}$", "$^{a+b}$", "costs $5 and $6", "\\(x^{2}\\)"])
def test_real_math_is_left_as_written(text):
    assert plain_marks(text) == text


def test_a_dollar_amount_before_a_mark_does_not_swallow_it():
    assert plain_marks("paid $5 by Li$^{1}$") == "paid $5 by Li1"


def test_text_regions_have_their_marks_made_plain_also_on_a_scan():
    reader = Reader(1, "m", "r", None, None)
    for kind in ("text", "doc_title", "paragraph_title", "header", "footer", "figure_title"):
        assert reader.block(region(kind, "Li,$^{1,*}$ Fu")).content == "Li,1,* Fu"
    assert reader.block(region("display_formula", "$x^{2}$")).content == "$$x^{2}$$"


def test_marks_in_table_cells_are_plain():
    grid = html_grid("<table><tr><th>A</th><th>B</th></tr><tr><td>Li$^{1,*}$</td><td>$x^{2}$</td></tr></table>")
    assert [c.text for c in grid.table_cells] == ["A", "B", "Li1,*", "$x^{2}$"]
    otsl = otsl_grid("<fcel>Li\\(^{\\dagger}\\)<fcel>\\(10^{{12}}/L\\)<nl>")
    assert [c.text for c in otsl.table_cells] == ["Li†", "10^12/L"]


def test_the_asterisk_operator_is_an_asterisk_when_readings_are_compared():
    assert fold("1, 2, ∗") == fold("1, 2, *")


def test_a_marked_author_line_takes_the_text_layers_characters_at_high(monkeypatch):
    pdf = ["D. Massarotti,1, 2, ∗ B. Jouault,3 V. Rouco,4"]
    model = "D. Massarotti,$^{1,2,*}$ B. Jouault,$^{3}$ V. Rouco,$^{4}$"
    assert agreement(pdf[0], model) < TEXT_AGREE
    monkeypatch.setattr(words, "lines_in", lambda native, box: pdf)
    monkeypatch.setattr(words, "chars_box", lambda native, box: None)
    block = Reader(1, "m", "r", object(), None).block(region("text", model))
    assert block.confidence == "high" and block.vlm is None
    assert block.content.replace(" ", "") == pdf[0].replace(" ", "")
    assert "∗" in block.content and "$" not in block.content
