"""Page outcomes when conversion passes finish only partly, on synthetic Docling results (fast).

test_failures.py checks the same behaviour against real Docling output.
"""

import random
from collections import Counter
from types import SimpleNamespace

import pytest
from docling.datamodel.base_models import (
    AssembledUnit,
    ConfidenceReport,
    DoclingComponentType,
    ErrorItem,
    FailureCategory,
    Page,
    PageConfidenceScores,
)
from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel, DoclingDocument, ProvenanceItem, Size

from lexer_studio.errors import ProcessingError
from lexer_studio.parse.adapter import _parse_confidence, build_response, compact_latex, well_formed_latex
from lexer_studio.parse.engine import Run

WIDTH, HEIGHT = 612.0, 792.0
SUMMARY = "Pipeline stage timeout: processed 118/206 pages successfully, 88 pages failed or incomplete."


def _result(blocks: dict[int, int], errors=(), completion_order: list[int] | None = None) -> SimpleNamespace:
    """A stand-in ConversionResult. blocks: each completed page -> its number of text blocks (0 = blank page).

    Like Docling, the document lists pages in page order, and res.pages holds only completed pages.
    """
    doc = DoclingDocument(name="synthetic")
    scores = {}
    for page in sorted(blocks):
        doc.add_page(page_no=page, size=Size(width=WIDTH, height=HEIGHT))
        for k in range(blocks[page]):
            top = HEIGHT - 72 - 30 * k
            box = BoundingBox(l=72, t=top, r=540, b=top - 20, coord_origin=CoordOrigin.BOTTOMLEFT)
            text = f"page {page} block {k}"
            doc.add_text(label=DocItemLabel.TEXT, text=text, prov=ProvenanceItem(page_no=page, bbox=box, charspan=(0, len(text))))
        scores[page] = PageConfidenceScores(parse_score=1.0, layout_score=0.9, ocr_score=float("nan"))
    order = completion_order or sorted(blocks)
    return SimpleNamespace(
        document=doc,
        pages=[Page(page_no=p) for p in order],
        errors=list(errors),
        confidence=ConfidenceReport(pages=scores),
        assembled=AssembledUnit(),
    )


def _error(page: int | None, message: str = "document timeout exceeded", category=FailureCategory.TIMEOUT) -> ErrorItem:
    return ErrorItem(
        component_type=DoclingComponentType.PIPELINE,
        module_name="StandardPdfPipeline",
        error_message=message,
        category=category,
        page_no=page,
    )


def _run(result, first: int, last: int, stage="primary", full_page_ocr=False) -> Run:
    return Run(result, stage, full_page_ocr, first, last, timeout_s=100.0, elapsed_s=1.0)


def _build(runs: list[Run], n_pages: int):
    return build_response(
        runs, [(WIDTH, HEIGHT)] * n_pages, [0] * n_pages, document_id="doc_test", job_id="job_test", duration=1.0
    )


def _block_counts(response) -> Counter:
    return Counter(b.bbox.page for b in response.result.chunks[0].blocks)


@pytest.mark.parametrize(("layout", "native", "ocr", "table", "score", "source", "text_source"), [
    (0.55, 0.98, None, None, 0.55, "layout", None),
    (0.96, 0.68, None, None, 0.68, "text", "native"),
    (0.96, 0.50, 0.67, None, 0.67, "text", "ocr"),
    (0.96, 0.91, None, 0.60, 0.60, "table", None),
])
def test_parse_confidence_records_the_weakest_signal(layout, native, ocr, table, score, source, text_source):
    result = _result({1: 1})
    result.confidence.pages[1].parse_score = native
    cell = SimpleNamespace(from_ocr=ocr is not None, confidence=ocr)
    region = SimpleNamespace(confidence=layout, cells=[cell])

    confidence = _parse_confidence(result, 1, region, table)

    assert confidence.parse_confidence == score
    assert confidence.weakest_source == source
    assert confidence.text_source == text_source


def test_a_formula_block_holds_its_latex_or_else_the_characters_docling_read():
    """The formula model's LaTeX, as display math. Docling leaves a formula's text empty when the model gives nothing,
    and keeps what it read in orig; a formula split over two regions keeps orig too, whose spans its regions are."""
    result = _result({1: 1})
    for k, (text, orig) in enumerate((("", "f(x) = α·x2 ± β ≤ ε"), ("\\alpha x^2", "αx2"))):
        box = BoundingBox(l=72, t=500 - 40 * k, r=540, b=480 - 40 * k, coord_origin=CoordOrigin.BOTTOMLEFT)
        result.document.add_text(label=DocItemLabel.FORMULA, text=text, orig=orig,
                                 prov=ProvenanceItem(page_no=1, bbox=box, charspan=(0, len(orig))))
    left = BoundingBox(l=72, t=400, r=300, b=380, coord_origin=CoordOrigin.BOTTOMLEFT)
    right = BoundingBox(l=320, t=400, r=540, b=380, coord_origin=CoordOrigin.BOTTOMLEFT)
    split = result.document.add_text(label=DocItemLabel.FORMULA, text="a + b = c, d = e", orig="a+b=c d=e",
                                     prov=ProvenanceItem(page_no=1, bbox=left, charspan=(0, 5)))
    split.prov.append(ProvenanceItem(page_no=1, bbox=right, charspan=(6, 9)))

    blocks = _build([_run(result, 1, 1)], 1).result.chunks[0].blocks

    assert [(b.type, b.content) for b in blocks[1:]] == [
        ("Text", "f(x) = α·x2 ± β ≤ ε"), ("Text", "$$\\alpha x^2$$"), ("Text", "a+b=c"), ("Text", "d=e")]


@pytest.mark.parametrize(("model", "compact"), [
    (r"M u l t i H e a d ( Q , K , V ) = \text {Concat} ( h e a d _ { 1 } , \dots , h e a d _ { h } ) W ^ { O }",
     r"MultiHead(Q,K,V)=\text{Concat}(head_{1},\dots,head_{h})W^{O}"),
    (r"\text {where head} _ { i } = \mbox { the } i", r"\text{where head}_{i}=\mbox{ the }i"),  # text keeps its spaces
    (r"\alpha x + \beta \in R ^ { d } \ y", r"\alpha x+\beta\in R^{d}\ y"),  # \alphax would be another command
    (r"\frac { a } { b } \\ \begin {array} { c c } a & b \end {array}", r"\frac{a}{b}\\\begin{array}{cc}a&b\end{array}"),
])
def test_the_formula_models_spaces_between_tokens_are_removed(model, compact):
    assert compact_latex(model) == compact


@pytest.mark.parametrize(("model", "fixed"), [
    # rows the model writes bare: aligned when they align, gathered when they don't
    (r"PE_{(pos,2i)}&=\sin(x)\\PE_{(pos,2i+1)}&=\cos(x)",
     r"\begin{aligned}PE_{(pos,2i)}&=\sin(x)\\PE_{(pos,2i+1)}&=\cos(x)\end{aligned}"),
    (r"a=b\\c=d", r"\begin{gathered}a=b\\c=d\end{gathered}"),
    # rows already inside an environment or a group are left alone
    (r"\begin{cases}a&b\\c&d\end{cases}", r"\begin{cases}a&b\\c&d\end{cases}"),
    (r"\frac{a}{b}\{x\&y\}", r"\frac{a}{b}\{x\&y\}"),
    # cut short: groups and \left closed at the end; an unmatched } dropped
    (r"\frac{a}{b", r"\frac{a}{b}"),
    (r"\left(a+\frac{b}{c", r"\left(a+\frac{b}{c\right.}"),
    (r"a}+b", r"a+b"),
    # a delimiter around row breaks cannot stretch: plain delimiter, then rows aligned
    (r"f(x)=\left\{x&x>0\\0&x\le0\right.", r"\begin{aligned}f(x)=\{x&x>0\\0&x\le0\end{aligned}"),
    (r"\left(\begin{matrix}a&b\\c&d\end{matrix}\right)", r"\left(\begin{matrix}a&b\\c&d\end{matrix}\right)"),
])
def test_the_formula_models_latex_is_made_well_formed(model, fixed):
    assert well_formed_latex(model) == fixed


def test_annual_report_timeout_keeps_118_finished_pages_and_the_ocr_page():
    """The reported run: a primary pass over 1-206 timed out after 118 pages; page 207 had its own OCR pass."""
    rng = random.Random(207)
    finished = sorted(rng.sample(range(1, 207), 118))
    blocks = {p: rng.randint(0, 6) for p in finished}
    unfinished = sorted(set(range(1, 207)) - set(finished))
    primary = _result(blocks, [_error(p) for p in unfinished] + [_error(None, SUMMARY)])
    ocr = _result({207: 3})

    response = _build([_run(primary, 1, 206), _run(ocr, 207, 207, full_page_ocr=True)], 207)

    pages = {p.page: p for p in response.pages}
    assert response.status == "partial"
    assert sorted(p for p, info in pages.items() if info.error is None) == finished + [207]
    assert {p: pages[p].error.code for p in unfinished} == dict.fromkeys(unfinished, "timeout")
    assert _block_counts(response) == Counter({p: n for p, n in blocks.items() if n} | {207: 3})
    assert pages[207].text_source == "ocr"
    assert [(e.code, e.stage, e.pages, e.message) for e in response.errors] == [("timeout", "primary", [1, 206], SUMMARY)]


def test_run_wide_error_alone_marks_unfinished_pages_incomplete_not_timeout():
    result = _result({1: 2, 3: 1}, [_error(None, "Pipeline stage timeout: processed 2/5 pages successfully")])

    response = _build([_run(result, 1, 5)], 5)

    errors = {p.page: p.error for p in response.pages if p.error}
    assert {p: e.code for p, e in errors.items()} == {2: "incomplete", 4: "incomplete", 5: "incomplete"}
    assert "primary pass over pages 1-5" in errors[2].message
    assert [e.code for e in response.errors] == ["timeout"]
    assert _block_counts(response) == Counter({1: 2, 3: 1})


def test_out_of_order_completion_is_read_from_completed_pages_not_counts():
    """Docling's summary says '4/10 pages': that is pages 2, 4, 7 and 9 here, not pages 1-4."""
    blocks = {2: 1, 4: 2, 7: 1, 9: 3}
    unfinished = [1, 3, 5, 6, 8, 10]
    result = _result(blocks, [_error(p) for p in unfinished] + [_error(None, "processed 4/10 pages")], completion_order=[9, 2, 7, 4])

    response = _build([_run(result, 1, 10)], 10)

    assert [p.page for p in response.pages if p.error is None] == [2, 4, 7, 9]
    assert [p.page for p in response.pages if p.error] == unfinished
    assert _block_counts(response) == Counter(blocks)
    assert [b.id for b in response.result.chunks[0].blocks][:3] == ["p2-b1", "p4-b1", "p4-b2"]


def test_blank_page_that_finished_is_not_a_failure():
    response = _build([_run(_result({1: 2, 2: 0, 3: 1}), 1, 3)], 3)

    assert response.status == "succeeded"
    assert all(p.error is None for p in response.pages)
    assert _block_counts(response) == Counter({1: 2, 3: 1})


def test_ocr_fallback_replaces_the_pages_it_finishes_and_keeps_the_rest():
    primary = _result({1: 1, 2: 1, 3: 1})
    fallback = _result({2: 2}, [_error(3), _error(None, "processed 1/2 pages")])

    response = _build([_run(primary, 1, 3), _run(fallback, 2, 3, stage="ocr_fallback", full_page_ocr=True)], 3)

    pages = {p.page: p for p in response.pages}
    assert _block_counts(response) == Counter({1: 1, 2: 2, 3: 1})  # page 3 keeps its primary content
    assert (pages[2].text_source, pages[2].error) == ("ocr", None)
    assert (pages[3].text_source, pages[3].error.code) == ("native", "timeout")
    assert "Kept the result of the earlier primary pass" in pages[3].error.message
    assert [(e.stage, e.pages) for e in response.errors] == [("ocr_fallback", [2, 3])]


def test_no_finished_page_fails_with_the_run_error():
    result = _result({}, [_error(p) for p in (1, 2)] + [_error(None, "processed 0/2 pages")])

    with pytest.raises(ProcessingError) as e:
        _build([_run(result, 1, 2)], 2)
    assert (e.value.code, e.value.message) == ("timeout", "No page could be processed: processed 0/2 pages")
