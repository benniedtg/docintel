import copy
import json
import re
import statistics

import pypdfium2 as pdfium
import pytest

from lexer_studio.parse.adapter import MARKDOWN_MAX_CELLS, MARKDOWN_MAX_MERGED
from lexer_studio.schema import Block
from lexer_studio.vlmparse import page, words
from lexer_studio.vlmparse.agree import agreement, fold
from lexer_studio.vlmparse.blocks import BLOCK_TYPES, TEXT_AGREE, Reader
from lexer_studio.vlmparse.regions import Region
from tests.test_vlmparse_readers import CATEGORIES
from tests.vlmparse_data import (
    MODELS,
    SCANNED,
    ids,
    native,
    parsed,
    pdf,
    record,
    recorded,
)

ALL = recorded()


def regions_of(kind: str, text: str = "x", level: int | None = None, score: float | None = None) -> Region:
    return Region(page=1, box=(0.1, 0.1, 0.2, 0.05), kind=kind, text=text, table=None, order=0, score=score, level=level)


def doctored(stem: str, number: int, change) -> dict:
    """OvisOCR3's record for the page with `change(items)` applied to its blocks."""
    rec = copy.deepcopy(record("ovisocr3", stem, number))
    items = json.loads(rec["raw"])
    change(items)
    rec["raw"] = json.dumps(items)
    return rec


def reparse(rec: dict, stem: str, number: int = 1):
    return page.parse_page(rec, page=number, native=native(stem, number))


@pytest.mark.parametrize(("model", "stem", "number"), ALL, ids=ids(ALL))
def test_blocks_are_schema_valid_with_unique_ids_in_the_parsers_order(model, stem, number):
    blocks = parsed(model, stem, number).blocks
    assert blocks and parsed(model, stem, number).failed is None
    assert [b.id for b in blocks] == [f"p{number}-b{n}" for n in range(1, len(blocks) + 1)]
    for b in blocks:
        assert Block.model_validate(b.model_dump()) == b
        assert b.bbox.page == b.bbox.original_page == number
        assert 0 <= b.bbox.left and 0 <= b.bbox.top and b.bbox.left + b.bbox.width <= 1.0001 and b.bbox.top + b.bbox.height <= 1.0001
        assert (b.level is not None) == (b.type == "Section Header")
        assert b.confidence in ("high", "low")
    ranks = [{"Header": 0, "Footer": 2}.get(b.type, 1) for b in blocks]
    assert ranks == sorted(ranks)


@pytest.mark.parametrize(("model", "stem", "number"), ALL, ids=ids(ALL))
def test_tables_follow_the_parsers_format_rule(model, stem, number):
    for b in (b for b in parsed(model, stem, number).blocks if b.type == "Table"):
        merged = sum(1 for c in b.cells if c.row_span > 1 or c.col_span > 1)
        simple = len(b.cells) <= MARKDOWN_MAX_CELLS and merged <= MARKDOWN_MAX_MERGED
        assert b.table_format == ("markdown" if simple else "html")
        assert b.content.lstrip().startswith("|" if simple else "<table")
        assert b.granular_confidence.weakest_source == "table"
        assert all(c.bbox is None or c.bbox.page == number for c in b.cells)


def test_every_category_has_a_block_type():
    assert set(BLOCK_TYPES) <= CATEGORIES
    expected = {
        "doc_title": "Title", "paragraph_title": "Section Header", "header": "Header", "header_image": "Header",
        "footer": "Footer", "footer_image": "Footer", "number": "Footer", "table": "Table", "image": "Figure",
        "chart": "Figure", "seal": "Figure",
    }
    for kind in CATEGORIES:
        block = Reader(1, "m", "r", None, None).block(regions_of(kind, "<img src='a.jpg' />" if "image" in kind else "text"))
        assert block.type == expected.get(kind, "Text"), kind


def test_headings_content_levels_and_figures():
    reader = Reader(1, "m", "r", None, None)
    assert reader.block(regions_of("paragraph_title", "Results", level=2)).level == 2
    assert reader.block(regions_of("paragraph_title", "Results")).level == 1
    assert reader.block(regions_of("doc_title", "Annual report")).level is None
    figure = reader.block(regions_of("image", '<img src="images/bbox_1_2_3_4.jpg" />'))
    assert figure.content == "" and figure.figure_text is None
    assert reader.block(regions_of("seal", "ACME PTY LTD")).figure_text == "ACME PTY LTD"
    formula = reader.block(regions_of("display_formula", "\\[ a ^ { 2 } + b ^ { 2 } \\]"))
    assert formula.type == "Text" and formula.content == "$$a^{2}+b^{2}$$"


def test_text_blocks_carry_no_markdown_heading_marks():
    for model, stem, number in ALL:
        for b in parsed(model, stem, number).blocks:
            assert not re.match(r"\s*#{1,6}\s", b.content)


@pytest.mark.parametrize("model", MODELS)
def test_born_digital_text_takes_the_pdfs_exact_characters(model):
    for stem, number in (("invoice_classic_s1", 1), ("bank_statement_s3", 1), ("lab_report_s1", 1), ("provider_directory_s3", 1)):
        page_ = native(stem, number)
        for b in parsed(model, stem, number).blocks:
            if b.granular_confidence.text_source != "native" or b.type == "Table":
                continue
            box = (b.bbox.left, b.bbox.top, b.bbox.left + b.bbox.width, b.bbox.top + b.bbox.height)
            assert words.join_lines(words.lines_in(page_, box)) == " ".join(b.content.split())
            assert b.confidence == "high" and b.vlm is None


def test_text_that_differs_only_in_case_or_dashes_gets_the_pdfs_characters():
    rec = doctored("invoice_classic_s1", 1, lambda items: items[4].update(content="INVOICE NO: TX41776"))
    block = next(b for b in reparse(rec, "invoice_classic_s1").blocks if b.content.casefold() == "invoice no: tx41776")
    assert block.content == "Invoice No: TX41776" and block.confidence == "high" and block.vlm is None
    assert fold("A—B “quoted” −") == "A-B 'quoted' -"
    assert agreement("Non‑binary", "non-binary") == 1.0


def test_text_that_disagrees_stays_the_models_and_low_with_the_pdfs_reading_kept():
    rec = doctored("invoice_classic_s1", 1, lambda items: items[4].update(content="Invoice No: TX41778 (draft)"))
    block = reparse(rec, "invoice_classic_s1").blocks[4]
    assert block.content == "Invoice No: TX41778 (draft)"
    assert block.confidence == "low"
    reading = block.vlm
    assert (reading.scope, reading.model, reading.before) == ("text", "ovisocr3", "Invoice No: TX41776")
    assert reading.revision == rec["revision"] and reading.agreement < TEXT_AGREE
    assert block.granular_confidence.text_source == "native"
    assert block.granular_confidence.parse_confidence == reading.agreement


def test_a_block_whose_box_holds_no_text_layer_text_keeps_the_models_text_low():
    rec = doctored("invoice_classic_s1", 1, lambda items: items[4].update(bbox=[100, 800, 300, 830], content="floating"))
    block = next(b for b in reparse(rec, "invoice_classic_s1").blocks if b.content == "floating")
    assert block.content == "floating" and block.confidence == "low" and block.vlm is None
    assert block.granular_confidence.parse_confidence is None


def _page_tree_sized_pdf(path, lines: list[tuple[float, str]], width: float = 612, height: float = 1122) -> None:
    """One page whose MediaBox is on the page tree, not on the page itself (an inherited attribute: the page has
    none of its own), with each (baseline y from the bottom, text) in 12 pt Helvetica at x = 72."""
    stream = "BT /F1 12 Tf " + " ".join(f"1 0 0 1 72 {y} Tm ({text}) Tj" for y, text in lines) + " ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 {width} {height}] >>",
        "<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)


def test_a_page_sized_by_its_page_tree_is_checked_against_its_text_layer(tmp_path):
    """A digital bill 612 x 1122 pt whose size the page inherits from the page tree. pdfium's get_cropbox() reads
    only the page's own boxes and falls back to Letter (612 x 792), which shifted every character up 330 pt and
    dropped those above 792. The model's text then met no text layer, or the wrong line: its blocks scored null or
    near 0, all low, and the text layer's characters came back again as loose blocks."""
    lines = [(1060, "Account summary for this period"), (400, "Total amount due 206.92")]
    _page_tree_sized_pdf(tmp_path / "bill.pdf", lines)
    rec = {"model": "ovisocr3", "revision": "r", "finish_reason": "stop", "raw": json.dumps([
        {"bbox": [100, round((1122 - y - 16) / 1122 * 1000), 700, round((1122 - y + 8) / 1122 * 1000)],
         "category": "text", "content": text}
        for y, text in lines
    ])}
    blocks = page.parse_page(rec, page=1, native=words.native_page(pdfium.PdfDocument(tmp_path / "bill.pdf"), 1)).blocks
    assert [b.content for b in blocks] == [text for _, text in lines]  # no loose copy of the text layer
    for b in blocks:
        assert b.granular_confidence.parse_confidence == 1.0 and b.granular_confidence.text_source == "native"
        assert b.confidence == "high" and b.vlm is None


def test_a_text_blocks_box_tightens_to_its_characters():
    block = next(b for b in parsed("ovisocr3", "invoice_classic_s1", 1).blocks if b.content == "Invoice No: TX41776")
    model_box = json.loads(record("ovisocr3", "invoice_classic_s1", 1)["raw"])[4]["bbox"]
    assert block.bbox.height < (model_box[3] - model_box[1]) / 1000
    assert block.bbox.left >= model_box[0] / 1000 - 0.003


def test_a_scan_has_no_text_layer_so_text_stays_the_models_and_follows_its_signal():
    ovis_page = parsed("ovisocr3", "invoice_long_s1_scan", 1)
    texts = [b for b in ovis_page.blocks if b.type != "Table" and b.content]
    assert texts and all(b.vlm is None and b.granular_confidence.text_source == "ocr" for b in texts)
    assert next(b for b in texts if b.content == "Invoice No: TX85618").confidence == "high"
    assert next(b for b in texts if b.content == "Currency: NZD14 days").confidence == "low"  # spotting read it differently
    for b in parsed("paddleocr-vl", "invoice_long_s1_scan", 1).blocks:
        if b.type != "Table":
            assert b.granular_confidence.weakest_source == "layout"
            assert b.confidence == ("high" if b.granular_confidence.parse_confidence >= 0.8 else "low")
    bare = page.parse_page(record("ovisocr3", "lab_report_s1_scan", 1), page=1)
    assert all(b.confidence == "low" for b in bare.blocks)
    assert all(b.granular_confidence.parse_confidence is None for b in bare.blocks if b.type != "Table")


def test_agreement_distribution_report(capsys):
    """Not an assertion about the numbers: the agreement of born-digital text blocks, per model (shown with -s)."""
    with capsys.disabled():
        for model in MODELS:
            found = [
                b.granular_confidence.parse_confidence for m, stem, number in recorded(model)
                for b in parsed(m, stem, number).blocks
                if b.type != "Table" and b.granular_confidence.text_source == "native"
                and b.granular_confidence.parse_confidence is not None  # a loose block has no second reading
            ]
            print(f"\n{model}: {len(found)} born-digital text blocks, agreement min {min(found):.3f} "
                  f"median {statistics.median(found):.3f}, below {TEXT_AGREE}: {sum(a < TEXT_AGREE for a in found)}")
    assert found


def test_scanned_pdfs_have_no_text_layer():
    assert all(native(stem, 1) is None for stem in SCANNED)
    assert pdf("invoice_long_s1_scan")
