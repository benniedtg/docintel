import io
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pypdfium2 as pdfium
import pytest
from reportlab.pdfgen.canvas import Canvas

from lexer_studio.errors import ErrorCode, ProcessingError
from lexer_studio.parse import ingest, orientation
from lexer_studio.parse.pool import ChunkPool
from tests.fixtures.make_fixtures import OUT, ground_truth
from tests.inherited_box import page_tree_sized_pdf

ground_truth()  # make sure the fixtures exist


def _read(name: str) -> bytes:
    return (OUT / name).read_bytes()


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("digital.pdf", "application/pdf"),
        ("scanned.png", "image/png"),
        ("scanned.jpg", "image/jpeg"),
        ("scanned.tiff", "image/tiff"),
        ("notpdf.pdf", None),
    ],
)
def test_sniff_uses_magic_bytes_not_extension(name, expected):
    assert ingest.sniff(_read(name)[:2048]) == expected


def test_sniff_accepts_leading_junk_before_pdf_header():
    assert ingest.sniff(b"\x00" * 100 + _read("digital.pdf")[:500]) == "application/pdf"


@pytest.mark.parametrize(("name", "pages"), [("scanned.png", 1), ("scanned.jpg", 1), ("scanned.tiff", 3)])
def test_images_become_one_pdf_page_per_frame(name, pages):
    data = _read(name)
    pdf = ingest.open_pdf(ingest.to_pdf(data, ingest.sniff(data)))
    assert len(pdf) == pages


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (lambda: _read("encrypted.pdf"), ErrorCode.ENCRYPTED),
        (lambda: _read("truncated.pdf"), ErrorCode.CORRUPT),
        (lambda: _read("notpdf.pdf"), ErrorCode.CORRUPT),
    ],
)
def test_unreadable_pdfs_raise_clear_codes(data, code):
    with pytest.raises(ProcessingError) as err:
        ingest.open_pdf(data())
    assert err.value.code == code


def test_damaged_image_is_corrupt():
    with pytest.raises(ProcessingError) as err:
        ingest.to_pdf(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "image/png")
    assert err.value.code == ErrorCode.CORRUPT


@pytest.mark.parametrize(
    ("name", "rotations"),
    [
        ("digital.pdf", [0, 0]),
        ("rotated.pdf", [0, 0]),  # upright text shown sideways by /Rotate is turned back
        ("rotated_scans.pdf", [90, 180, 270]),  # image-only pages: the orientation model, then Tesseract
        ("sideways.pdf", [90, 270]),  # text drawn sideways on a page with no /Rotate (landscape tables)
        ("skewed.pdf", [0]),  # 3 degrees is skew, not rotation
    ],
)
def test_prepare_makes_content_upright(name, rotations):
    pdf = pdfium.PdfDocument(_read(name))
    ingest.prepare(pdf)
    assert [p.get_rotation() for p in pdf] == rotations


def test_sideways_text_ends_up_upright():
    """Judged by the rendering, not by the angle convention: each page must look exactly like the original."""
    upright = np.asarray(pdfium.PdfDocument(_read("digital.pdf"))[0].render(scale=1).to_pil().convert("L"), dtype=float)
    pdf = pdfium.PdfDocument(_read("sideways.pdf"))
    ingest.prepare(pdf)
    for page in pdf:
        shown = np.asarray(page.render(scale=1).to_pil().convert("L"), dtype=float)
        assert shown.shape == upright.shape and np.abs(shown - upright).mean() < 1.0


def test_short_labels_drawn_sideways_do_not_turn_an_upright_page():
    """A plot whose words are drawn on end (as attention plots and charts' axis labels are) above an upright
    caption: the labels have more characters than the caption, but the page is upright."""
    words = ["The", "law", "will", "never", "be", "fair", "but", "its", "use", "must", "be", "just", "<pad>"] * 4
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=(612, 792))
    for row, y in enumerate((620, 420)):
        for k, word in enumerate(words):
            c.saveState()
            c.translate(80 + k * 9.5, y)
            c.rotate(90)
            c.drawString(0, 0, word)
            c.restoreState()
    for k in range(3):
        c.drawString(72, 300 - k * 14, f"Figure {k + 4}: Attention heads in layer 5 of 6, here for the word in row {k}.")
    c.save()
    pdf = pdfium.PdfDocument(buf.getvalue())
    assert ingest._char_angles(pdf[0]).most_common(1)[0][0] != 0  # the labels have more characters

    ingest.prepare(pdf)
    assert pdf[0].get_rotation() == 0


def test_skewed_scan_is_straightened():
    pdf = pdfium.PdfDocument(_read("skewed.pdf"))
    before = ingest._skew_angle(pdf[0].render(scale=1).to_pil().convert("L"))

    ingest.prepare(pdf)
    after = ingest._skew_angle(pdf[0].render(scale=1).to_pil().convert("L"))

    assert abs(before + 3) < 0.3  # fixture was turned 3 degrees counter-clockwise
    assert abs(after) < ingest.MIN_SKEW_DEGREES
    assert len(pdf) == 1


def test_prepare_leaves_digital_and_straight_pages_alone():
    for name in ("digital.pdf", "scanned.pdf"):
        original = _read(name)
        pdf = pdfium.PdfDocument(original)
        objects = [len(list(p.get_objects())) for p in pdf]
        ingest.prepare(pdf)
        assert [len(list(p.get_objects())) for p in pdf] == objects


def test_tesseract_judges_only_pages_the_orientation_model_sees_turned(monkeypatch):
    def no_tesseract(image):
        raise AssertionError("Tesseract asked about a page the model sees upright")

    monkeypatch.setattr(orientation, "turn_seen", lambda image: 0)
    monkeypatch.setattr(ingest, "_osd_turn", no_tesseract)
    pdf = pdfium.PdfDocument(_read("rotated_scans.pdf"))
    ingest.prepare(pdf)
    assert [p.get_rotation() for p in pdf] == [0, 0, 0]  # left as they are, model being wrong here

    monkeypatch.undo()
    monkeypatch.setattr(orientation, "turn_seen", lambda image: 90)  # upright scans the model would call turned
    pdf = pdfium.PdfDocument(_read("scanned.pdf"))
    ingest.prepare(pdf)
    assert {p.get_rotation() for p in pdf} == {0}  # turned only as Tesseract says


def test_pages_prepared_in_other_processes_come_out_the_same(monkeypatch):
    """ChunkPool.prepare's processes read batches of pages, text and scans, from a copy of the document; without
    Docling loaded."""
    monkeypatch.setattr(ingest, "BATCH", 2)
    pool = ChunkPool.__new__(ChunkPool)
    pool.processes, pool._pool = 2, ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"))
    pdfs = []
    try:
        for p in (None, pool):
            pdf = pdfium.PdfDocument.new()
            for name in ("rotated_scans.pdf", "digital.pdf", "skewed.pdf"):
                pdf.import_pages(pdfium.PdfDocument(_read(name)))
            pdfs.append((ingest.prepare(pdf, p).native, pdf))
    finally:
        pool.close()

    (native, here), (native_there, there) = pdfs
    assert native == native_there == [False, False, False, True, True, False]
    assert [p.get_rotation() for p in here] == [p.get_rotation() for p in there] == [90, 180, 270, 0, 0, 0]
    for a, b in zip(here, there, strict=True):
        assert np.array_equal(np.asarray(a.render(scale=0.5).to_pil()), np.asarray(b.render(scale=0.5).to_pil()))


def _renders(pdf) -> list[bytes]:
    return [np.asarray(page.render(scale=0.5).to_pil()).tobytes() for page in pdf]


@pytest.mark.parametrize(("names", "content_type"), [
    (("spread.pdf", "rotated.pdf", "rotated_scans.pdf", "skewed.pdf", "sideways.pdf"), ingest.PDF),
    (("scanned.tiff",), "image/tiff"),
])
def test_the_prepared_document_is_made_again_from_the_upload(names, content_type):
    """What the GPU service sends instead of normalized.pdf (ingest.recipe, the straightened pages) makes it again from
    the upload: the same pages, boxes, turns and look."""
    if content_type == ingest.PDF:
        joined = pdfium.PdfDocument.new()
        for name in names:
            joined.import_pages(pdfium.PdfDocument(_read(name)))
        buf = io.BytesIO()
        joined.save(buf)
        data = buf.getvalue()
    else:
        data = _read(names[0])
    pdf, sources = ingest.split_spreads(ingest.open_pdf(ingest.to_pdf(data, content_type)))
    prepared = ingest.prepare(pdf)
    if content_type == ingest.PDF:
        assert len(set(sources)) < len(sources) and prepared.straightened  # spreads cut, a scan straightened

    again = ingest.rebuild(data, content_type, ingest.recipe(pdf, sources), prepared.straightened)

    assert [(p.get_rotation(), p.get_mediabox(), p.get_cropbox()) for p in again] == [
        (p.get_rotation(), p.get_mediabox(), p.get_cropbox()) for p in pdf]
    assert _renders(again) == _renders(pdf)


def test_a_recipe_that_does_not_fit_the_upload_is_refused():
    recipe = {"sources": [0, 1], "boxes": [], "rotations": [0, 0, 0]}  # three pages, for a document of two
    with pytest.raises(ValueError):
        ingest.rebuild(_read("digital.pdf"), ingest.PDF, recipe, {})


# Two-page spreads (spread.pdf: two sheets of facing pages, then two landscape pages in two columns)


def test_spreads_are_cut_into_their_pages():
    pdf, sources = ingest.split_spreads(pdfium.PdfDocument(_read("spread.pdf")))

    assert sources == [1, 1, 2, 2, 3, 4]
    assert [tuple(round(v) for v in pdf[i].get_cropbox()) for i in range(4)] == [
        (0, 0, 612, 792), (612, 0, 1224, 792)
    ] * 2
    assert [tuple(round(v) for v in pdf[i].get_mediabox()) for i in range(2)] == [(0, 0, 612, 792), (612, 0, 1224, 792)]
    assert [tuple(round(v) for v in pdf[i].get_size()) for i in range(6)] == [(612, 792)] * 4 + [(792, 612)] * 2
    digital = pdfium.PdfDocument(_read("digital.pdf"))
    assert [ingest._char_angles(pdf[i]).total() for i in range(2)] == [ingest._char_angles(p).total() for p in digital]


def test_the_cut_document_shares_fonts_and_images():
    """One import of every page: the cut document is no bigger than the sheets themselves, not twice."""
    original = _read("spread.pdf")
    pdf, _ = ingest.split_spreads(pdfium.PdfDocument(original))
    buf = io.BytesIO()
    pdf.save(buf)

    assert len(buf.getvalue()) < 1.2 * len(original)


def _landscape(draw) -> pdfium.PdfDocument:
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=(1224, 792))
    draw(c)
    c.save()
    return pdfium.PdfDocument(buf.getvalue())


def test_pages_that_are_not_spreads_are_left_whole():
    def one_half(c):
        c.drawString(72, 700, "Text on the left half of a landscape page only, and nothing on the right.")

    def across(c):
        c.drawString(72, 700, "Left half text that is long enough to count as native text.")
        c.drawString(684, 700, "Right half text that is long enough to count as native text.")
        c.drawCentredString(612, 740, "A heading across the centre")

    sheet = pdfium.PdfDocument(_read("spread.pdf"))
    turned = pdfium.PdfDocument(_read("spread.pdf"))
    turned[0].set_rotation(90)
    scan = pdfium.PdfDocument(ingest.to_pdf(_png(sheet[0].render(scale=1).to_pil()), "image/png"))

    for pdf, pages in [
        (_landscape(one_half), [1]),
        (_landscape(across), [1]),
        (pdfium.PdfDocument(_read("digital.pdf")), [1, 2]),  # portrait
        (scan, [1]),  # image-only (scanned spreads are not cut yet)
        (turned, [1, 2, 2, 3, 4]),  # /Rotate 90: only the second sheet is cut
    ]:
        assert ingest.split_spreads(pdf)[1] == pages


def _png(image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def test_text_outside_the_crop_box_is_not_the_pages():
    pdf = pdfium.PdfDocument(_read("digital.pdf"))
    whole = ingest._char_angles(pdf[0]).total()
    pdf[0].set_cropbox(0, 0, 306, 792)  # the left half of the page

    assert 0 < ingest._char_angles(pdf[0]).total() < whole


# Pages that inherit their box from the page tree: get_cropbox() says Letter for them


def test_native_text_is_counted_up_to_the_top_of_a_page_sized_by_its_page_tree():
    data = page_tree_sized_pdf([(72, 1060, "Account summary for this period")])  # above 792, Letter's top
    pdf = pdfium.PdfDocument(data)

    assert ingest._char_angles(pdf[0]).total() == 27
    assert ingest.has_native_text(pdf[0])
    assert ingest.prepare(pdf).native == [True]


def test_a_spread_sized_by_its_page_tree_is_cut_into_halves_of_its_height():
    lines = [(x, y, f"Text on the {side} page of the spread") for x, side in ((72, "left"), (684, "right"))
             for y in (850, 400)]
    data = page_tree_sized_pdf(lines, box=(0, 0, 1224, 900))

    pdf, sources = ingest.split_spreads(pdfium.PdfDocument(data))

    assert sources == [1, 1]
    assert [page.get_size() for page in pdf] == [(612, 900), (612, 900)]
    assert [ingest._char_angles(page).total() for page in pdf] == [56, 58]  # "left", "right": two lines each
    again = ingest.rebuild(data, ingest.PDF, ingest.recipe(pdf, sources), {})
    assert [page.get_bbox() for page in again] == [page.get_bbox() for page in pdf]
