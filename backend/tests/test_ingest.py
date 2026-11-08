import numpy as np
import pypdfium2 as pdfium
import pytest

from docintel.errors import ErrorCode, ProcessingError
from docintel.parse import ingest
from tests.fixtures.make_fixtures import OUT, ground_truth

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
        ("rotated_scans.pdf", [90, 180, 270]),  # Tesseract OSD on image-only pages
        ("sideways.pdf", [90, 270]),  # text drawn sideways on a page with no /Rotate (landscape tables)
        ("skewed.pdf", [0]),  # 3 degrees is skew, not rotation
    ],
)
def test_orient_pages_makes_content_upright(name, rotations):
    pdf = pdfium.PdfDocument(_read(name))
    ingest.orient_pages(pdf)
    assert [p.get_rotation() for p in pdf] == rotations


def test_sideways_text_ends_up_upright():
    """Judged by the rendering, not by the angle convention: each page must look exactly like the original."""
    upright = np.asarray(pdfium.PdfDocument(_read("digital.pdf"))[0].render(scale=1).to_pil().convert("L"), dtype=float)
    pdf = pdfium.PdfDocument(_read("sideways.pdf"))
    ingest.orient_pages(pdf)
    for page in pdf:
        shown = np.asarray(page.render(scale=1).to_pil().convert("L"), dtype=float)
        assert shown.shape == upright.shape and np.abs(shown - upright).mean() < 1.0


def test_skewed_scan_is_straightened():
    pdf = pdfium.PdfDocument(_read("skewed.pdf"))
    before = ingest._skew_angle(pdf[0].render(scale=1).to_pil().convert("L"))

    ingest.deskew_pages(pdf)
    after = ingest._skew_angle(pdf[0].render(scale=1).to_pil().convert("L"))

    assert abs(before + 3) < 0.3  # fixture was turned 3 degrees counter-clockwise
    assert abs(after) < ingest.MIN_SKEW_DEGREES
    assert len(pdf) == 1


def test_deskew_leaves_digital_and_straight_pages_alone():
    for name in ("digital.pdf", "scanned.pdf"):
        original = _read(name)
        pdf = pdfium.PdfDocument(original)
        objects = [len(list(p.get_objects())) for p in pdf]
        ingest.deskew_pages(pdf)
        assert [len(list(p.get_objects())) for p in pdf] == objects
