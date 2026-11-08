"""Turn an upload into a normalized, upright PDF."""

import io
import logging
import math
import re
import shutil
import subprocess
import tempfile
from collections import Counter

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageOps, ImageSequence

from docintel.errors import ErrorCode, ProcessingError

log = logging.getLogger(__name__)

PDF = "application/pdf"
_MAGIC = [
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
]
SUPPORTED_TYPES = {PDF, "image/png", "image/jpeg", "image/tiff"}

DEFAULT_IMAGE_DPI = 200
MIN_NATIVE_CHARS = 20  # fewer native characters than this: treat the page as image-only
OSD_DPI = 150
OSD_MIN_CONFIDENCE = 3.0
DESKEW_DPI = 300
MIN_SKEW_DEGREES = 0.5
MAX_SKEW_DEGREES = 5.0


def sniff(head: bytes) -> str | None:
    """Content type from magic bytes, or None if unsupported. PDFs may have up to 1 KB of leading junk."""
    if b"%PDF-" in head[:1024]:
        return PDF
    return next((ctype for magic, ctype in _MAGIC if head.startswith(magic)), None)


def to_pdf(data: bytes, content_type: str) -> bytes:
    """PDFs pass through; PNG/JPEG/TIFF (all frames) become an image-only PDF."""
    if content_type == PDF:
        return data
    try:
        img = Image.open(io.BytesIO(data))
        frames = [ImageOps.exif_transpose(f.copy()) for f in ImageSequence.Iterator(img)]
    except Exception as e:  # Pillow raises many types for damaged images
        raise ProcessingError(ErrorCode.CORRUPT, f"The image could not be read ({e}).") from e
    frames = [f if f.mode in ("L", "RGB") else f.convert("RGB") for f in frames]
    dpi = img.info.get("dpi", (DEFAULT_IMAGE_DPI,))[0] or DEFAULT_IMAGE_DPI
    out = io.BytesIO()
    frames[0].save(out, "PDF", resolution=float(dpi), save_all=True, append_images=frames[1:])
    return out.getvalue()


def open_pdf(data: bytes) -> pdfium.PdfDocument:
    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as e:
        if "password" in str(e).lower():
            raise ProcessingError(ErrorCode.ENCRYPTED, "The PDF is password-protected.") from e
        raise ProcessingError(ErrorCode.CORRUPT, f"The file could not be read as a PDF ({e}).") from e
    if len(pdf) == 0:
        raise ProcessingError(ErrorCode.CORRUPT, "The PDF has no pages.")
    return pdf


def _char_angles(page: pdfium.PdfPage) -> Counter[int]:
    """Native (non-space) characters by angle, rounded to 90 degrees, in unrotated page space."""
    textpage = page.get_textpage()
    angles: Counter[int] = Counter()
    for i in range(textpage.count_chars()):
        if chr(pdfium_c.FPDFText_GetUnicode(textpage, i)).isspace():
            continue
        radians = pdfium_c.FPDFText_GetCharAngle(textpage, i)
        if radians >= 0:
            angles[round(math.degrees(radians) / 90) * 90 % 360] += 1
    return angles


def has_native_text(page: pdfium.PdfPage) -> bool:
    return _char_angles(page).total() >= MIN_NATIVE_CHARS


def orient_pages(pdf: pdfium.PdfDocument) -> list[bool]:
    """Set each page's /Rotate so its content displays upright, before layout analysis sees it.

    Returns, per page, whether it has native text (what has_native_text says), read in the same pass.
    """
    native = []
    for page in pdf:
        angles = _char_angles(page)
        native.append(angles.total() >= MIN_NATIVE_CHARS)
        if native[-1]:
            # pdfium measures character angles the other way round from /Rotate (clockwise): text it reports at
            # 270 runs upward and is upright at /Rotate 90 (judged by rendering, in test_ingest).
            target = (360 - angles.most_common(1)[0][0]) % 360
        else:
            target = _rotation_from_osd(page)
        if target is not None and target != page.get_rotation():
            page.set_rotation(target)
    return native


def deskew_pages(pdf: pdfium.PdfDocument, native: list[bool] | None = None) -> None:
    """Straighten image-only pages scanned a few degrees off, by re-rasterizing them upright.

    /Rotate only handles quarter turns, so a skewed scan is replaced by a straightened image page (which
    still has no native text). `native`: what orient_pages returned, to skip reading every page's text again.
    """
    for i in range(len(pdf)):
        page = pdf[i]
        if native[i] if native is not None else has_native_text(page):
            continue
        image = page.render(scale=DESKEW_DPI / 72).to_pil().convert("L")  # current /Rotate applied
        angle = _skew_angle(image)
        if abs(angle) < MIN_SKEW_DEGREES:
            continue
        straight = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
        buf = io.BytesIO()
        straight.save(buf, "PDF", resolution=float(DESKEW_DPI))
        pdf.import_pages(pdfium.PdfDocument(buf.getvalue()), [0], index=i)
        pdf.del_page(i + 1)


def _skew_angle(image: Image.Image) -> float:
    """Rotation (degrees, counter-clockwise) that best aligns text lines with rows: projection-profile search."""
    thumb = image.copy()
    thumb.thumbnail((1000, 1000))
    ink = Image.fromarray(((np.asarray(thumb) < 160) * 255).astype(np.uint8))

    def score(angle: float) -> float:
        rows = np.asarray(ink.rotate(angle, resample=Image.Resampling.NEAREST)).sum(axis=1, dtype=np.float64)
        return float(np.var(rows))

    coarse = max(np.arange(-MAX_SKEW_DEGREES, MAX_SKEW_DEGREES + 0.01, 0.5), key=score)
    return float(max(np.arange(coarse - 0.5, coarse + 0.51, 0.05), key=score))


def _rotation_from_osd(page: pdfium.PdfPage) -> int | None:
    """Tesseract orientation detection on the rendered page. Returns None when unsure or unavailable."""
    if shutil.which("tesseract") is None:
        log.warning("tesseract not found; skipping orientation detection for image-only pages")
        return None
    image = page.render(scale=OSD_DPI / 72).to_pil()
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        image.save(f.name)
        proc = subprocess.run(
            ["tesseract", f.name, "-", "--psm", "0", "--dpi", str(OSD_DPI)], capture_output=True, text=True, timeout=60
        )
    rotate = re.search(r"Rotate: (\d+)", proc.stdout)
    confidence = re.search(r"Orientation confidence: ([\d.]+)", proc.stdout)
    if not rotate or not confidence or float(confidence.group(1)) < OSD_MIN_CONFIDENCE:
        return None
    # "Rotate" is the clockwise correction for the image as displayed now.
    return (page.get_rotation() + int(rotate.group(1))) % 360
