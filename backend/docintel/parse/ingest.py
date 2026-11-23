"""Turn an upload into a normalized, upright PDF."""

import io
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageOps, ImageSequence

from docintel.config import settings
from docintel.errors import ErrorCode, ProcessingError
from docintel.parse import orientation

if TYPE_CHECKING:
    from docintel.parse.fanout import FanOut
    from docintel.parse.pool import ChunkPool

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
# A two-page spread (two pages printed side by side on one sheet) is cut into its pages: the layout model scales
# every page to the same input size, so a spread's text would reach it at half size, and the time budget counts
# pages. A spread: landscape, each half portrait-shaped (height / half-width in this range: A4 1.41, Letter 1.29,
# Legal 1.65), with native text on both halves and none within GUTTER_PT of the centre line. A spread's inner
# margins leave a wide gutter (55 pt each side at the median, on an annual report of 205 spreads); a two-column
# page's column gap is usually 36 pt or less, so its text comes closer.
SPREAD_HALF_ASPECT = (1.25, 1.7)
GUTTER_PT = 18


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


def page_count(data: bytes, content_type: str) -> int | None:
    """Pages in an upload, cheaply (nothing is converted or rendered); None if the file can't be read: the worker
    reports why when it parses it."""
    try:
        if content_type == PDF:
            pdf = pdfium.PdfDocument(data)
            try:
                return len(pdf)
            finally:
                pdf.close()
        return getattr(Image.open(io.BytesIO(data)), "n_frames", 1)
    except Exception:  # pdfium and Pillow raise many types for damaged or locked files
        return None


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


def _chars(page: pdfium.PdfPage) -> list[tuple[float, float, float, float, int]]:
    """Native (non-space) characters on the page: (left, bottom, right, top) in unrotated page space, and angle
    rounded to 90 degrees. pdfium's text API ignores the crop box, so characters whose centre lies outside it
    (another page's, on a spread cut in two) are left out here."""
    x0, y0, x1, y1 = page.get_cropbox()
    textpage = page.get_textpage()
    out = []
    for i in range(textpage.count_chars()):
        if chr(pdfium_c.FPDFText_GetUnicode(textpage, i)).isspace():
            continue
        radians = pdfium_c.FPDFText_GetCharAngle(textpage, i)
        if radians < 0:
            continue
        left, bottom, right, top = textpage.get_charbox(i)
        if x0 <= (left + right) / 2 <= x1 and y0 <= (bottom + top) / 2 <= y1:
            out.append((left, bottom, right, top, round(math.degrees(radians) / 90) * 90 % 360))
    return out


def _char_angles(page: pdfium.PdfPage) -> Counter[int]:
    """Native (non-space) characters by angle, rounded to 90 degrees, in unrotated page space."""
    return Counter(angle for *_, angle in _chars(page))


def has_native_text(page: pdfium.PdfPage) -> bool:
    return _char_angles(page).total() >= MIN_NATIVE_CHARS


def _spread_centre(page: pdfium.PdfPage) -> float | None:
    """The x of a spread's centre line in page space, or None when the page is not a spread (see GUTTER_PT)."""
    x0, y0, x1, y1 = page.get_cropbox()
    width, height = x1 - x0, y1 - y0
    if page.get_rotation() != 0 or not SPREAD_HALF_ASPECT[0] <= height / (width / 2) <= SPREAD_HALF_ASPECT[1]:
        return None
    chars = _chars(page)
    if not chars or Counter(angle for *_, angle in chars).most_common(1)[0][0] != 0:  # upright text only
        return None
    centre = x0 + width / 2
    left = 0
    for l, _, r, _, _ in chars:
        if r > centre - GUTTER_PT and l < centre + GUTTER_PT:
            return None
        left += r <= centre
    return centre if min(left, len(chars) - left) >= MIN_NATIVE_CHARS else None


def split_spreads(pdf: pdfium.PdfDocument) -> tuple[pdfium.PdfDocument, list[int]]:
    """Cut each two-page spread (see SPREAD_HALF_ASPECT) into its left and right page. Returns the document and,
    per page of it, the source page it came from (1-indexed).

    With spreads, the document is rebuilt and `pdf` closed: one import of every page, each spread twice, shares
    fonts and images between all pages (copying pages one at a time duplicated them: 51 MB instead of 18 on an
    annual report). Each copy of a spread gets one half as its MediaBox and CropBox; Docling's PDF parser and
    renderer then see only that half, pdfium's text API does not (hence _chars). The rebuilt document has no
    bookmarks, which Docling's heading levels would otherwise use; their pages would not match the cut ones.
    """
    spreads = {i: centre for i in range(len(pdf)) if (centre := _spread_centre(pdf[i])) is not None}
    if not spreads:
        return pdf, list(range(1, len(pdf) + 1))
    sources = [i for i in range(len(pdf)) for _ in range(2 if i in spreads else 1)]
    out = pdfium.PdfDocument.new()
    out.import_pages(pdf, sources)
    for k, i in enumerate(sources):
        if i in spreads:
            x0, y0, x1, y1 = pdf[i].get_cropbox()
            left, right = (x0, spreads[i]) if k == 0 or sources[k - 1] != i else (spreads[i], x1)
            out[k].set_mediabox(left, y0, right, y1)
            out[k].set_cropbox(left, y0, right, y1)
    pdf.close()
    log.info("Cut %d two-page spreads into their pages", len(spreads))
    return out, [i + 1 for i in sources]


def _in_parallel[T, R](fn: Callable[[T], R], inputs: Iterable[T], threads: int | None = None) -> Iterator[R]:
    """fn over inputs on `threads` threads (settings.prep_threads, worker_threads if 0, when None), results in input
    order. The inputs are produced (pages rendered, on the calling thread: pdfium is not thread-safe) at most two
    per thread ahead of the results taken, so memory stays bounded however long the document is."""
    workers = max(1, threads or settings.prep_threads or settings.worker_threads)
    with ThreadPoolExecutor(workers, thread_name_prefix="prep") as pool:
        pending = deque()
        for item in inputs:
            pending.append(pool.submit(fn, item))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


SCAN_BATCH = 16  # image-only pages per task when a pool's processes judge them


def prepare(pdf: pdfium.PdfDocument, pool: "ChunkPool | FanOut | None" = None) -> list[bool]:
    """Turn every page upright and straighten skewed scans, before layout analysis sees them. Returns, per page,
    whether it has native text (what has_native_text says).

    A page with native text gets the /Rotate its characters' direction calls for, here. Image-only pages are judged
    from a copy of the document (scan_pages): side by side in the pool's processes if there is one (the GPU service;
    they are idle until conversion starts), else on this process's prep threads. Each such page then gets its quarter
    turn, and a skewed one is replaced by its straightened image.
    """
    native, image_only = [], []
    for i, page in enumerate(pdf):
        angles = _char_angles(page)
        native.append(angles.total() >= MIN_NATIVE_CHARS)
        if not native[-1]:
            image_only.append(i)
            continue
        # pdfium measures character angles the other way round from /Rotate (clockwise): text it reports at
        # 270 runs upward and is upright at /Rotate 90 (judged by rendering, in test_ingest).
        target = (360 - angles.most_common(1)[0][0]) % 360
        if target != page.get_rotation():
            page.set_rotation(target)
    if not image_only:
        return native
    with tempfile.TemporaryDirectory(prefix="docintel-prepare-") as tmp:
        path = Path(tmp) / "pages.pdf"
        pdf.save(path)
        if pool is None:
            judged = scan_pages(path, image_only)
        else:
            batches = [image_only[k:k + SCAN_BATCH] for k in range(0, len(image_only), SCAN_BATCH)]
            judged = [j for f in [pool.prepare(path, b) for b in batches] for j in f.result()]
    for i, (turn, straight) in zip(image_only, judged, strict=True):
        if turn:  # the clockwise correction for the page as displayed now
            pdf[i].set_rotation((pdf[i].get_rotation() + turn) % 360)
        if straight is not None:
            pdf.import_pages(pdfium.PdfDocument(straight), [0], index=i)
            pdf.del_page(i + 1)
    return native


def scan_pages(path: Path, pages: list[int], threads: int | None = None) -> list[tuple[int, bytes | None]]:
    """For image-only pages of the PDF at `path` (0-based), in order: the clockwise quarter turn that makes each
    upright (0 for none), and, if it is skewed by MIN_SKEW_DEGREES or more, the page straightened, as a one-page PDF.

    Each page is rendered once at OSD_DPI for both checks (turned upright in memory for the skew; measured at OSD_DPI
    the skew comes out within 0.05 degrees of DESKEW_DPI's, docs/parse-plan.md), and a skewed one again at
    DESKEW_DPI to straighten it. Reads its own copy of the document, so it can run in another process; pdfium is
    used on the calling thread only, the checks on `threads` threads (prep_threads when None).
    """
    pdf = pdfium.PdfDocument(path)
    try:
        renders = (pdf[i].render(scale=OSD_DPI / 72).to_pil() for i in pages)  # /Rotate applied
        judged = list(_in_parallel(_judge, renders, threads))
        out = []
        for i, (turn, angle) in zip(pages, judged, strict=True):
            straight = None
            if abs(angle) >= MIN_SKEW_DEGREES:
                page = pdf[i]
                page.set_rotation((page.get_rotation() + turn) % 360)
                image = page.render(scale=DESKEW_DPI / 72).to_pil().convert("L")
                straight = _straight_pdf(image, angle)
            out.append((turn, straight))
        return out
    finally:
        pdf.close()


_UPRIGHT = {90: Image.Transpose.ROTATE_270, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_90}


def _judge(image: Image.Image) -> tuple[int, float]:
    """A page image's clockwise correction (0 for none) and its skew once upright (degrees, counter-clockwise)."""
    turn = _upright_turn(image) or 0
    if turn:
        image = image.transpose(_UPRIGHT[turn])
    return turn, _skew_angle(image.convert("L"))


def _upright_turn(image: Image.Image) -> int | None:
    """The clockwise quarter turn that makes a page image upright: none where the orientation model sees it upright;
    else Tesseract's, None when it is unsure (orientation.py)."""
    if orientation.turn_seen(image) == 0:
        return None
    return _osd_turn(image)


def _straight_pdf(image: Image.Image, angle: float) -> bytes:
    """The page image turned by `angle` (degrees, counter-clockwise), as a one-page PDF."""
    straight = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
    buf = io.BytesIO()
    straight.save(buf, "PDF", resolution=float(DESKEW_DPI))
    return buf.getvalue()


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


def _osd_turn(image: Image.Image) -> int | None:
    """Tesseract orientation detection on a page image rendered at OSD_DPI: the clockwise quarter turn that makes
    it upright, or None when unsure or unavailable. One Tesseract thread: pages are checked several at a time."""
    if shutil.which("tesseract") is None:
        log.warning("tesseract not found; skipping orientation detection for image-only pages")
        return None
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        image.save(f.name)
        proc = subprocess.run(
            ["tesseract", f.name, "-", "--psm", "0", "--dpi", str(OSD_DPI)], capture_output=True, text=True,
            timeout=60, check=False, env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
    rotate = re.search(r"Rotate: (\d+)", proc.stdout)
    confidence = re.search(r"Orientation confidence: ([\d.]+)", proc.stdout)
    if not rotate or not confidence or float(confidence.group(1)) < OSD_MIN_CONFIDENCE:
        return None
    return int(rotate.group(1)) % 360
