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
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageOps, ImageSequence

from lexer_studio.config import settings
from lexer_studio.errors import ErrorCode, ProcessingError
from lexer_studio.parse import orientation

if TYPE_CHECKING:
    from lexer_studio.parse.fanout import FanOut
    from lexer_studio.parse.pool import ChunkPool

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
# A page with native text is turned the way most of its characters in lines this long run. Shorter lines are labels
# (a chart's axis labels, the words of a plot drawn on end): many of them, drawn sideways, outnumbered the upright
# caption of an upright page and had it turned. All characters count on a page with no line this long.
LINE_CHARS = 20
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


def _chars(page: pdfium.PdfPage) -> list[tuple[float, float, float, float, int, int]]:
    """Native (non-space) characters on the page: (left, bottom, right, top) in unrotated page space, angle
    rounded to 90 degrees, and the number of the line it is on (pdfium breaks lines; so does a change of angle).
    pdfium's text API ignores the crop box, so characters whose centre lies outside it (another page's, on a spread
    cut in two) are left out here. The frame is get_bbox(), the crop box within the media box: get_cropbox() reads
    only the page's own boxes, and says Letter for a page that inherits them from the page tree."""
    x0, y0, x1, y1 = page.get_bbox()
    textpage = page.get_textpage()
    out, line = [], 0
    for i in range(textpage.count_chars()):
        char = chr(pdfium_c.FPDFText_GetUnicode(textpage, i))
        if char in "\r\n":
            line += 1
        if char.isspace():
            continue
        radians = pdfium_c.FPDFText_GetCharAngle(textpage, i)
        if radians < 0:
            continue
        angle = round(math.degrees(radians) / 90) * 90 % 360
        if out and out[-1][4] != angle and out[-1][5] == line:
            line += 1
        left, bottom, right, top = textpage.get_charbox(i)
        if x0 <= (left + right) / 2 <= x1 and y0 <= (bottom + top) / 2 <= y1:
            out.append((left, bottom, right, top, angle, line))
    return out


def _char_angles(page: pdfium.PdfPage) -> Counter[int]:
    """Native (non-space) characters by angle, rounded to 90 degrees, in unrotated page space."""
    return Counter(angle for *_, angle, _ in _chars(page))


def _text_angle(chars: list[tuple[float, float, float, float, int, int]]) -> int:
    """The angle the page's text runs at: that of most characters in lines of LINE_CHARS or more, or of most
    characters when no line is that long."""
    lengths = Counter(line for *_, line in chars)
    long = Counter(angle for *_, angle, line in chars if lengths[line] >= LINE_CHARS)
    return (long or Counter(angle for *_, angle, _ in chars)).most_common(1)[0][0]


def has_native_text(page: pdfium.PdfPage) -> bool:
    return _char_angles(page).total() >= MIN_NATIVE_CHARS


def _spread_centre(page: pdfium.PdfPage) -> float | None:
    """The x of a spread's centre line in page space, or None when the page is not a spread (see GUTTER_PT)."""
    x0, y0, x1, y1 = page.get_bbox()
    width, height = x1 - x0, y1 - y0
    if page.get_rotation() != 0 or not SPREAD_HALF_ASPECT[0] <= height / (width / 2) <= SPREAD_HALF_ASPECT[1]:
        return None
    chars = _chars(page)
    if not chars or Counter(angle for *_, angle, _ in chars).most_common(1)[0][0] != 0:  # upright text only
        return None
    centre = x0 + width / 2
    left = 0
    for l, _, r, *_ in chars:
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
            x0, y0, x1, y1 = pdf[i].get_bbox()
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


BATCH = 16  # pages per task when a pool's processes read them
# How to make normalized.pdf again from the upload (recipe, rebuild), and its straightened pages: <page index>.pdf
RECIPE, STRAIGHTENED = "normalized.json", "straightened"


class Prepared(NamedTuple):
    native: list[bool]  # per page, whether it has native text (what has_native_text says)
    straightened: dict[int, bytes]  # the pages replaced by their straightened image (0-based), each a one-page PDF


def prepare(pdf: pdfium.PdfDocument, pool: "ChunkPool | FanOut | None" = None) -> Prepared:
    """Turn every page upright and straighten skewed scans, before layout analysis sees them.

    Every page is read from a copy of the document (read_pages): side by side in the pool's processes if there is
    one (the GPU service; they are idle until conversion starts), else on this process's prep threads. Each page then
    gets the /Rotate that turns it upright, and a skewed scan is replaced by its straightened image.
    """
    with tempfile.TemporaryDirectory(prefix="lexer-studio-prepare-") as tmp:
        path = Path(tmp) / "pages.pdf"
        pdf.save(path)
        pages = list(range(len(pdf)))
        if pool is None:
            read = read_pages(path, pages)
        else:
            batches = [pages[k:k + BATCH] for k in range(0, len(pages), BATCH)]
            read = [r for f in [pool.prepare(path, b) for b in batches] for r in f.result()]
    straightened = {}
    for i, (_, rotation, straight) in enumerate(read):
        if straight is not None:
            pdf.import_pages(pdfium.PdfDocument(straight), [0], index=i)
            pdf.del_page(i + 1)
            straightened[i] = straight
        elif rotation != pdf[i].get_rotation():
            pdf[i].set_rotation(rotation)
    return Prepared([native for native, _, _ in read], straightened)


def read_pages(path: Path, pages: list[int], threads: int | None = None) -> list[tuple[bool, int, bytes | None]]:
    """For pages of the PDF at `path` (0-based), in order: whether each has native text, the /Rotate that makes it
    upright, and, for an image-only page skewed by MIN_SKEW_DEGREES or more, the page straightened, as a one-page PDF
    (upright at /Rotate 0, which then stands for it).

    A page with native text is turned as its characters' direction calls for. An image-only page is rendered once at
    OSD_DPI for both checks (turned upright in memory for the skew; measured at OSD_DPI the skew comes out within
    0.05 degrees of DESKEW_DPI's, docs/parse-plan.md), and a skewed one again at DESKEW_DPI to straighten it. Reads
    its own copy of the document, so it can run in another process; pdfium is used on the calling thread only, the
    image checks on `threads` threads (prep_threads when None).
    """
    pdf = pdfium.PdfDocument(path)
    try:
        native, rotations, scans = set(), {}, []
        for i in pages:
            chars = _chars(pdf[i])
            if len(chars) >= MIN_NATIVE_CHARS:
                native.add(i)
                # pdfium measures character angles the other way round from /Rotate (clockwise): text it reports at
                # 270 runs upward and is upright at /Rotate 90 (judged by rendering, in test_ingest).
                rotations[i] = (360 - _text_angle(chars)) % 360
            else:
                scans.append(i)
        renders = (pdf[i].render(scale=OSD_DPI / 72).to_pil() for i in scans)  # /Rotate applied
        judged = list(_in_parallel(_judge, renders, threads))
        straight = {}
        for i, (turn, angle) in zip(scans, judged, strict=True):
            page = pdf[i]
            rotations[i] = (page.get_rotation() + turn) % 360  # turn: the clockwise correction for the page as shown
            if abs(angle) >= MIN_SKEW_DEGREES:
                page.set_rotation(rotations[i])
                image = page.render(scale=DESKEW_DPI / 72).to_pil().convert("L")
                straight[i] = _straight_pdf(image, angle)
        return [(i in native, 0 if i in straight else rotations[i], straight.get(i)) for i in pages]
    finally:
        pdf.close()


def recipe(pdf: pdfium.PdfDocument, source_pages: list[int]) -> dict:
    """How to make the prepared document `pdf` again from the upload (rebuild), apart from its straightened pages:
    the source page of each page (0-based), the box of each half of a cut spread, and each page's /Rotate. The GPU
    service sends this back instead of normalized.pdf, mostly the upload over again for a scan (docs/parse-plan.md)."""
    halves = Counter(source_pages)
    return {
        "sources": [s - 1 for s in source_pages],
        "boxes": [[k, list(pdf[k].get_mediabox())] for k, s in enumerate(source_pages) if halves[s] > 1],
        "rotations": [page.get_rotation() for page in pdf],
    }


def rebuild(data: bytes, content_type: str, recipe: dict, straightened: dict[int, bytes]) -> pdfium.PdfDocument:
    """The prepared document made again from the upload: what split_spreads and prepare did to it, as `recipe` and
    the straightened pages say. Raises ValueError when they don't fit the upload."""
    pdf = open_pdf(to_pdf(data, content_type))
    if recipe["sources"] != list(range(len(pdf))):  # spreads were cut: one import of every page, as split_spreads
        out = pdfium.PdfDocument.new()
        out.import_pages(pdf, recipe["sources"])
        pdf.close()
        pdf = out
    for k, box in recipe["boxes"]:
        pdf[k].set_mediabox(*box)
        pdf[k].set_cropbox(*box)
    for k, page in sorted(straightened.items()):
        pdf.import_pages(pdfium.PdfDocument(page), [0], index=k)
        pdf.del_page(k + 1)
    for page, rotation in zip(pdf, recipe["rotations"], strict=True):
        if page.get_rotation() != rotation:
            page.set_rotation(rotation)
    return pdf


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
