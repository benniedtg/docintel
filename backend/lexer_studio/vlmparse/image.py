"""A page as the image the document VLMs read: PNG at 200 dpi (1700 x 2200 on Letter, inside OvisOCR3's pixel limit)."""

import io

import pypdfium2 as pdfium
from docling.utils.locks import pypdfium2_lock
from PIL import Image

DPI = 200


def render_png(pdf: pdfium.PdfDocument, page_no: int) -> tuple[bytes, int, int]:
    """Page `page_no` (1-based), rotation applied: the PNG and its width and height in pixels."""
    with pypdfium2_lock:
        page = pdf[page_no - 1]
        image = page.render(scale=DPI / 72).to_pil().convert("RGB")
        page.close()
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue(), image.width, image.height


def crop_png(png: bytes, box: list[float]) -> bytes:
    """The part of a PNG inside box (left, top, right, bottom in pixels), at least one pixel across."""
    image = Image.open(io.BytesIO(png))
    left, top, right, bottom = (max(0, int(v)) for v in box)
    out = io.BytesIO()
    image.crop((left, top, min(image.width, max(right, left + 1)), min(image.height, max(bottom, top + 1)))).save(out, "PNG")
    return out.getvalue()
