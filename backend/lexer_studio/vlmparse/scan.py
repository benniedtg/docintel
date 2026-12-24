"""Word boxes for a scanned page: the OCR the parser already ships for scans (engine.py: RapidOCR's PP-OCRv6 small
detection and recognition, ONNX on the CPU, PyTorch on a GPU), run on the page image alone, with no layout or table
model. They place a scan's text and its table cells, as a model's word spotting would (vlmparse.cells)."""

import io
import threading
from functools import cache

import numpy as np
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.pipeline_options import OcrMode, RapidOcrOptions
from docling.models.stages.ocr.rapid_ocr_model import RapidOcrModel
from PIL import Image

from lexer_studio.config import settings
from lexer_studio.parse import engine, ocr_gpu
from lexer_studio.vlmparse.words import Word, spotted_words

_lock = threading.Lock()  # one page at a time: the OCR already uses the CPU's threads


@cache
def _reader():
    """The OCR engine, as the converters build it (engine.converter), without the rest of their pipeline."""
    options = RapidOcrOptions(lang=["en"], mode=OcrMode.FULL_PAGE, use_cls=False, **engine._ocr_models())
    model = RapidOcrModel(True, None, options, AcceleratorOptions(device=settings.device, num_threads=settings.worker_threads))
    if ocr_gpu.available():
        ocr_gpu.pick_on_gpu(model.reader)
    return model.reader


def _box(points, width: int, height: int) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs) / width, min(ys) / height, max(xs) / width, max(ys) / height


def scan_words(png: bytes) -> list[Word]:
    """The words on a page image, with boxes as fractions of the page, in reading order."""
    pixels = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    height, width = pixels.shape[:2]
    with _lock:
        result = _reader()(pixels, use_det=True, use_cls=False, use_rec=True, return_word_box=True)
    if result is None or result.boxes is None:
        return []
    items = [(text, _box(points, width, height)) for line in result.word_results or () for text, _, points in line]
    return spotted_words(items)
