"""Run from backend: PYTHONPATH=. DOCINTEL_DEVICE=cpu uv run --locked python /tmp/docintel-layout-probe.py."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import pypdfium2
import torch
from PIL import Image
from reportlab import rl_config
from huggingface_hub.constants import HF_HUB_CACHE
from docling.backend import docling_parse_backend
from docling.backend.pypdfium2_backend import PyPdfiumPageBackend
from docling.utils.locks import pypdfium2_lock
from docling.models.inference_engines.object_detection.transformers_engine import TransformersObjectDetectionEngine
from docling.models.stages.layout.layout_object_detection_model import LayoutObjectDetectionModel
from docintel.config import settings
from docintel.parse import engine
from docintel.parse.pipeline import parse_document
from tests.fixtures.make_fixtures import OUT
from tests.test_chunks import _headed

PAGES = {"digital": {1, 2}, "overprint": {1}, "cover_form": {1}, "mixed": {3},
         "spread": {3}, "handbook": {6}, "headed": {1, 2, 3}, "rotated_tables": {6, 7}}
parser = argparse.ArgumentParser()
parser.add_argument("names", nargs="*", metavar="FIXTURE")
parser.add_argument("--raster-in", type=Path, help="Use matching saved images only for Heron inference")
parser.add_argument("--raster-out", type=Path, help="Save exact Heron inputs")
parser.add_argument("--no-mkldnn", action="store_true")
parser.add_argument("--pdfium-render", action="store_true", help="Use PDFium rasterization with unchanged Docling native cells")
parser.add_argument("--font-logs", action="store_true", help="Enable native parser debug messages; use one fixture")
parser.add_argument("--threads", type=int)
args = parser.parse_args()
if unknown := set(args.names) - PAGES.keys():
    parser.error(f"Unknown fixtures: {sorted(unknown)}")
rl_config.invariant = 1  # Match generated PDF bytes on either host.

if args.font_logs:
    original_parser_config = docling_parse_backend.ThreadedPdfParserConfig
    def verbose_config(**kwargs):
        return original_parser_config(**{**kwargs, "loglevel": "info"})
    docling_parse_backend.ThreadedPdfParserConfig = verbose_config

if args.no_mkldnn:
    torch.backends.mkldnn.enabled = False
if args.threads is not None:
    settings.worker_threads = args.threads

def emit(kind, **data):
    print("PROBE " + json.dumps({"kind": kind, **data}, ensure_ascii=False, sort_keys=True), flush=True)

def box_data(box):
    return [round(x, 3) for x in (box.l, box.t, box.r, box.b)]

def cell_data(cell):
    return {"text": cell.text, "box": box_data(cell.rect.to_bounding_box()),
            "ocr": cell.from_ocr, "score": round(cell.confidence, 4)}

def cluster_data(cluster):
    return {"label": cluster.label.value, "box": box_data(cluster.bbox),
            "score": round(cluster.confidence, 5), "cells": [cell_data(cell) for cell in cluster.cells]}

def number(value):
    return round(value, 5) if value is not None and math.isfinite(value) else None

def digest(im):
    return hashlib.sha256(im.tobytes()).hexdigest()

resolve = TransformersObjectDetectionEngine._resolve_model_folder

def resolve_model(self, *a, **kw):
    path = resolve(self, *a, **kw)
    def fingerprint(file):
        return file.resolve().name if file.is_symlink() else hashlib.file_digest(file.open("rb"), "sha256").hexdigest()
    emit("model", repo=kw.get("repo_id"), revision=kw.get("revision"), folder=str(path),
         files={p.name: fingerprint(p) for p in Path(path).iterdir()
                if p.is_file() and p.suffix in {".json", ".safetensors", ".bin"}})
    return path

TransformersObjectDetectionEngine._resolve_model_folder = resolve_model
predict = TransformersObjectDetectionEngine.predict_batch

def predict_rasters(self, inputs):
    for item in inputs:
        page = item.metadata["page_no"]
        if page not in PAGES[name]:
            continue
        filename = f"{name}-{phase}-{page}.png"
        image = item.image
        if args.raster_out:
            args.raster_out.mkdir(parents=True, exist_ok=True)
            image.save(args.raster_out / filename)
        if args.raster_in:
            with Image.open(args.raster_in / filename) as ref:
                item.image = ref.convert(image.mode)
        emit("raster", fixture=name, phase=phase, page=page, filename=filename,
             size=item.image.size, original_sha256=digest(image), model_sha256=digest(item.image))
    return predict(self, inputs)

TransformersObjectDetectionEngine.predict_batch = predict_rasters
predict_layout = LayoutObjectDetectionModel.predict_layout

def trace_predictions(self, conv, pages):
    pages = list(pages)
    predictions = predict_layout(self, conv, pages)
    for page, prediction in zip(pages, predictions, strict=True):
        if page.page_no in PAGES[name]:
            emit("layout", fixture=name, phase=phase, page=page.page_no,
                 clusters=[cluster_data(cluster) for cluster in prediction.clusters])
    return predictions

LayoutObjectDetectionModel.predict_layout = trace_predictions
clean = engine._CleanPageText.__call__

def trace_native(self, conv, pages):
    for page in clean(self, conv, pages):
        if page.page_no in PAGES[name]:
            emit("native", fixture=name, phase=phase, page=page.page_no,
                 cells=[cell_data(cell) for cell in page.cells])
        yield page

engine._CleanPageText.__call__ = trace_native
convert = engine.convert_pages

if args.pdfium_render:
    def pdfium_image(self, scale=1, cropbox=None):
        with pypdfium2_lock:
            page = PyPdfiumPageBackend(pdfium_document, "probe", self.page_no - 1)
        try:
            return page.get_page_image(scale, cropbox).convert("RGB")
        finally:
            page.unload()
    docling_parse_backend.ThreadedDoclingParsePageBackend.get_page_image = pdfium_image

def trace_assembled(pdf_path, first, last, full_page_ocr, timeout_s):
    global phase
    phase = "ocr" if full_page_ocr else "primary"
    global pdfium_document
    if args.pdfium_render:
        with pypdfium2_lock:
            pdfium_document = pypdfium2.PdfDocument(pdf_path)
        try:
            result, titles = convert(pdf_path, first, last, full_page_ocr, timeout_s)
        finally:
            with pypdfium2_lock:
                pdfium_document.close()
    else:
        result, titles = convert(pdf_path, first, last, full_page_ocr, timeout_s)
    for page in sorted(PAGES[name] & result.confidence.pages.keys()):
        scores = result.confidence.pages[page]
        elements = result.assembled.elements if result.assembled else []
        emit("assembled", fixture=name, phase=phase, page=page, native_score=number(scores.parse_score),
             ocr_score=number(scores.ocr_score), layout_score=number(scores.layout_score),
             clusters=[cluster_data(e.cluster) for e in elements if e.page_no == page],
             title_candidates=[{"box": box_data(box), "score": score} for box, score in titles.get(page, [])])
    return result, titles

engine.convert_pages = trace_assembled
packages = ["docling", "docling-slim", "docling-parse", "docling-ibm-models",
            "pillow", "torch", "torchvision", "pypdfium2", "onnxruntime", "numpy", "transformers"]
emit("environment", platform=platform.platform(), machine=platform.machine(), device=settings.device,
     threads=settings.worker_threads, mkldnn=torch.backends.mkldnn.enabled,
     mkldnn_available=torch.backends.mkldnn.is_available(), hf_hub_cache=HF_HUB_CACHE,
     packages={p: importlib.metadata.version(p) for p in packages})
for name in args.names or PAGES:
    with TemporaryDirectory(prefix="docintel-layout-probe-") as temp:
        work = Path(temp)
        src = OUT / (name + ".pdf")
        if name == "headed":
            src = work / "headed.pdf"
            _headed(src, [[("PART I", 0), ("1. Overview", 1), ("1.1 Scope", 2)],
                         [("1.2 Terms", 2), ("2. Operations", 1)], [("2.1 Depots", 2), ("2.2 Fleet", 2)]], False)
        data = src.read_bytes()
        emit("fixture", fixture=name, sha256=hashlib.sha256(data).hexdigest())
        result = parse_document(data, "application/pdf", work, document_id="diagnostic", job_id="diagnostic")
        emit("blocks", fixture=name, blocks=[
            {"id": b.id, "type": b.type, "text": b.content, "level": b.level,
             "box": b.bbox.model_dump(), "confidence": b.granular_confidence.model_dump()}
            for chunk in result.result.chunks for b in chunk.blocks if b.bbox.page in PAGES[name]
        ])
