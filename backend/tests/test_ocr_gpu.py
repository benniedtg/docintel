"""OCR on the GPU (ocr_gpu.py): which engine the converters get, and the best characters picked before the scores
leave the device, read as RapidOCR reads the scores themselves. Reading the same text as ONNX Runtime needs the
PyTorch weights, which only the GPU image has; it was checked on the generated scans (docs/parse-plan.md)."""

from types import SimpleNamespace

import numpy as np
import torch
from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode

from lexer_studio.parse import engine, ocr_gpu


def test_without_a_gpu_ocr_runs_the_onnx_models():
    assert not ocr_gpu.available()  # tests run without CUDA
    assert {k: v.rsplit(".", 1)[1] for k, v in engine._ocr_models().items() if k.endswith("model_path")} == {
        "det_model_path": "onnx", "cls_model_path": "onnx", "rec_model_path": "onnx"
    }


def test_with_a_gpu_ocr_runs_the_same_models_on_pytorch(monkeypatch):
    monkeypatch.setattr(ocr_gpu, "available", lambda: True)
    assert engine._ocr_models() == {
        "backend": "torch",
        "det_model_path": str(ocr_gpu.DET),
        "rec_model_path": str(ocr_gpu.REC),
        "rec_keys_path": str(ocr_gpu.KEYS),
    }
    assert ocr_gpu.DET.stem == "PP-OCRv6_det_small" and ocr_gpu.REC.stem == "PP-OCRv6_rec_small"


def test_the_best_characters_decode_as_the_scores_do():
    decode = CTCLabelDecode(character=list("abcdefgh"))  # with blank and space: 10 classes
    scores = torch.softmax(torch.randn(3, 25, 10, generator=torch.Generator().manual_seed(0)), dim=2)
    session = SimpleNamespace(predictor=lambda img: scores, device=torch.device("cpu"))
    wrapped = ocr_gpu._BestOnGpu(session)

    assert decode(wrapped(np.zeros((3, 3, 48, 320), dtype=np.float32))) == decode(scores.numpy())
    assert wrapped.device == torch.device("cpu")  # the rest of the session passes through
