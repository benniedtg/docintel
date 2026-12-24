"""OCR on the GPU: RapidOCR's PyTorch engine with the PP-OCRv6 small models the CPU path runs as ONNX files, and the
best character at each position picked on the GPU (docs/research-parse-speed.md, 5.6: 0.4 s of OCR per page on an
L4 against 2.4 s on the CPU, same word F1). Machines without a GPU keep ONNX Runtime on the CPU (engine.py).

RapidOCR's wheel ships the ONNX files only. The GPU image (lexer_studio/gpu/parse_app.py) downloads these weights at build time with
RapidOCR's own downloader, which checks them against its SHA256 list, and writes the recognizer's characters from
the ONNX model, so both paths read with the same dictionary.
"""

from pathlib import Path

import numpy as np
import rapidocr
import torch
from docling.utils.accelerator_utils import decide_device

from lexer_studio.config import settings

MODELS = Path(rapidocr.__file__).parent / "models"
DET = MODELS / "PP-OCRv6_det_small.pth"  # RapidOCR picks the network by the file's name
REC = MODELS / "PP-OCRv6_rec_small.pth"
KEYS = MODELS / "PP-OCRv6_rec_small.keys.txt"


def available() -> bool:
    """Whether the converters run on a CUDA GPU, as Docling decides it for the other models."""
    return decide_device(settings.device).startswith("cuda")


def release() -> None:
    """Give the GPU memory this process holds but no longer uses back, for the other processes on the GPU."""
    if available():
        torch.cuda.empty_cache()


class _Best:
    """What RapidOCR's CTC decoder takes from the recognizer's scores, preds.argmax(axis=2) and preds.max(axis=2),
    computed on the GPU. Copying every position's scores over the dictionary's 18,710 characters back to the CPU
    took a third of recognition (5.5)."""

    def __init__(self, scores: torch.Tensor):
        best, index = scores.max(dim=2)
        self._index, self._best = index.cpu().numpy(), best.cpu().numpy()

    def argmax(self, axis: int) -> np.ndarray:
        assert axis == 2
        return self._index

    def max(self, axis: int) -> np.ndarray:
        assert axis == 2
        return self._best


class _BestOnGpu:
    """RapidOCR's PyTorch recognition session, returning _Best instead of the scores."""

    def __init__(self, session):
        self.session = session

    def __call__(self, img: np.ndarray) -> _Best:
        with torch.no_grad():
            return _Best(self.session.predictor(torch.from_numpy(img).to(self.session.device)))

    def __getattr__(self, name: str):
        return getattr(self.session, name)


def pick_on_gpu(reader) -> None:
    """Load a RapidOCR reader's detection and recognition models now (RapidOCR loads them on first use), and make its
    recognizer pick the best characters on the GPU."""
    reader._load_det_model()
    recognizer = reader._load_rec_model()
    if not isinstance(recognizer.session, _BestOnGpu):
        recognizer.session = _BestOnGpu(recognizer.session)


def device(reader) -> str:
    return f"{reader.text_rec.session.device} (torch)"
