"""Which way up an image-only page is (ingest.prepare): a small classifier, PP-LCNet doc_ori (PaddlePaddle, Apache-2.0,
7 MB), on ONNX Runtime on the CPU, about 30 ms a page against 450 ms for Tesseract's orientation check.

Its classes are the clockwise quarter turn a page has. It sees three 224-pixel squares along the page's length and
averages them: with the published preprocessing, one square from the middle, it saw nothing on pages blank there and
called them upright. Measured on 113 pages (the public 10-K, its image-only copy, the generated fixtures), each
turned four ways: right on all 452, where Tesseract was unsure on 18 and never wrong (docs/parse-plan.md). It also
calls some pages without text turned (a bar chart, say), where Tesseract is unsure, so ingest turns a page the model
calls turned only as Tesseract says.

The weights come from the Hugging Face Hub at a pinned commit and are checked against their SHA256. Images download
them when they are built (lexer_studio/gpu/parse_app.py, the Dockerfile's first parses); nothing is downloaded at run time.
"""

import hashlib
import threading
from pathlib import Path

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx"
REVISION = "7330ab7039123e46af2dc03154b9969aa412c61d"
FILE = "inference.onnx"
SHA256 = "af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92"
TURNS = (0, 90, 180, 270)  # the model's classes
SIDE, SHORT, CROPS = 224, 256, 3  # squares of SIDE pixels, from the page scaled to SHORT on its short side
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

_lock = threading.Lock()
_session: onnxruntime.InferenceSession | None = None


def _model() -> onnxruntime.InferenceSession:
    global _session
    with _lock:
        if _session is None:
            path = Path(hf_hub_download(REPO, FILE, revision=REVISION))
            if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
                raise RuntimeError(f"{REPO}/{FILE} does not match its SHA256")
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = 1  # pages are judged several at a time (ingest)
            options.log_severity_level = 3  # the export leaves unused initializers, each a warning
            _session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        return _session


def _squares(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    scale = SHORT / min(image.size)
    image = image.resize((max(SIDE, round(image.width * scale)), max(SIDE, round(image.height * scale))),
                         Image.Resampling.BILINEAR)
    w, h = image.size
    out = []
    for k in range(CROPS):  # along the long side, end to end; centred across
        f = k / (CROPS - 1)
        left, top = (round((w - SIDE) * f), (h - SIDE) // 2) if w >= h else ((w - SIDE) // 2, round((h - SIDE) * f))
        a = np.asarray(image.crop((left, top, left + SIDE, top + SIDE)), np.float32) / 255.0
        out.append(((a - MEAN) / STD).transpose(2, 0, 1))
    return np.stack(out)


def turn_seen(image: Image.Image) -> int:
    """The clockwise quarter turn the page in `image` has, as the model sees it: 0 when upright."""
    logits = _model().run(None, {"x": _squares(image)})[0]
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return TURNS[int((e / e.sum(axis=1, keepdims=True)).mean(axis=0).argmax())]
