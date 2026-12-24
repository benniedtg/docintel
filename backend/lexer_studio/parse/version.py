"""What made a parse result: a hash of the parse code, the libraries that read the document and the settings that
change the output. Two results with the same version, of the same file, are the same parse, so a result can be
reused for an identical file instead of parsing it again (worker.py).

In `vision` mode the document VLM's code (lexer_studio/vlmparse, its server's app) and its model's pinned revision are
part of the version too, so a result of one engine is never reused for the other.

Any change to a file in lexer_studio/parse, to the GPU service's side of parsing (lexer_studio/gpu: the server in its
containers, the worker's client that unpacks its archive, the names they share) or to the response schema makes a new
version, even one that changes no output: reuse stops until results of the new version exist, never serves a stale one. Device builds (torch, ONNX
Runtime) are left out: the GPU service and a CPU worker run the same code with different ones.
"""

import hashlib
from functools import cache
from importlib import metadata
from pathlib import Path

from lexer_studio.config import settings

GPU_FILES = ("parse_service.py", "remote.py", "contract.py")
LIBRARIES = ("docling", "docling-core", "docling-ibm-models", "docling-parse", "rapidocr", "pypdfium2")


@cache
def parse_version(mode: str = "fast") -> str:
    """The version of a parse in `mode` ("fast" or "vision"): the two never share one, so a result of one mode is
    never reused for the other. "fast" is the value from before parse modes existed."""
    if mode not in ("fast", "vision"):
        raise ValueError(f"unknown parse mode {mode!r}")
    here = Path(__file__).parent
    digest = hashlib.sha256()
    gpu = here.parent / "gpu"
    paths = [*here.glob("*.py"), here.parent / "schema.py", *(gpu / f for f in GPU_FILES)]
    for path in sorted(paths):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    for name in LIBRARIES:
        digest.update(f"{name}={_installed(name)}\0".encode())
    digest.update(f"render_scale={settings.render_scale}\0".encode())  # page images
    if mode == "vision":  # a document VLM reads the pages: its code, server and pinned weights make the result
        from lexer_studio.vlmparse.client import LAYOUT_MODEL, REVISIONS
        from lexer_studio.vlmparse.page import PADDLE

        model = settings.vlm_parser_model
        for path in sorted([*(here.parent / "vlmparse").glob("*.py"), gpu / "vlmparse_app.py"]):
            digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
        digest.update(f"vlm_parser={model}@{REVISIONS.get(model)}\0".encode())
        if model == PADDLE:
            digest.update(f"layout={LAYOUT_MODEL['name']}@{LAYOUT_MODEL['revision']}\0".encode())
    return digest.hexdigest()[:32]


def _installed(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "none"
