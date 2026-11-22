"""Converter processes that convert one document's chunks side by side (engine.convert). The GPU service runs
several per GPU: one Python process keeps a GPU only partly busy. Each loads the models once and converts a warm-up
document, since a model's first use is slow. A chunk's result comes back without its PDF handles, which can't be
pickled and which nothing reads after conversion."""

import multiprocessing as mp
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

from docling.datamodel.document import ConversionResult


def _load(warm_up: Path) -> None:
    from docintel.parse import engine

    for full_page_ocr in (False, True):
        engine.converter(full_page_ocr).initialize_pipeline(engine.PDF)
        engine.convert_pages(warm_up, None, None, full_page_ocr, timeout_s=None)


def _ready() -> tuple[int, dict]:
    from docintel.parse import engine

    return os.getpid(), engine.devices()


def _convert(pdf_path: Path, first: int | None, last: int | None, full_page_ocr: bool, timeout_s: float):
    from docintel.parse import engine

    started = time.monotonic()
    result, titles = engine.convert_pages(pdf_path, first, last, full_page_ocr, timeout_s)
    elapsed = time.monotonic() - started
    result.input._backend = None
    for page in result.pages:
        page._backend = None
        page._image_cache = {}
    return result, titles, elapsed


class ChunkPool:
    def __init__(self, processes: int, warm_up: Path):
        self.processes = processes
        self._pool = ProcessPoolExecutor(
            processes, mp_context=mp.get_context("spawn"), initializer=_load, initargs=(warm_up,)
        )

    def start(self) -> dict:
        """Start every process and wait until each has loaded the models and converted the warm-up document;
        returns the devices the models run on."""
        pids: set[int] = set()
        devices: dict = {}
        while len(pids) < self.processes:  # a process can take two of these while another still loads
            for future in [self._pool.submit(_ready) for _ in range(self.processes)]:
                pid, devices = future.result()
                pids.add(pid)
        return devices

    def submit(
        self, pdf_path: Path, first: int | None, last: int | None, full_page_ocr: bool, timeout_s: float
    ) -> "Future[tuple[ConversionResult, dict, float]]":
        """Convert pages first..last (every page when None) in a free process: (result, title regions, seconds)."""
        return self._pool.submit(_convert, pdf_path, first, last, full_page_ocr, timeout_s)

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
