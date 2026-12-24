"""Converter processes that convert one document's chunks side by side (engine.convert). The GPU service runs
several per GPU: one Python process keeps a GPU only partly busy. Each loads the models once and converts a warm-up
document, since a model's first use is slow. A chunk's result comes back without its PDF handles, which can't be
pickled and which nothing reads after conversion."""

import multiprocessing as mp
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # Docling is imported where the models load: a new process starts on this module alone
    from docling.datamodel.document import ConversionResult

_timings: dict[str, float] = {}  # this process's start-up, wall clock


def _load(warm_up: Path) -> None:
    _timings["started"] = time.time()
    from lexer_studio.parse import engine

    _timings["imported"] = time.time()
    for full_page_ocr in (False, True):
        engine.converter(full_page_ocr).initialize_pipeline(engine.PDF)
    _timings["loaded"] = time.time()
    for full_page_ocr in (False, True):
        engine.convert_pages(warm_up, None, None, full_page_ocr, timeout_s=None)
    _timings["warmed"] = time.time()


def _ready() -> tuple[int, dict, dict]:
    from lexer_studio.parse import engine

    return os.getpid(), engine.devices(), _timings


def _convert(pdf_path: Path, first: int | None, last: int | None, full_page_ocr: bool, timeout_s: float,
             remaining_s: float):
    from lexer_studio.parse import engine
    from lexer_studio.parse.budget import Deadline

    started = time.monotonic()
    result, titles = engine.convert_pages(pdf_path, first, last, full_page_ocr, timeout_s)
    elapsed = time.monotonic() - started
    run = engine.Run(result, "primary", full_page_ocr, first, last, timeout_s, elapsed, titles=titles)
    engine.check_tables(run, pdf_path, Deadline(0, started, remaining_s))
    result.input._backend = None
    for page in result.pages:
        page._backend = None
        page._image_cache = {}
    return result, titles, elapsed, run.table_checks, (run.tables_turned, run.table_text_rebuilt)


class ChunkPool:
    def __init__(self, processes: int, warm_up: Path):
        self.processes = processes
        self._pool = ProcessPoolExecutor(
            processes, mp_context=mp.get_context("spawn"), initializer=_load, initargs=(warm_up,)
        )

    def spawn(self) -> None:
        """Start the processes loading, without waiting for them (start() waits)."""
        self._starting = [self._pool.submit(_ready) for _ in range(self.processes)]

    def start(self) -> dict:
        """Start every process and wait until each has loaded the models and converted the warm-up document;
        returns the devices the models run on. self.timings: each process's start-up (started, imported, loaded,
        warmed; wall clock)."""
        timings: dict[int, dict] = {}
        devices: dict = {}
        futures = getattr(self, "_starting", None) or [self._pool.submit(_ready) for _ in range(self.processes)]
        while True:
            for future in futures:
                pid, devices, timings[pid] = future.result()
            if len(timings) == self.processes:
                break
            futures = [self._pool.submit(_ready) for _ in range(self.processes)]  # one took two while another loaded
        self.timings = list(timings.values())
        return devices

    def submit(
        self, pdf_path: Path, first: int | None, last: int | None, full_page_ocr: bool, timeout_s: float,
        remaining_s: float,
    ) -> "Future[tuple[ConversionResult, dict, float, dict, tuple[int, int]]]":
        """Convert pages first..last (every page when None) in a free process, then check its tables
        (engine.check_tables) within remaining_s, what is left of the job's cap: (result, title regions, seconds,
        table checks, (tables turned, tables rebuilt))."""
        return self._pool.submit(_convert, pdf_path, first, last, full_page_ocr, timeout_s, remaining_s)

    def prepare(self, pdf_path: Path, pages: list[int]) -> "Future[list[tuple[bool, int, bytes | None]]]":
        """ingest.read_pages for these pages in a free process, on its share of the prep threads (ingest.prepare;
        the processes are idle until conversion starts)."""
        from lexer_studio.config import settings
        from lexer_studio.parse import ingest

        threads = max(1, (settings.prep_threads or settings.worker_threads) // self.processes)
        return self._pool.submit(ingest.read_pages, pdf_path, pages, threads)

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
