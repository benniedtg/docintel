"""Enhance an attempt's base parse after it is readable and before it becomes final."""

import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from io import BytesIO
from itertools import batched, groupby
from pathlib import Path
from typing import TypeVar

import pypdfium2 as pdfium
from PIL import Image

from lexer_studio.config import settings
from lexer_studio.errors import ErrorCode, ProcessingError
from lexer_studio.gpu import models
from lexer_studio.markdown import markdown
from lexer_studio.parse.budget import Deadline, vlm_chunk_timeout
from lexer_studio.schema import EnhanceConfig, ParseResponse, PassInfo
from lexer_studio.storage import storage

MAX_IN_FLIGHT = 16
POLL_S = 1.0
T = TypeVar("T")


def probe(timeout_s: float = 5.0) -> None:
    """Wake the server with a request that contains no document data."""
    models.chat(None, "Reply with 1.", max_tokens=1, timeout_s=min(timeout_s, settings.vlm_timeout_s))


def _available(
    call: Callable[[float], T], deadline: Deadline, work_s: float,
) -> tuple[T, float]:
    """Retry an unavailable server within this attempt. The retry wait has its own limit."""
    wait_until: float | None = None
    while True:
        deadline.check("waiting for VLM enhancement")
        started = time.monotonic()
        timeout = min(deadline.remaining(), work_s)
        if wait_until is not None:
            timeout = min(timeout, wait_until - started)
            if timeout <= 0:
                raise ProcessingError(ErrorCode.MODEL_SERVER_UNAVAILABLE, "The VLM model server is unavailable.")
        try:
            return call(timeout), time.monotonic() - started
        except models.ModelServerUnavailable:
            if wait_until is None:
                wait_until = started + settings.vlm_wait_s
            pause = min(POLL_S, wait_until - time.monotonic(), deadline.remaining())
            if pause > 0:
                time.sleep(pause)


def run(
    result: ParseResponse, normalized: Path, prefix: str, config: EnhanceConfig, deadline: Deadline,
    warmed: Future[None], on_progress: Callable[[str, list[tuple[str, int]]], None] | None = None,
) -> None:
    """Read crops in bounded batches. Only this process renders or writes artifacts."""
    from lexer_studio.parse import vlm

    started = time.monotonic()
    pages = result.usage.num_pages
    if on_progress:
        on_progress("vlm", [("vlm", pages)])
    blocks = vlm.candidates(result, config)
    if blocks:  # nothing to read: the server isn't needed
        try:
            warmed.result()
        except models.ModelServerUnavailable:
            _available(probe, deadline, 5.0)
        deadline.check("starting VLM enhancement")
    startup_wait = time.monotonic() - started
    passes: list[PassInfo] = []

    with pdfium.PdfDocument(normalized) as pdf, ThreadPoolExecutor(max_workers=MAX_IN_FLIGHT) as executor:
        chunk_pages = settings.chunk_pages
        for span, group in groupby(blocks, key=lambda block: (block.bbox.page - 1) // chunk_pages):
            first, last = span * chunk_pages + 1, min((span + 1) * chunk_pages, pages)
            chunk_started = time.monotonic()
            guard = remaining = vlm_chunk_timeout(last - first + 1, deadline)
            completed, timed_out = last - first + 1, False
            for batch in batched(group, MAX_IN_FLIGHT):
                render_started = time.monotonic()
                crops = []
                for block in batch:
                    png = vlm.crop_png(pdf, block.bbox)
                    source = block.granular_confidence
                    check_table = block.type == "Table" and source.weakest_source == "table" and source.text_source != "ocr"
                    check_figure = block.type == "Figure" and block.confidence == "low" and "figure" in config.correct
                    text = (
                        vlm.native_region_text(pdf, block.bbox) if check_table or check_figure else None
                    )
                    crops.append((block, png, text))
                remaining -= time.monotonic() - render_started
                if remaining <= 0:  # the chunk's other blocks keep their base reading
                    completed, timed_out = batch[0].bbox.page - first, True
                    break

                def reread(crop, work_s=remaining):
                    block, png, text = crop

                    def read(timeout: float) -> bool | None:
                        try:
                            return vlm.read_block(block, png, config, region_text=text, timeout_s=timeout)
                        except models.ModelServerTimeout:
                            return None

                    accepted, seconds = _available(read, deadline, work_s)
                    if accepted is None:  # a reply too slow for its block, unless the server is gone
                        _available(probe, deadline, 5.0)
                    return accepted, seconds

                replies = list(executor.map(reread, crops))
                remaining -= max(seconds for _, seconds in replies)
                deadline.check("reading VLM crops")
                for (block, png, _), (accepted, _) in zip(crops, replies, strict=True):
                    if accepted and block.type == "Figure":
                        output = BytesIO()
                        with Image.open(BytesIO(png)) as image:
                            image.save(output, format="WEBP", lossless=True)
                        storage.write_new(f"{prefix}/figures/{block.id}.webp", output.getvalue())
            passes.append(PassInfo(
                stage="vlm", pages=[first, last], full_page_ocr=False, timeout_s=round(guard, 2),
                elapsed_s=round(time.monotonic() - chunk_started, 2), completed_pages=completed, timed_out=timed_out,
            ))
            if timed_out and result.processing is not None and result.processing.timeout_stage is None:
                result.processing.timeout_stage = f"vlm pages {first}-{last}"

    for chunk in result.result.chunks:
        chunk.content = chunk.embed = markdown(chunk.blocks)
    elapsed = time.monotonic() - started
    result.duration += elapsed
    if result.processing is not None:
        result.processing.elapsed_s = round(deadline.elapsed(), 2)
        result.processing.server_wait_s = round(startup_wait, 2)
        result.processing.passes.extend(passes or [PassInfo(
            stage="vlm", pages=[1, pages], full_page_ocr=False, timeout_s=0, elapsed_s=round(elapsed, 2),
            completed_pages=pages, timed_out=False,
        )])
