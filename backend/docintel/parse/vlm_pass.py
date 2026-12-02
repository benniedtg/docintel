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

from docintel.config import settings
from docintel.errors import ErrorCode, ProcessingError
from docintel.gpu import models
from docintel.markdown import markdown
from docintel.parse.budget import Deadline, vlm_chunk_timeout
from docintel.schema import EnhanceConfig, ParseResponse, PassInfo
from docintel.storage import storage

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
        timeout = min(deadline.remaining(), work_s, settings.vlm_timeout_s)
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
    from docintel.parse import vlm

    started = time.monotonic()
    pages = result.usage.num_pages
    if on_progress:
        on_progress("vlm", [("vlm", pages)])
    try:
        warmed.result()
    except models.ModelServerUnavailable:
        _available(probe, deadline, 5.0)
    deadline.check("starting VLM enhancement")
    startup_wait = time.monotonic() - started
    blocks = vlm.candidates(result, config)
    passes: list[PassInfo] = []

    with pdfium.PdfDocument(normalized) as pdf, ThreadPoolExecutor(max_workers=MAX_IN_FLIGHT) as executor:
        chunk_pages = settings.chunk_pages
        for span, group in groupby(blocks, key=lambda block: (block.bbox.page - 1) // chunk_pages):
            first, last = span * chunk_pages + 1, min((span + 1) * chunk_pages, pages)
            chunk_started = time.monotonic()
            guard = remaining = vlm_chunk_timeout(last - first + 1, deadline)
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
                if remaining <= 0:
                    raise ProcessingError(ErrorCode.TIMEOUT, "The VLM chunk exceeded its time limit.")

                def reread(crop, work_s=remaining):
                    block, png, text = crop
                    return _available(
                        lambda timeout: vlm.read_block(block, png, config, region_text=text, timeout_s=timeout),
                        deadline, work_s,
                    )

                replies = list(executor.map(reread, crops))
                remaining -= max(seconds for _, seconds in replies)
                if remaining <= 0:
                    raise ProcessingError(ErrorCode.TIMEOUT, "The VLM chunk exceeded its time limit.")
                deadline.check("reading VLM crops")
                for (block, png, _), (accepted, _) in zip(crops, replies, strict=True):
                    if accepted and block.type == "Figure":
                        output = BytesIO()
                        with Image.open(BytesIO(png)) as image:
                            image.save(output, format="WEBP", lossless=True)
                        storage.write_new(f"{prefix}/figures/{block.id}.webp", output.getvalue())
            passes.append(PassInfo(
                stage="vlm", pages=[first, last], full_page_ocr=False, timeout_s=round(guard, 2),
                elapsed_s=round(time.monotonic() - chunk_started + (startup_wait if not passes else 0), 2),
                completed_pages=last - first + 1,
                timed_out=False,
            ))

    for chunk in result.result.chunks:
        chunk.content = chunk.embed = markdown(chunk.blocks)
    elapsed = time.monotonic() - started
    result.duration += elapsed
    if result.processing is not None:
        result.processing.elapsed_s = round(deadline.elapsed(), 2)
        result.processing.passes.extend(passes or [PassInfo(
            stage="vlm", pages=[1, pages], full_page_ocr=False, timeout_s=0, elapsed_s=round(elapsed, 2),
            completed_pages=pages, timed_out=False,
        )])
