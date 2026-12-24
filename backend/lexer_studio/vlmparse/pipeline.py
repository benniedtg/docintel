"""parse_document with a document VLM reading the pages (parse mode "vision"; lexer_studio/parse/pipeline.py hands
over). The same ingest, page images and result as today's parse; a page the model cannot read is parsed by Docling
instead (R6, docs/m4-plan.md), within the same job deadline.

    ingest -> prepare -> normalized.pdf -> per page: render, model, parse_page (text layer / OCR words) -> blocks
                                       \\-> pages that failed: engine passes (Docling) -> runs
    blocks + runs -> response.build_response
"""

import json
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING

import pypdfium2 as pdfium
from docling.utils.locks import pypdfium2_lock
from docling.utils.pdf_outline import extract_outline_from_pdfium

from lexer_studio import eta
from lexer_studio.config import settings
from lexer_studio.errors import ErrorCode, ProcessingError
from lexer_studio.parse import engine, ingest
from lexer_studio.parse.budget import Deadline
from lexer_studio.parse.render import PageImages
from lexer_studio.schema import ParseResponse, PassInfo, Processing
from lexer_studio.vlmparse import client as vlm_client
from lexer_studio.vlmparse import image, page, response, scan, words
from lexer_studio.vlmparse.regions import PageFailed

if TYPE_CHECKING:
    from lexer_studio.parse.fanout import FanOut
    from lexer_studio.parse.pool import ChunkPool

log = logging.getLogger(__name__)


def parse_document_vlm(
    data: bytes,
    content_type: str,
    workdir: Path,
    *,
    document_id: str,
    job_id: str,
    deadline_for: Callable[[int], Deadline] | None = None,
    on_progress: Callable[[str, list[tuple[str, int]]], None] | None = None,
    pool: "ChunkPool | FanOut | None" = None,
    recipe: bool = False,
    classify_figures: bool = False,
) -> ParseResponse:
    """parse_pipeline.parse_document, with the pages read by the document VLM (settings.vlm_parser_model) first.

    Same files in workdir, same errors, same result; Processing.passes says which pages the model read ("vlm_parse",
    with the model) and which Docling did (its own passes). classify_figures is not done on model-read pages: the
    model's figures carry no class. A page whose model call fails, times out or is refused, or whose reply cannot be
    used, is parsed by Docling; when the server stays down past settings.vlm_parser_wait_s, all the pages that have no
    reading yet are. The job's deadline covers both: the model's calls and Docling's chunks."""
    started = time.monotonic()
    pdf = ingest.open_pdf(ingest.to_pdf(data, content_type))
    images: PageImages | None = None
    reading: pdfium.PdfDocument | None = None
    try:
        if len(pdf) > settings.max_pages:
            raise ProcessingError(
                ErrorCode.TOO_MANY_PAGES, f"The document has {len(pdf)} pages; the limit is {settings.max_pages}."
            )
        pdf, source_pages = ingest.split_spreads(pdf)
        deadline = deadline_for(len(pdf)) if deadline_for else Deadline(len(pdf), started)
        deadline.check("starting")
        if on_progress:
            on_progress("preparing", eta.initial_work(len(pdf), content_type != ingest.PDF, vision=True))
        prepared = ingest.prepare(pdf, pool)
        normalized = workdir / "normalized.pdf"
        workdir.mkdir(parents=True, exist_ok=True)
        pdf.save(normalized)
        if recipe:
            (workdir / ingest.RECIPE).write_text(json.dumps(ingest.recipe(pdf, source_pages)))
            for k, straight in prepared.straightened.items():
                (workdir / ingest.STRAIGHTENED).mkdir(exist_ok=True)
                (workdir / ingest.STRAIGHTENED / f"{k}.pdf").write_bytes(straight)
        outline = extract_outline_from_pdfium(pdf)
        rotations = [p.get_rotation() for p in pdf]
        images = PageImages(pdf, workdir / "pages", settings.render_scale)  # from here on, only it uses pdf
        images.start()
        preparation_s = deadline.elapsed()
        deadline.check("preparing pages (orient, deskew)")

        with pypdfium2_lock:
            reading = pdfium.PdfDocument(str(normalized))  # this thread's own handle: the model's pages are read from it
        pages = len(prepared.native)
        if on_progress:
            on_progress("reading", [("vision", pages), ("finish", pages)])
        reads, server_wait_s = read_pages(reading, pages, deadline)
        deadline.check("reading pages with the model")
        runs = parse_with_docling(
            normalized, prepared.native, [p for p in range(1, pages + 1) if p not in reads], deadline, on_progress, pool
        )
        if on_progress:
            on_progress("finishing", [("finish", pages)])
        tables_turned = sum(r.tables_turned for r in runs)
        table_text_rebuilt = sum(r.table_text_rebuilt for r in runs)
        sizes = images.result()
        out = response.build_response(
            reads, runs, sizes, rotations, document_id=document_id, job_id=job_id,
            duration=time.monotonic() - started, source_pages=source_pages, outline=outline,
        )
        timed_out = next((r for r in runs if r.timed_out), None)
        out.processing = Processing(
            mode="vision",
            budget_s=deadline.budget_s,
            page_count=deadline.pages,
            elapsed_s=round(deadline.elapsed(), 2),
            preparation_s=round(preparation_s, 2),
            server_wait_s=round(server_wait_s, 2),
            tables_turned=tables_turned,
            table_text_rebuilt=table_text_rebuilt,
            spreads_split=len(source_pages) - len(set(source_pages)),
            passes=[*model_passes(reads), *docling_passes(runs)],
            timeout_stage=f"{timed_out.stage} pages {timed_out.first}-{timed_out.last}" if timed_out else None,
        )
        return out
    finally:
        if images is not None and images.is_alive():
            images.join()  # it still reads pdf
        if reading is not None:
            with pypdfium2_lock:
                reading.close()
        pdf.close()


def read_page(client, reading: pdfium.PdfDocument, number: int, deadline: Deadline) -> response.ModelPage:
    """Page `number` read by the model: its blocks, placed against the page's text layer, or for a scan, against the
    OCR's words. Raises whatever the client raises, and PageFailed for a reply that cannot be used."""
    png, width, height = image.render_png(reading, number)
    began = time.monotonic()
    record = client.read_page(
        png, (width, height), page=number, timeout_s=min(settings.vlm_parser_page_timeout_s, deadline.remaining())
    )
    native = words.native_page(reading, number)
    parsed = page.parse_page(record, page=number, native=native, scan_words=scan.scan_words(png) if native is None else None)
    if parsed.failed is not None:
        raise PageFailed(parsed.failed)
    return response.ModelPage(
        parsed.blocks, "native" if native is not None else "ocr", f"{record['model']}@{record.get('revision', '')}",
        began, time.monotonic(),
    )


def read_pages(reading: pdfium.PdfDocument, pages: int, deadline: Deadline) -> tuple[dict[int, response.ModelPage], float]:
    """Every page the model reads, with settings.vlm_parser_pages_in_flight pages at a time: {page: ModelPage}, and
    the seconds the server took to start. A page that fails is left out (Docling parses it)."""
    try:
        client = vlm_client.from_settings()
    except Exception as e:  # noqa: BLE001 (not configured: say so, and parse every page as today)
        log.warning("The document VLM is not available (%s): parsing every page with Docling", type(e).__name__)
        return {}, 0.0
    reads: dict[int, response.ModelPage] = {}
    try:
        with ThreadPoolExecutor(max(1, settings.vlm_parser_pages_in_flight), thread_name_prefix="vlm-page") as threads:
            futures = {n: threads.submit(read_page, client, reading, n, deadline) for n in range(1, pages + 1)}
            for number, future in futures.items():
                try:
                    reads[number] = future.result()
                except Exception as e:  # noqa: BLE001 (any failure of one page: the message may not quote its text)
                    log.warning("Page %d: the model's reading failed (%s): parsing it with Docling", number, type(e).__name__)
    finally:
        client.close()
    return reads, client.waited_s


def parse_with_docling(
    normalized: Path, native_text: list[bool], pages: list[int], deadline: Deadline,
    on_progress: Callable[[str, list[tuple[str, int]]], None] | None, pool: "ChunkPool | FanOut | None",
) -> list[engine.Run]:
    """Docling's passes over `pages` only, as engine.convert plans them over a whole document: chunks of pages of
    one kind (native text, or image-only for full-page OCR), then again with full-page OCR for pages whose native
    text it grades unusable."""
    planned: list[engine.Chunk] = []
    for first, last in engine._ranges(pages):
        number = first
        for has_text, group in groupby(native_text[first - 1:last]):
            count = len(list(group))
            planned += [(a, b, "primary", not has_text) for a, b in engine._chunks(number, number + count - 1)]
            number += count
    runs = engine._convert_chunks(normalized, planned, deadline, on_progress, pool, len(native_text))
    poor = sorted(
        p for r in runs if not r.full_page_ocr for p, s in r.result.confidence.pages.items()
        if s.parse_score < engine.POOR_TEXT
    )
    again = [(a, b, "ocr_fallback", True) for first, last in engine._ranges(poor) for a, b in engine._chunks(first, last)]
    return runs + engine._convert_chunks(normalized, again, deadline, on_progress, pool, len(native_text))


def model_passes(reads: dict[int, response.ModelPage]) -> list[PassInfo]:
    """One pass per run of consecutive pages the model read."""
    out = []
    for first, last in engine._ranges(sorted(reads)):
        pages = [reads[p] for p in range(first, last + 1)]
        out.append(PassInfo(
            stage="vlm_parse", pages=[first, last], full_page_ocr=False, timeout_s=settings.vlm_parser_page_timeout_s,
            elapsed_s=round(max(p.finished for p in pages) - min(p.started for p in pages), 2),
            completed_pages=len(pages), timed_out=False, model=pages[0].model,
        ))
    return out


def docling_passes(runs: list[engine.Run]) -> list[PassInfo]:
    return [
        PassInfo(
            stage=r.stage, pages=[r.first, r.last], full_page_ocr=r.full_page_ocr, timeout_s=round(r.timeout_s, 2),
            elapsed_s=round(r.elapsed_s, 2), completed_pages=len(r.result.pages), timed_out=r.timed_out,
        )
        for r in runs
    ]
