"""The ParseResponse of a document some of whose pages a document VLM read and some of whose pages Docling did:
adapter.build_response's assembly (heading levels, one title, block ids, original pages, page infos, Markdown) over
both kinds of page."""

from dataclasses import dataclass

from lexer_studio.errors import ErrorCode, ProcessingError
from lexer_studio.markdown import markdown
from lexer_studio.parse import adapter
from lexer_studio.parse.engine import Run
from lexer_studio.schema import (
    Block,
    Chunk,
    FullResult,
    PageError,
    PageInfo,
    PageScores,
    ParseResponse,
    TextSource,
    Usage,
)
from lexer_studio.vlmparse.blocks import RANK


@dataclass
class ModelPage:
    """A page the model read: its blocks (ids and pages set), where its text came from, and the model that read it."""

    blocks: list[Block]
    text_source: TextSource
    model: str  # "<id>@<revision>"
    started: float  # time.monotonic() at the model call, and when the page was done
    finished: float


def _outcomes(runs: list[Run], pages: list[int]) -> tuple[dict[int, Run], dict[int, PageError]]:
    """adapter._outcomes for the pages Docling was asked to read: each page's source is the last pass that completed
    it; a page has an error when the last pass that tried it did not."""
    done = [(r, adapter._completed(r.result)) for r in runs]
    sources: dict[int, Run] = {}
    errors: dict[int, PageError] = {}
    for page in pages:
        tried = [(r, page in completed) for r, completed in done if page in r.pages]
        finished = [r for r, ok in tried if ok]
        if finished:
            sources[page] = finished[-1]
        last, ok = tried[-1]
        if not ok:
            errors[page] = adapter._page_error(last, page, kept=sources.get(page))
    return sources, errors


def build_response(
    read: dict[int, ModelPage],
    runs: list[Run],
    page_sizes: list[tuple[float, float]],
    rotations: list[int],
    *,
    document_id: str,
    job_id: str,
    duration: float,
    source_pages: list[int],
    outline,
) -> ParseResponse:
    """read: the pages the model read, by page number; runs: Docling's passes over every other page, in order."""
    n_pages = len(page_sizes)
    sources, errors = _outcomes(runs, [p for p in range(1, n_pages + 1) if p not in read])
    run_errors = adapter._run_errors(runs)
    if not read and not sources:
        first = run_errors[0] if run_errors else errors[1]
        raise ProcessingError(ErrorCode(first.code), f"No page could be processed: {first.message}")

    levels = adapter._heading_levels(sources, outline)
    keyed = [(page, RANK.get(b.type, 1), b, None) for page, found in read.items() for b in found.blocks]
    for run in {id(r): r for r in sources.values()}.values():
        pages_of_run = {p for p, r in sources.items() if r is run}
        keyed += adapter._blocks(run.result, pages_of_run, run.table_checks, run.titles, levels, run.figure_regions)
    keyed.sort(key=lambda k: (k[0], k[1]))  # stable: keeps reading order within a page
    blocks = [b for _, _, b, _ in keyed]
    scored = [(score, b) for _, _, b, score in keyed if score is not None]
    if scored:  # the document's one title among Docling's pages (adapter.TITLE_OVERLAP)
        title = max(scored, key=lambda s: s[0])[1]
        title.type, title.level = "Title", None
    counters: dict[int, int] = {}
    for b in blocks:
        counters[b.bbox.page] = counters.get(b.bbox.page, 0) + 1
        b.id = f"p{b.bbox.page}-b{counters[b.bbox.page]}"
        for box in [b.bbox] + [c.bbox for c in b.cells or [] if c.bbox]:
            box.original_page = source_pages[box.page - 1]

    pages = []
    for p in range(1, n_pages + 1):
        run = sources.get(p)
        scores = run.result.confidence.pages.get(p) if run else None
        if p in read:
            text_source, page_scores = read[p].text_source, PageScores(native_text=None, layout=None, ocr=None)
        else:
            text_source = adapter._text_source(run.result, p, run.full_page_ocr) if run else "none"
            page_scores = PageScores(
                native_text=adapter._native_text_score(runs, p),
                layout=adapter._score(scores.layout_score) if scores else None,
                ocr=adapter._score(scores.ocr_score) if scores else None,
            )
        pages.append(PageInfo(
            page=p, original_page=source_pages[p - 1], width=round(page_sizes[p - 1][0], 2),
            height=round(page_sizes[p - 1][1], 2), rotation=rotations[p - 1], text_source=text_source,
            error=errors.get(p), scores=page_scores,
        ))

    content = markdown(blocks)
    return ParseResponse(
        job_id=job_id, duration=round(duration, 2), result=FullResult(chunks=[Chunk(content=content, embed=content, blocks=blocks)]),
        usage=Usage(num_pages=n_pages), document_id=document_id, status="partial" if errors else "succeeded",
        phase="final", pages=pages, errors=run_errors,
    )
