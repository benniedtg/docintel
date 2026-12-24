"""A parse job's result as one JSON object: the job, then the document's Markdown and its items, page by page.

Built from the stored ParseResponse when it is read, so it works for every result there is. Its models are here and not
in schema.py, which is part of the parse version (parse/version.py): a change here is no new parse.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from lexer_studio.db import Document, Job
from lexer_studio.markdown import block_markdown, markdown
from lexer_studio.schema import Block, ChartData, PageInfo, ParseResponse

ItemType = Literal["heading", "text", "list", "table", "image", "header", "footer"]
_TYPES: dict[str, ItemType] = {
    "Title": "heading", "Section Header": "heading", "List Item": "list", "Table": "table", "Figure": "image",
    "Header": "header", "Footer": "footer",
}  # every other block type is text; the box's label keeps the exact one


class ResultJob(BaseModel):
    id: str
    status: str  # queued | running | succeeded | partial | failed | canceled
    project_id: str  # the organization: there are no projects within one yet
    name: str  # the file's name
    mode: Literal["fast", "vision"] | None
    created_at: datetime
    updated_at: datetime  # when it last changed: finished, else started, else created
    error_message: str | None
    user_metadata: dict | None  # as given with the upload


class ItemBox(BaseModel):
    """In points of the page (page_width, page_height), from its top-left corner."""

    x: float
    y: float
    w: float
    h: float
    confidence: float | None
    label: str  # the block's type, as in ParseResponse


class Item(BaseModel):
    """One block, in reading order. What its type does not have is left out."""

    id: str
    type: ItemType
    level: int | None = None  # headings: 1 is the title
    md: str
    value: str | None = None  # the text without Markdown marks, when that is not what `md` says
    rows: list[list[str | None]] | None = None  # tables: a merged cell's text is in its first cell, null in the others
    caption: str | None = None  # images: the summary written by the VLM
    text: str | None = None  # images: the text read inside it
    chart: ChartData | None = None
    url: str | None = None
    bbox: list[ItemBox]


class MarkdownPage(BaseModel):
    page_number: int
    success: bool
    error: str | None = None  # why the page was not read; it has no content then
    markdown: str | None = None
    header: str | None = None
    footer: str | None = None


class ItemsPage(BaseModel):
    page_number: int
    success: bool
    error: str | None = None
    page_width: float | None = None
    page_height: float | None = None
    items: list[Item] | None = None


class MarkdownPages(BaseModel):
    pages: list[MarkdownPage]


class ItemsPages(BaseModel):
    pages: list[ItemsPage]


class JobResult(BaseModel):
    """`job` is always there. The rest is null until the job has a result."""

    job: ResultJob
    markdown: MarkdownPages | None
    items: ItemsPages | None


def result_job(job: Job, doc: Document) -> ResultJob:
    return ResultJob(
        id=job.id, status=job.status, project_id=job.org_id, name=doc.filename, mode=job.mode,
        created_at=job.created_at, updated_at=job.finished_at or job.started_at or job.created_at,
        error_message=job.error_message, user_metadata=doc.user_metadata,
    )


def result_pages(response: ParseResponse) -> tuple[MarkdownPages, ItemsPages]:
    by_page: dict[int, list[Block]] = {p.page: [] for p in response.pages}
    for chunk in response.result.chunks:
        for block in chunk.blocks:
            by_page[block.bbox.page].append(block)
    texts, items = [], []
    for page in response.pages:
        blocks = by_page[page.page]
        if page.error is not None and not blocks:
            failed = {"page_number": page.page, "success": False, "error": page.error.message}
            texts.append(MarkdownPage(**failed))
            items.append(ItemsPage(**failed))
            continue
        # A page can fail in a later pass and still have what an earlier one read.
        state = {"page_number": page.page, "success": page.error is None}
        if page.error is not None:
            state["error"] = page.error.message
        texts.append(MarkdownPage(
            **state, markdown=markdown([b for b in blocks if b.type not in ("Header", "Footer")]),
            header=markdown([b for b in blocks if b.type == "Header"]) or None,
            footer=markdown([b for b in blocks if b.type == "Footer"]) or None,
        ))
        items.append(ItemsPage(
            **state, page_width=page.width, page_height=page.height, items=[_item(b, page) for b in blocks],
        ))
    return MarkdownPages(pages=texts), ItemsPages(pages=items)


def _item(block: Block, page: PageInfo) -> Item:
    md = block_markdown(block)
    fields = {"id": block.id, "type": _TYPES.get(block.type, "text"), "md": md}
    if fields["type"] == "heading":
        fields["level"] = 1 if block.type == "Title" else min((block.level or 1) + 1, 6)  # as block_markdown writes it
    optional = {
        "value": block.content if block.content != md else None, "rows": _rows(block), "caption": block.description,
        "text": block.figure_text, "chart": block.chart, "url": block.image_url,
    }
    fields |= {k: v for k, v in optional.items() if v is not None}
    box = block.bbox
    return Item(**fields, bbox=[ItemBox(
        x=round(box.left * page.width, 2), y=round(box.top * page.height, 2), w=round(box.width * page.width, 2),
        h=round(box.height * page.height, 2), confidence=block.granular_confidence.parse_confidence, label=block.type,
    )])


def _rows(block: Block) -> list[list[str | None]] | None:
    if not block.cells:
        return None
    n_rows = max(c.row + c.row_span for c in block.cells)
    n_cols = max(c.col + c.col_span for c in block.cells)
    rows: list[list[str | None]] = [[None] * n_cols for _ in range(n_rows)]
    for cell in block.cells:
        rows[cell.row][cell.col] = cell.text
    return rows
