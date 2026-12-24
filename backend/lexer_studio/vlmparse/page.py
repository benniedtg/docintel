"""One page: a model's recorded or live reply (and the page's text layer, or the model's word spotting) as blocks.
Pure: the model call, the fallback parser and the GPU client belong to the pipeline."""

from dataclasses import dataclass, field

from lexer_studio.schema import Block
from lexer_studio.vlmparse import ovis, paddle
from lexer_studio.vlmparse.blocks import Reader, order_blocks
from lexer_studio.vlmparse.regions import PageFailed, Region
from lexer_studio.vlmparse.words import NativePage, Word

OVIS = "ovisocr3"
PADDLE = "paddleocr-vl"


@dataclass
class PageParse:
    blocks: list[Block] = field(default_factory=list)
    failed: str | None = None  # why the page has no blocks: the fallback parser reads it


def read_regions(record: dict, page: int) -> list[Region]:
    """The record's regions; raises PageFailed for a reply that cannot be used or a model this package does not read."""
    model = record.get("model")
    if model == OVIS:
        return ovis.read_regions(record, page)
    if model == PADDLE:
        return paddle.read_regions(record, page)
    raise PageFailed(f"no reader for model {model!r}")


def _in_place(blocks: list[Block], modelled: int) -> list[Block]:
    """The loose blocks (those after the first `modelled`) each before the first block that starts below them."""
    out = blocks[:modelled]
    for loose in blocks[modelled:]:
        at = next((i for i, b in enumerate(out) if b.bbox.top > loose.bbox.top), len(out))
        out.insert(at, loose)
    return out


def parse_page(
    record: dict, *, page: int, native: NativePage | None = None, spotting: dict | None = None,
    scan_words: list[Word] | None = None,
) -> PageParse:
    """Blocks for page `page` (1-based) from a model's record: {model, revision, raw | layout + crops}.

    native: the page's text layer (words.native_page), None for a scan; spotting: an OvisOCR3 word_spotting record for
    the same page, which places and double-checks a scan's text; scan_words: the same from OCR (scan.scan_words), which
    takes the spotting's place. Block ids are p<page>-b<n>, in reading order."""
    try:
        regions = read_regions(record, page)
    except PageFailed as failure:
        return PageParse(failed=str(failure))
    words = scan_words if scan_words is not None else ovis.read_words(spotting) if spotting else None
    reader = Reader(page, record["model"], record.get("revision", ""), native, words)
    blocks = [reader.block(region) for region in regions]
    blocks = order_blocks(_in_place(blocks + reader.loose_blocks(regions, blocks), len(blocks)))
    for n, block in enumerate(blocks, 1):
        block.id = f"p{page}-b{n}"
    return PageParse(blocks)
