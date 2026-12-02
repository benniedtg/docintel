"""Install the pinned figure classifier ahead of parsing, in the Hugging Face artifacts directory."""

import re
from functools import cache
from hashlib import file_digest
from pathlib import Path

from docling_core.types.doc import BoundingBox, DocItem, DocItemLabel, DoclingDocument, PictureItem, TableItem
from huggingface_hub import constants, snapshot_download

REPO = "docling-project/DocumentFigureClassifier-v2.5"
REVISION = "f859dfbff5c9916cd996942d4b0db7fa25808220"
WEIGHTS = "model.safetensors"
WEIGHTS_SHA256 = "6bf1e44d6bce316dcade6eb9929d8f8d23b6e8d9d29062b3b4011cff87c7c3cd"
FILES = ("config.json", "preprocessor_config.json", WEIGHTS)
FIGURE_CAPTION = re.compile(r"^\s*(?:Figure|Fig\.)\s+\d+\s*[.:]", re.IGNORECASE)


def _path() -> Path:
    return Path(constants.HF_HOME) / "docintel-artifacts" / REVISION


def artifacts() -> Path | None:
    path = _path()
    model = path / REPO.replace("/", "--")
    return path if all((model / file).is_file() for file in FILES) else None


def check_weights(path: Path) -> None:
    with (path / REPO.replace("/", "--") / WEIGHTS).open("rb") as weights:
        if file_digest(weights, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise RuntimeError("Figure classifier weights do not match the pinned SHA256")


def install() -> None:
    path = _path()
    snapshot_download(REPO, revision=REVISION, allow_patterns=FILES, token=False,
                      local_dir=path / REPO.replace("/", "--"))
    check_weights(path)


@cache
def _classifier():
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.models.stages.picture_classifier.document_picture_classifier import (
        DocumentPictureClassifier,
    )

    from docintel.config import settings
    from docintel.errors import ErrorCode, ProcessingError

    path = artifacts()
    if path is None:
        raise ProcessingError(
            ErrorCode.INTERNAL, "Install the figure classifier with python -m docintel.parse.figure_classifier.",
        )
    check_weights(path)
    options = PdfPipelineOptions(
        do_picture_classification=True, artifacts_path=path,
        accelerator_options=AcceleratorOptions(device=settings.device, num_threads=settings.worker_threads),
    )
    return DocumentPictureClassifier(
        enabled=options.do_picture_classification, artifacts_path=options.artifacts_path,
        options=options.picture_classification_options, accelerator_options=options.accelerator_options,
    )


def _shares_caption(anchor: BoundingBox, panel: BoundingBox, caption: BoundingBox, height: float,
                    *, detached_strip: bool) -> bool:
    width = max(0, min(panel.r, caption.r) - max(panel.l, caption.l))
    if width < 0.7 * panel.width or panel.b > caption.t or anchor.b > caption.t:
        return False
    overlap = min(panel.b, anchor.b) - max(panel.t, anchor.t)
    return overlap >= 0.45 * min(panel.height, anchor.height) or (
        detached_strip and 0 <= anchor.t - panel.b <= 0.05 * height and panel.height <= 0.25 * anchor.height
    )


def _confident_tables(run, pages: set[int]) -> set[str]:
    """The tables whose grid reads confidently. The table model finds a grid in a chart or diagram labelled a table
    too; the ones seen scored low."""
    from docintel.parse.adapter import _confidence_label, _elements_by_page, _parse_confidence, _region

    doc = run.result.document
    elements = _elements_by_page(run.result)
    confident = set()
    for table in doc.tables:
        if len(table.prov) != 1 or table.prov[0].page_no not in pages or not table.data.num_rows:
            continue
        page = table.prov[0].page_no
        region = _region(elements[page], table.prov[0].bbox.to_top_left_origin(doc.pages[page].size.height))
        score = _parse_confidence(run.result, page, region, run.table_checks.get(table.self_ref))
        if _confidence_label(score) == "high":
            confident.add(table.self_ref)
    return confident


def captioned_regions(
    doc: DoclingDocument, pages: set[int], confident_tables: set[str],
) -> dict[str, PictureItem | None]:
    """Use linked figure captions to join adjacent panels or recover a region the layout called a table, unless it is
    one of confident_tables.

    Keys are original item references in the adapter. A merged region occupies its first panel's slot.
    """
    items = [
        item for item, _ in doc.iterate_items()
        if isinstance(item, DocItem) and len(item.prov) == 1 and item.prov[0].page_no in pages
    ]
    regions: dict[str, PictureItem | None] = {}
    for i, item in enumerate(items):
        if not isinstance(item, (PictureItem, TableItem)) or item.self_ref in regions or len(item.captions) != 1:
            continue
        if item.self_ref in confident_tables:
            continue
        caption = item.captions[0].resolve(doc)
        prov = item.prov[0]
        if (caption.label != DocItemLabel.CAPTION or not FIGURE_CAPTION.match(caption.text)
                or len(caption.prov) != 1 or caption.prov[0].page_no != prov.page_no):
            continue
        height = doc.pages[prov.page_no].size.height
        anchor_box = prov.bbox.to_top_left_origin(height)
        caption_box = caption.prov[0].bbox.to_top_left_origin(height)
        first, last = i, i
        boxes = [anchor_box]
        for step in (-1, 1):
            adjacent = i + step
            while 0 <= adjacent < len(items):
                panel = items[adjacent]
                if (not isinstance(panel, PictureItem) or panel.self_ref in regions
                        or (panel.captions and panel.captions != item.captions)
                        or panel.prov[0].page_no != prov.page_no):
                    break
                panel_box = panel.prov[0].bbox.to_top_left_origin(height)
                if not _shares_caption(anchor_box, panel_box, caption_box, height,
                                       detached_strip=isinstance(item, TableItem)):
                    break
                first, last = min(first, adjacent), max(last, adjacent)
                boxes.append(panel_box)
                adjacent += step
        if first == last and isinstance(item, PictureItem):
            continue
        for panel in items[first : last + 1]:
            regions[panel.self_ref] = None
        first_item = items[first]
        regions[first_item.self_ref] = PictureItem(
            label=DocItemLabel.PICTURE, self_ref=first_item.self_ref, parent=first_item.parent,
            content_layer=first_item.content_layer, captions=item.captions,
            prov=[prov.model_copy(update={"bbox": BoundingBox.enclosing_bbox(boxes)})],
        )
    return regions


def enrich(runs, normalized: Path, pages: int) -> None:
    """Apply Docling's picture stage to the kept runs, using one model in the parse coordinator."""
    from io import BytesIO
    from itertools import batched

    import pypdfium2 as pdfium
    from docling.datamodel.base_models import ItemAndImageEnrichmentElement
    from PIL import Image

    from docintel.parse.adapter import _bbox, _outcomes
    from docintel.parse.vlm import crop_png

    sources, _ = _outcomes(runs, pages)
    with pdfium.PdfDocument(normalized) as pdf:
        for run in runs:
            doc = run.result.document
            if doc is None:
                continue
            kept = {page for page, source in sources.items() if source is run}
            run.figure_regions = captioned_regions(doc, kept, _confident_tables(run, kept))
            pictures = [
                item for item in doc.pictures
                if item.prov and item.prov[0].page_no in kept and item.self_ref not in run.figure_regions
            ]
            pictures.extend(item for item in run.figure_regions.values() if item is not None)
            for batch in batched(pictures, 8):
                elements = []
                for item in batch:
                    prov = item.prov[0]
                    size = doc.pages[prov.page_no].size
                    box = prov.bbox.to_top_left_origin(size.height)
                    bbox = _bbox(box, size.width, size.height, prov.page_no)
                    if bbox.width > 0 and bbox.height > 0:
                        with Image.open(BytesIO(crop_png(pdf, bbox))) as image:
                            elements.append(ItemAndImageEnrichmentElement(item=item, image=image.copy()))
                if elements:
                    list(_classifier()(doc, elements))


if __name__ == "__main__":
    install()
