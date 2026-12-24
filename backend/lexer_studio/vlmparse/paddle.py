"""PaddleOCR-VL's page as regions: PP-DocLayoutV3's boxes (pixels) with the VL model's reply for each box's crop.

record["layout"] = {image_size: [w, h], results: [{res: {boxes: [{label, score, coordinate: [x1, y1, x2, y2],
order}]}}]}; record["crops"] = [{box_index, label, raw, finish_reason}], box_index counting the boxes of all results.
`order` is the reading order of text-like boxes; tables, headers and footers have none."""

from lexer_studio.vlmparse import tables
from lexer_studio.vlmparse.regions import PageFailed, Region, region_box

HEADERS = frozenset({"header", "header_image"})
FOOTERS = frozenset({"footer", "footer_image"})


def _boxes(layout: dict) -> list[dict]:
    return [b for r in layout.get("results", []) for b in (r.get("res") or r).get("boxes", [])]


def _by_position(items: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
    """Top to bottom, left to right inside a line (boxes whose vertical middle lies within the line's first box)."""
    lines: list[list[tuple[int, dict]]] = []
    for item in sorted(items, key=lambda b: b[1]["coordinate"][1]):
        _, top, _, bottom = item[1]["coordinate"]
        if lines and lines[-1][0][1]["coordinate"][1] <= (top + bottom) / 2 <= lines[-1][0][1]["coordinate"][3]:
            lines[-1].append(item)
        else:
            lines.append([item])
    return [b for line in lines for b in sorted(line, key=lambda b: b[1]["coordinate"][0])]


def reading_order(boxes: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
    """Boxes in reading order: those with an `order` as the model gives it; headers first and footers last, each by
    position; any other box without one (a table) just before the first box that starts below its top, else last."""
    ordered = sorted((b for b in boxes if b[1].get("order") is not None), key=lambda b: b[1]["order"])
    loose = _by_position([b for b in boxes if b[1].get("order") is None])
    body = list(ordered)
    for item in (b for b in loose if b[1]["label"] not in HEADERS | FOOTERS):
        at = next((i for i, other in enumerate(body) if other[1]["coordinate"][1] > item[1]["coordinate"][1]), len(body))
        body.insert(at, item)
    return (
        [b for b in loose if b[1]["label"] in HEADERS] + body + [b for b in loose if b[1]["label"] in FOOTERS]
    )


def read_regions(record: dict, page: int) -> list[Region]:
    """Regions of a layout+crops record in reading order. Raises PageFailed when the layout is missing or a crop's
    reply was cut off."""
    layout = record.get("layout") or {}
    size = layout.get("image_size")
    if not (isinstance(size, list) and len(size) == 2 and all(size)):
        raise PageFailed("the layout result has no image size")
    width, height = size
    crops = {c["box_index"]: c for c in record.get("crops") or []}
    boxes = list(enumerate(_boxes(layout)))
    for index, box in boxes:
        crop = crops.get(index)
        if crop is not None and crop.get("finish_reason") != "stop":
            raise PageFailed(f"the reply for box {index} ({box['label']}) stopped with {crop.get('finish_reason')!r}")
    regions = []
    for index, box in reading_order(boxes):
        label = box["label"]
        raw = ((crops.get(index) or {}).get("raw") or "").strip()
        table = tables.otsl_grid(raw) if label == "table" else None
        left, top, right, bottom = box["coordinate"]
        regions.append(Region(
            page=page, box=region_box(left / width, top / height, right / width, bottom / height), kind=label,
            text=tables.plain_text(raw) if label == "table" else raw, table=table, order=len(regions),
            score=box.get("score"),
        ))
    return regions
