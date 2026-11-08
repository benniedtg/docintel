"""Table extraction accuracy and speed against a labeled table set: TEDS per table, and seconds per table.

usage (from backend/):
  uv run python tools/table_bench.py DATA_DIR [--limit N] [--json OUT]

DATA_DIR holds pdfs/<name>.pdf and groundtruth/<name>.html: one table per PDF, and its reference as an HTML
table. Each PDF goes through the whole parse pipeline (parse_document), in this process: models load once, on
the first file, and that file's seconds are left out of the timing. The largest table found (by cells) is
compared with the reference; a PDF where none is found scores 0.

TEDS (tree edit distance similarity, Zhong et al. 2020) compares the two tables as trees, table > tr > td:
1 is identical. A cell renamed to a cell with the same spans costs the normalized edit distance of their
texts; TEDS-struct ignores the texts and scores rows, columns and spans only. th counts as td, rows without
cells are dropped, and cell text is compared with its whitespace collapsed.

DOCINTEL_DEVICE picks the device (auto by default: CUDA, else CPU for tables; Docling never runs TableFormer
on MPS). --json OUT writes each table's scores and seconds, keyed by file name, without any table text.
Keep the data set outside the repo.
"""

import argparse
import json
import statistics
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from apted import APTED, Config
from lxml import html as lxml_html
from rapidfuzz.distance import Levenshtein


@dataclass
class Node:
    tag: str
    text: str = ""
    colspan: int = 1
    rowspan: int = 1
    children: list["Node"] = field(default_factory=list)


def _span(value: str | None) -> int:
    try:
        return max(1, int(value or 1))
    except ValueError:
        return 1


def tree_from_html(markup: str) -> Node | None:
    """The first table in markup as table > tr > td, or None when there is none."""
    tables = lxml_html.fromstring(markup).xpath("//table")
    if not tables:
        return None
    root = Node("table")
    for tr in tables[0].xpath(".//tr"):
        cells = [
            Node("td", " ".join(td.text_content().split()), _span(td.get("colspan")), _span(td.get("rowspan")))
            for td in tr.xpath("./td|./th")
        ]
        if cells:
            root.children.append(Node("tr", children=cells))
    return root


def tree_from_cells(cells) -> Node:
    """A parse result's table cells (each once, at its top-left position) as table > tr > td. Grid positions no
    cell covers become empty cells, as an HTML table writes them."""
    rows = max((c.row + c.row_span for c in cells), default=0)
    cols = max((c.col + c.col_span for c in cells), default=0)
    start = {(c.row, c.col): c for c in cells}
    covered = set()
    root = Node("table")
    for r in range(rows):
        tr = Node("tr")
        for col in range(cols):
            if (r, col) in covered:
                continue
            c = start.get((r, col))
            if c is None:
                tr.children.append(Node("td"))
                continue
            tr.children.append(Node("td", " ".join(c.text.split()), c.col_span, c.row_span))
            covered.update((r + i, col + j) for i in range(c.row_span) for j in range(c.col_span))
        if tr.children:
            root.children.append(tr)
    return root


class _Cost(Config):
    def __init__(self, structure_only: bool):
        self.structure_only = structure_only

    def rename(self, a: Node, b: Node) -> float:
        if (a.tag, a.colspan, a.rowspan) != (b.tag, b.colspan, b.rowspan):
            return 1.0
        if a.tag == "td" and not self.structure_only:
            return Levenshtein.normalized_distance(a.text, b.text)
        return 0.0

    def children(self, node: Node) -> list[Node]:
        return node.children


def _size(node: Node) -> int:
    return 1 + sum(_size(c) for c in node.children)


def teds(predicted: Node, reference: Node, structure_only: bool = False) -> float:
    distance = APTED(predicted, reference, _Cost(structure_only)).compute_edit_distance()
    return 1.0 - distance / max(_size(predicted), _size(reference))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    from docling.models.stages.table_structure.table_structure_model import TableStructureModel

    from docintel.parse import engine
    from docintel.parse.ingest import sniff
    from docintel.parse.pipeline import parse_document

    table_s = [0.0]
    predict = TableStructureModel.predict_tables

    def timed(self, *a, **kw):
        started = time.perf_counter()
        try:
            return predict(self, *a, **kw)
        finally:
            table_s[0] += time.perf_counter() - started

    TableStructureModel.predict_tables = timed

    names = sorted(p.stem for p in (args.data / "pdfs").glob("*.pdf"))[: args.limit]
    out: dict[str, dict] = {}
    for i, name in enumerate(names):
        data = (args.data / "pdfs" / f"{name}.pdf").read_bytes()
        reference = tree_from_html((args.data / "groundtruth" / f"{name}.html").read_text(errors="replace"))
        table_s[0] = 0.0
        started = time.perf_counter()
        with tempfile.TemporaryDirectory() as workdir:
            response = parse_document(data, sniff(data), Path(workdir), document_id="doc_bench", job_id="job_bench")
        seconds = time.perf_counter() - started
        tables = [b for c in response.result.chunks for b in c.blocks if b.type == "Table" and b.cells]
        row = {"tables": len(tables), "seconds": round(seconds, 3), "table_s": round(table_s[0], 3),
               "status": response.status}
        if tables and reference:
            predicted = tree_from_cells(max(tables, key=lambda b: len(b.cells)).cells)
            row["teds"] = round(teds(predicted, reference), 4)
            row["teds_struct"] = round(teds(predicted, reference, structure_only=True), 4)
        else:
            row["teds"] = row["teds_struct"] = 0.0
        out[name] = row
        print(f"{i + 1}/{len(names)} {name[:12]} tables={row['tables']} teds={row['teds']:.3f} "
              f"struct={row['teds_struct']:.3f} {seconds:.1f}s (tables {table_s[0]:.1f}s)", flush=True)

    rows = list(out.values())
    timed_rows = rows[1:] or rows  # the first file loads the models
    summary = {
        "device": engine.devices()["full_page_ocr"]["table_structure"],
        "tables": len(rows),
        "teds_mean": round(statistics.fmean(r["teds"] for r in rows), 4),
        "teds_median": round(statistics.median(r["teds"] for r in rows), 4),
        "teds_struct_mean": round(statistics.fmean(r["teds_struct"] for r in rows), 4),
        "no_table": sum(r["tables"] == 0 for r in rows),
        "several_tables": sum(r["tables"] > 1 for r in rows),
        "not_succeeded": sum(r["status"] != "succeeded" for r in rows),
        "seconds_per_table": round(statistics.fmean(r["seconds"] for r in timed_rows), 3),
        "table_s_per_table": round(statistics.fmean(r["table_s"] for r in timed_rows), 3),
    }
    print(json.dumps(summary, indent=1))
    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "tables": out}, indent=1))


if __name__ == "__main__":
    main()
