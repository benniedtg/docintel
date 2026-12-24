"""Measure VLM enhancement on public data. From backend/:

    python -m tools.vlm_bench --tables DATA_DIR --papers PAPER_DIR [--limit N]

DATA_DIR uses table_bench's pdfs/ and groundtruth/ layout, with the dev split. PAPER_DIR uses
symbol_bench's pdfs/ layout. Either input can be measured on its own. Optional --figure-reference JSON
holds manual references by paper stem and block id (figure_text and/or chart with columns and rows).
References and parser artifacts stay outside the repository. Output contains aggregate numbers only.
"""

import argparse
import json
import logging
import os
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path
from statistics import mean

import pypdfium2 as pdfium
from lexer_studio.config import settings
from lexer_studio.gpu import models
from lexer_studio.schema import Block, EnhanceConfig, ParseResponse
from rapidfuzz.distance import Levenshtein
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas
from tools.table_bench import split_of, teds, tree_from_cells, tree_from_html

IDLE_TAIL_S = 60
A10_USD_PER_HOUR = 1.55


@dataclass
class TextScores:
    scored: int = 0
    characters: int = 0
    words: int = 0
    cer_before: int = 0
    cer_after: int = 0
    wer_before: int = 0
    wer_after: int = 0
    cer_regressions: int = 0
    wer_regressions: int = 0

    def add(self, reference: str, before: str, after: str) -> None:
        reference, before, after = (" ".join(text.split()) for text in (reference, before, after))
        if not reference:
            return
        char_before, char_after = (Levenshtein.distance(reference, text) for text in (before, after))
        word_before, word_after = (Levenshtein.distance(reference.split(), text.split()) for text in (before, after))
        self.scored += 1
        self.characters += len(reference)
        self.words += len(reference.split())
        self.cer_before += char_before
        self.cer_after += char_after
        self.wer_before += word_before
        self.wer_after += word_after
        self.cer_regressions += int(char_after > char_before)
        self.wer_regressions += int(word_after > word_before)

    def summary(self) -> dict:
        if not self.scored:
            return {"scored": 0}
        return {
            "scored": self.scored,
            "cer_before": self.cer_before / self.characters,
            "cer_after": self.cer_after / self.characters,
            "wer_before": self.wer_before / self.words,
            "wer_after": self.wer_after / self.words,
            "cer_regression_rate": self.cer_regressions / self.scored,
            "wer_regression_rate": self.wer_regressions / self.scored,
        }


def rasterize(source: Path, out: Path) -> None:
    """Create a 216 DPI scan with the same displayed page dimensions as the normalized original."""
    canvas = Canvas(str(out))
    with pdfium.PdfDocument(source) as pdf:
        for page in pdf:
            width, height = page.get_size()
            image = page.render(scale=3)
            try:
                canvas.setPageSize((width, height))
                canvas.drawImage(ImageReader(image.to_pil()), 0, 0, width, height)
                canvas.showPage()
            finally:
                image.close()
                page.close()
    canvas.save()


def wait_for_vlm() -> float | None:
    """Measured readiness seconds if the first probe failed. A probe uses no document content."""
    from lexer_studio.parse.vlm_pass import probe

    started = time.monotonic()
    failed = False
    while True:
        try:
            probe()
            return time.monotonic() - started if failed else None
        except models.ModelServerUnavailable:
            failed = True
            remaining = settings.vlm_wait_s - (time.monotonic() - started)
            if remaining <= 0:
                raise
            time.sleep(min(2.0, remaining))


@dataclass
class Timings:
    requests_s: list[float] = field(default_factory=list)
    documents_s: list[float] = field(default_factory=list)
    startup_s: list[float] = field(default_factory=list)

    def read(self, source: Path, blocks: list[Block], config: EnhanceConfig) -> list[Block]:
        from lexer_studio.parse import vlm
        from lexer_studio.parse.vlm_pass import MAX_IN_FLIGHT

        if not blocks:
            return []
        cold = wait_for_vlm()
        if cold is not None:
            self.startup_s.append(cold)

        def read_one(request):
            block, crop, reference = request
            after = block.model_copy(deep=True)
            started = time.monotonic()
            vlm.read_block(after, crop, config, region_text=reference)
            return after, time.monotonic() - started

        result = []
        duration = 0.0
        with pdfium.PdfDocument(source) as pdf, ThreadPoolExecutor(max_workers=MAX_IN_FLIGHT) as pool:
            for group in batched(blocks, MAX_IN_FLIGHT):
                requests = []
                for block in group:
                    quality = block.granular_confidence
                    reference = (
                        vlm.native_region_text(pdf, block.bbox)
                        if block.type == "Table" and quality.weakest_source == "table" and quality.text_source != "ocr"
                        else None
                    )
                    requests.append((block, vlm.crop_png(pdf, block.bbox), reference))
                start = time.monotonic()
                observations = list(pool.map(read_one, requests))
                duration += time.monotonic() - start
                result.extend(after for after, _ in observations)
                self.requests_s.extend(elapsed for _, elapsed in observations)
        self.documents_s.append(duration)
        return result

    def summary(self) -> dict[str, int | float]:
        counts = {"requests": len(self.requests_s), "documents": len(self.documents_s),
                  "startup_observations": len(self.startup_s)}
        if not self.documents_s:
            return counts
        warm = mean(self.documents_s)
        stats = counts | {
            "seconds_per_candidate": mean(self.requests_s),
            "warm_seconds_per_document": warm,
            "estimated_warm_usd_per_document": warm * A10_USD_PER_HOUR / 3600,
        }
        if self.startup_s:
            startup = mean(self.startup_s)
            cold = startup + warm + IDLE_TAIL_S
            stats |= {"observed_startup_seconds": startup, "estimated_cold_seconds_per_document": cold,
                      "estimated_cold_usd_per_document": cold * A10_USD_PER_HOUR / 3600}
        return stats


def parse(source: Path, work: Path, *, classify_figures: bool = False) -> ParseResponse:
    from lexer_studio.parse.pipeline import parse_document

    return parse_document(source.read_bytes(), "application/pdf", work, document_id="doc_bench", job_id="job_bench",
                          classify_figures=classify_figures)


def blocks_of(result: ParseResponse, kind: str) -> list[Block]:
    return [block for chunk in result.result.chunks for block in chunk.blocks if block.type == kind]


def measure_tables(directory: Path, limit: int | None, root: Path) -> dict:
    from lexer_studio.parse import vlm
    config = EnhanceConfig(summarize_figures=False, correct=["table"])
    paths = [path for path in sorted((directory / "pdfs").glob("*.pdf")) if split_of(path.stem) == "dev"]
    if not paths:
        raise ValueError("no dev inputs")
    scores, timings = Counter(input_documents=0, low_tables=0, accepted=0), Timings()
    before, after = [], []
    for source in paths[:limit]:
        reference = tree_from_html((directory / "groundtruth" / f"{source.stem}.html").read_text(errors="replace"))
        scores["input_documents"] += 1
        if reference is None:
            scores["no_reference"] += 1
            continue
        with tempfile.TemporaryDirectory(dir=root) as temp:
            work = Path(temp)
            result = parse(source, work)
            table = max(blocks_of(result, "Table"), key=lambda block: len(block.cells or []), default=None)
            if table is None or table.confidence != "low":
                continue
            scores["low_tables"] += 1
            base = teds(tree_from_cells(table.cells), reference) if table.cells else 0.0
            before.append(base)
            selected = [table] if any(candidate.id == table.id for candidate in vlm.candidates(result, config)) else []
            reread = timings.read(work / "normalized.pdf", selected, config)
            if reread and reread[0].vlm is not None:
                scores["accepted"] += 1
                after.append(teds(tree_from_cells(reread[0].cells), reference))
            else:
                after.append(base)
    summary = dict(scores) | timings.summary()
    if before:
        summary |= {"teds_before": mean(before), "teds_after": mean(after)}
    if timings.requests_s:
        summary["accepted_share"] = scores["accepted"] / len(timings.requests_s)
    return summary


def aligned_reference(native: ParseResponse, scanned: ParseResponse, block: Block) -> bool:
    """Skip pages whose normalization changed the crop's coordinate frame."""
    page = block.bbox.page
    if page > len(native.pages) or page > len(scanned.pages):
        return False
    a, b = native.pages[page - 1], scanned.pages[page - 1]
    return a.rotation == b.rotation == 0 and abs(a.width - b.width) < 1 and abs(a.height - b.height) < 1


def measure_papers(directory: Path, limit: int | None, root: Path, figure_reference: dict) -> dict:
    from lexer_studio.parse import vlm
    text_config = EnhanceConfig(summarize_figures=False, correct=["text"])
    figure_config = EnhanceConfig(summarize_figures=True, correct=["figure"])
    paths = sorted((directory / "pdfs").glob("*.pdf"))
    if not paths:
        raise ValueError("no paper inputs")
    text_scores, figure_scores = TextScores(), TextScores()
    text_counts = Counter(input_documents=0, accepted=0, no_reference=0)
    figure_counts = Counter(input_documents=0, figures=0, class_skips=0, described=0, charts_with_data=0,
                            charts_scored=0, charts_exact=0)
    text_timing, figure_timing = Timings(), Timings()
    for source in paths[:limit]:
        text_counts["input_documents"] += 1
        figure_counts["input_documents"] += 1
        with tempfile.TemporaryDirectory(dir=root) as temp:
            work = Path(temp)
            native = parse(source, work / "native", classify_figures=True)
            native_pdf = work / "native" / "normalized.pdf"
            figures = vlm.candidates(native, figure_config)
            figure_count = len(blocks_of(native, "Figure"))
            figure_counts["figures"] += figure_count
            figure_counts["class_skips"] += figure_count - len(figures)
            for figure in figure_timing.read(native_pdf, figures, figure_config):
                figure_counts["described"] += int(bool(figure.description))
                figure_counts["charts_with_data"] += int(bool(figure.chart and figure.chart.rows))
                label = figure_reference.get(source.stem, {}).get(figure.id, {})
                if "figure_text" in label:
                    figure_scores.add(label["figure_text"], "", figure.figure_text or "")
                if "chart" in label:
                    figure_counts["charts_scored"] += 1
                    figure_counts["charts_exact"] += int(bool(figure.chart and figure.chart.model_dump() == label["chart"]))

            scan = work / "rasterized.pdf"
            rasterize(native_pdf, scan)
            scanned = parse(scan, work / "scan")
            selected, references = [], []
            with pdfium.PdfDocument(native_pdf) as pdf:
                for block in vlm.candidates(scanned, text_config):
                    reference = vlm.native_region_text(pdf, block.bbox) if aligned_reference(native, scanned, block) else None
                    if reference and reference.strip():
                        selected.append(block)
                        references.append(reference)
                    else:
                        text_counts["no_reference"] += 1
            corrected = text_timing.read(work / "scan" / "normalized.pdf", selected, text_config)
            for block, reread, reference in zip(selected, corrected, references, strict=True):
                text_counts["accepted"] += int(reread.vlm is not None)
                text_scores.add(reference, block.content, reread.content)

    return {
        "text": dict(text_counts) | text_scores.summary() | text_timing.summary(),
        "figures": dict(figure_counts) | figure_scores.summary() | figure_timing.summary(),
    }


def benchmark(args: argparse.Namespace) -> dict:
    if not settings.vlm_url:
        raise ValueError("VLM must be configured")
    summary = {}
    with tempfile.TemporaryDirectory(prefix="lexer-studio-vlm-bench-") as temp:
        root = Path(temp)
        if args.tables:
            summary["tables"] = measure_tables(args.tables, args.limit, root)
        if args.papers:
            reference = json.loads(args.figure_reference.read_text()) if args.figure_reference else {}
            summary.update(measure_papers(args.papers, args.limit, root, reference))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--papers", type=Path)
    parser.add_argument("--figure-reference", type=Path)
    parser.add_argument("--limit", type=int, help="first N documents in each corpus, for smoke runs")
    args = parser.parse_args(argv)
    if not (args.tables or args.papers) or (args.limit is not None and args.limit < 1):
        parser.error("choose at least one corpus and a positive limit if supplied")

    # Dependencies and exceptions may write a filename, prompt or model output. Only the aggregate report leaves.
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            summary = benchmark(args)
    except Exception:  # noqa: BLE001 - parser and model errors can include source or reply text
        print(json.dumps({"errors": 1}))
        return 1
    finally:
        logging.disable(previous)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
