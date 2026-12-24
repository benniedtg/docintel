"""The recorded model replies (tests/fixtures/vlm_recorded) with their PDFs, for the vlmparse tests."""

import json
import re
from functools import lru_cache
from pathlib import Path

import pypdfium2 as pdfium

from lexer_studio.vlmparse import page, words

FIXTURES = Path(__file__).parent / "fixtures"
RECORDED = FIXTURES / "vlm_recorded"
MODELS = ("ovisocr3", "paddleocr-vl")
SCANNED = {"invoice_long_s1_scan", "lab_report_s1_scan", "invoice_split_s1_scan", "annual_report_cover_s1_scan"}


def recorded(model: str | None = None) -> list[tuple[str, str, int]]:
    """(model, pdf stem, page) of every recorded page, word-spotting records left out."""
    found = []
    for name in [model] if model else MODELS:
        for path in sorted((RECORDED / name).glob("*.json")):
            if "word_spotting" not in path.name:
                match = re.fullmatch(r"(.*)_p(\d+)", path.stem)
                found.append((name, match[1], int(match[2])))
    return found


def ids(items: list[tuple[str, str, int]]) -> list[str]:
    return [f"{m}-{s}-p{p}" for m, s, p in items]


def record(model: str, stem: str, number: int, suffix: str = "") -> dict:
    return json.loads((RECORDED / model / f"{stem}_p{number}{suffix}.json").read_text())


def spotting(model: str, stem: str, number: int) -> dict | None:
    path = RECORDED / model / f"{stem}_p{number}_word_spotting.json"
    return json.loads(path.read_text()) if path.exists() else None


@lru_cache
def pdf(stem: str) -> pdfium.PdfDocument:
    for folder in (FIXTURES / "generated" / "extract", FIXTURES / "generated"):
        if (folder / f"{stem}.pdf").exists():
            return pdfium.PdfDocument(str(folder / f"{stem}.pdf"))
    raise FileNotFoundError(stem)


@lru_cache
def native(stem: str, number: int) -> words.NativePage | None:
    return words.native_page(pdf(stem), number)


@lru_cache
def parsed(model: str, stem: str, number: int) -> page.PageParse:
    return page.parse_page(
        record(model, stem, number), page=number, native=native(stem, number), spotting=spotting(model, stem, number)
    )
