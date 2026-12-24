"""parse_document in vision mode (M4 Part B, phase B2): the parse contract on the recorded generated
pages, for both models, and the fallback to today's parser for pages the model did not read. The model answers from
the recorded replies (tests/fixtures/vlm_recorded); a page without a recording fails, as an unreadable one would."""

import math
import re
import time

import httpx
import numpy as np
import pypdfium2 as pdfium
import pytest
from PIL import Image

from lexer_studio.config import settings
from lexer_studio.errors import ErrorCode, ProcessingError
from lexer_studio.gpu.models import ModelServerTimeout
from lexer_studio.markdown import markdown
from lexer_studio.parse.budget import Deadline
from lexer_studio.vlmparse import client as vlm_client
from lexer_studio.vlmparse import pipeline as vlm_pipeline
from lexer_studio.vlmparse.blocks import RANK
from lexer_studio.vlmparse.client import REVISIONS, ServerDown, VlmClient
from tests.test_parse_fixtures import INK_COVERAGE, MARGIN, _box, _rules
from tests.vlmparse_data import MODELS, SCANNED, ids, recorded
from tests.vlmparse_recorded import RecordedClient, parse_vlm, pdf_path

STEMS = [
    "invoice_classic_s1", "invoice_long_s4", "invoice_long_s1_scan", "lab_report_s1", "lab_report_s1_scan",
    "provider_directory_s3", "bank_statement_s3", "tables", "rotated_tables",
]
CASES = [(m, s) for m in MODELS for s in STEMS]
EPSILON = 1e-3  # boxes are rounded to four places
# Pages whose replies were recorded on the page as uploaded: the pipeline turns this one upright first, so the model's
# boxes no longer lie on it. Placement and ink are not checked there.
UNORIENTED = {("rotated_tables", 8)}
# PP-DocLayoutV3's layout leaves some of a page's ink out of any box (the header of 3 of the pages); B3 measures it.
INK = {"ovisocr3": INK_COVERAGE, "paddleocr-vl": 0.8}


def recorded_pages(model: str, stem: str) -> list[int]:
    return sorted(p for m, s, p in recorded(model) if s == stem)


def pages_of(stem: str) -> int:
    return len(pdfium.PdfDocument(str(pdf_path(stem))))


@pytest.fixture(scope="module")
def vlm(tmp_path_factory):
    """parse_document with the VLM parser on a recorded PDF, once per (model, stem): (response, workdir, client)."""
    cache = {}

    def get(model: str, stem: str):
        if (model, stem) not in cache:
            workdir = tmp_path_factory.mktemp(f"{model}_{stem}")
            client = RecordedClient(model, stem)
            cache[model, stem] = (parse_vlm(stem, workdir, client), workdir, client)
        return cache[model, stem]

    return get


@pytest.fixture(scope="module")
def docling(tmp_path_factory):
    """parse_document with today's parser (the default settings) on a generated PDF, once per stem. No client is
    made: building one fails the test."""
    cache = {}
    made: list[str] = []

    def get(stem: str):
        if stem not in cache:
            def forbidden(*args, **kwargs):
                made.append(stem)
                raise AssertionError("the default parser made a VLM client")

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(VlmClient, "__init__", forbidden)
                patch.setattr(vlm_client, "from_settings", forbidden)
                patch.setattr(vlm_pipeline, "parse_document_vlm", forbidden)
                cache[stem] = (parse_vlm(stem, tmp_path_factory.mktemp(f"docling_{stem}"), None, mode="fast"), made)
        return cache[stem][0]

    get.made = made
    return get


def blocks_of(response, page: int | None = None):
    return [b for b in response.result.chunks[0].blocks if page is None or b.bbox.page == page]


def ranges_of(passes, stage: str) -> set[int]:
    return {p for info in passes if info.stage == stage for p in range(info.pages[0], info.pages[1] + 1)}


# --- the parse contract, both models --------------------------------------------------------------------------------


@pytest.mark.parametrize(("model", "stem"), CASES, ids=[f"{m}-{s}" for m, s in CASES])
def test_the_response_says_which_pages_the_model_read(vlm, model, stem):
    response, workdir, client = vlm(model, stem)
    n = pages_of(stem)
    read = recorded_pages(model, stem)
    processing = response.processing

    assert response.status == "succeeded" and response.errors == [] and response.usage.num_pages == n
    assert sorted(client.asked) == list(range(1, n + 1))  # every page went to the model
    assert ranges_of(processing.passes, "vlm_parse") == set(read)  # the pages it had a reply for, no others
    docling = ranges_of(processing.passes, "primary") | ranges_of(processing.passes, "ocr_fallback")
    assert docling == set(range(1, n + 1)) - set(read)  # today's parser read the rest
    for info in processing.passes:
        if info.stage == "vlm_parse":
            assert info.model == f"{model}@{REVISIONS[model]}" and info.timed_out is False
            assert info.completed_pages == info.pages[1] - info.pages[0] + 1
        else:
            assert info.model is None
    assert (processing.page_count, processing.budget_s) == (n, settings.max_timeout_s)
    assert processing.timeout_stage is None and processing.server_wait_s == 0 and processing.mode == "vision"

    assert [p.page for p in response.pages] == list(range(1, n + 1))
    normalized = pdfium.PdfDocument(str(workdir / "normalized.pdf"))
    assert [p.rotation for p in response.pages] == [page.get_rotation() for page in normalized]
    assert all((workdir / "pages" / f"{p}.webp").exists() for p in range(1, n + 1))
    for info in response.pages:
        assert info.error is None and info.original_page == info.page and info.width > 0 and info.height > 0
        if info.page in read:
            assert info.text_source == ("ocr" if stem in SCANNED else "native")
            assert (info.scores.native_text, info.scores.layout, info.scores.ocr) == (None, None, None)


@pytest.mark.parametrize(("model", "stem"), CASES, ids=[f"{m}-{s}" for m, s in CASES])
def test_blocks_and_chunks_keep_the_shape_of_a_parse(vlm, model, stem):
    response, _, _ = vlm(model, stem)
    blocks = blocks_of(response)

    assert blocks and len(response.result.chunks) == 1
    chunk = response.result.chunks[0]
    assert chunk.content == chunk.embed == markdown(blocks)
    assert len({b.id for b in blocks}) == len(blocks) and all(re.fullmatch(r"p\d+-b\d+", b.id) for b in blocks)
    assert [b.bbox.page for b in blocks] == sorted(b.bbox.page for b in blocks)
    for page in {b.bbox.page for b in blocks}:
        on_page = blocks_of(response, page)
        assert [b.id for b in on_page] == [f"p{page}-b{n}" for n in range(1, len(on_page) + 1)]
        ranks = [RANK.get(b.type, 1) for b in on_page]
        assert ranks == sorted(ranks)  # headers first, footers last
    for b in blocks:
        for box in [b.bbox] + [c.bbox for c in b.cells or [] if c.bbox]:
            assert box.original_page == box.page
            assert -EPSILON <= box.left and -EPSILON <= box.top and box.width >= 0 and box.height >= 0
            assert box.left + box.width <= 1 + EPSILON and box.top + box.height <= 1 + EPSILON
        for cell in b.cells or []:
            assert cell.bbox is None or cell.bbox.page == b.bbox.page
        score = b.granular_confidence.parse_confidence
        assert score is None or 0 <= score <= 1
        assert b.confidence in ("high", "low")
        if b.type == "Table":
            assert b.cells and b.table_format in ("markdown", "html")
            assert b.content.startswith("<table" if b.table_format == "html" else "|")
            assert all(c.row_span >= 1 and c.col_span >= 1 for c in b.cells)
            assert len({(c.row, c.col) for c in b.cells}) == len(b.cells)


@pytest.mark.parametrize(("model", "stem"), CASES, ids=[f"{m}-{s}" for m, s in CASES])
def test_the_model_places_tables_cells_on_the_page(vlm, model, stem):
    """On model-read pages, nearly every cell with text has a box: from the text layer, or for a scan, the OCR's words."""
    response, _, _ = vlm(model, stem)
    read = {p for p in recorded_pages(model, stem) if (stem, p) not in UNORIENTED}
    cells = [c for b in blocks_of(response) if b.type == "Table" and b.bbox.page in read for c in b.cells if c.text.strip()]
    if cells:
        placed = sum(c.bbox is not None for c in cells) / len(cells)
        assert placed >= 0.9, (model, stem, placed)


@pytest.mark.parametrize(("model", "stem"), CASES, ids=[f"{m}-{s}" for m, s in CASES])
def test_ink_is_covered_by_blocks(vlm, model, stem):
    """As the same check on today's parse: the page's text ink falls inside some block."""
    response, workdir, _ = vlm(model, stem)
    for page in response.pages:
        if (stem, page.page) in UNORIENTED:
            continue
        ink = np.asarray(Image.open(workdir / "pages" / f"{page.page}.webp").convert("L")) < 128
        ink &= ~_rules(ink)
        h, w = ink.shape
        covered = np.zeros_like(ink)
        for b in blocks_of(response, page.page):
            left, top, right, bottom = _box(b)
            covered[
                max(0, math.floor((top - MARGIN) * h)) : math.ceil((bottom + MARGIN) * h),
                max(0, math.floor((left - MARGIN) * w)) : math.ceil((right + MARGIN) * w),
            ] = True
        coverage = (ink & covered).sum() / max(ink.sum(), 1)
        assert coverage >= INK[model], f"page {page.page}: only {coverage:.1%} of ink inside blocks"


def test_a_page_the_model_read_keeps_the_text_layers_characters(vlm):
    response, _, _ = vlm("ovisocr3", "invoice_classic_s1")
    blocks = blocks_of(response)
    assert any(b.granular_confidence.text_source == "native" and b.confidence == "high" for b in blocks)
    scan, _, _ = vlm("ovisocr3", "lab_report_s1_scan")
    assert {b.granular_confidence.text_source for b in blocks_of(scan)} <= {"ocr", None}


# --- the default parser is untouched -------------------------------------------------------------------------------


def test_the_default_mode_never_reaches_the_vlm_code(docling):
    response = docling("lab_report_s1")

    assert response.processing.mode == "fast"
    assert docling.made == []
    assert {p.stage for p in response.processing.passes} == {"primary"}
    assert all(p.model is None for p in response.processing.passes)


# --- fallback (R6) --------------------------------------------------------------------------------------------------


class FailsOn(RecordedClient):
    """The recorded replies, except for one page."""

    def __init__(self, model: str, stem: str, bad: int, how: str):
        super().__init__(model, stem)
        self.bad, self.how = bad, how

    def read_page(self, png, size, *, page=0, timeout_s=None):
        if page != self.bad:
            return super().read_page(png, size, page=page, timeout_s=timeout_s)
        if self.how == "raises":
            raise RuntimeError("the server broke")
        if self.how == "times out":
            raise ModelServerTimeout("no answer")
        if self.how == "refused":
            raise httpx.HTTPStatusError("too large", request=httpx.Request("POST", "http://x"), response=httpx.Response(400))
        found = super().read_page(png, size, page=page, timeout_s=timeout_s)
        if self.how == "not json":
            return {**found, "raw": "this is not { json"}
        if self.how == "cut off":
            return {**found, "finish_reason": "length"}
        raise AssertionError(self.how)


def content_of(response, page: int) -> list[tuple[str, str]]:
    return [(b.type, b.content) for b in blocks_of(response, page)]


@pytest.mark.parametrize("how", ["raises", "times out", "refused", "not json", "cut off"])
def test_a_page_the_model_fails_is_todays_parse_and_the_rest_the_models(vlm, docling, tmp_path, how):
    stem = "bank_statement_s3"
    whole, _, _ = vlm("ovisocr3", stem)
    response = parse_vlm(
        stem, tmp_path, FailsOn("ovisocr3", stem, 2, how),
        deadline_for=lambda pages: Deadline(pages, time.monotonic(), budget_s=60),
    )

    assert response.status == "succeeded"
    assert ranges_of(response.processing.passes, "vlm_parse") == {1, 3}
    assert ranges_of(response.processing.passes, "primary") == {2}
    fallback = next(p for p in response.processing.passes if p.stage == "primary")
    assert fallback.timeout_s <= 60  # Docling's guard is cut to what is left of the job's cap
    assert content_of(response, 2) == content_of(docling(stem), 2)  # page 2 is what today's parser makes of it
    for page in (1, 3):
        assert content_of(response, page) == content_of(whole, page)
    ids_ = [b.id for b in blocks_of(response)]
    assert len(set(ids_)) == len(ids_) and ids_[0] == "p1-b1"
    assert [p.text_source for p in response.pages] == ["native"] * 3


def test_a_server_that_goes_down_leaves_every_later_page_to_todays_parser(vlm, docling, tmp_path):
    stem = "bank_statement_s3"

    class DownAfterOne(RecordedClient):
        def read_page(self, png, size, *, page=0, timeout_s=None):
            if page == 1:
                return super().read_page(png, size, page=page, timeout_s=timeout_s)
            raise ServerDown("the model server did not answer within 900 s")

    response = parse_vlm(stem, tmp_path, DownAfterOne("ovisocr3", stem))

    assert ranges_of(response.processing.passes, "vlm_parse") == {1}
    assert ranges_of(response.processing.passes, "primary") == {2, 3}
    for page in (2, 3):
        assert content_of(response, page) == content_of(docling(stem), page)


@pytest.mark.parametrize("down", ["503", "unset"])
def test_a_server_that_never_comes_up_gives_todays_parse_of_every_page(docling, tmp_path, monkeypatch, down):
    stem = "lab_report_s1"
    asked = []

    def refuse(request):
        asked.append(request)
        return httpx.Response(503)

    monkeypatch.setattr(vlm_client, "POLL_S", 0)
    monkeypatch.setattr(settings, "vlm_parser_url", "http://vlm.test" if down == "503" else "")
    real = vlm_client.from_settings
    made = (
        (lambda: VlmClient("http://vlm.test", "ovisocr3", wait_s=0, transport=httpx.MockTransport(refuse)))
        if down == "503" else real
    )
    response = parse_vlm(stem, tmp_path, made)

    assert {p.stage for p in response.processing.passes} == {"primary"}
    assert ranges_of(response.processing.passes, "primary") == {1}
    assert content_of(response, 1) == content_of(docling(stem), 1)
    assert len(asked) == (1 if down == "503" else 0)


def test_the_models_calls_are_given_what_is_left_of_the_deadline(tmp_path):
    stem = "lab_report_s1"
    timeouts = []

    class Records(RecordedClient):
        def read_page(self, png, size, *, page=0, timeout_s=None):
            timeouts.append(timeout_s)
            return super().read_page(png, size, page=page, timeout_s=timeout_s)

    parse_vlm(stem, tmp_path, Records("ovisocr3", stem), deadline_for=lambda n: Deadline(n, time.monotonic(), budget_s=30))
    assert len(timeouts) == 1 and 0 < timeouts[0] <= 30 < settings.vlm_parser_page_timeout_s


def test_a_job_whose_cap_runs_out_while_the_model_reads_fails_as_today(tmp_path):
    stem = "lab_report_s1"

    class Slow(RecordedClient):
        def read_page(self, png, size, *, page=0, timeout_s=None):
            time.sleep(1.2)
            return super().read_page(png, size, page=page, timeout_s=timeout_s)

    with pytest.raises(ProcessingError) as raised:
        parse_vlm(stem, tmp_path, Slow("ovisocr3", stem), deadline_for=lambda n: Deadline(n, time.monotonic(), budget_s=1.0))
    assert raised.value.code == ErrorCode.TIMEOUT and "reading pages with the model" in raised.value.message


def test_pages_are_read_a_few_at_a_time(tmp_path, monkeypatch):
    stem = "bank_statement_s3"
    monkeypatch.setattr(settings, "vlm_parser_pages_in_flight", 2)
    running, most = [0], [0]

    class Counts(RecordedClient):
        def read_page(self, png, size, *, page=0, timeout_s=None):
            running[0] += 1
            most[0] = max(most[0], running[0])
            time.sleep(0.2)
            running[0] -= 1
            return super().read_page(png, size, page=page, timeout_s=timeout_s)

    response = parse_vlm(stem, tmp_path, Counts("ovisocr3", stem))
    assert response.status == "succeeded" and most[0] == 2
