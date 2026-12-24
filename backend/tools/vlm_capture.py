"""Record what the two dev document VLMs return on generated pages (M4 Part B, phase B2). From backend/:

    source <env file with LEXER_STUDIO_MODEL_API_KEY>
    python -m tools.vlm_capture ovisocr3|paddleocr-vl --url URL [--pages-only NAME ...]

Needs the dev app (lexer_studio/gpu/vlmparse_app.py) deployed; --url is the model's server URL, or set
LEXER_STUDIO_VLMPARSE_OVISOCR3_URL / LEXER_STUDIO_VLMPARSE_PADDLEOCR_VL_URL. One JSON per page goes to
tests/fixtures/vlm_recorded/<model>/<pdf stem>_p<page>.json: the raw replies, exactly as returned, no images.
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import pypdfium2 as pdfium

from lexer_studio.vlmparse import image
from lexer_studio.vlmparse.client import OVIS, PADDLE, VlmClient

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
OUT = FIXTURES / "vlm_recorded"
EXTRACT = FIXTURES / "generated" / "extract"
GENERATED = FIXTURES / "generated"
# (file, pages; None = all, 1-based). rotated_tables.pdf is only read.
PAGES: list[tuple[Path, list[int] | None]] = [
    (EXTRACT / "invoice_classic_s1.pdf", None),
    (EXTRACT / "invoice_long_s4.pdf", [1, 2]),
    (EXTRACT / "invoice_long_s1_scan.pdf", [1]),
    (EXTRACT / "lab_report_s1.pdf", None),
    (EXTRACT / "lab_report_s1_scan.pdf", None),
    (EXTRACT / "provider_directory_s3.pdf", None),
    (EXTRACT / "bank_statement_s3.pdf", None),
    (GENERATED / "tables.pdf", [1, 3]),  # merged header cells; dense numbers
    (GENERATED / "rotated_tables.pdf", [3, 8]),  # a table turned 90 degrees; a page upside down
    # Pages where PaddleOCR-VL's parse lost text (B3 fixes): forms, a split invoice, a cover, a purchase order
    (EXTRACT / "registration_form_s3.pdf", [1]),
    (EXTRACT / "registration_form_s8.pdf", [1]),
    (EXTRACT / "invoice_split_s1.pdf", [1]),
    (EXTRACT / "invoice_split_s1_scan.pdf", [1]),
    (EXTRACT / "annual_report_cover_s1.pdf", [1]),
    (EXTRACT / "annual_report_cover_s1_scan.pdf", [1]),
    (EXTRACT / "purchase_order_s1.pdf", [1]),
    (EXTRACT / "invoice_classic_s4.pdf", [1]),
    # Table shapes the list extraction reads (B3 fixes): group rows, unruled, a bulleted cell, a continuation page
    (EXTRACT / "lab_report_s4.pdf", None),
    (EXTRACT / "lab_report_s5.pdf", None),
    (EXTRACT / "provider_directory_s4.pdf", None),
    (EXTRACT / "invoice_long_s10.pdf", [2]),
    (EXTRACT / "invoice_compact_s9.pdf", [1]),  # a table whose cells hold a label and its value on two lines
]
SCANNED = {"invoice_long_s1_scan", "lab_report_s1_scan", "invoice_split_s1_scan", "annual_report_cover_s1_scan"}
# The page is rendered at image.DPI (1700 x 2200 on Letter), inside OvisOCR3's 2880 x 2880 pixel limit. The card passes
# min_pixels 448*448 and max_pixels 2880*2880 per request; the server refuses per-request processor settings, and a
# page that size is inside both limits, so they would change nothing.
CALL_TIMEOUT_S = 900
WAIT_S = 3600  # a cold start


def capture(client: VlmClient, png: bytes, size: tuple[int, int], scanned: bool) -> list[dict]:
    """The records of one page: OvisOCR3's document_structured, and word_spotting too for a scan; PaddleOCR-VL's
    layout and crops."""
    if client.model == OVIS:
        return [client.ovis_record(png, size, name) for name in ["document_structured", *(["word_spotting"] if scanned else [])]]
    return [client.paddle_record(png, size)]


def targets(only: list[str]) -> list[tuple[Path, int]]:
    found = []
    for pdf, pages in PAGES:
        if only and pdf.stem not in only:
            continue
        count = len(pdfium.PdfDocument(str(pdf)))
        found += [(pdf, page) for page in (pages or range(1, count + 1))]
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=[OVIS, PADDLE])
    parser.add_argument("--url", default="")
    parser.add_argument("--only", nargs="*", default=[], help="PDF stems to capture, default all")
    args = parser.parse_args()
    url = args.url or os.environ.get(f"LEXER_STUDIO_VLMPARSE_{args.model.upper().replace('-', '_')}_URL", "")
    if not url:
        raise SystemExit("no server URL: pass --url")
    client = VlmClient(url, args.model, api_key=os.environ.get("LEXER_STUDIO_MODEL_API_KEY", ""), timeout_s=CALL_TIMEOUT_S, wait_s=WAIT_S)
    out_dir = OUT / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    seconds: list[float] = []
    for pdf, page in targets(args.only):
        png, width, height = image.render_png(pdfium.PdfDocument(str(pdf)), page)
        began = time.monotonic()
        records = capture(client, png, (width, height), pdf.stem in SCANNED)
        page_seconds = time.monotonic() - began
        for record in records:
            suffix = "" if record["prompt_name"] in ("document_structured", "layout+crops") else f"_{record['prompt_name']}"
            (out_dir / f"{pdf.stem}_p{page}{suffix}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
            print(f"{pdf.stem} p{page} {record['prompt_name']}: {record['seconds']:.2f} s, "
                  f"{record['tokens']['prompt']} prompt / {record['tokens']['completion']} completion tokens")
        seconds.append(page_seconds)
    if seconds:
        print(f"{args.model}: first page {seconds[0]:.2f} s; warm median {statistics.median(seconds[1:] or seconds):.2f} s "
              f"per page over {len(seconds) - 1} pages (all prompts of a page counted)")


if __name__ == "__main__":
    main()
