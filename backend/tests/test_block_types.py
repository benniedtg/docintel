"""How the adapter decides Title, Key Value and Checkbox blocks, on synthetic Docling results (fast).

Docling renames every title a section header and nests form and key-value regions as groups of text items, so these
types come from the adapter, not from Docling's labels alone.
"""

from types import SimpleNamespace

from docling.datamodel.base_models import (
    AssembledUnit,
    ConfidenceReport,
    Page,
    PageConfidenceScores,
)
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    GroupLabel,
    ProvenanceItem,
    Size,
)

from lexer_studio.parse.adapter import build_response
from lexer_studio.parse.engine import Run

WIDTH, HEIGHT = 612.0, 792.0


class Doc:
    """A synthetic document: one line per call, each 20 points below the last on its page."""

    def __init__(self, pages: int = 1):
        self.doc = DoclingDocument(name="synthetic")
        self.top = {}
        for page in range(1, pages + 1):
            self.doc.add_page(page_no=page, size=Size(width=WIDTH, height=HEIGHT))
            self.top[page] = 72.0

    def box(self, page: int = 1) -> BoundingBox:
        """The next line's box (top-left origin)."""
        top = self.top[page]
        self.top[page] += 20
        return BoundingBox(l=72, t=top, r=400, b=top + 14)

    def line(self, text: str, label=DocItemLabel.TEXT, page: int = 1, parent=None, box: BoundingBox | None = None):
        box = (box or self.box(page)).to_bottom_left_origin(HEIGHT)
        prov = ProvenanceItem(page_no=page, bbox=box, charspan=(0, len(text)))
        if label == DocItemLabel.SECTION_HEADER:
            return self.doc.add_heading(text=text, level=1, prov=prov, parent=parent)
        return self.doc.add_text(label=label, text=text, prov=prov, parent=parent)

    def group(self, label: GroupLabel):
        return self.doc.add_group(label=label)

    def blocks(self, titles: dict[int, list[tuple[BoundingBox, float]]] | None = None):
        n = len(self.top)
        scores = PageConfidenceScores(parse_score=1.0, layout_score=0.9, ocr_score=float("nan"))
        result = SimpleNamespace(
            document=self.doc,
            pages=[Page(page_no=p) for p in range(1, n + 1)],
            errors=[],
            confidence=ConfidenceReport(pages={p: scores for p in range(1, n + 1)}),
            assembled=AssembledUnit(),
        )
        run = Run(result, "primary", False, 1, n, timeout_s=100.0, elapsed_s=1.0, titles=titles or {})
        response = build_response(
            [run], [(WIDTH, HEIGHT)] * n, [0] * n, document_id="doc_test", job_id="job_test", duration=1.0
        )
        return response.result.chunks[0].blocks


def _types(blocks) -> list[tuple[str, str]]:
    return [(b.type, b.content) for b in blocks]


# Title


def test_the_first_page_heading_scored_most_as_a_title_is_the_title():
    d = Doc()
    agency = d.box()
    d.line("NORTHWIND REGISTRY OFFICE", DocItemLabel.SECTION_HEADER, box=agency)
    form = d.box()
    d.line("FORM 7-Q", DocItemLabel.SECTION_HEADER, box=form)
    d.line("Quarterly statement of a fictional company.")

    blocks = d.blocks({1: [(agency, 0.30), (form, 0.58)]})

    assert _types(blocks)[:2] == [("Section Header", "NORTHWIND REGISTRY OFFICE"), ("Title", "FORM 7-Q")]
    assert blocks[1].level is None
    assert blocks[0].level == 1


def test_a_document_has_at_most_one_title_and_only_on_its_first_page():
    d = Doc(pages=2)
    first, second = d.box(1), d.box(2)
    d.line("Annual Operations Report", DocItemLabel.SECTION_HEADER, box=first)
    d.line("Appendix", DocItemLabel.SECTION_HEADER, page=2, box=second)

    blocks = d.blocks({1: [(first, 0.38)], 2: [(second, 0.95)]})

    assert [b.type for b in blocks] == ["Title", "Section Header"]


def test_without_a_title_region_headings_stay_section_headers():
    d = Doc()
    d.line("Annual Operations Report", DocItemLabel.SECTION_HEADER)
    elsewhere = BoundingBox(l=72, t=500, r=400, b=514)

    assert [b.type for b in d.blocks({1: [(elsewhere, 0.9)]})] == ["Section Header"]
    assert [b.type for b in d.blocks()] == ["Section Header"]


def test_text_the_model_also_called_a_title_stays_text():
    d = Doc()
    box = d.box()
    d.line("Prepared for the board, March 2026", box=box)

    assert [b.type for b in d.blocks({1: [(box, 0.7)]})] == ["Text"]


# Key Value


def test_label_value_lines_in_a_form_are_key_values():
    d = Doc()
    form = d.group(GroupLabel.FORM_AREA)
    for text in [
        "(Mark One)",
        "For the fiscal year ended March 31, 2026",
        "or",
        "Registry File Number: 000-12345",
        "Securities registered pursuant to Section 9(g) of the Statute: None",
        "Date of incorporation: 4 July 1998",
        "Filed on 2026-03-31",
        "Note: the company changed its reporting period during the year to align it with the statute.",
        "The registrant filed late. Reason: none given",
        "Website: https://northwind.example",
    ]:
        d.line(text, parent=form)

    assert _types(d.blocks()) == [
        ("Text", "(Mark One)"),
        ("Key Value", "For the fiscal year ended March 31, 2026"),
        ("Text", "or"),
        ("Key Value", "Registry File Number: 000-12345"),
        ("Key Value", "Securities registered pursuant to Section 9(g) of the Statute: None"),
        ("Key Value", "Date of incorporation: 4 July 1998"),
        ("Key Value", "Filed on 2026-03-31"),
        ("Text", "Note: the company changed its reporting period during the year to align it with the statute."),
        ("Text", "The registrant filed late. Reason: none given"),
        ("Key Value", "Website: https://northwind.example"),
    ]


def test_label_value_lines_outside_a_form_stay_text():
    d = Doc()
    d.line("Registry File Number: 000-12345")
    d.line("For the fiscal year ended March 31, 2026")

    assert [b.type for b in d.blocks()] == ["Text", "Text"]


def test_a_key_value_region_is_one_key_value_block():
    d = Doc()
    d.line("Shipment details", DocItemLabel.SECTION_HEADER)
    region = d.group(GroupLabel.KEY_VALUE_AREA)
    d.line("Consignee", parent=region)
    d.line("Northwind Depot 4", parent=region)
    d.line("Weight", parent=region)
    d.line("12 kg", parent=region)
    d.line("Delivered next day.")

    blocks = d.blocks()

    assert _types(blocks) == [
        ("Section Header", "Shipment details"),
        ("Key Value", "Consignee\nNorthwind Depot 4\nWeight\n12 kg"),
        ("Text", "Delivered next day."),
    ]
    box = blocks[1].bbox
    assert (box.left, box.top) == (round(72 / WIDTH, 4), round(92 / HEIGHT, 4))
    assert round(box.top + box.height, 4) == round(166 / HEIGHT, 4)  # down to the last line's bottom
    assert [b.id for b in blocks] == ["p1-b1", "p1-b2", "p1-b3"]


# Checkbox


def test_a_line_holding_a_box_character_is_a_checkbox_and_keeps_its_characters():
    d = Doc()
    form = d.group(GroupLabel.FORM_AREA)
    d.line("☒ ANNUAL STATEMENT UNDER SECTION 9 OF THE FICTIONAL STATUTE", DocItemLabel.SECTION_HEADER, parent=form)
    d.line("☐ TRANSITION STATEMENT UNDER SECTION 9 OF THE FICTIONAL STATUTE", DocItemLabel.CHECKBOX_UNSELECTED, parent=form)
    d.line("Yes ☐ No ☒", DocItemLabel.CHECKBOX_UNSELECTED, parent=form)
    d.line("Large filer ☑ Small filer ☐", parent=form)

    assert _types(d.blocks()) == [
        ("Checkbox", "☒ ANNUAL STATEMENT UNDER SECTION 9 OF THE FICTIONAL STATUTE"),
        ("Checkbox", "☐ TRANSITION STATEMENT UNDER SECTION 9 OF THE FICTIONAL STATUTE"),
        ("Checkbox", "Yes ☐ No ☒"),
        ("Checkbox", "Large filer ☑ Small filer ☐"),
    ]


def test_a_checkbox_without_box_characters_takes_its_state_from_the_layout_model():
    d = Doc()
    d.line("Approved", DocItemLabel.CHECKBOX_SELECTED)
    d.line("Rejected", DocItemLabel.CHECKBOX_UNSELECTED)

    assert _types(d.blocks()) == [("Checkbox", "[x] Approved"), ("Checkbox", "[ ] Rejected")]
