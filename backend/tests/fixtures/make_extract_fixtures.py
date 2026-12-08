"""Generate Tier A of M3's golden set: fictional business documents with labels from the generator itself.

Run: uv run python -m tests.fixtures.make_extract_fixtures [--overlay DIR]

Writes PDFs to generated/extract/ and one golden JSON per PDF to extract_golden/ (format version 1, described in
docs/m3-plan.md, Phase 2). Every label is recorded at the moment its value is drawn, so no parser is involved. Makes:
- eight layouts (three invoices, a purchase order, a registration form, a letter, a contract, an annual report
  cover), each from several seeds, with decoys (other values that could be mistaken for a field) and absent fields;
- a scanned twin (`<stem>_scan.pdf`) of seed 1 of each layout, the same labels on rasterised pages;
- `extract_manual.pdf`, a 200-page haystack with five needle fields deep inside it.
--overlay DIR writes one PNG per labelled page with each field's box in green and each decoy's in red.

Boxes are normalized (0-1), top-left origin, as in make_fixtures.py. Never imports docintel.
"""

import argparse
import calendar
import json
import random
import re
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pypdfium2 as pdfium
from PIL import ImageDraw
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import getAscentDescent, stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from tests.fixtures.make_fixtures import (
    BOX_FONTS,
    W,
    _norm,
    filler,
    image_pdf,
    merge,
    render,
    scanify,
)

# make_fixtures.filler() makes its Canvas without invariant=1; this makes every Canvas in the process invariant.
rl_config.invariant = 1

OUT = Path(__file__).parent / "generated" / "extract"
GOLDEN = Path(__file__).parent / "extract_golden"
ABOUT = (
    "Tier A of the M3 golden set: a generated, fictional document whose labels were recorded by the generator "
    "that drew it, never by a parser."
)
TAGS = ["exact-token", "table-cell", "decoy", "ambiguous-date", "long-string", "checkbox", "scan", "needle"]
F, FB = "Helvetica", "Helvetica-Bold"
GREY = colors.Color(0.4, 0.4, 0.4)
HAYSTACK_PAGES = 200

# --- schemas -----------------------------------------------------------------------------------------------------


def _leaf(kind: str, desc: str, nullable: bool, **extra) -> dict:
    return {"type": [kind, "null"] if nullable else kind, "description": desc, **extra}


def S(desc: str, n: bool = False) -> dict:
    return _leaf("string", desc, n)


def N(desc: str, n: bool = False) -> dict:
    return _leaf("number", desc, n)


def I(desc: str, n: bool = False) -> dict:
    return _leaf("integer", desc, n)


def B(desc: str, n: bool = False) -> dict:
    return _leaf("boolean", desc, n)


def D(desc: str, n: bool = False) -> dict:
    return _leaf("string", desc, n, format="date")


def E(desc: str, options: list[str]) -> dict:
    return {"type": "string", "enum": options, "description": desc}


def obj(desc: str, **props: dict) -> dict:
    return {"type": "object", "description": desc, "properties": props}


def schema(title: str, **props: dict) -> dict:
    return {"type": "object", "title": title, "properties": props}


def leaves(node: dict, prefix: str = "") -> list[str]:
    out = []
    for key, sub in node["properties"].items():
        out += leaves(sub, f"{prefix}{key}.") if sub.get("type") == "object" else [f"{prefix}{key}"]
    return out


def party(role: str) -> dict:
    return obj(
        f"The {role}.",
        name=S(f"Legal name of the {role}."),
        abn=S(f"The {role}'s Australian Business Number, as printed.", True),
        address=S(f"Postal or street address of the {role}."),
    )


CURRENCIES = ["AUD", "NZD", "USD"]
INVOICE = schema(
    "Invoice",
    invoice_number=S("Identifier the seller gave this invoice."),
    invoice_date=D("Date the invoice was issued."),
    due_date=D("Date by which the invoice must be paid.", True),
    purchase_order_number=S("Purchase order the buyer quoted when ordering, if any.", True),
    payment_terms_days=I("Number of days allowed for payment, from the stated payment terms.", True),
    seller=party("seller"),
    buyer=obj(
        "The buyer, who is billed.",
        name=S("Legal name of the buyer."),
        address=S("Billing address of the buyer."),
        phone=S("Telephone number of the buyer.", True),
    ),
    currency=E("Currency the amounts are in.", CURRENCIES),
    payment_method=E("How the buyer is asked to pay.", ["bank transfer", "credit card", "cheque", "direct debit"]),
    subtotal=N("Sum of the line items before any discount and tax."),
    discount=N("Discount given, as a negative amount.", True),
    gst_rate=N("Goods and services tax rate as a percentage figure, for example 10 for 10%."),
    gst_amount=N("Goods and services tax charged, in currency units."),
    total=N("Total amount payable, tax included."),
)
PURCHASE_ORDER = schema(
    "Purchase order",
    po_number=S("Identifier of this purchase order."),
    requisition_number=S("Internal requisition the order was raised from.", True),
    order_date=D("Date the order was placed."),
    delivery_date=D("Date the goods are required."),
    buyer=obj(
        "The organisation placing the order.",
        name=S("Legal name of the buyer."),
        address=S("Address of the buyer."),
    ),
    supplier=party("supplier"),
    shipping_method=E("How the goods are to be sent.", ["road", "air", "sea", "courier"]),
    payment_terms_days=I("Number of days allowed for payment.", True),
    currency=E("Currency the amounts are in.", CURRENCIES),
    gst_amount=N("Goods and services tax on the order, in currency units."),
    total_amount=N("Total value of the order, tax included."),
    is_urgent=B("Whether the order is marked urgent."),
    accepts_partial_delivery=B("Whether the buyer accepts the goods in more than one delivery.", True),
    approved_by=S("Name of the person who approved the order.", True),
)
MEMBERSHIP_TYPES = ["standard", "family", "concession", "corporate"]
CONTACTS = ["email", "phone", "post"]
FREQUENCIES = ["monthly", "quarterly", "annual"]
REGISTRATION_FORM = schema(
    "Membership registration form",
    applicant=obj(
        "The person registering.",
        full_name=S("Full name of the applicant."),
        date_of_birth=D("Applicant's date of birth."),
        email=S("Applicant's email address.", True),
        phone=S("Applicant's telephone number.", True),
        address=S("Applicant's home address."),
    ),
    membership_number=S("Membership number of an existing member.", True),
    membership_type=E("Kind of membership requested.", MEMBERSHIP_TYPES),
    start_date=D("Date the membership is to begin."),
    is_existing_member=B("Whether the applicant is already a member.", True),
    receive_newsletter=B("Whether the applicant agreed to receive the newsletter.", True),
    has_medical_conditions=B("Whether the applicant reported any medical conditions.", True),
    accepts_terms=B("Whether the applicant accepted the terms and conditions."),
    preferred_contact=E("How the applicant wants to be contacted.", CONTACTS),
    payment_frequency=E("How often the applicant pays the fee.", FREQUENCIES),
    emergency_contact=obj(
        "Person to contact in an emergency.",
        name=S("Name of the emergency contact.", True),
        phone=S("Telephone number of the emergency contact.", True),
    ),
)
LETTER = schema(
    "Business letter",
    sender=obj(
        "The writer's organisation.",
        name=S("Name of the organisation that sent the letter."),
        address=S("Address of the sender."),
        phone=S("Telephone number of the sender.", True),
        email=S("Email address of the sender.", True),
    ),
    recipient=obj(
        "The person or organisation written to.",
        name=S("Name of the addressee."),
        address=S("Address of the addressee."),
    ),
    letter_date=D("Date the letter is dated."),
    reference_number=S("Reference the sender quotes for this matter.", True),
    subject=S("What the letter is about, as a short title."),
    amount_outstanding=N("Amount the letter says is owed, in dollars.", True),
    response_deadline=D("Date by which the recipient is asked to reply.", True),
    enclosure_count=I("Number of documents enclosed with the letter.", True),
    signatory_name=S("Name of the person who signed the letter."),
    signatory_title=S("Job title of the person who signed the letter."),
)
LAWS = ["New South Wales", "Victoria", "Queensland", "Western Australia", "South Australia"]
CONTRACT = schema(
    "Services agreement",
    contract_number=S("Identifier of the agreement.", True),
    provider=party("provider of the services"),
    client=obj(
        "The party buying the services.",
        name=S("Legal name of the client."),
        abn=S("The client's Australian Business Number, as printed.", True),
        signatory=S("Name of the person who signs for the client."),
    ),
    effective_date=D("Date the agreement starts to apply."),
    signing_date=D("Date the agreement was signed."),
    term_months=I("Length of the initial term, in months.", True),
    notice_period_days=I("Days of written notice needed to end the agreement.", True),
    auto_renewal=B("Whether the agreement renews by itself when the term ends.", True),
    governing_law=E("State whose law governs the agreement.", LAWS),
    contract_value=N("Total value of the agreement over its initial term."),
    currency=E("Currency of the contract value.", ["AUD", "NZD"]),
    payment_frequency=E("How often the client is invoiced.", ["monthly", "quarterly", "annual"]),
    scope_of_services=S("The services the provider agrees to supply, as written in the agreement."),
)
OPINIONS = ["unmodified", "qualified", "adverse", "disclaimer"]
ANNUAL_REPORT_COVER = schema(
    "Annual report cover page",
    entity_name=S("Legal name of the reporting entity."),
    trading_name=S("Name the entity trades under, if different.", True),
    report_title=S("Title of the report."),
    financial_year_end=D("Last day of the financial year the report covers."),
    publication_date=D("Date the report was published.", True),
    registration_number=S("Company registration number, without its label."),
    registered_office=S("Address of the entity's registered office."),
    auditor_name=S("Name of the firm that audited the accounts."),
    auditor_opinion=E("Kind of audit opinion given.", OPINIONS),
    chair_name=S("Name of the chair of the board.", True),
    ceo_name=S("Name of the chief executive officer.", True),
    employee_count=I("Number of people the entity employs.", True),
    reporting_currency=E("Currency the figures are reported in.", ["AUD", "NZD", "USD"]),
    is_listed=B("Whether the entity is listed on a stock exchange."),
    website=S("Web address of the entity.", True),
)
FACILITIES_MANUAL = schema(
    "Facilities manual",
    warehouse_lease_reference=S("Reference number of the lease on the warehouse."),
    insurance_policy_number=S("Policy number of the site's insurance."),
    fire_warden_phone=S("Telephone number of the chief fire warden."),
    lease_expiry_date=D("Date the warehouse lease ends."),
    site_manager_name=S("Name of the manager responsible for the site."),
    fire_panel_serial_number=S("Serial number of the fire alarm panel.", True),
    generator_service_interval_months=I("Months between services of the standby generator.", True),
    cleaning_contractor_abn=S("Australian Business Number of the cleaning contractor.", True),
)
SCHEMAS = {
    "invoice": INVOICE, "purchase_order": PURCHASE_ORDER, "registration_form": REGISTRATION_FORM, "letter": LETTER,
    "contract": CONTRACT, "annual_report_cover": ANNUAL_REPORT_COVER, "facilities_manual": FACILITIES_MANUAL,
}

# Chance each optional leaf is left out of a document, by kind. Leaves not listed are always printed.
ABSENT_P = {
    "invoice": {
        "due_date": 0.4, "purchase_order_number": 0.45, "payment_terms_days": 0.45, "buyer.phone": 0.5,
        "discount": 0.55, "payment_method": 0.4, "seller.abn": 0.2, "currency": 0.25,
    },
    "purchase_order": {
        "requisition_number": 0.5, "payment_terms_days": 0.45, "supplier.abn": 0.2, "approved_by": 0.45,
        "accepts_partial_delivery": 0.4, "currency": 0.25,
    },
    "registration_form": {
        "applicant.email": 0.2, "applicant.phone": 0.4, "membership_number": 0.45, "is_existing_member": 0.25,
        "receive_newsletter": 0.35, "has_medical_conditions": 0.35, "preferred_contact": 0.35,
        "payment_frequency": 0.4, "emergency_contact.name": 0.35, "emergency_contact.phone": 0.5,
    },
    "letter": {
        "sender.phone": 0.4, "sender.email": 0.5, "reference_number": 0.4, "amount_outstanding": 0.5,
        "response_deadline": 0.45, "enclosure_count": 0.5,
    },
    "contract": {
        "contract_number": 0.4, "provider.abn": 0.2, "client.abn": 0.3, "term_months": 0.2,
        "notice_period_days": 0.4, "auto_renewal": 0.4, "payment_frequency": 0.35,
    },
    "annual_report_cover": {
        "trading_name": 0.5, "publication_date": 0.4, "chair_name": 0.35, "ceo_name": 0.4, "employee_count": 0.45,
        "website": 0.45, "auditor_opinion": 0.1,
    },
}

# --- fictional data ----------------------------------------------------------------------------------------------

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
COMPANY_A = ["Kestrel", "Marlow", "Quillon", "Tarrant", "Brindle", "Cobalt Ridge", "Wattle", "Ironbark", "Saltbush",
             "Larkin", "Halden", "Pemberly", "Yarrow", "Fenwick", "Ostrava", "Dunmore", "Tillerman", "Garnet"]
COMPANY_B = ["Supply", "Freight", "Timber", "Cabling", "Foods", "Textiles", "Packaging", "Hydraulics", "Print",
             "Logistics", "Cleaning", "Fabrication", "Stationers", "Glassworks"]
COMPANY_SUFFIX = ["Pty Ltd", "Co.", "Group Pty Ltd", "& Sons Pty Ltd", "Ltd"]
FIRST = ["Maren", "Tobias", "Ilsa", "Dev", "Lucan", "Priya", "Henrik", "Odette", "Rafael", "Noor", "Cassian", "Yuki",
         "Marguerite", "Anselm", "Saoirse", "Emeka"]
LAST = ["Verhoeven", "Okafor", "Lindqvist", "Marchetti", "Thackeray", "Nakamura", "Abernethy", "Delacroix",
        "Sorensen", "Quiroga", "Hallworth", "Ibrahim", "Castellan", "Vandermeer"]
STREETS = ["Marlin Street", "Wattle Avenue", "Brewer Lane", "Quarry Road", "Foundry Way", "Ashby Crescent",
           "Linden Parade", "Tanner Close", "Harbour Drive", "Mill Street", "Orchard Place", "Signal Road"]
SUBURBS = [("Newtown", "NSW", "2042"), ("Fitzroy", "VIC", "3065"), ("Paddington", "QLD", "4064"),
           ("Subiaco", "WA", "6008"), ("Glenelg", "SA", "5045"), ("Battery Point", "TAS", "7004"),
           ("Kingston", "ACT", "2604"), ("Parap", "NT", "0820"), ("Carlton", "VIC", "3053"), ("Balmain", "NSW", "2041")]
ITEMS = ["Pallet racking bay", "Label printer", "Stretch film roll", "Packing tape carton", "Safety vest", "LED batten",
         "Forklift battery", "Cable tie pack", "Steel shelving unit", "Thermal label roll", "Trolley wheel set",
         "Hi-vis jacket", "Barcode scanner", "Cardboard carton pack", "Floor marking tape"]
SUBJECTS = ["Overdue account for supplied goods", "Renewal of the delivery arrangement for the northern depot",
            "Confirmation of revised service levels following the quarterly review",
            "Request for payment of outstanding invoices and clarification of the disputed freight charges"]
TITLES = ["Finance Manager", "Accounts Receivable Officer", "Operations Director", "Customer Relations Lead",
          "Chief Financial Officer"]
AUDITORS = ["Halloran Quigg Chartered Accountants", "Brandt & Okoye Assurance", "Tolliver Marsh Audit Partners",
            "Pennington Vale & Co. Auditors"]
SCOPES = [
    ("The Provider will supply cleaning, waste removal and minor grounds maintenance at the Client's warehouse and "
    "office sites, attend each site on every weekday between 5 am and 7 am, supply all consumables and equipment, "
    "keep a written log of every visit, and report any damage or safety hazard to the Client's site manager on the "
    "same day it is found."),
    ("The Provider will design, install and maintain a barcode tracking system for the Client's inbound and outbound "
    "goods, train up to twenty of the Client's staff, provide telephone support during business hours, and deliver "
    "a written report each quarter that sets out scan volumes, error rates and any recommended changes to the "
    "system's settings."),
    ("The Provider will plan and carry out the monthly servicing of the Client's refrigerated trailers and forklifts, "
    "supply replacement parts at the prices in the attached schedule, respond to any breakdown within four working "
    "hours, and keep a maintenance register that the Client may inspect at any time during the term of this "
    "agreement."),
]


def company(rng: random.Random, taken: set[str] = frozenset()) -> str:
    while True:
        name = f"{rng.choice(COMPANY_A)} {rng.choice(COMPANY_B)} {rng.choice(COMPANY_SUFFIX)}"
        if name not in taken:
            return name


def person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def address(rng: random.Random) -> list[str]:
    suburb, state, post = rng.choice(SUBURBS)
    return [f"{rng.randint(2, 240)} {rng.choice(STREETS)}", f"{suburb} {state} {post}"]


def abn(rng: random.Random) -> str:
    return f"{rng.randint(10, 99)} {rng.randint(100, 999)} {rng.randint(100, 999)} {rng.randint(100, 999)}"


def phone(rng: random.Random) -> str:
    return f"(0{rng.choice([2, 3, 7, 8])}) 5550 {rng.randint(1000, 9999)}"


def slug(name: str) -> str:
    return "".join(ch for ch in name.lower().split(" pty")[0].split(" ltd")[0] if ch.isalnum() or ch == " ").replace(" ", "-")


def fmt_date(d: date, style: str) -> str:
    return {
        "long": f"{d.day} {MONTHS[d.month - 1]} {d.year}", "short": f"{d.day} {MONTHS[d.month - 1][:3]} {d.year}",
        "iso": d.isoformat(), "slash": f"{d.day:02d}/{d.month:02d}/{d.year}",
    }[style]


def fmt_money(x: float, sym: bool = True) -> str:
    text = f"{'$' if sym else ''}{abs(x):,.2f}"
    return f"({text})" if x < 0 else text


def add_months(d: date, months: int) -> date:
    index = d.month - 1 + months
    year, month = d.year + index // 12, index % 12 + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def pick_style(rng: random.Random, styles: tuple[str, ...] = ("long", "short", "slash")) -> str:
    return rng.choice(styles)


def reads_day_first(style: str, dates: list[date]) -> bool:
    """dd/mm/yyyy needs one printed date whose day is over 12, so the document can only be read day first."""
    return style != "slash" or any(d.day > 12 for d in dates)


def random_date(rng: random.Random, start: date = date(2025, 6, 1), days: int = 540) -> date:
    return start + timedelta(days=rng.randint(0, days))


# --- drawing and recording -----------------------------------------------------------------------------------------


@dataclass
class Ref:
    """A value as drawn: its typed value, the text printed, and where."""

    value: object
    printed: str
    page: int
    bbox: list[float]


def register_boxes() -> None:
    font = next((f for f in BOX_FONTS if Path(f).exists()), None)
    if font is None:
        raise SystemExit(f"the form layouts need a font with ☒ and ☐; none of these exist: {BOX_FONTS}")
    pdfmetrics.registerFont(TTFont("Boxes", font))


class Sheet:
    """One PDF page being drawn, with every field and decoy recorded as it is drawn."""

    def __init__(self, path: Path, schema_: dict, present: set[str]):
        register_boxes()
        self.c = Canvas(str(path), pagesize=letter, invariant=1)
        self.leaves, self.present = leaves(schema_), present
        self.fields: dict[str, dict] = {}
        self.decoys: dict[str, list[dict]] = {}

    def text(self, s: str, x: float, y: float, font: str = F, size: float = 10, align: str = "l", grey: bool = False):
        width = stringWidth(s, font, size)
        x0 = {"l": x, "r": x - width, "c": x - width / 2}[align]
        self.c.setFont(font, size)
        self.c.setFillColor(GREY if grey else colors.black)
        self.c.drawString(x0, y, s)
        self.c.setFillColor(colors.black)
        return x0, width

    def put(self, value: object, lines: list[str], x: float, y: float, font: str = F, size: float = 10,
            align: str = "l", gap: float = 12, joiner: str = ", ") -> Ref:
        """Draw a value, one string per line, and return what was drawn. value None means the lines joined."""
        ascent, descent = getAscentDescent(font, size)
        left, right = 1e9, -1e9
        for i, line in enumerate(lines):
            x0, width = self.text(line, x, y - i * gap, font, size, align)
            left, right = min(left, x0), max(right, x0 + width)
        box = _norm(left, y - (len(lines) - 1) * gap + descent, right, y + ascent)
        value = joiner.join(lines) if value is None else value
        return Ref(value.isoformat() if isinstance(value, date) else value, "\n".join(lines), 1, box)

    def pair(self, label: str, value: object, printed: str, x: float, y: float, vx: float | None = None,
             size: float = 10, font: str = F, align: str = "l") -> Ref:
        """A label, then its value: beside the label, or at vx (right edge of the value when align is r)."""
        self.text(label, x, y, F, size, grey=True)
        at = (x + stringWidth(label, F, size) + 5) if vx is None else vx
        return self.put(value, [printed], at, y, font, size, align)

    def sentence(self, parts: list, x: float, y: float, font: str = F, size: float = 10, center: bool = False):
        """One line made of plain strings and (value, text) pairs, drawn edge to edge. Returns the pairs' Refs."""
        texts = [p if isinstance(p, str) else p[1] for p in parts]
        if center:
            x -= sum(stringWidth(t, font, size) for t in texts) / 2
        refs = []
        for part, text in zip(parts, texts):
            if isinstance(part, str):
                self.text(text, x, y, font, size)
            else:
                refs.append(self.put(part[0], [text], x, y, font, size))
            x += stringWidth(text, font, size)
        return refs

    def choice(self, value: object, label: str, ticked: bool, x: float, y: float, size: float = 10) -> tuple[Ref, float]:
        """A ballot box and its option text. Returns the Ref (printed like "☒ Yes") and the x where it ends."""
        glyph = "☒" if ticked else "☐"
        self.c.setFont("Boxes", size + 1)
        self.c.drawString(x, y, glyph)
        gw = stringWidth(glyph, "Boxes", size + 1)
        self.c.setFont(F, size)
        self.c.drawString(x + gw + 4, y, label)
        end = x + gw + 4 + stringWidth(label, F, size)
        ascent = max(getAscentDescent("Boxes", size + 1)[0], getAscentDescent(F, size)[0])
        descent = min(getAscentDescent("Boxes", size + 1)[1], getAscentDescent(F, size)[1])
        return Ref(value, f"{glyph} {label}", 1, _norm(x, y + descent, end, y + ascent)), end

    def field(self, path: str, ref: Ref, *tags: str) -> None:
        assert path in self.present and path not in self.fields, path
        self.fields[path] = {"value": ref.value, "printed": ref.printed, "page": ref.page, "bbox": ref.bbox,
                             "tags": set(tags)}

    def decoy(self, path: str, ref: Ref, label: str) -> None:
        if path in self.fields and ref.value != self.fields[path]["value"]:  # an equal value can't mislead
            self.decoys.setdefault(path, []).append({"value": ref.value, "printed": ref.printed, "label": label,
                                                     "page": ref.page, "bbox": ref.bbox})

    def finish(self, meta: dict) -> dict:
        self.c.showPage()
        self.c.save()
        assert set(self.fields) == self.present, sorted(set(self.fields) ^ self.present)
        fields = {}
        for path in self.leaves:
            if path in self.fields:
                f = self.fields[path]
                tags = set(f["tags"])
                if path in self.decoys:
                    tags.add("decoy")
                if "\n" in f["printed"] or len(f["printed"]) > 200:
                    tags.add("long-string")
                fields[path] = {**f, "tags": [t for t in TAGS if t in tags]}
        return {
            "version": 1, "about": ABOUT, "tier": "A", **meta, "schema": SCHEMAS[meta["kind"]], "fields": fields,
            "decoys": {p: self.decoys[p] for p in self.leaves if p in self.decoys},
            "absent": [p for p in self.leaves if p not in self.fields], "retired": [],
        }


def date_tags(d: date, style: str) -> tuple[str, ...]:
    return ("exact-token", "ambiguous-date") if style == "slash" and d.day <= 12 else ("exact-token",)


def money_ref(s: Sheet, value: float, x: float, y: float, sym: bool, font: str = F, size: float = 10,
              align: str = "r") -> Ref:
    return s.put(value, [fmt_money(value, sym)], x, y, font, size, align)


def link_decoys(s: Sheet, refs: dict[str, Ref], rules: dict[str, list[str]], labels: dict[str, str]) -> None:
    """Record, for each field that was drawn, the refs its rule names (when they were drawn) as decoys."""
    for path, others in rules.items():
        for other in others:
            if path in s.fields and other in refs:
                s.decoy(path, refs[other], labels.get(other, other))


# --- invoice -----------------------------------------------------------------------------------------------------


def invoice_values(rng: random.Random, p: set[str], layout: str) -> dict:
    slash = layout == "compact"
    show_order = rng.random() < 0.8
    seller = company(rng)
    buyer = company(rng, {seller})
    items = []
    for _ in range(rng.randint(3, 5)):
        qty, unit = rng.randint(1, 12), round(rng.uniform(8, 480), 2)
        items.append((rng.choice(ITEMS), qty, unit, round(qty * unit, 2)))
    subtotal = round(sum(i[3] for i in items), 2)
    discount = -round(subtotal * rng.choice([0.05, 0.1, 0.15]), 2)
    net = round(subtotal + (discount if "discount" in p else 0), 2)
    gst = round(net * 0.1, 2)
    terms = rng.choice([14, 30, 45, 60])
    while True:
        issued = random_date(rng)
        due, order = issued + timedelta(days=terms), issued - timedelta(days=rng.randint(5, 40))
        shown = [issued] + [due] * ("due_date" in p) + [order] * show_order
        if not slash or any(d.day > 12 for d in shown):  # dd/mm/yyyy needs one date that only reads day first
            break
    return {
        "invoice_number": f"{rng.choice(['INV-', 'TX', 'K'])}{rng.randint(20000, 99999)}",
        "invoice_date": issued, "due_date": due, "purchase_order_number": f"PO-{rng.randint(10000, 99999)}",
        "payment_terms_days": terms, "seller.name": seller, "seller.abn": abn(rng), "seller.address": address(rng),
        "buyer.name": buyer, "buyer.address": address(rng), "buyer.phone": phone(rng),
        "currency": rng.choice(CURRENCIES), "payment_method": rng.choice(["bank transfer", "credit card", "cheque", "direct debit"]),
        "subtotal": subtotal, "discount": discount, "gst_rate": 10.0, "gst_amount": gst, "total": round(net + gst, 2),
        "_items": items, "_order": order if show_order else None, "_sym": rng.random() < 0.7,
        "_ship": (person(rng), address(rng)), "_style": {"classic": "long", "split": rng.choice(["short", "iso"]),
                                                         "compact": "slash"}[layout],
    }


INVOICE_DECOYS = {
    "invoice_number": ["purchase_order_number"], "purchase_order_number": ["invoice_number"],
    "invoice_date": ["due_date", "order"], "due_date": ["invoice_date", "order"],
    "subtotal": ["gst_amount", "total"], "gst_amount": ["subtotal", "total"], "total": ["subtotal", "gst_amount"],
    "seller.name": ["buyer.name"], "buyer.name": ["seller.name", "ship.name"],
    "seller.address": ["buyer.address"], "buyer.address": ["seller.address", "ship.address"],
}
INVOICE_TOKENS = {"invoice_number", "purchase_order_number", "seller.abn", "currency", "subtotal", "discount",
                  "gst_rate", "gst_amount", "total"}
INVOICE_DATES = {"invoice_date", "due_date"}
PAYMENT_LABEL = {"bank transfer": "Bank transfer", "credit card": "Credit card", "cheque": "Cheque",
                 "direct debit": "Direct debit"}


def register_invoice(s: Sheet, v: dict, R: dict[str, Ref], labels: dict[str, str], table: set[str] = frozenset()):
    for path, ref in R.items():
        if path in s.present:
            tags = list(date_tags(v[path], v["_style"])) if path in INVOICE_DATES else []
            tags += ["exact-token"] * (path in INVOICE_TOKENS) + ["table-cell"] * (path in table)
            s.field(path, ref, *tags)
    link_decoys(s, R, INVOICE_DECOYS, labels)


def invoice_classic(s: Sheet, v: dict, p: set[str]) -> None:
    sym, ds = v["_sym"], v["_style"]
    R: dict[str, Ref] = {}
    R["seller.name"] = s.put(v["seller.name"], [v["seller.name"]], 48, 744, FB, 16)
    R["seller.address"] = s.put(None, v["seller.address"], 48, 727, F, 9.5, gap=12)
    if "seller.abn" in p:
        R["seller.abn"] = s.pair("ABN:", v["seller.abn"], v["seller.abn"], 48, 700, size=9.5)
    s.text("TAX INVOICE", 564, 744, FB, 20, "r")
    y = 714
    rows = [("Invoice No:", "invoice_number", v["invoice_number"]), ("Invoice Date:", "invoice_date", fmt_date(v["invoice_date"], ds)),
            ("Due Date:", "due_date", fmt_date(v["due_date"], ds)),
            ("Order Date:", "order", fmt_date(v["_order"], ds) if v["_order"] else None),
            ("PO Number:", "purchase_order_number", v["purchase_order_number"]),
            ("Terms:", "payment_terms_days", f"Net {v['payment_terms_days']} days")]
    values = {"order": v["_order"]}
    for label, key, printed in rows:
        if printed is not None and (key in p or key == "order"):
            R[key] = s.pair(label, values.get(key, v.get(key)), printed, 372, y, 462)
            y -= 15
    s.text("Bill To", 48, 640, FB, 10, grey=True)
    R["buyer.name"] = s.put(v["buyer.name"], [v["buyer.name"]], 48, 626, FB, 11)
    R["buyer.address"] = s.put(None, v["buyer.address"], 48, 612, F, 10)
    if "buyer.phone" in p:
        R["buyer.phone"] = s.pair("Phone:", v["buyer.phone"], v["buyer.phone"], 48, 586)
    if "currency" in p:
        R["currency"] = s.pair("Currency:", v["currency"], v["currency"], 372, 640, 462)
    if "payment_method" in p:
        R["payment_method"] = s.pair("Payment method:", v["payment_method"], PAYMENT_LABEL[v["payment_method"]], 372, 625, 462)
    # line items: a ruled table
    widths, top, row_h = [270, 50, 96, 100], 556, 20
    items = v["_items"]
    n = len(items) + 1
    s.c.setStrokeColor(colors.black)
    s.c.rect(48, top - n * row_h, sum(widths), n * row_h)
    for r in range(1, n):
        s.c.line(48, top - r * row_h, 48 + sum(widths), top - r * row_h)
    edge = 48
    for w in widths[:-1]:
        edge += w
        s.c.line(edge, top, edge, top - n * row_h)
    for c, head in enumerate(["Description", "Qty", "Unit price", "Amount"]):
        s.text(head, 54 if c == 0 else 48 + sum(widths[:c + 1]) - 6, top - 14, FB, 10, "l" if c == 0 else "r")
    for r, (desc, qty, unit, amount) in enumerate(items, 1):
        base = top - r * row_h - 14
        s.text(desc, 54, base)
        for c, text in enumerate([str(qty), fmt_money(unit, sym), fmt_money(amount, sym)], 1):
            s.text(text, 48 + sum(widths[:c + 1]) - 6, base, F, 10, "r")
    # totals: a ruled table of Subtotal / Discount / GST / Total rows
    labels = [("Subtotal", "subtotal"), ("Discount", "discount"), ("GST", "gst_amount"), ("Total", "total")]
    labels = [(t, k) for t, k in labels if k in p]
    cw, row_h2 = [110, 56, 90], 20
    tx, ttop = 564 - sum(cw), top - n * row_h - 18
    s.c.rect(tx, ttop - len(labels) * row_h2, sum(cw), len(labels) * row_h2)
    for r in range(1, len(labels)):
        s.c.line(tx, ttop - r * row_h2, tx + sum(cw), ttop - r * row_h2)
    s.c.line(tx + cw[0], ttop, tx + cw[0], ttop - len(labels) * row_h2)
    s.c.line(tx + cw[0] + cw[1], ttop, tx + cw[0] + cw[1], ttop - len(labels) * row_h2)
    for r, (label, key) in enumerate(labels):
        base, bold = ttop - r * row_h2 - 14, FB if key == "total" else F
        s.text(label, tx + 6, base, bold)
        R[key] = money_ref(s, v[key], tx + sum(cw) - 6, base, sym, bold)
        if key == "gst_amount":
            R["gst_rate"] = s.put(v["gst_rate"], ["10%"], tx + cw[0] + 6, base)
    register_invoice(s, v, R, {"invoice_number": "Invoice No", "purchase_order_number": "PO Number",
                               "invoice_date": "Invoice Date", "due_date": "Due Date", "order": "Order Date",
                               "subtotal": "Subtotal", "gst_amount": "GST", "total": "Total",
                               "seller.name": "seller", "buyer.name": "Bill To", "seller.address": "seller",
                               "buyer.address": "Bill To"},
                     {"subtotal", "discount", "gst_rate", "gst_amount", "total"})


def invoice_split(s: Sheet, v: dict, p: set[str]) -> None:
    sym, ds = v["_sym"], v["_style"]
    R: dict[str, Ref] = {}
    R["seller.name"] = s.put(v["seller.name"], [v["seller.name"]], 48, 744, FB, 15)
    R["seller.address"] = s.put(None, v["seller.address"], 48, 728, F, 9, gap=11)
    if "seller.abn" in p:
        R["seller.abn"] = s.pair("ABN", v["seller.abn"], v["seller.abn"], 48, 700, size=9)
    s.text("INVOICE", 564, 744, F, 24, "r", grey=True)
    y = 716
    rows = [("Invoice #", "invoice_number", v["invoice_number"]), ("Issued", "invoice_date", fmt_date(v["invoice_date"], ds)),
            ("Due", "due_date", fmt_date(v["due_date"], ds)),
            ("Ordered", "order", fmt_date(v["_order"], ds) if v["_order"] else None),
            ("PO ref", "purchase_order_number", v["purchase_order_number"]),
            ("Terms", "payment_terms_days", f"{v['payment_terms_days']} days")]
    for label, key, printed in rows:
        if printed is not None and (key in p or key == "order"):
            s.text(label, 380, y, F, 9, grey=True)
            R[key] = s.put(v["_order"] if key == "order" else v.get(key), [printed], 564, y, FB, 9, "r")
            y -= 14
    for x, title in ((48, "BILL TO"), (324, "SHIP TO")):
        s.c.rect(x, 520, 240, 92)
        s.text(title, x + 8, 600, F, 8, grey=True)
    R["buyer.name"] = s.put(v["buyer.name"], [v["buyer.name"]], 56, 586, FB, 10)
    R["buyer.address"] = s.put(None, v["buyer.address"], 56, 572, F, 9, gap=11)
    if "buyer.phone" in p:
        R["buyer.phone"] = s.pair("Tel", v["buyer.phone"], v["buyer.phone"], 56, 540, size=9)
    ship_name, ship_addr = v["_ship"]
    R["ship.name"] = s.put(ship_name, [ship_name], 332, 586, FB, 10)
    R["ship.address"] = s.put(None, ship_addr, 332, 572, F, 9, gap=11)
    top, items = 490, v["_items"]
    s.c.setFillColor(colors.Color(0.9, 0.9, 0.9))
    s.c.rect(48, top - 20, 516, 20, stroke=0, fill=1)
    s.c.setFillColor(colors.black)
    xs = [54, 380, 470, 558]
    for text, x, align in zip(["Item", "Qty", "Price", "Total"], xs, "lrrr"):
        s.text(text, x, top - 14, FB, 9, align)
    for r, (desc, qty, unit, amount) in enumerate(items, 1):
        base = top - 20 - r * 18 + 4
        s.text(desc, xs[0], base, F, 9)
        s.text(str(qty), xs[1], base, F, 9, "r")
        s.text(fmt_money(unit, sym), xs[2], base, F, 9, "r")
        s.text(fmt_money(amount, sym), xs[3], base, F, 9, "r")
        s.c.line(48, base - 5, 564, base - 5)
    y = top - 20 - len(items) * 18 - 26
    if "payment_method" in p:
        R["payment_method"] = s.pair("Pay by:", v["payment_method"], PAYMENT_LABEL[v["payment_method"]], 48, y, size=9)
    if "currency" in p:
        s.text("All amounts in", 48, y - 14, F, 9, grey=True)
        R["currency"] = s.put(v["currency"], [v["currency"]], 48 + stringWidth("All amounts in", F, 9) + 5, y - 14, F, 9)
    for key, label in (("subtotal", "Subtotal"), ("discount", "Discount"), ("gst_amount", "GST"), ("total", "Total")):
        if key not in p:
            continue
        bold = FB if key == "total" else F
        if key == "total":
            s.c.line(388, y + 12, 564, y + 12)
        s.text(label, 388, y, bold, 10)
        if key == "gst_amount":
            R["gst_rate"] = s.put(v["gst_rate"], ["10%"], 440, y, F, 10)
        R[key] = money_ref(s, v[key], 564, y, sym, bold)
        y -= 16
    register_invoice(s, v, R, {"invoice_number": "Invoice #", "purchase_order_number": "PO ref", "invoice_date": "Issued",
                               "due_date": "Due", "order": "Ordered", "subtotal": "Subtotal", "gst_amount": "GST",
                               "total": "Total", "seller.name": "seller", "buyer.name": "BILL TO",
                               "ship.name": "SHIP TO", "seller.address": "seller", "buyer.address": "BILL TO",
                               "ship.address": "SHIP TO"})


def invoice_compact(s: Sheet, v: dict, p: set[str]) -> None:
    sym, ds = v["_sym"], v["_style"]
    R: dict[str, Ref] = {}
    s.text("Invoice", 48, 744, FB, 14)
    addr = lambda lines: [", ".join(lines)]
    cells = [  # (label, key, value, printed, span); a cell is skipped when its field is absent
        ("Invoice number", "invoice_number", v["invoice_number"], v["invoice_number"], 1),
        ("Invoice date", "invoice_date", v["invoice_date"], fmt_date(v["invoice_date"], ds), 1),
        ("Due date", "due_date", v["due_date"], fmt_date(v["due_date"], ds), 1),
        ("Order date", "order", v["_order"], fmt_date(v["_order"], ds) if v["_order"] else "", 1),
        ("PO number", "purchase_order_number", v["purchase_order_number"], v["purchase_order_number"], 1),
        ("Payment terms", "payment_terms_days", v["payment_terms_days"], f"{v['payment_terms_days']} days", 1),
        ("Currency", "currency", v["currency"], v["currency"], 1),
        ("Payment method", "payment_method", v["payment_method"], PAYMENT_LABEL[v["payment_method"]], 1),
        ("Seller", "seller.name", v["seller.name"], v["seller.name"], 2),
        ("Seller ABN", "seller.abn", v["seller.abn"], v["seller.abn"], 1),
        ("Seller address", "seller.address", None, addr(v["seller.address"])[0], 3),
        ("Buyer", "buyer.name", v["buyer.name"], v["buyer.name"], 2),
        ("Buyer phone", "buyer.phone", v["buyer.phone"], v["buyer.phone"], 1),
        ("Buyer address", "buyer.address", None, addr(v["buyer.address"])[0], 3),
        ("Subtotal", "subtotal", v["subtotal"], fmt_money(v["subtotal"], sym), 1),
        ("Discount", "discount", v["discount"], fmt_money(v["discount"], sym), 1),
        ("GST rate", "gst_rate", v["gst_rate"], "10%", 1),
        ("GST amount", "gst_amount", v["gst_amount"], fmt_money(v["gst_amount"], sym), 1),
        ("Total due", "total", v["total"], fmt_money(v["total"], sym), 1),
    ]
    col, top, cw, ch = 0, 724, 172, 36
    for label, key, value, printed, span in cells:
        if not (key in p or (key == "order" and v["_order"])):
            continue
        if col + span > 3:
            col, top = 0, top - ch - 4
        x = 48 + col * cw
        s.c.rect(x, top - ch, cw * span - 4, ch)
        s.text(label, x + 4, top - 10, F, 6.5, grey=True)
        R[key] = s.put(value, [printed], x + 4, top - 26, FB if key == "total" else F, 10.5)
        col += span
    y = top - ch - 28
    s.text("Items", 48, y, FB, 9)
    for desc, qty, unit, amount in v["_items"]:
        y -= 13
        s.text(f"{qty} x {desc} at {fmt_money(unit, sym)} = {fmt_money(amount, sym)}", 48, y, F, 9)
    register_invoice(s, v, R, {"invoice_number": "Invoice number", "purchase_order_number": "PO number",
                               "invoice_date": "Invoice date", "due_date": "Due date", "order": "Order date",
                               "subtotal": "Subtotal", "gst_amount": "GST amount", "total": "Total due",
                               "seller.name": "Seller", "buyer.name": "Buyer", "seller.address": "Seller address",
                               "buyer.address": "Buyer address"})


# --- purchase order -------------------------------------------------------------------------------------------------


def po_values(rng: random.Random, p: set[str], layout: str) -> dict:
    supplier = company(rng)
    buyer = company(rng, {supplier})
    items = []
    for _ in range(rng.randint(3, 5)):
        qty, unit = rng.randint(2, 40), round(rng.uniform(5, 300), 2)
        items.append((f"{rng.choice('ABCDEFGH')}{rng.randint(100, 999)}", rng.choice(ITEMS), qty, unit, round(qty * unit, 2)))
    subtotal = round(sum(i[4] for i in items), 2)
    gst = round(subtotal * 0.1, 2)
    style = pick_style(rng)
    while True:
        ordered, deliver = random_date(rng), rng.randint(7, 45)
        quote = ordered - timedelta(days=rng.randint(6, 30))
        if reads_day_first(style, [ordered, ordered + timedelta(days=deliver), quote]):
            break
    return {
        "po_number": f"PO-{rng.randint(100000, 999999)}", "requisition_number": f"REQ-{rng.randint(1000, 9999)}",
        "order_date": ordered, "delivery_date": ordered + timedelta(days=deliver),
        "buyer.name": buyer, "buyer.address": address(rng), "supplier.name": supplier, "supplier.abn": abn(rng),
        "supplier.address": address(rng), "shipping_method": rng.choice(["road", "air", "sea", "courier"]),
        "payment_terms_days": rng.choice([14, 30, 45]), "currency": rng.choice(CURRENCIES), "gst_amount": gst,
        "total_amount": round(subtotal + gst, 2), "is_urgent": rng.random() < 0.4,
        "accepts_partial_delivery": rng.random() < 0.5, "approved_by": person(rng), "_items": items,
        "_subtotal": subtotal, "_quote": quote,
        "_style": style,
    }


def purchase_order(s: Sheet, v: dict, p: set[str]) -> None:
    ds = v["_style"]
    R: dict[str, Ref] = {}
    s.text("PURCHASE ORDER", 48, 744, FB, 20)
    ship = {"road": "Road freight", "air": "Air freight", "sea": "Sea freight", "courier": "Courier"}
    y = 712
    rows = [("PO number", "po_number", v["po_number"]), ("Order date", "order_date", fmt_date(v["order_date"], ds)),
            ("Deliver by", "delivery_date", fmt_date(v["delivery_date"], ds)),
            ("Quote date", "quote", fmt_date(v["_quote"], ds)),
            ("Requisition", "requisition_number", v["requisition_number"]),
            ("Ship via", "shipping_method", ship[v["shipping_method"]]),
            ("Terms", "payment_terms_days", f"{v['payment_terms_days']} days net"),
            ("Currency", "currency", v["currency"])]
    for label, key, printed in rows:
        if key in p or key == "quote":
            R[key] = s.pair(label + ":", v["_quote"] if key == "quote" else v[key], printed, 48, y, 130)
            y -= 16
    s.text("BUYER", 330, 712, F, 8, grey=True)
    R["buyer.name"] = s.put(v["buyer.name"], [v["buyer.name"]], 330, 699, FB, 10)
    R["buyer.address"] = s.put(None, v["buyer.address"], 330, 686, F, 9.5)
    s.text("SUPPLIER", 330, 650, F, 8, grey=True)
    R["supplier.name"] = s.put(v["supplier.name"], [v["supplier.name"]], 330, 637, FB, 10)
    R["supplier.address"] = s.put(None, v["supplier.address"], 330, 624, F, 9.5)
    if "supplier.abn" in p:
        R["supplier.abn"] = s.pair("ABN", v["supplier.abn"], v["supplier.abn"], 330, 598, size=9.5)
    x, boxes_y = 48, 540
    for key, label in (("is_urgent", "Urgent order"), ("accepts_partial_delivery", "Partial delivery accepted")):
        if key in p:
            R[key], end = s.choice(v[key], label, v[key], x, boxes_y)
            x = end + 30
    top, widths, items, row_h = 515, [60, 230, 50, 80, 96], v["_items"], 20
    n = len(items) + 1
    s.c.rect(48, top - n * row_h, sum(widths), n * row_h)
    for r in range(1, n):
        s.c.line(48, top - r * row_h, 48 + sum(widths), top - r * row_h)
    edge = 48
    for w in widths[:-1]:
        edge += w
        s.c.line(edge, top, edge, top - n * row_h)
    ends = [48 + sum(widths[:c + 1]) - 6 for c in range(5)]
    for c, head in enumerate(["Code", "Description", "Qty", "Unit price", "Amount"]):
        s.text(head, (54, 114)[c] if c < 2 else ends[c], top - 14, FB, 10, "l" if c < 2 else "r")
    for r, (code, desc, qty, unit, amount) in enumerate(items, 1):
        base = top - r * row_h - 14
        s.text(code, 54, base)
        s.text(desc, 114, base)
        for c, text in zip((2, 3, 4), [str(qty), fmt_money(unit), fmt_money(amount)]):
            s.text(text, ends[c], base, F, 10, "r")
    tx, ttop, cw = 564 - 196, top - n * row_h - 18, [100, 96]
    rows = [("Subtotal", "subtotal", v["_subtotal"]), ("GST", "gst_amount", v["gst_amount"]),
            ("Total", "total_amount", v["total_amount"])]
    s.c.rect(tx, ttop - 3 * row_h, sum(cw), 3 * row_h)
    for r in range(1, 3):
        s.c.line(tx, ttop - r * row_h, tx + sum(cw), ttop - r * row_h)
    s.c.line(tx + cw[0], ttop, tx + cw[0], ttop - 3 * row_h)
    for r, (label, key, value) in enumerate(rows):
        base = ttop - r * row_h - 14
        s.text(label, tx + 6, base, FB if key == "total_amount" else F)
        R[key] = money_ref(s, value, tx + sum(cw) - 6, base, True)
    if "approved_by" in p:
        R["approved_by"] = s.pair("Approved by:", v["approved_by"], v["approved_by"], 48, ttop - 100)
    tokens = {"po_number", "requisition_number", "order_date", "delivery_date", "supplier.abn", "currency",
              "gst_amount", "total_amount"}
    for path, ref in R.items():
        if path in p:
            tags = ["exact-token"] * (path in tokens) + ["table-cell"] * (path in {"gst_amount", "total_amount"})
            tags += date_tags(v[path], ds) if isinstance(v.get(path), date) else ()
            tags += ["checkbox"] * (path in {"is_urgent", "accepts_partial_delivery"})
            s.field(path, ref, *tags)
    link_decoys(s, R, {
        "order_date": ["delivery_date", "quote"], "delivery_date": ["order_date", "quote"],
        "po_number": ["requisition_number"], "requisition_number": ["po_number"],
        "gst_amount": ["subtotal", "total_amount"], "total_amount": ["subtotal", "gst_amount"],
        "buyer.name": ["supplier.name"], "supplier.name": ["buyer.name"],
        "buyer.address": ["supplier.address"], "supplier.address": ["buyer.address"],
    }, {"delivery_date": "Deliver by", "order_date": "Order date", "quote": "Quote date", "po_number": "PO number",
        "requisition_number": "Requisition", "subtotal": "Subtotal", "gst_amount": "GST", "total_amount": "Total",
        "buyer.name": "BUYER", "supplier.name": "SUPPLIER", "buyer.address": "BUYER", "supplier.address": "SUPPLIER"})


# --- registration form ---------------------------------------------------------------------------------------------


def form_values(rng: random.Random, p: set[str], layout: str) -> dict:
    name = person(rng)
    style = pick_style(rng)
    while True:
        start = random_date(rng, date(2026, 1, 1), 300)
        born = date(rng.randint(1950, 2006), rng.randint(1, 12), rng.randint(1, 28))
        signed = start - timedelta(days=rng.randint(3, 40))
        if reads_day_first(style, [start, born, signed]):
            break
    return {
        "applicant.full_name": name, "applicant.date_of_birth": born,
        "applicant.email": f"{name.lower().replace(' ', '.')}@mail-{rng.choice(['kestrel', 'wattle', 'larkin'])}.example",
        "applicant.phone": phone(rng), "applicant.address": address(rng), "membership_number": f"MBR-{rng.randint(100000, 999999)}",
        "membership_type": rng.choice(MEMBERSHIP_TYPES), "start_date": start, "is_existing_member": rng.random() < 0.5,
        "receive_newsletter": rng.random() < 0.6, "has_medical_conditions": rng.random() < 0.3,
        "accepts_terms": rng.random() < 0.85, "preferred_contact": rng.choice(CONTACTS),
        "payment_frequency": rng.choice(FREQUENCIES), "emergency_contact.name": person(rng),
        "emergency_contact.phone": phone(rng), "_signed": signed,
        "_style": style,
    }


def registration_form(s: Sheet, v: dict, p: set[str]) -> None:
    ds = v["_style"]
    R: dict[str, Ref] = {}
    s.text("Membership Registration", 48, 744, FB, 18)
    y = 706

    def line(label: str, key: str, printed: str | list[str], value: object = None, tags: tuple = ()) -> None:
        nonlocal y
        if key not in p:
            return
        s.text(label, 48, y, F, 9, grey=True)
        lines = printed if isinstance(printed, list) else [printed]
        R[key] = s.put(v[key] if value is None else value, lines, 200, y)
        y -= 26 + 12 * (len(lines) - 1)

    def options(label: str, key: str, opts: list[tuple[object, str]]) -> None:
        nonlocal y
        if key not in p:
            return
        s.text(label, 48, y, F, 9, grey=True)
        x = 200
        for option, text in opts:
            ref, x = s.choice(option, text, option == v[key], x, y)
            x += 16
            if option == v[key]:
                R[key] = ref
        y -= 26

    line("Full name", "applicant.full_name", v["applicant.full_name"])
    line("Date of birth", "applicant.date_of_birth", fmt_date(v["applicant.date_of_birth"], ds))
    line("Email", "applicant.email", v["applicant.email"])
    line("Phone", "applicant.phone", v["applicant.phone"])
    line("Home address", "applicant.address", v["applicant.address"], value=", ".join(v["applicant.address"]))
    line("Membership number", "membership_number", v["membership_number"])
    options("Membership type", "membership_type", [(m, m.capitalize()) for m in MEMBERSHIP_TYPES])
    line("Start date", "start_date", fmt_date(v["start_date"], ds))
    for label, key in (("Already a member?", "is_existing_member"), ("Send me the newsletter?", "receive_newsletter"),
                       ("Any medical conditions?", "has_medical_conditions"),
                       ("I accept the terms and conditions", "accepts_terms")):
        options(label, key, [(True, "Yes"), (False, "No")])
    options("Preferred contact", "preferred_contact", [(c, c.capitalize()) for c in CONTACTS])
    options("Pay fee", "payment_frequency", [(f, f.capitalize()) for f in FREQUENCIES])
    line("Emergency contact", "emergency_contact.name", v["emergency_contact.name"])
    line("Emergency phone", "emergency_contact.phone", v["emergency_contact.phone"])
    s.text("Date signed", 48, y, F, 9, grey=True)
    R["signed"] = s.put(v["_signed"].isoformat(), [fmt_date(v["_signed"], ds)], 200, y)
    assert y > 50
    checks = {"is_existing_member", "receive_newsletter", "has_medical_conditions", "accepts_terms", "membership_type",
              "preferred_contact", "payment_frequency"}
    for path, ref in R.items():
        if path in p:
            tags = ["checkbox"] * (path in checks)
            tags += ["exact-token"] * (path == "membership_number")
            tags += date_tags(v[path], ds) if isinstance(v.get(path), date) else ()
            s.field(path, ref, *tags)
    link_decoys(s, R, {
        "applicant.date_of_birth": ["start_date", "signed"], "start_date": ["applicant.date_of_birth", "signed"],
        "applicant.full_name": ["emergency_contact.name"], "emergency_contact.name": ["applicant.full_name"],
        "applicant.phone": ["emergency_contact.phone"], "emergency_contact.phone": ["applicant.phone"],
    }, {"start_date": "Start date", "signed": "Date signed", "applicant.date_of_birth": "Date of birth",
        "emergency_contact.name": "Emergency contact", "applicant.full_name": "Full name",
        "emergency_contact.phone": "Emergency phone", "applicant.phone": "Phone"})


# --- letter ----------------------------------------------------------------------------------------------------------


def letter_values(rng: random.Random, p: set[str], layout: str) -> dict:
    sender = company(rng)
    recipient_company = company(rng, {sender})
    signer = person(rng)
    style = pick_style(rng, ("long", "short", "slash"))
    while True:
        letter_date = random_date(rng)
        wait, ago = rng.randint(7, 28), rng.randint(9, 60)
        if reads_day_first(style, [letter_date, letter_date + timedelta(days=wait), letter_date - timedelta(days=ago)]):
            break
    return {
        "sender.name": sender, "sender.address": address(rng), "sender.phone": phone(rng),
        "sender.email": f"accounts@{slug(sender)}.example", "recipient.name": recipient_company,
        "recipient.address": address(rng), "letter_date": letter_date,
        "reference_number": f"{rng.choice(['REF', 'ACC', 'CR'])}/{rng.randint(1000, 9999)}",
        "subject": rng.choice(SUBJECTS), "amount_outstanding": round(rng.uniform(900, 48000), 2),
        "response_deadline": letter_date + timedelta(days=wait), "enclosure_count": rng.randint(1, 4),
        "signatory_name": signer, "signatory_title": rng.choice(TITLES), "_meeting": letter_date - timedelta(days=ago),
        "_salute": rng.choice(FIRST), "_style": style,
    }


def letter_doc(s: Sheet, v: dict, p: set[str]) -> None:
    ds = v["_style"]
    R: dict[str, Ref] = {}
    R["sender.name"] = s.put(v["sender.name"], [v["sender.name"]], 564, 744, FB, 13, "r")
    R["sender.address"] = s.put(None, v["sender.address"], 564, 728, F, 9.5, "r")
    y = 704
    for key, label in (("sender.phone", "Tel"), ("sender.email", "Email")):
        if key in p:
            R[key] = s.pair(f"{label}:", v[key], v[key], 480 if key == "sender.phone" else 300, y, 564, 9.5, align="r")
            y -= 13
    R["letter_date"] = s.put(v["letter_date"].isoformat(), [fmt_date(v["letter_date"], ds)], 48, 640)
    if "reference_number" in p:
        R["reference_number"] = s.pair("Our ref:", v["reference_number"], v["reference_number"], 48, 625)
    R["recipient.name"] = s.put(v["recipient.name"], [v["recipient.name"]], 48, 590, FB)
    R["recipient.address"] = s.put(None, v["recipient.address"], 48, 577)
    s.text("Dear Sir or Madam,", 48, 535)
    subject_lines = simpleSplit(v["subject"], FB, 11, 430)
    s.text("Subject:", 48, 510, FB, 11)
    R["subject"] = s.put(None, subject_lines, 110, 510, FB, 11, gap=14, joiner=" ")
    y = 510 - 14 * len(subject_lines) - 14
    body: list = [("_meeting", ["Thank you for meeting with us on ", (v["_meeting"], fmt_date(v["_meeting"], ds)),
                                 " to discuss the account."])]
    body += ["We value your business and want to keep our working relationship strong."]
    if "amount_outstanding" in p:
        body += [("amount_outstanding", ["Our records show a balance of ",
                                         (v["amount_outstanding"], fmt_money(v["amount_outstanding"])),
                                         " is still owed on the account."])]
    body += ["Please check your records against the statement we sent, and tell us about any difference."]
    if "response_deadline" in p:
        body += [("response_deadline", ["We would be grateful for your reply by ",
                                        (v["response_deadline"], fmt_date(v["response_deadline"], ds)),
                                        " so that we can plan the next steps."])]
    body += ["If it is easier, you are welcome to call me to talk it through."]
    for item in body:
        if isinstance(item, str):
            s.text(item, 48, y)
        else:
            R[item[0]] = s.sentence(item[1], 48, y)[0]
        y -= 20
    y -= 6
    s.text("Yours faithfully,", 48, y)
    R["signatory_name"] = s.put(v["signatory_name"], [v["signatory_name"]], 48, y - 50, FB)
    R["signatory_title"] = s.put(v["signatory_title"], [v["signatory_title"]], 48, y - 64)
    if "enclosure_count" in p:
        R["enclosure_count"] = s.pair("Enclosures:", v["enclosure_count"], str(v["enclosure_count"]), 48, y - 90)
    assert y - 90 > 50
    tokens = {"letter_date", "reference_number", "amount_outstanding", "response_deadline"}
    for path, ref in R.items():
        if path in p:
            s.field(path, ref, *("exact-token",) * (path in tokens),
                    *(date_tags(v[path], ds) if isinstance(v.get(path), date) else ()))
    link_decoys(s, R, {
        "letter_date": ["_meeting", "response_deadline"], "response_deadline": ["letter_date", "_meeting"],
        "sender.name": ["recipient.name"], "recipient.name": ["sender.name"],
        "sender.address": ["recipient.address"], "recipient.address": ["sender.address"],
        "signatory_name": ["recipient.name"],
    }, {"_meeting": "meeting on", "response_deadline": "reply by", "letter_date": "date of letter",
        "sender.name": "sender", "recipient.name": "addressee", "sender.address": "sender",
        "recipient.address": "addressee"})


# --- contract --------------------------------------------------------------------------------------------------------


def contract_values(rng: random.Random, p: set[str], layout: str) -> dict:
    provider = company(rng)
    client = company(rng, {provider})
    style = pick_style(rng)
    term = rng.choice([12, 18, 24, 36])
    while True:
        effective = random_date(rng, date(2025, 9, 1), 400)
        signing = effective - timedelta(days=rng.randint(4, 30))
        if reads_day_first(style, [effective, signing, add_months(effective, term)]):
            break
    value = round(rng.uniform(20, 480) * 1000, 2)
    return {
        "contract_number": f"SA-{rng.randint(2025, 2026)}-{rng.randint(100, 999)}", "provider.name": provider,
        "provider.abn": abn(rng), "provider.address": address(rng), "client.name": client, "client.abn": abn(rng),
        "client.signatory": person(rng), "effective_date": effective, "signing_date": signing,
        "term_months": term, "notice_period_days": rng.choice([14, 30, 60, 90]), "auto_renewal": rng.random() < 0.6,
        "governing_law": rng.choice(LAWS), "contract_value": value, "currency": rng.choice(["AUD", "NZD"]),
        "payment_frequency": rng.choice(["monthly", "quarterly", "annual"]), "scope_of_services": rng.choice(SCOPES),
        "_style": style, "_cap": round(value * 2, 2), "_renewal": rng.choice([3, 6, 12]),
    }


def contract(s: Sheet, v: dict, p: set[str]) -> None:
    ds = v["_style"]
    R: dict[str, Ref] = {}
    dtext = lambda key: (v[key].isoformat(), fmt_date(v[key], ds))
    s.text("SERVICES AGREEMENT", 48, 744, FB, 18)
    if "contract_number" in p:
        R["contract_number"] = s.pair("Agreement no:", v["contract_number"], v["contract_number"], 48, 724)
    y = 696

    def head(text: str) -> None:
        nonlocal y
        s.text(text, 48, y, FB, 11)
        y -= 16

    def say(parts: list, gap: float = 16) -> list[Ref]:
        nonlocal y
        refs = s.sentence(parts, 48, y)
        y -= gap
        return refs

    head("1. Parties")
    provider = ["This agreement is made between ", (v["provider.name"], v["provider.name"])]
    if "provider.abn" in p:
        provider += [" (ABN ", (v["provider.abn"], v["provider.abn"]), ")"]
    refs = say(provider + [" (the Provider)"])
    R["provider.name"], R["provider.abn"] = refs[0], (refs[1] if "provider.abn" in p else None)
    client = ["and ", (v["client.name"], v["client.name"])]
    if "client.abn" in p:
        client += [" (ABN ", (v["client.abn"], v["client.abn"]), ")"]
    addr = ", ".join(v["provider.address"])
    R["provider.address"] = say(["The Provider's address is ", (addr, addr), "."])[0]
    refs = say(client + [" (the Client)."], 22)
    R["client.name"], R["client.abn"] = refs[0], (refs[1] if "client.abn" in p else None)
    head("2. Term")
    (R["effective_date"], *rest) = say(["The agreement starts on ", dtext("effective_date"),
                                        " and runs for an initial term" + ("" if "term_months" in p else ".")]
                                       + ([" of ", (v["term_months"], f"{v['term_months']} months"), "."] if "term_months" in p else []),
                                       16 if "term_months" in p else 22)
    if rest:
        R["term_months"] = rest[0]
        expiry = add_months(v["effective_date"], v["term_months"])
        R["expiry"] = say(["The initial term ends on ", (expiry.isoformat(), fmt_date(expiry, ds)), "."])[0]
    if "auto_renewal" in p:
        parts: list = ["Automatic renewal when the term ends: ", (v["auto_renewal"], "Yes" if v["auto_renewal"] else "No")]
        R["auto_renewal"] = say(parts)[0]
        if v["auto_renewal"]:
            R["renewal"] = say(["Each renewal term is ", (v["_renewal"], f"{v['_renewal']} months"), "."])[0]
    y -= 6
    if "notice_period_days" in p:
        head("3. Notice")
        R["notice_period_days"] = say(["Either party may end this agreement by giving ",
                                       (v["notice_period_days"], f"{v['notice_period_days']} days"),
                                       " written notice."], 22)[0]
    head("4. Scope of services")
    lines = simpleSplit(v["scope_of_services"], F, 10, 500)
    R["scope_of_services"] = s.put(None, lines, 48, y, F, 10, gap=13, joiner=" ")
    y -= 13 * len(lines) + 12
    head("5. Fees")
    refs = say(["The total contract value is ", (v["contract_value"], fmt_money(v["contract_value"])), " in ",
                (v["currency"], v["currency"]), "."])
    R["contract_value"], R["currency"] = refs
    per = round(v["contract_value"] / 7, 2)  # an invoice amount that matches no other figure
    R["instalment"] = say(["Each invoice is for ", (per, fmt_money(per)), "."])[0]
    if "payment_frequency" in p:
        R["payment_frequency"] = say(["The Provider invoices the Client ", (v["payment_frequency"], v["payment_frequency"]),
                                      "."])[0]
    R["cap"] = say(["The Provider's liability is capped at ", (v["_cap"], fmt_money(v["_cap"])), "."], 22)[0]
    head("6. Governing law")
    R["governing_law"] = say(["This agreement is governed by the law of ", (v["governing_law"], v["governing_law"]),
                              "."], 26)[0]
    R["signing_date"] = say(["Signed on ", dtext("signing_date"), "."])[0]
    R["client.signatory"] = say(["Signed for the Client by ", (v["client.signatory"], v["client.signatory"]), "."])[0]
    assert y > 50
    tokens = {"contract_number", "provider.abn", "client.abn", "effective_date", "signing_date", "contract_value",
              "currency"}
    for path, ref in R.items():
        if path in p and ref is not None:
            s.field(path, ref, *("exact-token",) * (path in tokens),
                    *(date_tags(v[path], ds) if isinstance(v.get(path), date) else ()))
    link_decoys(s, R, {
        "effective_date": ["signing_date", "expiry"], "signing_date": ["effective_date", "expiry"],
        "contract_value": ["instalment", "cap"], "term_months": ["renewal"],
        "provider.name": ["client.name"], "client.name": ["provider.name"],
        "notice_period_days": ["renewal"],
    }, {"effective_date": "starts on", "signing_date": "Signed on", "expiry": "initial term ends on",
        "instalment": "Each invoice is for", "cap": "liability is capped at", "renewal": "Each renewal term is",
        "provider.name": "Provider", "client.name": "Client"})


# --- annual report cover ---------------------------------------------------------------------------------------------


def cover_values(rng: random.Random, p: set[str], layout: str) -> dict:
    entity = company(rng)
    year_end = date(rng.choice([2025, 2026]), rng.choice([3, 6, 9, 12]), 28)
    return {
        "entity_name": entity, "trading_name": f"{rng.choice(COMPANY_A)} {rng.choice(COMPANY_B)}",
        "report_title": f"Annual Report {year_end.year}", "financial_year_end": year_end,
        "publication_date": year_end + timedelta(days=rng.randint(40, 110)),
        "registration_number": f"{rng.randint(100, 999)} {rng.randint(100, 999)} {rng.randint(100, 999)}",
        "registered_office": address(rng), "auditor_name": rng.choice(AUDITORS), "auditor_opinion": rng.choice(OPINIONS),
        "chair_name": person(rng), "ceo_name": person(rng), "employee_count": rng.randint(80, 9800),
        "reporting_currency": rng.choice(["AUD", "NZD", "USD"]), "is_listed": rng.random() < 0.5,
        "website": f"www.{slug(entity)}.example", "_prior": add_months(year_end, -12), "_style": pick_style(rng),
    }


def annual_report_cover(s: Sheet, v: dict, p: set[str]) -> None:
    ds = v["_style"]
    R: dict[str, Ref] = {}
    s.text("ANNUAL REPORT", 306, 700, F, 11, "c", grey=True)
    R["entity_name"] = s.put(v["entity_name"], [v["entity_name"]], 306, 640, FB, 24, "c")
    y = 618
    if "trading_name" in p:
        s.text("trading as", 306, y, F, 9, "c", grey=True)
        R["trading_name"] = s.put(v["trading_name"], [v["trading_name"]], 306, y - 15, F, 13, "c")
    R["report_title"] = s.put(v["report_title"], [v["report_title"]], 306, 540, FB, 20, "c")
    (R["financial_year_end"],) = s.sentence(["For the financial year ended ", (v["financial_year_end"].isoformat(),
                                             fmt_date(v["financial_year_end"], ds))], 306, 510, center=True)
    (R["prior"],) = s.sentence(["Comparative figures: year ended ", (v["_prior"].isoformat(), fmt_date(v["_prior"], ds))],
                               306, 494, F, 9, center=True)
    if "publication_date" in p:
        (R["publication_date"],) = s.sentence(["Published ", (v["publication_date"].isoformat(),
                                               fmt_date(v["publication_date"], ds))], 306, 478, F, 9, center=True)
    y = 380
    R["registration_number"] = s.pair("ACN", v["registration_number"], v["registration_number"], 72, y)
    s.text("Registered office", 72, y - 22, F, 9, grey=True)
    R["registered_office"] = s.put(None, v["registered_office"], 72, y - 36)
    y -= 66
    s.text("Auditor", 72, y, F, 9, grey=True)
    R["auditor_name"] = s.put(v["auditor_name"], [v["auditor_name"]], 150, y)
    y -= 16
    if "auditor_opinion" in p:
        s.text("Audit opinion", 72, y, F, 9, grey=True)
        R["auditor_opinion"] = s.put(v["auditor_opinion"], [v["auditor_opinion"].capitalize()], 150, y)
        y -= 16
    for key, label in (("chair_name", "Chair"), ("ceo_name", "Chief Executive Officer")):
        if key in p:
            s.text(label, 72, y, F, 9, grey=True)
            R[key] = s.put(v[key], [v[key]], 190, y)
            y -= 16
    if "employee_count" in p:
        s.text("Employees", 72, y, F, 9, grey=True)
        R["employee_count"] = s.put(v["employee_count"], [f"{v['employee_count']:,}"], 150, y)
        y -= 16
    s.text("All figures in", 72, y, F, 9, grey=True)
    R["reporting_currency"] = s.put(v["reporting_currency"], [v["reporting_currency"]], 150, y)
    y -= 20
    s.text("Listed entity", 72, y, F, 9, grey=True)
    x = 150
    for answer, text in ((True, "Yes"), (False, "No")):
        ref, x = s.choice(answer, text, answer == v["is_listed"], x, y)
        x += 16
        if answer == v["is_listed"]:
            R["is_listed"] = ref
    if "website" in p:
        R["website"] = s.put(v["website"], [v["website"]], 306, 120, F, 11, "c")
    tokens = {"financial_year_end", "publication_date", "registration_number", "reporting_currency"}
    for path, ref in R.items():
        if path in p:
            tags = ["exact-token"] * (path in tokens) + ["checkbox"] * (path == "is_listed")
            s.field(path, ref, *tags, *(date_tags(v[path], ds) if isinstance(v.get(path), date) else ()))
    link_decoys(s, R, {
        "financial_year_end": ["publication_date", "prior"], "publication_date": ["financial_year_end", "prior"],
        "chair_name": ["ceo_name"], "ceo_name": ["chair_name"], "entity_name": ["trading_name", "auditor_name"],
        "auditor_name": ["entity_name"],
    }, {"publication_date": "Published", "financial_year_end": "financial year ended", "prior": "year ended",
        "chair_name": "Chair", "ceo_name": "Chief Executive Officer", "trading_name": "trading as",
        "auditor_name": "Auditor", "entity_name": "ANNUAL REPORT"})


# --- documents -------------------------------------------------------------------------------------------------------

Builder = Callable[[Sheet, dict, set[str]], None]
# kind, layout, values, builder, seeds, base for the seed
LAYOUTS: list[tuple[str, str, Callable, Builder, int, int]] = [
    ("invoice", "classic", invoice_values, invoice_classic, 10, 1000),
    ("invoice", "split", invoice_values, invoice_split, 10, 2000),
    ("invoice", "compact", invoice_values, invoice_compact, 10, 3000),
    ("purchase_order", "standard", po_values, purchase_order, 10, 4000),
    ("registration_form", "standard", form_values, registration_form, 10, 5000),
    ("letter", "standard", letter_values, letter_doc, 10, 6000),
    ("contract", "standard", contract_values, contract, 10, 7000),
    ("annual_report_cover", "standard", cover_values, annual_report_cover, 10, 8000),
]


def stem(kind: str, layout: str, seed: int) -> str:
    return f"invoice_{layout}_s{seed}" if kind == "invoice" else f"{kind}_s{seed}"


def build_document(kind: str, layout: str, seed: int, pdf_dir: Path) -> dict:
    """Draw one document into pdf_dir and return its golden dict. The same seed always gives the same bytes."""
    _, _, make_values, build, _, base = next(l for l in LAYOUTS if l[:2] == (kind, layout))
    rng = random.Random(base + seed)
    present = {path for path in leaves(SCHEMAS[kind]) if rng.random() >= ABSENT_P[kind].get(path, 0.0)}
    values = make_values(rng, present, layout)
    name = stem(kind, layout, seed)
    sheet = Sheet(pdf_dir / f"{name}.pdf", SCHEMAS[kind], present)
    build(sheet, values, present)
    return sheet.finish({"doc": f"{name}.pdf", "kind": kind, "layout": layout, "seed": seed})


def fix_stamps(path: Path) -> None:
    """Overwrite what PIL and pdfium stamp from the clock (dates, the trailer /ID) with fixed text of the same
    length, so the xref offsets stay valid and the same build gives the same bytes."""
    def date_(m: re.Match) -> bytes:
        return b"D:20260101000000" + (b"Z" if m[0].endswith(b"Z") else b"+00'00'")

    data = re.sub(rb"D:\d{14}(?:Z|[+-]\d\d'\d\d')", date_, path.read_bytes())
    data = re.sub(rb"/ID\[<([0-9A-Fa-f]+)><([0-9A-Fa-f]+)>\]",
                  lambda m: b"/ID[<" + b"0" * len(m[1]) + b"><" + b"0" * len(m[2]) + b">]", data)
    path.write_bytes(data)


def build_twin(golden: dict, pdf_dir: Path) -> dict:
    """The scanned twin of a built document: every page rendered, made noisy, saved as images; same labels."""
    source = pdf_dir / golden["doc"]
    n = len(pdfium.PdfDocument(source))
    twin = f"{Path(golden['doc']).stem}_scan.pdf"
    image_pdf([scanify(render(source, i), seed=i + golden["seed"]) for i in range(n)], pdf_dir / twin)
    fix_stamps(pdf_dir / twin)
    out = json.loads(json.dumps(golden))
    out["doc"] = twin
    for item in out["fields"].values():
        item["tags"] = [t for t in TAGS if t in {*item["tags"], "scan"}]
    return out


# --- haystack --------------------------------------------------------------------------------------------------------

NEEDLES = [  # page, leaf, label, value, printed
    (37, "warehouse_lease_reference", "Warehouse lease reference:", "WL-2291-AUS", "WL-2291-AUS"),
    (88, "insurance_policy_number", "Insurance policy number:", "POL-7741-0382", "POL-7741-0382"),
    (143, "fire_warden_phone", "Chief fire warden, direct line:", "(03) 5550 4172", "(03) 5550 4172"),
    (171, "lease_expiry_date", "Lease expiry date:", "2029-11-30", "30 November 2029"),
    (196, "site_manager_name", "Site manager:", "Odette Marchetti", "Odette Marchetti"),
]
NEEDLE_TEXT = [
    ("The register is kept up to date by the site office, and any change is entered within two working days of it "
    "being agreed."),
    "Staff who need a copy of an entry should ask the office, which will send it by email or print it on request.",
    "Entries are checked against the originals every six months, and any difference is corrected at that review.",
    "Contractors who work on site are given the relevant entries before they start and must sign for them.",
    "Questions about the register go to the facilities team, which answers within three working days.",
]


def needle_pages(path: Path) -> list[dict]:
    """One short page per needle, built like a filler page: a heading, paragraphs, a footer. Returns the needles."""
    c = Canvas(str(path), pagesize=letter, invariant=1)
    found = []
    for k, (page, leaf, label, value, printed) in enumerate(NEEDLES):
        rng = random.Random(page)
        c.setFont(FB, 12)
        c.drawString(72, 728, "Site facilities register")
        y = 700
        c.setFont(F, 10.5)
        for text in rng.sample(NEEDLE_TEXT, 2):
            for line in simpleSplit(text, F, 10.5, 468):
                c.drawString(72, y, line)
                y -= 14
            y -= 10
        c.drawString(72, y, label)
        x = 72 + stringWidth(label, F, 10.5) + 5
        ascent, descent = getAscentDescent(F, 10.5)
        c.drawString(x, y, printed)
        box = _norm(x, y + descent, x + stringWidth(printed, F, 10.5), y + ascent)
        y -= 24
        for text in rng.sample(NEEDLE_TEXT, 2):
            for line in simpleSplit(text, F, 10.5, 468):
                c.drawString(72, y, line)
                y -= 14
            y -= 10
        c.setFont(F, 9)
        c.drawCentredString(W / 2, 40, f"Northwind Operations Handbook · page {page}")
        c.showPage()
        found.append({"leaf": leaf, "value": value, "printed": printed, "page": page, "bbox": box})
    c.save()
    return found


def build_haystack(pdf_dir: Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        base, needles = Path(tmp) / "filler.pdf", Path(tmp) / "needles.pdf"
        filler(base, first_page=1, pages=HAYSTACK_PAGES)
        found = needle_pages(needles)
        total = len(pdfium.PdfDocument(base))
        assert total >= max(n["page"] for n in found), total
        parts, start = [], 0
        for k, n in enumerate(found):
            parts += [(base, list(range(start, n["page"] - 1))), (needles, [k])]
            start = n["page"]
        parts.append((base, list(range(start, total))))
        merge([part for part in parts if part[1]], pdf_dir / "extract_manual.pdf")
    fix_stamps(pdf_dir / "extract_manual.pdf")
    by_leaf = {n["leaf"]: n for n in found}
    present = {path: by_leaf[path] for path in leaves(FACILITIES_MANUAL) if path in by_leaf}
    return {
        "version": 1, "about": ABOUT, "tier": "A", "doc": "extract_manual.pdf", "kind": "facilities_manual",
        "layout": "haystack", "seed": 1, "schema": FACILITIES_MANUAL,
        "fields": {p: {"value": n["value"], "printed": n["printed"], "page": n["page"], "bbox": n["bbox"],
                       "tags": ["exact-token", "needle"]} for p, n in present.items()},
        "decoys": {}, "absent": [p for p in leaves(FACILITIES_MANUAL) if p not in present], "retired": [],
    }


# --- run -------------------------------------------------------------------------------------------------------------


def write_overlay(golden: dict, pdf_dir: Path, overlay: Path) -> None:
    items = [("field", g["page"], g["bbox"]) for g in golden["fields"].values()]
    items += [("decoy", d["page"], d["bbox"]) for ds in golden["decoys"].values() for d in ds]
    for page in sorted({page for _, page, _ in items}):
        img = render(pdf_dir / golden["doc"], page - 1, dpi=100).convert("RGB")
        draw = ImageDraw.Draw(img)
        for kind, pg, (l, t, r, b) in items:
            if pg == page:
                draw.rectangle([l * img.width, t * img.height, r * img.width, b * img.height],
                               outline="green" if kind == "field" else "red", width=1)
        img.save(overlay / f"{Path(golden['doc']).stem}_p{page}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--overlay", type=Path, help="write one PNG per labelled page into this directory")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    GOLDEN.mkdir(parents=True, exist_ok=True)
    if args.overlay:
        args.overlay.mkdir(parents=True, exist_ok=True)
    goldens = []
    for kind, layout, _, _, seeds, _ in LAYOUTS:
        for seed in range(1, seeds + 1):
            goldens.append(build_document(kind, layout, seed, OUT))
            if seed == 1:
                goldens.append(build_twin(goldens[-1], OUT))
    goldens.append(build_haystack(OUT))
    for g in goldens:
        (GOLDEN / f"{Path(g['doc']).stem}.json").write_text(json.dumps(g, indent=2, ensure_ascii=False) + "\n")
        if args.overlay:
            write_overlay(g, OUT, args.overlay)
    present = sum(len(g["fields"]) for g in goldens)
    absent = sum(len(g["absent"]) for g in goldens)
    decoys = sum(len(d) for g in goldens for d in g["decoys"].values())
    tags = {t: sum(t in f["tags"] for g in goldens for f in g["fields"].values()) for t in TAGS}
    print(f"{len(goldens)} documents, {present} present fields, {absent} absent fields, {decoys} decoys")
    print("fields per tag:", ", ".join(f"{t} {n}" for t, n in tags.items()))
    sys.exit(0)


if __name__ == "__main__":
    main()
