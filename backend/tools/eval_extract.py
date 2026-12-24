"""Field extraction with evidence (M3, SPEC §5): the scorer for extraction results against the golden set
(docs/m3-plan.md, Phase 2), the run mode that measures the extraction library against a real model server (Phase 6),
and the analyses and tables printed from a run's files.

usage (from backend/, with the model server settings exported, see docs/model-server.md):
  uv run python tools/eval_extract.py --tier A|B [--split dev|holdout] [--docs STEM,...] [--kinds KIND,...]
      [--label NAME] [--out DIR | --resume RUN_DIR] [--repeat N]
      [--group-size G] [--budget B] [--reply-tokens N] [--timeout S] [--hits H]
      [--concurrency C] [--repair] [--strategy auto|document|search] [--thinking] [--instruction FILE]
      [--front N] [--lists]
      [--database-url URL] [--json FILE]
  uv run python tools/eval_extract.py --parse-only --tier A|B [--split ...] [--docs ...]
  uv run python tools/eval_extract.py --rescore RUN_DIR [RUN_DIR ...] [--json FILE]
  uv run python tools/eval_extract.py --prefix-probe --tier A|B [--split ...] [--docs ...] [--group-size G]
      [--rounds R]
  uv run python tools/eval_extract.py --try FILE [FILE ...] --schema SCHEMA.json [--instructions TEXT] --out DIR
      [--overlay] [--json] [--database-url URL]

Run mode. Tier A is the 89 golden files of tests/fixtures/extract_golden; Tier B the labels of
~/datasets/field-eval/labels (PDFs through that folder's manifest.json; Tier B needs --split). Each document is
parsed once and the parse kept in a cache, <root>/parsed/<stem>.json with a .meta.json (PDF sha256 and parse version;
a cached parse is used only when both match), root ~/datasets/m3-eval (A) or ~/datasets/field-eval/m3 (B).
--parse-only fills the cache and stops. A document the search strategy needs gets its chunk set (size 1,000, no table
summaries, as an extract job makes it) in the database named by --database-url (default eval_search.py's, which must
end in _eval; only missing tables are created, nothing is dropped); the vectors are kept next to the parse
(<stem>.vectors.npy and .vectors.meta.json) and reused while chunker, size, embedding model and entry count match.
The knobs set the library's constants for the run only (apply_knobs): G group size, B context budget in tokens, reply
tokens, model length, timeout, search hits; --strategy document skips a document that does not fit ("does not fit"),
--strategy search forces the search strategy; --thinking sends enable_thinking true (the server side is yours); --front N sets the first page's share of a search context in tokens (0 = off); --instruction FILE replaces the prompt's
instruction (run.INSTRUCTION) with the file's text, kept in config.json (knobs) with its SHA-256 (constants);
--repeat N runs the whole list N times. Every chat call goes through a recorder wrapped round models._post; its
kinds are group (scalar groups: token fits and group stats read only these), repair, list_map (a list's column
mapping call), list_text (a list read from the text) and probe. --lists scores lists (M4): it selects the version-2
golden files, Tier A's tests/fixtures/extract_golden_lists and Tier B's <field-eval>/labels-lists (made in phase 6c;
a missing folder is an error), kept as golden_dir in config.json so --rescore finds them; roots and the parse cache
are the same, since list golden files share their stems with M3's.

The run directory (default <root>/runs/<UTC time>-<label>) holds config.json (arguments, knobs, constants in effect,
git commit and dirtiness, the VLM host, times), results/<stem>.json (<stem>.r2.json for repeat 2: the extraction and
its timing, values and quotes included, so keep it outside the repo), calls.jsonl (one line per chat call: numbers and
fixed labels only) and summary.json. Results are written as each document finishes. --resume RUN_DIR reuses its
config and skips finished documents; a models.ModelServerUnavailable stops the run with a one-line message and exit
code 2, keeping what is written. Nothing that is printed or written to calls.jsonl or summary.json holds document
text, a prompt, a reply, a value or a quote: only numbers, document stems and schema paths.

Try mode (Phase 8): runs a schema you write on any PDF, PNG, JPEG or TIFF files, with no golden labels, to check
extraction on your own documents. THIS MODE PRINTS AND WRITES DOCUMENT CONTENT ON PURPOSE: values, quotes and the text
of blocks, for your own files. Never point it at Tier B (or any licensed set) with the output captured into the repo;
--out must be outside the git repository (the tool refuses otherwise). --schema is read as the API reads it
(load_schema_json, compile_schema): an invalid schema prints its issues and exits 1 before anything is parsed. Each file
is parsed once and the parse kept in DIR/parsed/<file sha256>.json (with .meta.json, as run mode; the page images and
normalized.pdf of the parse go to DIR/parsed/<sha256>.work/), reused while the file and the parse version match.
Extraction uses the library's defaults (the search strategy's chunk set is made as run mode makes it, in the
--database-url database, which must end in _eval). Per file DIR/results/<stem>.json holds the response as
GET /v1/extractions/{id} gives it (ids that don't exist here are null; context_blocks and signals included) plus
"file", "sha256", "pages", "seconds" (extraction) and "parse" ({how, seconds}). Printed per file: a header, then a field
table (path, value, status, confidence as high/low and extract_confidence, page, quote) and, for each not_found field,
the blocks the model saw with the start of their text; --json prints each response JSON instead of the table. --overlay
writes DIR/overlays/<stem>/page-<n>.png for each page a field cites: the page image the parse wrote (pages/<n>.webp, the
page as the API serves it; a bbox is normalized to [0, 1] in that image's frame, after rotation, deskew and the
processed pages' numbering) with each evidence box drawn, green when the quote was found and its value checked, orange
otherwise, labelled with the field path; a table value's cell box is drawn too. A models.ModelServerUnavailable stops
with a one-line message and exit code 2, keeping what is written.

Analyses (summary.json and printed, computed only from a run directory's files, so --rescore, which needs the golden
files and the parse cache and imports nothing from lexer_studio, reproduces them; two or more run directories also get a
headline row each and, for the first two, per-field flips by kind):
  scores       summarize() below: all, by tier, kind, field and tag; absent fields given a value and copy errors with
               their Wilson intervals; evidence accuracy; contract errors; misses by stage; verified-but-wrong;
  schema       documents whose result failed the result schema, counts by issue code, apart from accuracy;
  tokens       over group calls a least-squares fit prompt_tokens ~ k0 + k_text * text chars + k_table * table chars
               (table chars: document lines that start "[id] Table row:" or "[id] Table header:"), the plain ratio, a
               fit on the document part alone, the largest prompt and prompt plus reply against the model length,
               reply tokens by fields per call, truncations, HTTP errors, the cached share when the server reports it;
  time         per document calls, seconds and pages; seconds by page-count bin; per-call seconds by kind;
               index seconds;
  confidence   over verified present fields, right and wrong per band of extract_confidence, block signal and value
               signal, by field type, the fields with no signal, and the rank AUROC of the signal separating right
               from wrong (the chance a right field scores above a wrong one; null under 5 of either), next to the
               high/low table; wrong is not right or a copy error;
  repair       repaired fields and how many are right, repair calls and seconds, coverage without the repaired-and-right
               fields.

Prefix probe. For each document with strategy document and at least two groups (--group-size 4 for Tier A), the first
two groups' prompts are sent with max_tokens 1 and no structured output, per round: (1) a nonce line and prompt 1, a
cold prompt; (2) the same again, a cache hit if prefix caching works; (3) the same nonce and prompt 2, which shares
prompt 1's instruction and document as a prefix; (4) a fresh nonce and prompt 2, cold again. The nonce is the first
text of the prompt. It prints medians of t2/t1, t3/t4 and step 3's cached tokens as a share of its prompt tokens.

The scoring core imports nothing from lexer_studio: the matching rules below are its own, so the scorer stays
independent of the verification it measures. The run mode imports lexer_studio inside its functions, after main() has
pointed LEXER_STUDIO_DATABASE_URL at the _eval database.

Inputs:
  golden   a tests/fixtures/extract_golden/*.json file (version 1): schema, fields (value, printed, page, bbox, tags),
           decoys, absent and retired paths (retired paths are skipped everywhere);
  result   the extraction API's response: fields (value, status, confidence, evidence, context_blocks, repaired),
           result (verified values only), usage and processing;
  blocks   the parse result's blocks as dicts (id, type, content, bbox, cells).
Row ids: "p3-b2.r4" is row 4 of block p3-b2, where the row number is TableCell.row as stored (0-based). An evidence
item's `row` holds that number. A row's text is its cells (spanning cells included) joined by " " in column order.

The run mode takes `context_blocks` from the extraction library's own output (the API omits it unless
?expand=context); without it the context stage can't fail.

Lists (golden version 2: version 1 plus `lists`, array path -> {route table|text, items [{item leaf: label}],
variant}; a leaf key is the leaf's path inside the item, or "value" for a list of single values; a nullable leaf
missing from an item is a cell the document leaves empty; retired entries may be a cell (skipped everywhere) or a
whole list (skipped)). score_lists matches a result's items (result["lists"][path]["items"], cells at
fields["line_items[3].amount"], "tags[3]") to the golden items in order, by values: sim(g, p) is the share of g's
present, non-retired cells whose predicted value is same() as the label; a pair needs sim >= 0.5 and one such cell;
the matching with no crossings and the highest total sim wins (dynamic programming, ties to the earliest pairs). A
golden item whose every labelled cell is retired is a placeholder: it may pair with one predicted item at sim 0
(the objective is (total sim, placeholder pairs)), which absorbs it; neither counts as an item (retired_items,
absorbed).
A list whose items hold lists (D11) has `inner` in its entry, {item key: {route}}, and each item holds its inner list's
items, in the same shape, under that key. Each inner list is scored at its template path ("panels[].results") inside
each parent: parents are matched as above, by their own cells (not the inner lists); a matched parent's inner items are
matched in order by value, a golden parent with no match counts its inner items as missed, a predicted parent with no
match counts its inner items as extra. The inner list has its own record (route right or wrong, items summed over all
parents) and its cells are keyed by its path ("key:panels[].results.value"); the variant is the outer list's.
Measures, per group (all, tier:, kind:, layout:, route:, list:, key:, tag:, variant:):
  items         golden, predicted, matched; recall = matched/golden, precision = matched/predicted, with Wilson;
  cells         present cells (unmatched golden items count wrong): accuracy, coverage, copy errors, evidence and
                misses by stage, scored as the fields are (_present_record);
  high cells    verified cells with confidence high among matched present cells, absent cells given a verified value
                and extra cells (every non-null cell of an unmatched predicted item); wrong is not right, a copy
                error, an absent cell given a value or an extra cell; reported as count, wrong, rate with Wilson;
  absent cells  nullable cells the golden item leaves empty: given a value, given a verified value;
  lists         route right (the expected route), truncated, errors by code, checks passed, failed, incomplete.
Contract errors for lists (path and check name only): a missing field record at an item cell, the result array's
length differing from the list record's item count, and M3's checks on each item cell.

Measures (per present field):
  accuracy      the value equals the label (same(): numbers within 0.005, signs count, dates ISO, strings normalized),
                whatever the status;
  coverage      verified and right;
  copy errors   a verified value its cited text doesn't hold (text_holds_value; not scored for boolean and enum, which
                can't be read back from a quote); target: under 1% of verified fields (provisional);
  wrong-field   a wrong value equal to a labelled decoy's, which names the decoy (the label), verified or not;
  evidence      a covered field's evidence boxes (the cell's box for a table value) on the label's page cover at least
                half of the label's box;
  attribution   each field not covered, at its first failing stage:
                  parse         no text of the parse holds the labelled item,
                  context       the blocks the model saw (context_blocks) don't hold it; when context_blocks is
                                missing the whole document counts as seen,
                  extraction    the value is null or wrong, or the status is error or missing,
                  verification  the value is right but not verified.
Per absent field: given a value (any status) and given a verified value; target: at most 2% given a value
(provisional). Confidence counts high and low over verified fields by right and wrong (wrong: not right, or a copy
error). Rates carry a Wilson 95% interval for copy errors and absent fields given a value. Usage: calls, tokens and
seconds, with p50 and p95 seconds per document. Contract errors (a golden path missing, `result` disagreeing with
`fields`, evidence citing an unknown block, a verified field without evidence) are listed by path and check name only,
never a value or quote.
"""

import argparse
import functools
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from dataclasses import field as dc_field
from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

NUMBER_TOL = 0.005
MIN_COVER = 0.5
STAGES = ("parse", "context", "extraction", "verification")
KINDS_READ_BACK = ("string", "number", "integer", "date")
GLYPHS = "☐☒☑■□✓✗"
MONTHS = {
    m: i + 1
    for i, names in enumerate(
        [
            "jan january",
            "feb february",
            "mar march",
            "apr april",
            "may",
            "jun june",
            "jul july",
            "aug august",
            "sep sept september",
            "oct october",
            "nov november",
            "dec december",
        ]
    )
    for m in names.split()
}


# ---- matching ----


@cache
def norm_text(s: str) -> str:
    """NFKC, casefold, unified quotes and dashes, whitespace and commas as one space, edge punctuation stripped."""
    s = unicodedata.normalize("NFKC", s).casefold()
    s = s.translate(str.maketrans("’‘“”–—", "''\"\"--"))
    return re.sub(r"[\s,]+", " ", s).strip(" .,;:\t\n")


def leaf_kind(leaf) -> str:
    """The kind of a leaf: a kind name, or its schema property (enum, date, or the non-null type)."""
    if isinstance(leaf, str):
        return leaf
    if "enum" in leaf:
        return "enum"
    kind = leaf.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "string")
    return "date" if leaf.get("format") == "date" else kind or "string"


def leaves(schema: dict, prefix: str = "") -> dict[str, str]:
    """Dotted path -> kind for every leaf of a schema, through nested objects."""
    out = {}
    for name, prop in schema.get("properties", {}).items():
        path = prefix + name
        if prop.get("type") == "object" or "properties" in prop:
            out.update(leaves(prop, path + "."))
        else:
            out[path] = leaf_kind(prop)
    return out


def same(expected, got, leaf) -> bool:
    """An extracted value equals a labelled one."""
    kind = leaf_kind(leaf)
    if got is None or expected is None:
        return False
    if kind == "number":
        return (
            isinstance(got, (int, float))
            and not isinstance(got, bool)
            and abs(got - expected) <= NUMBER_TOL
        )
    if kind == "integer":
        if isinstance(got, bool) or not isinstance(got, (int, float)):
            return False
        return (isinstance(got, int) or got.is_integer()) and got == expected
    if kind == "boolean":
        return isinstance(got, bool) and got == expected
    if kind == "date":
        return isinstance(got, str) and got.strip() == expected
    if kind == "enum":
        return isinstance(got, str) and got.casefold() == str(expected).casefold()
    return isinstance(got, str) and norm_text(got) == norm_text(str(expected))


_NUM = re.compile(r"(\()?(?:(?<!\w)([-−]))?\$?\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\))?")
_DMY = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\.?,?\s+(\d{4})\b")
_MDY = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b")
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_SLASH = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")


def numbers_in(text: str) -> list[float]:
    """Numbers in a text: "1,234.50", "$1,234.50", "10%" (10), "-5", and "(300.34)" as both 300.34 and -300.34."""
    out = []
    for m in _NUM.finditer(text):
        n = float(m.group(3).replace(",", "") + (m.group(4) or ""))
        if m.group(1) and m.group(5):
            out += [n, -n]
        else:
            out.append(-n if m.group(2) else n)
    return out


def dates_in(text: str) -> set[str]:
    """ISO dates a text reads as; numeric d/m/yyyy reads day-first only."""
    found = set()

    def add(y, m, d):
        try:
            found.add(date(int(y), int(m), int(d)).isoformat())
        except (ValueError, TypeError):
            pass

    for y, m, d in _ISO.findall(text):
        add(y, m, d)
    for d, mon, y in _DMY.findall(text):
        add(y, MONTHS.get(mon.lower()), d)
    for mon, d, y in _MDY.findall(text):
        add(y, MONTHS.get(mon.lower()), d)
    for d, m, y in _SLASH.findall(text):
        add(y, m, d)
    return found


def _contains(hay: str, needle: str) -> bool:
    """Normalized needle in normalized hay, not glued to a letter or digit at an edge that is one itself."""
    if not needle:
        return False
    start = 0
    while (i := hay.find(needle, start)) >= 0:
        j = i + len(needle)
        if (not needle[0].isalnum() or i == 0 or not hay[i - 1].isalnum()) and (
            not needle[-1].isalnum() or j == len(hay) or not hay[j].isalnum()
        ):
            return True
        start = i + 1
    return False


def text_holds_value(text: str, value, leaf) -> bool | None:
    """A text holds an extracted value; None for kinds that can't be read back (boolean, enum)."""
    kind = leaf_kind(leaf)
    if kind in ("boolean", "enum"):
        return None
    if value is None:
        return False
    if kind in ("number", "integer"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        return any(abs(n - value) <= NUMBER_TOL for n in numbers_in(text))
    if kind == "date":
        return isinstance(value, str) and value.strip() in dates_in(text)
    return _contains(norm_text(text), norm_text(str(value)))


@cache
def _clean(s: str) -> str:
    """norm_text with checkbox glyphs removed."""
    s = re.sub(r"\[[xX ]\]", " ", s)
    return norm_text("".join(c for c in s if c not in GLYPHS))


def _lines(item: dict) -> list[str]:
    return [c for c in (_clean(p) for p in item["printed"].split("\n")) if c]


def text_holds_item(text: str, item: dict, leaf) -> bool:
    """A text holds a labelled item: every line of its printed form, or its value."""
    lines, t = _lines(item), _clean(text)
    return (
        bool(lines)
        and all(_contains(t, ln) for ln in lines)
        or text_holds_value(text, item["value"], leaf) is True
    )


def texts_hold_item(texts: list[str], item: dict, leaf) -> bool:
    """A set of texts holds an item: one text does, or each line of a multi-line printed form is held by some text."""
    if any(text_holds_item(t, item, leaf) for t in texts):
        return True
    lines = _lines(item)
    cleaned = [_clean(t) for t in texts]
    return len(lines) > 1 and all(
        any(_contains(t, ln) for t in cleaned) for ln in lines
    )


# ---- blocks, rows and cited text ----


def row_text(block: dict, row: int) -> str:
    """The text of one row of a table: its cells, spanning ones included, in column order."""
    cells = [
        c
        for c in block.get("cells") or []
        if c["row"] <= row < c["row"] + c.get("row_span", 1)
    ]
    return " ".join(c["text"] for c in sorted(cells, key=lambda c: c["col"]))


def block_texts(block: dict) -> list[str]:
    """A block's texts: its content, and for a table each cell and each row."""
    cells = block.get("cells") or []
    texts = [block.get("content") or ""]
    texts += [c["text"] for c in cells]
    rows = sorted(
        {r for c in cells for r in range(c["row"], c["row"] + c.get("row_span", 1))}
    )
    return texts + [row_text(block, r) for r in rows]


def id_texts(index: dict[str, dict], ident: str) -> list[str]:
    """The texts of a block id, or of a row id ("p3-b2.r4")."""
    if ident in index:
        return block_texts(index[ident])
    block_id, _, row = ident.rpartition(".r")
    if block_id in index and row.isdigit():
        return [row_text(index[block_id], int(row))]
    return []


def _row_number(row) -> int | None:
    try:
        return int(str(row).rsplit("r", 1)[-1])
    except ValueError:
        return None


def cited_text(item: dict, index: dict[str, dict]) -> str:
    """The text an evidence item cites: its cell, else its row, else its block."""
    block = index.get(item.get("block_id"))
    if block is None:
        return ""
    cell = item.get("cell")
    if cell:
        r, k = cell.get("row"), cell.get("col")
        found = [
            c
            for c in block.get("cells") or []
            if c["row"] <= r < c["row"] + c.get("row_span", 1)
            and c["col"] <= k < c["col"] + c.get("col_span", 1)
        ]
        return found[0]["text"] if found else ""
    if item.get("row") is not None:
        row = _row_number(item["row"])
        return row_text(block, row) if row is not None else ""
    return block.get("content") or ""


def evidence_cover(evidence: list[dict], label: dict) -> float:
    """The share of the label's box (on its page) that the evidence boxes cover, capped at 1."""
    left, top, right, bottom = label["bbox"]
    area = max((right - left) * (bottom - top), 1e-9)
    total = 0.0
    for item in evidence:
        box = (item.get("cell") or {}).get("bbox") or item.get("bbox")
        if not box or box.get("page") != label["page"]:
            continue
        w = min(right, box["left"] + box["width"]) - max(left, box["left"])
        h = min(bottom, box["top"] + box["height"]) - max(top, box["top"])
        total += max(w, 0) * max(h, 0)
    return min(total, area) / area


# ---- scoring ----


def _dig(obj: dict, path: str):
    for part in path.split("."):
        obj = obj.get(part) if isinstance(obj, dict) else None
    return obj


def _context_texts(field: dict, index: dict[str, dict]) -> list[str] | None:
    ids = field.get("context_blocks")
    return None if ids is None else [t for i in ids for t in id_texts(index, i)]


def _present_record(path, info, decoys, kind, field, all_texts, index) -> dict:
    got, status = field.get("value"), field.get("status", "missing")
    evidence = field.get("evidence") or []
    right = same(info["value"], got, kind)
    verified = status == "verified"
    rec = {
        "right": right,
        "verified": verified,
        "covered": verified and right,
        "decoy": None,
    }
    if not right:
        rec["decoy"] = next(
            (d["label"] for d in decoys if same(d["value"], got, kind)), None
        )
    holds = None
    if verified:
        holds = text_holds_value(
            " ".join(cited_text(e, index) for e in evidence), got, kind
        )
    rec["copy_error"] = None if holds is None else not holds
    rec["evidence_ok"] = (
        evidence_cover(evidence, info) >= MIN_COVER if rec["covered"] else None
    )
    rec["stage"] = None
    if not rec["covered"]:
        context = _context_texts(field, index)
        if not texts_hold_item(all_texts, info, kind):
            rec["stage"] = "parse"
        elif context is not None and not texts_hold_item(context, info, kind):
            rec["stage"] = "context"
        elif status in ("error", "missing") or not right:
            rec["stage"] = "extraction"
        else:
            rec["stage"] = "verification"
    return rec


def _check_field(path, field, shown, index) -> list[str]:
    """The contract checks of one field record against the `result` value shown for it."""
    if field is None:
        return [f"{path}: field missing"]
    errors = []
    evidence = field.get("evidence") or []
    verified = field.get("status") == "verified"
    if verified and shown != field.get("value"):
        errors.append(f"{path}: result differs from verified field")
    if not verified and shown is not None:
        errors.append(f"{path}: result holds an unverified value")
    if any(e.get("block_id") not in index for e in evidence):
        errors.append(f"{path}: evidence cites an unknown block")
    if verified and not evidence:
        errors.append(f"{path}: verified without evidence")
    return errors


def _contract_errors(path, field, evidence, result, index) -> list[str]:
    return _check_field(path, field, _dig(result.get("result") or {}, path), index)


# ---- lists ----

MATCH_MIN = 0.5  # the share of a golden item's cells a predicted item must hold for the two to match
_TIE = 1e-9


def _array_schemas(schema: dict, prefix: str = "") -> dict[str, dict]:
    """Dotted array path -> its `items` schema, through nested objects (an array holding an array is not walked)."""
    out = {}
    for name, prop in (schema.get("properties") or {}).items():
        kind = prop.get("type")
        if kind == "array" or (isinstance(kind, list) and "array" in kind):
            out[prefix + name] = prop.get("items") or {}
        elif kind == "object" or "properties" in prop:
            out.update(_array_schemas(prop, prefix + name + "."))
    return out


def _nullable_leaves(schema: dict, prefix: str = "") -> set[str]:
    """Dotted paths of the leaves whose type allows null."""
    out = set()
    for name, prop in (schema.get("properties") or {}).items():
        if prop.get("type") == "object" or "properties" in prop:
            out |= _nullable_leaves(prop, prefix + name + ".")
        elif isinstance(prop.get("type"), list) and "null" in prop["type"]:
            out.add(prefix + name)
    return out


def _item_keys(items: dict) -> tuple[dict[str, str], set[str], bool]:
    """An array's item cells: key -> kind, the nullable keys, and whether items are single values (key "value")."""
    if items.get("type") == "object" or "properties" in items:
        kinds = {k: v for k, v in leaves(items).items() if v != "array"}
        return kinds, _nullable_leaves(items) & kinds.keys(), False
    return {"value": leaf_kind(items)}, set(), True


def _cell_path(path: str, j: int, key: str, scalar: bool) -> str:
    return f"{path}[{j}]" if scalar else f"{path}[{j}].{key}"


def _match_items(
    golden_cells: list[dict], predicted: list[dict], kinds: dict[str, str], holders: frozenset[int] = frozenset()
) -> list[tuple[int, int]]:
    """The order-preserving (no crossings) pairs of golden and predicted items that maximize (total similarity,
    placeholder pairs), found by dynamic programming. sim(g, p) is the share of g's cells (label by key, retired ones
    left out) whose predicted value is same() as the label; a pair needs at least one cell and sim >= MATCH_MIN. A
    placeholder (a golden item in `holders`, every labelled cell retired) may pair with any predicted item at
    similarity 0, which absorbs a prediction in its slot. Ties go to the earliest pairs: the earliest golden item
    first, then the earliest predicted one."""
    n, m = len(golden_cells), len(predicted)
    weight: list[list[float | None]] = []
    for i, cells in enumerate(golden_cells):
        row: list[float | None] = []
        for p in predicted:
            if i in holders:
                row.append(0.0)
                continue
            hits = sum(same(label["value"], p.get(k), kinds[k]) for k, label in cells.items())
            row.append(hits / len(cells) if cells and hits / len(cells) >= MATCH_MIN else None)
        weight.append(row)

    def better(a, b):
        return a if (a[0] > b[0] + _TIE or (abs(a[0] - b[0]) <= _TIE and a[1] >= b[1])) else b

    def equal(a, b):
        return abs(a[0] - b[0]) <= _TIE and a[1] == b[1]

    best = [[(0.0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            top = better(best[i + 1][j], best[i][j + 1])
            if weight[i][j] is not None:
                nxt = best[i + 1][j + 1]
                top = better(top, (weight[i][j] + nxt[0], nxt[1] + (i in holders)))
            best[i][j] = top
    pairs, i, j = [], 0, 0
    while i < n and j < m:
        w = weight[i][j]
        nxt = best[i + 1][j + 1]
        if w is not None and equal((w + nxt[0], nxt[1] + (i in holders)), best[i][j]):
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif equal(best[i][j + 1], best[i][j]):
            j += 1
        else:
            i += 1
    return pairs


@dataclass
class _Scoring:
    """What scoring one result against a golden file shares: the result's field records and list records, the
    blocks, the retired paths, and the cell records and contract errors found so far."""

    fields: dict
    lists: dict
    index: dict[str, dict]
    all_texts: list[str]
    retired: set[str]
    cells: list[dict] = dc_field(default_factory=list)
    errors: list[str] = dc_field(default_factory=list)


@dataclass
class _Level:
    """One list scored in one parent (or the document): item counts, and how golden and predicted items pair up."""

    golden: int = 0
    retired_items: int = 0
    absorbed: int = 0
    predicted: int = 0
    matched: int = 0
    retired: bool = False
    found: dict[int, int] = dc_field(default_factory=dict)  # golden item -> predicted item
    holders: frozenset[int] = frozenset()  # golden items with every labelled cell retired
    lookup: dict[int, int] = dc_field(default_factory=dict)  # predicted item -> golden item in its slot

    def add(self, other: "_Level") -> None:
        for name in ("golden", "retired_items", "absorbed", "predicted", "matched"):
            setattr(self, name, getattr(self, name) + getattr(other, name))


def _score_level(
    sc: _Scoring, tpath: str, gprefix: str, pprefix: str, items: list[dict], count: int, shown, schema: dict | None
) -> _Level:
    """Score one list: `items` are its golden items, with their cells at concrete paths under gprefix (what retired
    paths name); `count` is how many items the result has, with cells at paths under pprefix, `shown` being the
    list's part of `result`; `tpath` is the list's template path. Items are matched in order by their values
    (_match_items); a matched golden item's cells are scored like M3's fields, its empty nullable cells as absent,
    and the cells of unmatched predicted items as extra. Retired concrete cells are left out everywhere, a retired
    list is not scored. Cell records go to sc.cells, contract errors to sc.errors."""
    if schema is not None:
        kinds, nullable, scalar = _item_keys(schema)
    else:
        kinds = {k: "string" for it in items for k, v in it.items() if isinstance(v, dict)}
        nullable, scalar = set(), False
    fields, retired = sc.fields, sc.retired
    gp = functools.partial(_cell_path, gprefix, scalar=scalar)
    pp = functools.partial(_cell_path, pprefix, scalar=scalar)
    # a parent object with no verified value is left out of `result`, and its list with it
    verified = any((fields.get(pp(j, k)) or {}).get("status") == "verified" for j in range(count) for k in kinds)
    if (shown is not None or verified) and (not isinstance(shown, list) or len(shown) != count):
        sc.errors.append(f"{tpath}: result length differs from the list record")
    predicted = []
    for j in range(count):
        row = {}
        for k in kinds:
            field = fields.get(pp(j, k))
            row[k] = (field or {}).get("value")
            inner = shown[j] if isinstance(shown, list) and j < len(shown) else None
            sc.errors += _check_field(pp(j, k), field, inner if scalar else _dig(inner, k), sc.index)
        predicted.append(row)
    list_retired = gprefix in retired
    labelled = [{k: it[k] for k in kinds if k in it and gp(i, k) not in retired} for i, it in enumerate(items)]
    holders = frozenset(  # every labelled cell retired: the item holds its place, scored nowhere
        i for i in range(len(items)) if not labelled[i] and any(gp(i, k) in retired for k in kinds)
    ) if not list_retired else frozenset()
    every = [] if list_retired else _match_items(labelled, predicted, kinds, holders)
    pairs = [(i, j) for i, j in every if i not in holders]
    level = _Level(
        len(items) - len(holders), len(holders), len(every) - len(pairs), count, len(pairs), list_retired,
        dict(pairs), holders, {j: i for i, j in every},  # a prediction in a placeholder's slot is absorbed
    )
    if list_retired:
        return level
    for i, item in enumerate(items):
        if i in holders:
            continue
        j = level.found.get(i)
        for k, kind in kinds.items():
            gpath = gp(i, k)
            if gpath in retired:
                continue
            f = (fields.get(pp(j, k)) or {}) if j is not None else {}
            head = {
                "list": tpath, "key": f"{tpath}.{k}", "path": gpath, "type": kind, "matched": j is not None,
                "status": f.get("status", "missing"), "confidence": f.get("confidence"),
                "extract_confidence": (f.get("granular_confidence") or {}).get("extract_confidence"),
            }
            if k in item:
                label = item[k]
                rec = {**head, "item": "present", "tags": list(label["tags"])}
                rec.update(_present_record(gpath, label, [], kind, f, sc.all_texts, sc.index))
            elif k in nullable:
                rec = {**head, "item": "absent", "tags": ["absent"], "given_value": f.get("value") is not None,
                       "given_verified": f.get("status") == "verified"}
            else:
                continue
            sc.cells.append(rec)
    for j in range(count):
        if j in level.lookup:
            continue
        for k, kind in kinds.items():
            f = fields.get(pp(j, k)) or {}
            if f.get("value") is not None:
                sc.cells.append({
                    "list": tpath, "key": f"{tpath}.{k}", "path": pp(j, k), "type": kind, "matched": False,
                    "item": "extra", "tags": [], "status": f.get("status", "missing"),
                    "confidence": f.get("confidence"),
                    "extract_confidence": (f.get("granular_confidence") or {}).get("extract_confidence"),
                })
    return level


def _list_record(tpath: str, golden: dict, spec: dict, level: _Level, lrec: dict, route_expected) -> dict:
    return {
        "list": tpath, "layout": golden.get("layout"), "golden_items": level.golden,
        "retired_items": level.retired_items, "absorbed": level.absorbed, "predicted_items": level.predicted,
        "matched": level.matched, "route_expected": route_expected, "route": lrec.get("route"),
        "truncated": bool(lrec.get("truncated")), "error": (lrec.get("error") or {}).get("code"),
        "tables": len(lrec.get("tables") or []), "checks": [c.get("status") for c in lrec.get("checks") or []],
        "variant": spec.get("variant"), "retired": level.retired,
    }


def _inner_count(fields: dict, prefix: str, kinds: dict[str, str], scalar: bool) -> int:
    """How many items the result has in the list at a concrete path: the leading run of items with a field record."""
    cp = functools.partial(_cell_path, prefix, scalar=scalar)
    n = 0
    while any(cp(n, k) in fields for k in kinds):
        n += 1
    return n


def _score_inner(
    sc: _Scoring, path: str, key: str, schema: dict, items: list[dict], count: int, shown, outer: _Level
) -> _Level:
    """Score the list at `key` inside the items of the list at `path`, in each parent: a matched parent's inner
    items are matched like the outer ones, an unmatched golden parent's are missed, an unmatched predicted parent's
    are extra. Parents that are placeholders (retired) hold no inner items. Returns the counts over all parents."""
    ipath = f"{path}[].{key}"
    kinds, _, scalar = _item_keys(schema)
    total = _Level()
    if ipath in sc.retired:
        total.retired = True
        return total

    def shown_in(j: int):
        return _dig(shown[j], key) if isinstance(shown, list) and j < len(shown) else None

    for i, item in enumerate(items):
        if i in outer.holders:
            continue
        j = outer.found.get(i)
        n = _inner_count(sc.fields, f"{path}[{j}].{key}", kinds, scalar) if j is not None else 0
        total.add(_score_level(sc, ipath, f"{path}[{i}].{key}", f"{path}[{j}].{key}", item.get(key) or [], n,
                               shown_in(j) if j is not None else None, schema))
    for j in range(count):
        if j not in outer.lookup:
            n = _inner_count(sc.fields, f"{path}[{j}].{key}", kinds, scalar)
            total.add(_score_level(sc, ipath, f"{path}[?].{key}", f"{path}[{j}].{key}", [], n, shown_in(j), schema))
    return total


def score_lists(golden: dict, result: dict, blocks: list[dict]) -> tuple[list[dict], list[dict], list[str]]:
    """Score the lists of a version-2 golden file: (list records, cell records, contract errors). A list whose items
    hold lists (`inner` in its golden entry, the inner lists nested in each item) is scored at its template path
    (`panels`), and each inner list at its own (`panels[].results`): inside each parent matched to a golden parent,
    its items matched in order like any list; a golden parent with no match counts its inner items as missed, a
    predicted parent with no match counts its inner items as extra. One record per template path, cells under their
    item keys (`panels[].results.value`)."""
    gold = golden.get("lists") or {}
    if not gold:
        return [], [], []
    sc = _Scoring(
        result.get("fields") or {}, result.get("lists") or {}, {b["id"]: b for b in blocks},
        [t for b in blocks for t in block_texts(b)], {r["path"] for r in golden.get("retired", [])},
    )
    schemas = _array_schemas(golden.get("schema", {}))
    records = []
    for path, spec in gold.items():
        items = spec.get("items") or []
        schema = schemas.get(path)
        count = (sc.lists.get(path) or {}).get("items") or 0
        shown = _dig(result.get("result") or {}, path)
        level = _score_level(sc, path, path, path, items, count, shown, schema)
        records.append(_list_record(path, golden, spec, level, sc.lists.get(path) or {}, spec.get("route")))
        if level.retired or schema is None:
            continue
        for key, inner_schema in _array_schemas(schema).items():
            ipath = f"{path}[].{key}"
            total = _score_inner(sc, path, key, inner_schema, items, count, shown, level)
            route = ((spec.get("inner") or {}).get(key) or {}).get("route")
            records.append(_list_record(ipath, golden, spec, total, sc.lists.get(ipath) or {}, route))
    return records, sc.cells, sc.errors


def score_document(golden: dict, result: dict, blocks: list[dict]) -> dict:
    """Score one extraction result against one golden file."""
    index = {b["id"]: b for b in blocks}
    all_texts = [t for b in blocks for t in block_texts(b)]
    kinds = leaves(golden.get("schema", {}))
    retired = {r["path"] for r in golden.get("retired", [])}
    fields = result.get("fields") or {}
    records, errors = [], []
    items = [(p, i) for p, i in golden["fields"].items()] + [
        (p, None) for p in golden.get("absent", [])
    ]
    for path, info in items:
        if path in retired:
            continue
        kind = kinds.get(path, "string")
        field = fields.get(path)
        evidence = (field or {}).get("evidence") or []
        errors += _contract_errors(path, field, evidence, result, index)
        f = field or {}
        rec = {
            "path": path,
            "item": "present" if info else "absent",
            "tags": list(info["tags"]) if info else ["absent"],
            "status": f.get("status", "missing"),
            "confidence": f.get("confidence"),
            "type": kind,
            "extract_confidence": (f.get("granular_confidence") or {}).get("extract_confidence"),
            "signal_block": (f.get("signals") or {}).get("block"),
            "signal_value": (f.get("signals") or {}).get("value"),
            "repaired": bool(f.get("repaired", False)),
        }
        if info:
            decoys = golden.get("decoys", {}).get(path, [])
            rec.update(_present_record(path, info, decoys, kind, f, all_texts, index))
        else:
            rec["given_value"] = f.get("value") is not None
            rec["given_verified"] = rec["status"] == "verified"
        records.append(rec)
    lists, list_cells, list_errors = score_lists(golden, result, blocks)
    return {
        "doc": golden["doc"],
        "tier": golden["tier"],
        "kind": golden["kind"],
        "records": records,
        "lists": lists,
        "list_cells": list_cells,
        "contract_errors": errors + list_errors,
        "usage": result.get("usage") or {},
        "processing": result.get("processing") or {},
    }


# ---- summary ----


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score interval for k of n; None when n is 0."""
    if n == 0:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(centre - half, 0.0), min(centre + half, 1.0)


def _rate(k: int, n: int) -> float | None:
    return k / n if n else None


def _group() -> dict:
    keys = (
        "n right verified covered copy_errors copy_scored wrong_field wrong_field_verified evidence_ok "
        "evidence_scored absent_n given_value given_verified"
    )
    g = {k: 0 for k in keys.split()}
    g["stages"] = dict.fromkeys(STAGES, 0)
    g["confidence"] = {c: {"right": 0, "wrong": 0} for c in ("high", "low")}
    return g


def _add(g: dict, r: dict) -> None:
    if r["item"] == "absent":
        g["absent_n"] += 1
        g["given_value"] += r["given_value"]
        g["given_verified"] += r["given_verified"]
        return
    g["n"] += 1
    for key in ("right", "verified", "covered"):
        g[key] += r[key]
    if r["decoy"] is not None:
        g["wrong_field"] += 1
        g["wrong_field_verified"] += r["verified"]
    if r["copy_error"] is not None:
        g["copy_scored"] += 1
        g["copy_errors"] += r["copy_error"]
    if r["evidence_ok"] is not None:
        g["evidence_scored"] += 1
        g["evidence_ok"] += r["evidence_ok"]
    if r["stage"]:
        g["stages"][r["stage"]] += 1
    if r["verified"] and r["confidence"] in g["confidence"]:
        wrong = not r["right"] or r["copy_error"] is True
        g["confidence"][r["confidence"]]["wrong" if wrong else "right"] += 1


def _finish(g: dict) -> dict:
    g["verified_wrong"] = g["verified"] - g["covered"]
    g["accuracy"] = _rate(g["right"], g["n"])
    g["coverage"] = _rate(g["covered"], g["n"])
    g["copy_error_rate"] = _rate(g["copy_errors"], g["copy_scored"])
    g["wrong_field_rate"] = _rate(g["wrong_field"], g["n"])
    g["absent_given_rate"] = _rate(g["given_value"], g["absent_n"])
    g["evidence_accuracy"] = _rate(g["evidence_ok"], g["evidence_scored"])
    g["copy_error_ci"] = wilson(g["copy_errors"], g["copy_scored"])
    g["absent_given_ci"] = wilson(g["given_value"], g["absent_n"])
    return g


def _percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (q in 0-100); None for no values."""
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def summarize(scored: list[dict]) -> dict:
    """Groups (all, by tier, kind, field and tag) of counts and rates, plus usage and contract errors."""
    groups = {
        "all": _group(),
        "by_tier": {},
        "by_kind": {},
        "by_field": {},
        "by_tag": {},
    }
    for doc in scored:
        for r in doc["records"]:
            targets = [
                groups["all"],
                groups["by_tier"].setdefault(doc["tier"], _group()),
                groups["by_kind"].setdefault(doc["kind"], _group()),
                groups["by_field"].setdefault(f"{doc['kind']}:{r['path']}", _group()),
            ] + [groups["by_tag"].setdefault(t, _group()) for t in r["tags"]]
            for g in targets:
                _add(g, r)
    out = {"all": _finish(groups["all"])}
    for name in ("by_tier", "by_kind", "by_field", "by_tag"):
        out[name] = {k: _finish(g) for k, g in groups[name].items()}
    seconds = [(d["usage"] or {}).get("seconds") or 0.0 for d in scored]

    def total(key: str):
        return sum((d["usage"] or {}).get(key) or 0 for d in scored)

    out["usage"] = {
        "calls": total("calls"),
        "prompt_tokens": total("prompt_tokens"),
        "completion_tokens": total("completion_tokens"),
        "seconds": sum(seconds),
        "seconds_p50": _percentile(seconds, 50),
        "seconds_p95": _percentile(seconds, 95),
    }
    errors = [f"{d['doc']}: {e}" for d in scored for e in d["contract_errors"]]
    out["contract_errors"] = {"n": len(errors), "items": errors}
    return out


_LIST_COUNTS = (
    "lists route_right truncated errors items_golden items_predicted items_matched retired_items cells right covered "
    "copy_scored copy_errors evidence_scored evidence_ok high high_wrong absent_n given_value given_verified"
)


def _list_group() -> dict:
    g = {k: 0 for k in _LIST_COUNTS.split()}
    g["stages"] = dict.fromkeys(STAGES, 0)
    g["checks"] = dict.fromkeys(("passed", "failed", "incomplete"), 0)
    g["error_codes"] = {}
    return g


def _add_list(g: dict, lr: dict) -> None:
    g["lists"] += 1
    g["route_right"] += lr["route"] is not None and lr["route"] == lr["route_expected"]
    g["truncated"] += lr["truncated"]
    if lr["error"] is not None:
        g["errors"] += 1
        g["error_codes"][lr["error"]] = g["error_codes"].get(lr["error"], 0) + 1
    for status in lr["checks"]:
        g["checks"][status] = g["checks"].get(status, 0) + 1
    g["items_golden"] += lr["golden_items"]
    g["items_predicted"] += lr["predicted_items"] - lr.get("absorbed", 0)
    g["items_matched"] += lr["matched"]
    g["retired_items"] += lr.get("retired_items", 0)


def _add_cell(g: dict, c: dict) -> None:
    high = c["verified"] if c["item"] == "present" else c["status"] == "verified"
    high = high and c["confidence"] == "high"
    if c["item"] == "absent":
        g["absent_n"] += 1
        g["given_value"] += c["given_value"]
        g["given_verified"] += c["given_verified"]
        high = high and c["given_verified"]
        wrong = True
    elif c["item"] == "extra":
        wrong = True
    else:
        g["cells"] += 1
        g["right"] += c["right"]
        g["covered"] += c["covered"]
        if c["copy_error"] is not None:
            g["copy_scored"] += 1
            g["copy_errors"] += c["copy_error"]
        if c["evidence_ok"] is not None:
            g["evidence_scored"] += 1
            g["evidence_ok"] += c["evidence_ok"]
        if c["stage"]:
            g["stages"][c["stage"]] += 1
        high = high and c["matched"]
        wrong = not c["right"] or c["copy_error"] is True
    if high:
        g["high"] += 1
        g["high_wrong"] += wrong


def _finish_list(g: dict) -> dict:
    g["recall"] = _rate(g["items_matched"], g["items_golden"])
    g["precision"] = _rate(g["items_matched"], g["items_predicted"])
    g["recall_ci"] = wilson(g["items_matched"], g["items_golden"])
    g["precision_ci"] = wilson(g["items_matched"], g["items_predicted"])
    g["accuracy"] = _rate(g["right"], g["cells"])
    g["coverage"] = _rate(g["covered"], g["cells"])
    g["accuracy_ci"] = wilson(g["right"], g["cells"])
    g["copy_error_rate"] = _rate(g["copy_errors"], g["copy_scored"])
    g["copy_error_ci"] = wilson(g["copy_errors"], g["copy_scored"])
    g["evidence_accuracy"] = _rate(g["evidence_ok"], g["evidence_scored"])
    g["high_wrong_rate"] = _rate(g["high_wrong"], g["high"])
    g["high_wrong_ci"] = wilson(g["high_wrong"], g["high"])
    g["absent_given_rate"] = _rate(g["given_value"], g["absent_n"])
    return g


def variant_label(v: dict) -> str:
    """A long invoice's layout as words: "ruled, header repeated, box top" (totals alone is added when true). A
    nested document's variant carries its own `label`."""
    if "label" in v:
        return v["label"]
    parts = ["ruled" if v.get("ruled") else "unruled", "header repeated" if v.get("header_repeated") else "header once",
             f"box {v.get('info_box') or 'none'}"]
    return ", ".join(parts + (["totals alone"] if v.get("totals_alone") else []))


def summarize_lists(scored: list[dict]) -> dict | None:
    """Groups of list measures, flat by name (all, tier:, kind:, layout:, route:, list:, key:, tag:, variant:); None
    when no document has a list. Retired lists are left out. Items and list-level counts fill the groups a whole list
    belongs to (not key: and tag:, which hold cells only)."""
    groups: dict[str, dict] = {}

    def group(name):
        return groups.setdefault(name, _list_group())

    seen = False
    for doc in scored:
        for lr in doc.get("lists") or []:
            if lr["retired"]:
                continue
            seen = True
            names = ["all", f"tier:{doc['tier']}", f"kind:{doc['kind']}", f"layout:{lr.get('layout')}",
                     f"route:{lr['route_expected']}", f"list:{lr['list']}"]
            if lr["variant"]:
                names.append(f"variant:{variant_label(lr['variant'])}")
            for name in names:
                _add_list(group(name), lr)
            for c in doc["list_cells"]:
                if c["list"] != lr["list"]:
                    continue
                for name in names + [f"key:{c['key']}"] + [f"tag:{t}" for t in c["tags"]]:
                    _add_cell(group(name), c)
    if not seen:
        return None
    order = ("all", "tier:", "kind:", "layout:", "route:", "list:", "key:", "tag:", "variant:")
    names = sorted(groups, key=lambda n: (next(i for i, o in enumerate(order) if n.startswith(o)), n))
    return {n: _finish_list(groups[n]) for n in names}


# ---- analyses: pure functions over a run directory's files ----

BANDS = ((0.5, "<0.5"), (0.8, "0.5-0.8"), (0.9, "0.8-0.9"), (0.95, "0.9-0.95"), (0.99, "0.95-0.99"))
TOP_BAND = ">=0.99"
BAND_NAMES = tuple(name for _, name in BANDS) + (TOP_BAND,)
PAGE_BINS = ((1, 1, "1"), (2, 10, "2-10"), (11, 50, "11-50"), (51, 150, "51-150"), (151, 10**9, ">150"))
MIN_AUROC = 5


def _pcts(values: list[float]) -> dict:
    return {"n": len(values), "p50": _percentile(values, 50), "p95": _percentile(values, 95)}


def band(value: float) -> str:
    """The confidence band a probability falls in."""
    return next((name for edge, name in BANDS if value < edge), TOP_BAND)


def auroc(right: list[float], wrong: list[float], minimum: int = MIN_AUROC) -> float | None:
    """The chance a right field's score is above a wrong one's (ties count half); None under `minimum` of either."""
    if len(right) < minimum or len(wrong) < minimum:
        return None
    ranked = sorted([(v, True) for v in right] + [(v, False) for v in wrong], key=lambda x: x[0])
    total, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        total += (i + 1 + j) / 2 * sum(1 for _, r in ranked[i:j] if r)  # average rank of the tied run
        i = j
    return (total - len(right) * (len(right) + 1) / 2) / (len(right) * len(wrong))


def _band_table(rows: list[tuple[float | None, bool]]) -> dict:
    """Right and wrong counts per band for (score, is_wrong) rows, the rows with no score, and the AUROC."""
    out = {"bands": {n: {"right": 0, "wrong": 0} for n in BAND_NAMES}, "null": {"right": 0, "wrong": 0}}
    right, wrong = [], []
    for score, is_wrong in rows:
        key = "wrong" if is_wrong else "right"
        if score is None:
            out["null"][key] += 1
            continue
        out["bands"][band(score)][key] += 1
        (wrong if is_wrong else right).append(score)
    out["auroc"] = auroc(right, wrong)
    return out


def confidence_bands(scored: list[dict]) -> dict:
    """Over verified present fields, per signal, all and by field type: right and wrong per band."""
    rows = [r for d in scored for r in d["records"] if r["item"] == "present" and r["verified"]]
    signals = {"extract_confidence": "extract_confidence", "block": "signal_block", "value": "signal_value"}
    out = {}
    for name, key in signals.items():
        pairs = [(r["type"], r[key], not r["right"] or r["copy_error"] is True) for r in rows]
        by_type = {t: _band_table([(s, w) for tt, s, w in pairs if tt == t]) for t in sorted({t for t, _, _ in pairs})}
        out[name] = {"all": _band_table([(s, w) for _, s, w in pairs]), "by_type": by_type}
    return out


def token_fit(rows: list[tuple[int, float, float]]) -> dict | None:
    """Least squares prompt_tokens ~ k0 + k_text * text + k_table * table over (tokens, text, table) rows. An all-zero
    column (no tables) is left out and its k is None; None when the rows can't pin the rest down."""
    cols = [c for c in (1, 2) if any(r[c] for r in rows)]
    if len(rows) < 2 + len(cols):
        return None
    x = np.array([[1.0] + [r[c] for c in cols] for r in rows])
    beta, _, rank, _ = np.linalg.lstsq(x, np.array([float(r[0]) for r in rows]), rcond=None)
    if rank < x.shape[1]:
        return None
    names = ["k0"] + [("k_text", "k_table")[c - 1] for c in cols]
    k = dict(zip(names, (round(float(b), 6) for b in beta), strict=True))
    return {"k0": k["k0"], "k_text": k.get("k_text"), "k_table": k.get("k_table"), "n": len(rows)}


def token_stats(calls: list[dict], model_len: int | None) -> dict:
    """Prompt and reply tokens, truncations, HTTP errors and cached share over a run's calls (probes apart)."""
    chat = [c for c in calls if c["kind"] != "probe"]
    group = [c for c in chat if c["kind"] == "group" and c["prompt_tokens"] is not None]
    out: dict = {"group_calls": len([c for c in chat if c["kind"] == "group"]), "with_usage": len(group)}
    ratios = [c["prompt_tokens"] / c["prompt_chars"] for c in group if c["prompt_chars"]]
    out["tokens_per_char_p50"] = _percentile(ratios, 50)
    out["fit"] = token_fit(
        [(c["prompt_tokens"], c["prompt_chars"] - c["table_chars"], c["table_chars"]) for c in group]
    )
    out["doc_fit"] = token_fit(
        [(c["prompt_tokens"], c["doc_chars"] - c["table_chars"], c["table_chars"]) for c in group]
    )
    used = [c for c in chat if c["prompt_tokens"] is not None]
    out["model_len"] = model_len
    out["max_prompt_tokens"] = max((c["prompt_tokens"] for c in used), default=None)
    out["max_total_tokens"] = max((c["prompt_tokens"] + (c["completion_tokens"] or 0) for c in used), default=None)
    by_fields: dict[int, list[float]] = {}
    for c in group:
        if c["completion_tokens"] is not None:
            by_fields.setdefault(c["fields"], []).append(c["completion_tokens"])
    out["completion_by_fields"] = {
        str(k): {**_pcts(v), "max": max(v)} for k, v in sorted(by_fields.items())
    }
    out["truncations"] = sum(c["finish_reason"] == "length" for c in chat)
    errors = Counter(str(c["http_status"] if c["http_status"] not in (None, 200) else c["error"])
                     for c in chat if c["error"] or c["http_status"] not in (None, 200))
    out["errors"] = dict(sorted(errors.items()))
    cached = [c for c in used if c["cached_tokens"] is not None]
    prompt = sum(c["prompt_tokens"] for c in cached)
    out["cached"] = (
        {"calls": len(cached), "cached_tokens": sum(c["cached_tokens"] for c in cached), "prompt_tokens": prompt,
         "share": sum(c["cached_tokens"] for c in cached) / prompt if prompt else None}
        if cached else None
    )
    return out


def time_stats(results: list[dict], calls: list[dict]) -> dict:
    """Seconds per document by page count, per call by kind, and the index seconds."""
    done = [r for r in results if r["extraction"]]
    docs = [
        {"doc": r["doc"], "repeat": r["repeat"], "pages": r["pages"], "calls": r["extraction"]["usage"]["calls"],
         "seconds": r["seconds"]}
        for r in done
    ]
    by_pages = {name: _pcts([d["seconds"] for d in docs if lo <= d["pages"] <= hi]) for lo, hi, name in PAGE_BINS}
    chat = [c for c in calls if c["kind"] != "probe" and c["seconds"] is not None and not c["error"]]
    kinds = sorted({c["kind"] for c in chat})
    index = [r["index_seconds"] for r in results if r["index_seconds"] is not None]
    return {
        "documents": docs,
        "by_pages": by_pages,
        "call_seconds": {k: _pcts([c["seconds"] for c in chat if c["kind"] == k]) for k in kinds},
        "index": {**_pcts(index), "total": sum(index), "max": max(index, default=None)},
    }


def schema_validity(results: list[dict]) -> dict:
    """Documents whose result failed the result schema, with counts by issue code."""
    done = [r for r in results if r["extraction"]]
    bad = [r for r in done if not r["extraction"]["schema_valid"]]
    codes = Counter(i["code"] for r in bad for i in r["extraction"]["schema_issues"])
    return {
        "documents": len(done), "invalid": len(bad), "codes": dict(sorted(codes.items())),
        "docs": [f"{r['doc']}#{r['repeat']}" for r in bad],
    }


def repair_stats(scored: list[dict], calls: list[dict]) -> dict:
    """Repaired fields and their precision, repair calls, and coverage without the repaired-and-right fields."""
    rows = [r for d in scored for r in d["records"] if r["item"] == "present"]
    repaired = [r for r in rows if r["repaired"]]
    covered = sum(r["covered"] for r in rows)
    mine = [c for c in calls if c["kind"] == "repair"]
    return {
        "fields": len(repaired), "right": sum(r["right"] for r in repaired),
        "calls": len(mine), "call_seconds": sum(c["seconds"] or 0 for c in mine),
        "coverage": _rate(covered, len(rows)),
        "coverage_without_repaired_right": _rate(covered - sum(r["covered"] for r in repaired), len(rows)),
    }


def build_summary(scored: list[dict], results: list[dict], calls: list[dict], model_len: int | None) -> dict:
    """Every analysis of one run."""
    summary = {
        "runs": {
            "results": len(results), "scored": len(scored), "repeats": max((r["repeat"] for r in results), default=0),
            "skipped": [
                {"doc": r["doc"], "repeat": r["repeat"], "reason": r["skipped"]} for r in results if r["skipped"]
            ],
            "strategies": dict(Counter(r["extraction"]["processing"]["strategy"] for r in results if r["extraction"])),
        },
        "scores": summarize(scored),
        "schema": schema_validity(results),
        "tokens": token_stats(calls, model_len),
        "time": time_stats(results, calls),
        "confidence": confidence_bands(scored),
        "repair": repair_stats(scored, calls),
    }
    if lists := summarize_lists(scored):
        summary["lists"] = lists
    return summary


def headline(label: str, summary: dict) -> str:
    """One row: the run's overall measures."""
    a = summary["scores"]["all"]
    row = (f"{label:<28} docs {summary['runs']['scored']:>4}  fields {a['n']:>5}  accuracy {_f(a['accuracy'])}  "
           f"coverage {_f(a['coverage'])}  copy errors {_f(a['copy_error_rate'])}  "
           f"absent given {_f(a['absent_given_rate'])}  evidence {_f(a['evidence_accuracy'])}")
    if "lists" in summary:
        la = summary["lists"]["all"]
        row += (f"  item recall {_f(la['recall'])}  cell accuracy {_f(la['accuracy'])}  "
                f"high wrong {_f(la['high_wrong_rate'])}")
    return row


def flips(first: list[dict], second: list[dict]) -> dict:
    """Per kind, the present fields (of documents both runs scored) that changed from the first run to the second."""

    def index(scored):
        return {(d["doc"], d["repeat"], r["path"]): (d["kind"], r)
                for d in scored for r in d["records"] if r["item"] == "present"}

    a, b = index(first), index(second)
    keys = ("right_to_wrong", "wrong_to_right", "covered_to_not", "not_to_covered")
    out: dict = {"all": dict.fromkeys(keys, 0)}
    out["all"]["n"] = 0
    for key in sorted(a.keys() & b.keys()):
        kind, x = a[key]
        y = b[key][1]
        row = out.setdefault(kind, {**dict.fromkeys(keys, 0), "n": 0})
        for target in (out["all"], row):
            target["n"] += 1
            target["right_to_wrong"] += x["right"] and not y["right"]
            target["wrong_to_right"] += y["right"] and not x["right"]
            target["covered_to_not"] += x["covered"] and not y["covered"]
            target["not_to_covered"] += y["covered"] and not x["covered"]
    return out


# ---- run directories ----


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def result_name(stem: str, repeat: int) -> str:
    return f"{stem}.json" if repeat == 1 else f"{stem}.r{repeat}.json"


def read_results(run_dir: Path) -> list[dict]:
    """The run's result files, by document and repeat."""
    out = [read_json(p) for p in (run_dir / "results").glob("*.json")]
    return sorted(out, key=lambda r: (r["doc"], r["repeat"]))


def read_calls(run_dir: Path) -> list[dict]:
    path = run_dir / "calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def load_goldens(golden_dir: Path, tier: str) -> dict[str, dict]:
    """Stem -> golden file of a tier, from a folder of golden files."""
    out = {}
    for path in sorted(golden_dir.glob("*.json")):
        golden = read_json(path)
        if golden.get("tier") == tier:
            out[path.stem] = golden
    return out


def parse_blocks(path: Path) -> list[dict]:
    """The blocks of a cached parse, as dicts (the file is ParseResponse.model_dump_json())."""
    return [b for c in read_json(path)["result"]["chunks"] for b in c["blocks"]]


def score_results(results: list[dict], goldens: dict[str, dict], root: Path) -> list[dict]:
    """Score each finished result against its golden file and the cached parse's blocks."""
    scored, held = [], (None, None)
    for r in results:
        if not r["extraction"]:
            continue
        if held[0] != r["doc"]:
            held = (r["doc"], parse_blocks(root / "parsed" / f"{r['doc']}.json"))
        doc = score_document(goldens[r["doc"]], r["extraction"], held[1])
        doc["repeat"] = r["repeat"]
        scored.append(doc)
    return scored


def summarize_run(run_dir: Path) -> dict:
    """The run's summary, from config.json, results/ and calls.jsonl, the golden files and the parse cache."""
    config = read_json(run_dir / "config.json")
    goldens = load_goldens(Path(config["golden_dir"]), config["tier"])
    results = read_results(run_dir)
    scored = score_results(results, goldens, Path(config["root"]))
    summary = build_summary(scored, results, read_calls(run_dir), config["constants"]["MAX_MODEL_LEN"])
    return json.loads(json.dumps(summary))  # as it reads back from summary.json


# ---- inputs: documents and the parse cache ----

HOME = Path.home()
FIELD_EVAL = HOME / "datasets" / "field-eval"
TIER_ROOTS = {"A": HOME / "datasets" / "m3-eval", "B": FIELD_EVAL / "m3"}
FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
GOLDEN_A = FIXTURES / "extract_golden"
GOLDEN_A_LISTS = FIXTURES / "extract_golden_lists"
PDFS_A = FIXTURES / "generated" / "extract"
SIZE = 1000  # the chunk set an extract job makes: RetrievalConfig's default size, no table summaries


def tier_b_pdf(stem: str, manifest: dict[str, dict], data_dir: Path) -> Path:
    """A Tier B document's PDF: the manifest entry's own path, else pdfs/<id>.pdf; a scan twin is pdfs/<id>_scan.pdf."""
    if stem.endswith("_scan"):
        return data_dir / "pdfs" / f"{stem}.pdf"
    if stem not in manifest:
        raise ValueError(f"{stem} is not in the manifest")
    pdf = manifest[stem]["pdf"]
    return Path(pdf["path"]) if "path" in pdf else data_dir / "pdfs" / f"{stem}.pdf"


def golden_folder(tier: str, lists: bool = False, data_dir: Path = FIELD_EVAL) -> Path:
    """The folder of a tier's golden files: version 1, or with `lists` version 2 (Tier B's labels-lists)."""
    if tier == "A":
        return GOLDEN_A_LISTS if lists else GOLDEN_A
    return data_dir / ("labels-lists" if lists else "labels")


def select_documents(
    tier: str, split: str | None = None, docs: list[str] | None = None, kinds: list[str] | None = None, *,
    golden_dir: Path | None = None, data_dir: Path = FIELD_EVAL, pdf_dir: Path = PDFS_A, lists: bool = False,
) -> list[dict]:
    """The documents of a run: {stem, golden, pdf}, by stem. Tier B needs a split; an unknown stem is an error."""
    if tier == "B" and split not in ("dev", "holdout"):
        raise ValueError("Tier B needs --split dev or holdout")
    if tier == "A" and split:
        raise ValueError("--split is for Tier B")
    folder = golden_dir or golden_folder(tier, lists, data_dir)
    if not folder.is_dir():
        note = " (Tier B's list labels are made in M4 phase 6c)" if lists else ""
        raise ValueError(f"the golden folder {folder} does not exist{note}")
    goldens = load_goldens(folder, tier)
    unknown = [d for d in docs or [] if d not in goldens]
    if unknown:
        raise ValueError("no golden file for " + ", ".join(unknown))
    manifest = {e["id"]: e for e in read_json(data_dir / "manifest.json")} if tier == "B" else {}
    out = []
    for stem, golden in goldens.items():
        if (docs and stem not in docs) or (kinds and golden["kind"] not in kinds):
            continue
        if tier == "B" and golden.get("split") != split:
            continue
        pdf = pdf_dir / golden["doc"] if tier == "A" else tier_b_pdf(stem, manifest, data_dir)
        out.append({"stem": stem, "golden": golden, "pdf": pdf})
    return out


def _eval_search():
    """tools/eval_search.py: its parse() and index(), imported when run as a script (tools/ is on the path) or not."""
    try:
        import eval_search
    except ModuleNotFoundError:
        from tools import eval_search
    return eval_search


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def parsed_folder(mode: str | None) -> str:
    """The parse cache's folder: vision parses keep their own, so switching modes keeps both caches."""
    return "parsed-vision" if mode == "vision" else "parsed"


def cached_parse(item: dict, root: Path, parse=None, mode: str | None = "fast"):
    """(ParseResponse, "cached" | "parsed", seconds): the cached parse when its PDF hash and the mode's parse version
    match, else a fresh one (eval_search.parse, in `mode`) written to the cache."""
    mode = mode or "fast"
    from lexer_studio.parse.version import parse_version
    from lexer_studio.schema import ParseResponse

    folder = root / parsed_folder(mode)
    folder.mkdir(parents=True, exist_ok=True)
    body, meta = folder / f"{item['stem']}.json", folder / f"{item['stem']}.meta.json"
    sha = hashlib.sha256(item["pdf"].read_bytes()).hexdigest()
    if body.exists() and meta.exists():
        have = read_json(meta)
        if have.get("pdf_sha256") == sha and have.get("parse_version") == parse_version(mode):
            return ParseResponse.model_validate_json(body.read_text()), "cached", have.get("seconds")
    started = time.perf_counter()
    response = (parse or functools.partial(_eval_search().parse, mode=mode))(item["pdf"])
    seconds = round(time.perf_counter() - started, 2)
    _write_atomic(body, response.model_dump_json())
    stage = response.processing.timeout_stage if response.processing else None
    _write_atomic(meta, json.dumps({
        "pdf_sha256": sha, "parse_version": parse_version(mode), "seconds": seconds, "pages": response.usage.num_pages,
        "status": response.status, "timeout_stage": stage,
    }))
    return response, "parsed", seconds


def index_document(session, response, root: Path, stem: str):
    """(chunk set, embedding seconds or None): the document's entries embedded (or their cached vectors) and stored."""
    from lexer_studio.gpu import models
    from lexer_studio.retrieval import chunking, indexing

    out = chunking.entries(response, SIZE, {})
    meta = {"chunker": chunking.VERSION, "size": SIZE, "embedding_model": indexing.embedding_model(),
            "entries": len(out)}
    (root / "parsed").mkdir(parents=True, exist_ok=True)
    npy = root / "parsed" / f"{stem}.vectors.npy"
    meta_path = root / "parsed" / f"{stem}.vectors.meta.json"
    vectors, seconds = None, None
    if npy.exists() and meta_path.exists() and read_json(meta_path) == meta:
        array = np.load(npy)
        if array.shape[0] == len(out):
            vectors = array.tolist()
    if vectors is None:
        started = time.perf_counter()
        vectors = []
        for i in range(0, len(out), models.BATCH):
            vectors += models.embed([e.embed for e in out[i : i + models.BATCH]]).vectors
        seconds = round(time.perf_counter() - started, 2)
        np.save(npy, np.asarray(vectors, dtype=np.float32))
        meta_path.write_text(json.dumps(meta))
    return _eval_search().index(session, out, vectors, SIZE, response.usage.num_pages, 1), seconds


# ---- knobs and the call recorder ----

KNOB_CONSTANTS = (("budget", "CONTEXT_TOKENS"), ("reply_tokens", "REPLY_TOKENS"),
                  ("timeout", "TIMEOUT_S"))
CALL_KEYS = (
    "doc", "repeat", "kind", "step", "fields", "prompt_chars", "doc_chars", "table_chars", "prompt_tokens",
    "cached_tokens", "completion_tokens", "finish_reason", "http_status", "error", "seconds", "started", "thinking",
)
TABLE_LINE = re.compile(r"\[[^\]\n]+\] Table (?:row|header):")
REPAIR_NOTE = "Your previous answer for"


def apply_knobs(knobs: dict, setattr=setattr) -> None:
    """Set the library's constants for this run, where the library reads them. `setattr` is replaceable so tests can
    pass monkeypatch.setattr."""
    from lexer_studio.extract import context, groups, run

    if knobs.get("group_size"):
        size = knobs["group_size"]
        setattr(run, "group_leaves", lambda compiled: groups.group_leaves(compiled, size))
    for key, name in KNOB_CONSTANTS:
        if knobs.get(key) is not None:
            setattr(run, name, knobs[key])
    if knobs.get("hits"):
        setattr(run, "search_context", functools.partial(context.search_context, hits=knobs["hits"]))
    if knobs.get("strategy") in ("document", "search"):
        forced = knobs["strategy"]
        setattr(run, "choose_strategy", lambda view, budget=None: forced)
    if knobs.get("front") is not None:
        setattr(context, "FRONT_TOKENS", knobs["front"])
    if knobs.get("instruction"):
        setattr(run, "INSTRUCTION", knobs["instruction"])


def constants_in_effect(knobs: dict) -> dict:
    from lexer_studio.extract import context, groups, run
    from lexer_studio.gpu import models

    return {
        "REPLY_TOKENS": run.REPLY_TOKENS, "MAX_MODEL_LEN": models.prompt_size("")[1], "TIMEOUT_S": run.TIMEOUT_S,
        "CONTEXT_TOKENS": run.CONTEXT_TOKENS,
        "HITS": knobs.get("hits") or context.SEARCH_HITS, "GROUP_SIZE": knobs.get("group_size") or groups.GROUP_SIZE,
        "CONCURRENCY": knobs.get("concurrency") or run.CONCURRENCY, "IN_FLIGHT_TOKENS": run.IN_FLIGHT_TOKENS,
        "REPAIR": bool(knobs.get("repair")),
        "STRATEGY": knobs.get("strategy") or "auto", "THINKING": bool(knobs.get("thinking")),
        "FRONT_TOKENS": context.FRONT_TOKENS, "INSTRUCTION_SHA256": hashlib.sha256(run.INSTRUCTION.encode()).hexdigest(),
    }


def auto_strategy(response, compiled) -> str:
    """The strategy the library would choose unforced: the knob may replace run.choose_strategy."""
    from lexer_studio.extract import context, run

    view, _, _, budgets, _ = run._plan(response, compiled, None)
    return context.choose_strategy(view, min((b for b in budgets if b > 0), default=run.CONTEXT_TOKENS))


def prompt_facts(prompt: str) -> dict:
    """Numbers about a prompt, never its text: its length, the fields listed, the document's characters and the
    characters of its table lines. A repair prompt carries our repair note after the document."""
    start = prompt.find("Document:\n```\n")
    document = ""
    after = prompt
    if start >= 0:
        start += len("Document:\n```\n")
        end = prompt.find("\n```", start)  # every document line starts with "[": nothing in it closes the fence
        document, after = prompt[start:end], prompt[end:]
    fields = after.rsplit("\n\nFields:\n", 1)[1] if "\n\nFields:\n" in after else ""
    return {
        "prompt_chars": len(prompt),
        "doc_chars": len(document),
        "table_chars": sum(len(line) for line in document.split("\n") if TABLE_LINE.match(line)),
        "fields": sum(line.startswith("- ") for line in fields.split("\n")),
        "repair": REPAIR_NOTE in after,
    }


class CallRecorder:
    """Records each chat call (numbers and fixed labels only) to calls.jsonl, from any thread. Wraps models._post."""

    def __init__(self, path: Path | None = None, thinking: bool = False):
        self.path, self.thinking = path, thinking
        self.calls: list[dict] = []
        self.doc: str | None = None
        self.repeat = 1
        self.probe_step: int | None = None
        self._lock = threading.Lock()
        self._t0 = time.perf_counter()

    def start_document(self, doc: str, repeat: int) -> None:
        self.doc, self.repeat = doc, repeat

    def _add(self, rec: dict) -> None:
        with self._lock:
            self.calls.append(rec)
            if self.path is not None:
                with self.path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")

    def wrap(self, post):
        from lexer_studio.extract import lists

        def wrapped(base_url, path, body, timeout):
            if path != "/v1/chat/completions":
                return post(base_url, path, body, timeout)
            if self.thinking:
                body.setdefault("chat_template_kwargs", {})["enable_thinking"] = True
            content = body["messages"][0]["content"]
            facts = prompt_facts(content if isinstance(content, str) else "")
            text = content if isinstance(content, str) else ""
            kind = (
                "probe" if self.probe_step is not None
                else "list_map" if lists.INSTRUCTION in text
                else "list_text" if lists.TEXT_INSTRUCTION in text
                else "repair" if facts["repair"] else "group"
            )
            rec = {
                "doc": self.doc, "repeat": self.repeat, "kind": kind, "step": self.probe_step,
                "fields": facts["fields"], "prompt_chars": facts["prompt_chars"], "doc_chars": facts["doc_chars"],
                "table_chars": facts["table_chars"], "prompt_tokens": None, "cached_tokens": None,
                "completion_tokens": None, "finish_reason": None, "http_status": None, "error": None,
                "seconds": None, "started": round(time.perf_counter() - self._t0, 3), "thinking": self.thinking,
            }
            began = time.perf_counter()
            try:
                out = post(base_url, path, body, timeout)
            except Exception as e:
                rec["seconds"] = round(time.perf_counter() - began, 3)
                response = getattr(e, "response", None)
                rec["http_status"] = getattr(response, "status_code", None)
                rec["error"] = type(e).__name__
                self._add(rec)
                raise
            rec["seconds"] = round(time.perf_counter() - began, 3)
            usage = out.get("usage") or {}
            rec["http_status"] = 200
            rec["prompt_tokens"] = usage.get("prompt_tokens")
            rec["completion_tokens"] = usage.get("completion_tokens")
            rec["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            rec["finish_reason"] = ((out.get("choices") or [{}])[0]).get("finish_reason")
            self._add(rec)
            return out

        return wrapped


# ---- one document ----


def blocks_of(response) -> list[dict]:
    return [b.model_dump() for c in response.result.chunks for b in c.blocks]


def run_document(
    item: dict, response, *, results_dir: Path, session, root: Path, recorder: CallRecorder, repeat: int = 1,
    strategy: str = "auto", repair: bool = False, concurrency: int | None = None,
):
    """Extract one document and write its result file: (result, scored or None when skipped). A forced `document`
    strategy skips a document whose automatic strategy is search. Raises models.ModelServerUnavailable."""
    from lexer_studio.extract import context, run
    from lexer_studio.extract.schema import compile_schema

    golden = item["golden"]
    compiled = compile_schema(golden["schema"])
    view = context.document_view(response)
    auto = auto_strategy(response, compiled)
    result = {
        "doc": item["stem"], "repeat": repeat, "pages": response.usage.num_pages,
        "doc_chars": sum(len(line.text) for line in view.lines), "auto_strategy": auto, "skipped": None,
        "index_seconds": None, "seconds": 0.0, "extraction": None,
    }
    scored = None
    if strategy == "document" and auto == "search":
        result["skipped"] = "does not fit"
    else:
        recorder.start_document(item["stem"], repeat)
        chunk_set = None
        if run.needs_search(response, compiled):
            chunk_set, result["index_seconds"] = index_document(session, response, root, item["stem"])
        started = time.perf_counter()
        # image stays False: every golden input is a PDF.
        extraction = run.extract(
            response, compiled, None, session=session, chunk_set=chunk_set, repair=repair,
            concurrency=concurrency or run.CONCURRENCY,
        )
        result["seconds"] = round(time.perf_counter() - started, 2)
        result["extraction"] = asdict(extraction)
        scored = score_document(golden, result["extraction"], blocks_of(response))
        scored["repeat"] = repeat
    write_json(results_dir / result_name(item["stem"], repeat), result)
    return result, scored


# ---- the prefix probe ----


def probe_prompts(item: dict, response):
    """The first two groups' prompts as extract builds them, or (None, why) when the document can't be probed."""
    from lexer_studio.extract import run
    from lexer_studio.extract.schema import compile_schema

    compiled = compile_schema(item["golden"]["schema"])
    view, groups, parents, budgets, strategy = run._plan(response, compiled, None)
    if strategy != "document":
        return None, "strategy is search"
    if len(groups) < 2:
        return None, "fewer than two groups"
    contexts = run._contexts(strategy, view, groups, budgets, None, None)
    first_two = zip(groups[:2], contexts[:2], strict=True)
    return [run.build_prompt(g, parents, [x.text for x in c.lines], None) for g, c in first_two], None


def probe_document(item: dict, response, recorder: CallRecorder, rounds: int = 3) -> dict:
    """Per round the four probes' seconds, and step 3's prompt and cached tokens; {"skipped": why} if not probed."""
    from lexer_studio.config import settings
    from lexer_studio.extract import run
    from lexer_studio.gpu import models

    prompts, why = probe_prompts(item, response)
    if prompts is None:
        return {"skipped": why, "rounds": []}
    recorder.start_document(item["stem"], 1)
    out = []
    for _ in range(rounds):
        nonce, fresh = (f"Run {uuid.uuid4().hex}.\n" for _ in range(2))
        steps = ((1, nonce + prompts[0]), (2, nonce + prompts[0]), (3, nonce + prompts[1]), (4, fresh + prompts[1]))
        row: dict = {}
        for step, prompt in steps:
            body = {
                "model": settings.vlm_model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1,
                "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
            }
            recorder.probe_step = step
            began = time.perf_counter()
            try:
                reply = models._post(settings.vlm_url, "/v1/chat/completions", body, run.TIMEOUT_S)
            finally:
                recorder.probe_step = None
            row[f"t{step}"] = time.perf_counter() - began
            if step == 3:
                usage = reply.get("usage") or {}
                row["prompt_tokens"] = usage.get("prompt_tokens")
                row["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        out.append(row)
    return {"skipped": None, "rounds": out}


def probe_summary(per_doc: dict[str, dict]) -> dict:
    """Medians of t2/t1, t3/t4 and step 3's cached share, per document and over all rounds."""

    def ratios(rounds):
        return {
            "t2_t1": [r["t2"] / r["t1"] for r in rounds if r["t1"]],
            "t3_t4": [r["t3"] / r["t4"] for r in rounds if r["t4"]],
            "cached_share": [r["cached_tokens"] / r["prompt_tokens"] for r in rounds
                             if r.get("cached_tokens") is not None and r.get("prompt_tokens")],
        }

    def medians(rounds):
        return {k: _percentile(v, 50) for k, v in ratios(rounds).items()} | {"rounds": len(rounds)}

    docs = {d: ({"skipped": p["skipped"]} if p["skipped"] else medians(p["rounds"])) for d, p in per_doc.items()}
    every = [r for p in per_doc.values() for r in p["rounds"]]
    return {"documents": docs, "overall": medians(every)}


# ---- printing ----


def _f(x, digits: int = 3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _ci(ci) -> str:
    return "" if ci is None else f" (95% {ci[0]:.3f}-{ci[1]:.3f})"


def _group_row(name: str, g: dict) -> str:
    return (f"{name:<36} {g['n']:>5} {_f(g['accuracy'])} {_f(g['coverage'])} {g['verified_wrong']:>4} "
            f"{g['wrong_field']:>4} {g['stages']['parse']:>5} {g['stages']['context']:>5} "
            f"{g['stages']['extraction']:>5} {g['stages']['verification']:>5}  "
            f"{g['given_value']}/{g['absent_n']}")


def _table(title: str, rows: dict) -> list[str]:
    head = (f"{title:<36} {'n':>5} {'acc':>5} {'cov':>5} {'vbw':>4} {'wf':>4} {'parse':>5} {'ctx':>5} "
            f"{'extr':>5} {'verif':>5}  absent given")
    return ["", head] + [_group_row(k, g) for k, g in rows.items()]


def _list_row(name: str, g: dict) -> str:
    items = f"{g['items_golden']}/{g['items_predicted']}/{g['items_matched']}"
    return (f"{name:<48} {g['lists']:>5} {items:>13} {_f(g['recall']):>6} {_f(g['precision']):>6} {g['cells']:>6} "
            f"{_f(g['accuracy']):>6} {_f(g['coverage']):>6} {g['high']:>6} {_f(g['high_wrong_rate']):>6} "
            f"{g['copy_errors']:>5} {g['given_value']}/{g['absent_n']}")


def format_lists(lists: dict) -> list[str]:
    """The Lists section: one row per group, then the route, truncation, error and check counts of all lists."""
    head = (f"{'lists':<48} {'lists':>5} {'items G/P/M':>13} {'recl':>6} {'prec':>6} {'cells':>6} {'acc':>6} "
            f"{'cov':>6} {'high':>6} {'hiwr':>6} {'cerr':>5} absent given")
    out = ["", head] + [_list_row(k, g) for k, g in lists.items()]
    a = lists["all"]
    out.append("")
    out.append(f"items                        recall {a['items_matched']}/{a['items_golden']} = {_f(a['recall'])}"
               f"{_ci(a['recall_ci'])}; precision {a['items_matched']}/{a['items_predicted']} = {_f(a['precision'])}"
               f"{_ci(a['precision_ci'])}; placeholders {a['retired_items']}")
    out.append(f"cell accuracy                {a['right']}/{a['cells']} = {_f(a['accuracy'])}{_ci(a['accuracy_ci'])}")
    out.append(f"high cells wrong             {a['high_wrong']}/{a['high']} = {_f(a['high_wrong_rate'])}"
               f"{_ci(a['high_wrong_ci'])}")
    out.append(f"lists                        route right {a['route_right']}/{a['lists']}; truncated {a['truncated']}; "
               f"errors {a['errors']}" + "".join(f" {k} {n}" for k, n in sorted(a["error_codes"].items())))
    out.append("checks                       " + ", ".join(f"{k} {n}" for k, n in a["checks"].items()))
    return out


def format_report(s: dict) -> list[str]:
    """The printed tables of one run's summary: numbers, stems and schema paths only."""
    runs, sc = s["runs"], s["scores"]
    a = sc["all"]
    out = [f"{runs['scored']} documents scored of {runs['results']} results ({runs['repeats']} repeats); strategies "
           + ", ".join(f"{k} {v}" for k, v in sorted(runs["strategies"].items()))]
    for k in runs["skipped"]:
        out.append(f"  skipped {k['doc']} #{k['repeat']}: {k['reason']}")
    out += _table("overall", {"all": a})
    out += _table("by kind", sc["by_kind"])
    out += _table("by tag", sc["by_tag"])
    out += _table("by field (kind:path)", sc["by_field"])
    out.append("")
    out.append(f"absent fields given a value  {a['given_value']}/{a['absent_n']} = {_f(a['absent_given_rate'])}"
               f"{_ci(a['absent_given_ci'])}; verified {a['given_verified']}")
    out.append(f"copy errors                  {a['copy_errors']}/{a['copy_scored']} = {_f(a['copy_error_rate'])}"
               f"{_ci(a['copy_error_ci'])}")
    out.append(f"evidence accuracy            {a['evidence_ok']}/{a['evidence_scored']} = {_f(a['evidence_accuracy'])}")
    c = a["confidence"]
    out.append(f"confidence (verified)        high right {c['high']['right']} wrong {c['high']['wrong']}; "
               f"low right {c['low']['right']} wrong {c['low']['wrong']}")
    ce = sc["contract_errors"]
    out.append(f"contract errors              {ce['n']}" + "".join(f"\n  {i}" for i in ce["items"]))
    if "lists" in s:
        out += format_lists(s["lists"])
    v = s["schema"]
    out.append(f"\nresult schema invalid        {v['invalid']}/{v['documents']} documents; codes "
               + (", ".join(f"{k} {n}" for k, n in v["codes"].items()) or "none")
               + "".join(f"\n  {d}" for d in v["docs"]))
    out += format_tokens(s["tokens"]) + format_time(s["time"]) + format_confidence(s["confidence"])
    r = s["repair"]
    out.append(f"\nrepair: {r['fields']} fields repaired, {r['right']} right; {r['calls']} calls, "
               f"{r['call_seconds']:.1f}s; coverage {_f(r['coverage'])}, without the repaired-and-right "
               f"{_f(r['coverage_without_repaired_right'])}")
    return out


def _fit(fit) -> str:
    if fit is None:
        return "none"
    shown = ", ".join(f"{k} {fit[k]}" for k in ("k0", "k_text", "k_table") if fit[k] is not None)
    return f"{shown} (n {fit['n']})"


def format_tokens(t: dict) -> list[str]:
    out = [(f"\ntokens: {t['with_usage']} of {t['group_calls']} group calls with usage; prompt tokens per character "
            f"p50 {_f(t['tokens_per_char_p50'], 4)}"),
           f"  fit prompt ~ k0 + k_text*text + k_table*table chars: {_fit(t['fit'])}",
           f"  fit on the document part alone: {_fit(t['doc_fit'])}",
           (f"  max prompt {t['max_prompt_tokens']}, max prompt+reply {t['max_total_tokens']}, "
            f"model length {t['model_len']}")]
    out += [f"  reply tokens, {k} fields per call: n {v['n']} p50 {_f(v['p50'], 0)} p95 {_f(v['p95'], 0)} "
            f"max {v['max']}" for k, v in t["completion_by_fields"].items()]
    errors = ", ".join(f"{k} {n}" for k, n in t["errors"].items()) or "none"
    out.append(f"  truncated {t['truncations']}; errors {errors}")
    ca = t["cached"]
    shown = ("not reported" if ca is None else
             f"{ca['cached_tokens']} of {ca['prompt_tokens']} prompt tokens = {_f(ca['share'])} "
             f"over {ca['calls']} calls")
    out.append("  cached tokens " + shown)
    return out


def format_time(t: dict) -> list[str]:
    out = ["\ntime: seconds per document by pages"]
    out += [f"  {k:>7}: n {v['n']:>3} p50 {_f(v['p50'], 1)} p95 {_f(v['p95'], 1)}"
            for k, v in t["by_pages"].items() if v["n"]]
    out += [f"  calls {k}: n {v['n']} p50 {_f(v['p50'], 2)}s p95 {_f(v['p95'], 2)}s"
            for k, v in t["call_seconds"].items()]
    i = t["index"]
    out.append(f"  index: n {i['n']} total {i['total']:.1f}s max {_f(i['max'], 1)}s")
    out += [f"  {d['doc']} #{d['repeat']}: {d['pages']} pages, {d['calls']} calls, {d['seconds']}s"
            for d in t["documents"]]
    return out


def format_confidence(c: dict) -> list[str]:
    out = []
    for name, tables in c.items():
        out.append(f"\nconfidence by {name} (right/wrong per band; verified present fields); AUROC all "
                   f"{_f(tables['all']['auroc'])}")
        for kind, tab in {"all": tables["all"], **tables["by_type"]}.items():
            bands = "  ".join(f"{b} {tab['bands'][b]['right']}/{tab['bands'][b]['wrong']}" for b in BAND_NAMES)
            none = f"{tab['null']['right']}/{tab['null']['wrong']}"
            out.append(f"  {kind:<8} {bands}  none {none}  auroc {_f(tab['auroc'])}")
    return out


def format_flips(f: dict, first: str, second: str) -> list[str]:
    out = [f"\nflips {first} -> {second} by kind",
           f"{'kind':<20} {'n':>5} {'r->w':>5} {'w->r':>5} {'c->n':>5} {'n->c':>5}"]
    for kind, row in f.items():
        out.append(f"{kind:<20} {row['n']:>5} {row['right_to_wrong']:>5} {row['wrong_to_right']:>5} "
                   f"{row['covered_to_not']:>5} {row['not_to_covered']:>5}")
    return out


def format_probe(p: dict) -> list[str]:
    def line(name, m):
        if m.get("skipped"):
            return f"{name:<36} skipped: {m['skipped']}"
        return (f"{name:<36} rounds {m['rounds']:>3}  t2/t1 {_f(m['t2_t1'])}  t3/t4 {_f(m['t3_t4'])}  "
                f"step 3 cached share {_f(m['cached_share'])}")

    return [line(d, m) for d, m in p["documents"].items()] + ["", line("overall (medians)", p["overall"])]


# ---- try mode: a schema on any document, no labels (Phase 8) ----

REPO_ROOT = Path(__file__).resolve().parents[2]
UNVERIFIED, VERIFIED = (255, 140, 0), (0, 160, 60)  # overlay colours
STATUSES = ("verified", "unverified", "not_found", "error")


def refuse_out_inside_repo(out: Path) -> str | None:
    """A message when `out` is inside this git repository (it would hold the user's values and quotes), else None."""
    resolved = out.resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        return f"--out must be outside the git repository ({REPO_ROOT}): it holds values and quotes of your documents."
    return None


def try_items(files: list[Path]) -> list[dict]:
    """{stem, name, sha, pdf} per file; the stem is the file name's, with the hash start added to a repeated one."""
    out, seen = [], set()
    for path in files:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        stem = path.stem if path.stem not in seen else f"{path.stem}-{sha[:8]}"
        seen.add(stem)
        out.append({"stem": stem, "name": path.name, "sha": sha, "pdf": path})
    return out


def make_try_parse(root: Path, sha: str, mode: str | None = "fast"):
    """eval_search.parse's stand-in that keeps the page images and normalized.pdf in <root>/parsed/<sha>.work
    (parsed-vision for the vision mode)."""

    def parse(path: Path):
        from lexer_studio.parse import ingest
        from lexer_studio.parse.pipeline import parse_document

        data = path.read_bytes()
        content_type = ingest.sniff(data[:2048])
        if content_type is None:
            raise ValueError("not a PDF, PNG, JPEG or TIFF file")
        work = root / parsed_folder(mode) / f"{sha}.work"
        shutil.rmtree(work, ignore_errors=True)
        return parse_document(data, content_type, work, document_id="eval", job_id="eval", mode=mode or "fast")

    return parse


def try_response(extraction, compiled) -> dict:
    """The extraction as GET /v1/extractions/{id} gives it; ids that don't exist outside the API are null."""
    from lexer_studio.extract import identity

    return {
        "extraction_id": None, "job_id": None, "document_id": None, "parse_result_id": None,
        "status": extraction.status, "error": None, "stale": False, "schema_hash": compiled.schema_hash,
        "model": identity.model_id(), "extractor_version": identity.EXTRACTOR_VERSION,
        "schema_valid": extraction.schema_valid, "schema_issues": extraction.schema_issues,
        "result": extraction.result, "fields": extraction.fields, "usage": extraction.usage,
        "processing": extraction.processing, "lists": extraction.lists,
    }


def _one_line(text, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _shown_value(value) -> str:
    return "null" if value is None else value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _first_box(field: dict) -> dict | None:
    for item in field.get("evidence") or []:
        box = (item.get("cell") or {}).get("bbox") or item.get("bbox")
        if box:
            return box
    return None


def seen_text(index: dict[str, dict], ident: str) -> str:
    """The start of the text of a block or row id the model saw (a table with no content shows its cells)."""
    texts = id_texts(index, ident)
    return (texts[0] or " ".join(texts[1:])) if texts else ""


def field_rows(fields: dict[str, dict]) -> list[list[str]]:
    """path | value | status | confidence | page | quote, one row per field."""
    rows = []
    for path, f in fields.items():
        extract = (f.get("granular_confidence") or {}).get("extract_confidence")
        box = _first_box(f)
        evidence = f.get("evidence") or []
        rows.append([
            path, _one_line(_shown_value(f.get("value")), 40), f["status"],
            f"{f['confidence']} {_f(extract, 2)}" if extract is not None else f"{f['confidence']} -",
            str(box["page"]) if box else "-", _one_line(evidence[0]["quote"], 60) if evidence else "",
        ])
    return rows


def format_try(doc: dict, response: dict, blocks: list[dict]) -> list[str]:
    """The printed header and field table of one document, and the blocks seen for each not_found field."""
    fields, usage = response["fields"], response["usage"]
    by_status = Counter(f["status"] for f in fields.values())
    shown = ", ".join(f"{by_status[s]} {s}" for s in STATUSES if by_status[s])
    out = [f"== {doc['name']}: {doc['pages']} pages, {response['processing']['strategy']}, {usage['calls']} calls, "
           f"{usage['prompt_tokens'] + usage['completion_tokens']} tokens, {usage['seconds']}s; {shown or 'no fields'}"]
    head = ["path", "value", "status", "confidence", "page", "quote"]
    rows = [head] + field_rows(fields)
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    out += ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows]
    index = {b["id"]: b for b in blocks}
    for path, f in fields.items():
        if f["status"] == "not_found":
            ids = f.get("context_blocks") or []
            out.append(f"\nnot_found {path}: the model saw {len(ids)} blocks")
            out += [f"  {i}  {_one_line(seen_text(index, i), 80)}" for i in ids]
    for path, rec in (response.get("lists") or {}).items():
        err = (rec.get("error") or {}).get("code") or "none"
        checks = ", ".join(c["status"] for c in rec.get("checks") or []) or "none"
        out.append(f"\nlist {path}: route {rec['route']}, {len(rec['tables'])} tables, {rec['items']} items, "
                   f"truncated {rec['truncated']}, error {err}, checks {checks}")
    return out


def draw_overlays(fields: dict[str, dict], pages_dir: Path, out_dir: Path) -> list[Path]:
    """Page PNGs with each cited evidence box drawn (verified green, otherwise orange, labelled with the field path;
    a table value's cell box too), for every page a field cites. A bbox is normalized to the page image's frame."""
    from PIL import Image, ImageDraw

    cited: dict[int, list[tuple[str, tuple[int, int, int], dict]]] = {}
    for path, f in fields.items():
        for item in f.get("evidence") or []:
            ok = item.get("match") is not None and item.get("value_check") in ("match", "n/a")
            boxes = [item.get("bbox"), (item.get("cell") or {}).get("bbox")]
            for box in {json.dumps(b, sort_keys=True): b for b in boxes if b}.values():
                cited.setdefault(box["page"], []).append((path, VERIFIED if ok else UNVERIFIED, box))
    written = []
    for page, boxes in sorted(cited.items()):
        source = pages_dir / f"{page}.webp"
        if not source.exists():
            continue
        base = Image.open(source).convert("RGB")
        layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        w, h = base.size
        for path, colour, box in boxes:
            left, top = box["left"] * w, box["top"] * h
            right, bottom = left + box["width"] * w, top + box["height"] * h
            draw.rectangle((left, top, right, bottom), fill=(*colour, 50), outline=(*colour, 255), width=3)
            label = draw.textbbox((left, top), path)
            lw, lh = label[2] - label[0] + 6, label[3] - label[1] + 6
            y = top - lh if top - lh >= 0 else top
            draw.rectangle((left, y, left + lw, y + lh), fill=(*colour, 255))
            draw.text((left + 3, y + 3), path, fill=(255, 255, 255, 255))
        target = out_dir / f"page-{page}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB").save(target)
        written.append(target)
    return written


def try_summary_line(doc: dict, response: dict) -> str:
    fields = response["fields"].values()
    by_status = Counter(f["status"] for f in fields)
    by_conf = Counter(f["confidence"] for f in fields)
    return (f"{doc['name']}: " + ", ".join(f"{by_status[s]} {s}" for s in STATUSES) +
            f"; high {by_conf['high']} low {by_conf['low']}; {response['usage']['seconds']}s, "
            f"{response['usage']['calls']} calls")


def try_documents(
    items: list[dict], compiled, instructions: str | None, out: Path, *, overlay: bool = False,
    as_json: bool = False, session_factory=None, parse=None, say=print, parse_mode: str | None = "fast",
) -> int:
    """Parse (cached), extract and write/print each document; returns 0, or 1 when a document could not be parsed
    or extracted. Raises models.ModelServerUnavailable. `session_factory` is called only for a search document."""
    from lexer_studio.extract import run

    results = out / "results"
    results.mkdir(parents=True, exist_ok=True)
    failed, summaries, totals = 0, [], Counter()
    for item in items:
        pitem = {"stem": item["sha"], "pdf": item["pdf"]}
        try:
            response, how, parse_seconds = cached_parse(pitem, out, parse or make_try_parse(out, item["sha"], parse_mode), parse_mode)
        except Exception as e:  # noqa: BLE001  one bad file must not stop the rest
            say(f"== {item['name']}: parse failed ({type(e).__name__}: {_one_line(e, 200)})")
            failed += 1
            continue
        chunk_set, session = None, None
        try:
            if run.needs_search(response, compiled, instructions):
                session = session_factory()
                chunk_set, _ = index_document(session, response, out, item["sha"])
            from lexer_studio.parse import ingest

            image = ingest.sniff(item["pdf"].read_bytes()[:2048]) not in (None, ingest.PDF)
            started = time.perf_counter()
            extraction = run.extract(
                response, compiled, instructions, session=session, chunk_set=chunk_set, image=image
            )
            seconds = round(time.perf_counter() - started, 2)
        finally:
            if session is not None:
                session.close()
        body = try_response(extraction, compiled)
        doc = {"name": item["name"], "pages": response.usage.num_pages}
        stored = {"file": item["name"], "sha256": item["sha"], "pages": doc["pages"], "seconds": seconds,
                  "parse": {"how": how, "seconds": parse_seconds}, **body}
        write_json(results / f"{item['stem']}.json", stored)
        if as_json:
            say(json.dumps(stored, indent=2, ensure_ascii=False))
        else:
            say("\n".join(format_try(doc, body, blocks_of(response))) + "\n")
        if overlay:
            pages_dir = out / "parsed" / f"{item['sha']}.work" / "pages"
            written = draw_overlays(body["fields"], pages_dir, out / "overlays" / item["stem"])
            if not as_json:
                say(f"overlays: {len(written)} pages in {out / 'overlays' / item['stem']}"
                    + ("" if pages_dir.exists() else " (no page images kept for this parse: delete "
                       f"parsed/{item['sha']}.* and run again)"))
        summaries.append(try_summary_line(doc, body))
        counts = Counter(f["status"] for f in body["fields"].values()) + Counter(
            {"high": sum(f["confidence"] == "high" for f in body["fields"].values()),
             "calls": body["usage"]["calls"], "documents": 1})
        totals += counts
    if summaries:
        say("\n== summary\n" + "\n".join(summaries))
        say("total: " + ", ".join(f"{totals[s]} {s}" for s in STATUSES) + f"; high {totals['high']}; "
            f"{totals['calls']} calls; {totals['documents']} documents")
    return 1 if failed else 0


def try_main(args, parser) -> int:
    """--try: checks that need nothing from Lexer Studio's database come first, so a mistake costs nothing."""
    if args.out is None or args.schema is None:
        parser.error("--try needs --schema and --out.")
    if any(getattr(args, k) for k in ("tier", "resume", "rescore", "parse_only", "prefix_probe")):
        parser.error("--try doesn't go with --tier, --resume, --rescore, --parse-only or --prefix-probe.")
    if isinstance(args.json, Path):
        parser.error("--json takes no file with --try: it prints each response.")
    if message := refuse_out_inside_repo(args.out):
        sys.exit(message)
    missing = [str(p) for p in [args.schema, *args.try_files] if not p.is_file()]
    if missing:
        sys.exit("not a file: " + ", ".join(missing))
    from lexer_studio.extract.schema import SchemaError, compile_schema, load_schema_json

    try:
        compiled = compile_schema(load_schema_json(args.schema.read_bytes()))
    except (SchemaError, ValueError) as e:
        print("The schema is not valid:")
        for issue in getattr(e, "issues", None) or []:
            print(f"  {issue.path or '/'}  {issue.keyword}  {issue.message}")
        if not hasattr(e, "issues"):
            print(f"  {e}")
        return 1
    database_url = args.database_url or _eval_search().EVAL_DB
    if not database_url.rsplit("/", 1)[-1].endswith("_eval"):
        sys.exit("--database-url must name a database ending in _eval.")
    os.environ["LEXER_STUDIO_DATABASE_URL"] = database_url  # before lexer_studio reads its settings

    from lexer_studio.config import settings
    from lexer_studio.db import Base, SessionLocal, engine
    from lexer_studio.gpu import models

    if not engine.url.database.endswith("_eval"):
        sys.exit(f"The database engine names {engine.url.database!r}, not an _eval database: import nothing from "
                 f"lexer_studio before main() runs.")
    if not settings.vlm_url:
        sys.exit("Set LEXER_STUDIO_VLM_URL (and the embedding and reranker URLs) first (docs/model-server.md).")
    made = []

    def session_factory():
        if not made:
            Base.metadata.create_all(engine)  # missing tables only
            made.append(True)
        return SessionLocal()

    try:
        return try_documents(
            try_items(args.try_files), compiled, args.instructions, args.out, overlay=args.overlay,
            as_json=bool(args.json), session_factory=session_factory, parse_mode=args.parse_mode,
        )
    except models.ModelServerUnavailable as e:
        print(f"stopped: the model server is unavailable ({e}); {args.out} keeps what is written.")
        return 2


# ---- main ----

ARG_KEYS = (
    "tier", "split", "docs", "kinds", "label", "repeat", "group_size", "budget", "reply_tokens",
    "timeout", "hits", "concurrency", "repair", "strategy", "thinking",
    "instruction", "front", "lists", "parse_mode",
)


def saved_args(args) -> dict:
    """The arguments config.json keeps (ARG_KEYS), JSON-ready: the instruction file's path as a string."""
    return {k: str(v) if isinstance(v, Path) else v for k, v in ((k, getattr(args, k)) for k in ARG_KEYS)}


def read_instruction(path: Path | str | None) -> str | None:
    """The text of the --instruction file (the path is a string after --resume), None without one."""
    return Path(path).read_text() if path else None


def _csv(text: str | None) -> list[str] | None:
    return [x for x in (text or "").split(",") if x] or None


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tier", choices=("A", "B"))
    p.add_argument("--split", choices=("dev", "holdout"), help="Tier B's split (required for Tier B)")
    p.add_argument("--docs", type=_csv, help="golden file stems, comma separated")
    p.add_argument("--kinds", type=_csv, help="document kinds, comma separated")
    p.add_argument("--label", help="name added to the run directory")
    p.add_argument("--out", type=Path, help="the run directory (default <root>/runs/<UTC time>-<label>)")
    p.add_argument("--resume", type=Path, help="a run directory to continue: its config, skipping finished documents")
    p.add_argument("--repeat", type=int, default=1, help="run the document list N times")
    p.add_argument("--group-size", type=int, help="G: leaves per call")
    p.add_argument("--budget", type=int, help="B: context tokens per prompt")
    p.add_argument("--reply-tokens", type=int)
    p.add_argument("--timeout", type=float, help="seconds per call")
    p.add_argument("--hits", type=int, help="search hits per field")
    p.add_argument("--concurrency", type=int, help="C: calls in flight per extraction")
    p.add_argument("--repair", action="store_true")
    p.add_argument("--strategy", choices=("auto", "document", "search"), default="auto")
    p.add_argument("--thinking", action="store_true", help="send enable_thinking true")
    p.add_argument("--front", type=int, help="tokens of the first page in every search context (0 = off)")
    p.add_argument("--instruction", type=Path, help="a file whose text replaces the prompt's instruction")
    p.add_argument("--lists", action="store_true",
                   help="score lists: the version-2 golden files (extract_golden_lists, labels-lists)")
    p.add_argument("--parse-mode", choices=("fast", "vision"), default="fast",
                   help="how documents are parsed: fast (Docling) or vision (the document VLM; needs "
                        "LEXER_STUDIO_VLM_PARSER_URL); each mode has its own parse cache")
    p.add_argument("--parse-only", action="store_true", help="fill the parse cache and stop")
    p.add_argument("--rescore", type=Path, nargs="+", metavar="RUN_DIR", help="print the analyses of run directories")
    p.add_argument("--prefix-probe", action="store_true", help="measure prefix caching")
    p.add_argument("--rounds", type=int, default=3, help="prefix probe rounds per document")
    p.add_argument("--database-url", help="must name a database ending in _eval (default eval_search.py's)")
    p.add_argument("--json", type=Path, nargs="?", const=True,
                   help="also write the summary here (with --try, a flag: print each response JSON)")
    p.add_argument("--try", dest="try_files", type=Path, nargs="+", metavar="FILE",
                   help="run --schema on these documents, no labels (prints their content: see the docstring)")
    p.add_argument("--schema", type=Path, help="with --try: the schema file")
    p.add_argument("--instructions", help="with --try: text added to the prompt")
    p.add_argument("--overlay", action="store_true", help="with --try: write the cited pages with the boxes drawn")
    return p


def rescore(dirs: list[Path], json_out: Path | None) -> int:
    """Print the analyses recomputed from each run directory's files, and compare the first two runs."""
    summaries = []
    for d in dirs:
        summary = summarize_run(d)
        summaries.append(summary)
        stored = d / "summary.json"
        print(f"== {d}")
        print("\n".join(format_report(summary)))
        if stored.exists():
            print("\nstored summary.json " + ("is identical" if read_json(stored) == summary else "differs"))
    if len(dirs) > 1:
        print("\n== headline rows")
        print("\n".join(headline(d.name, s) for d, s in zip(dirs, summaries, strict=True)))
        first = score_results(read_results(dirs[0]), load_goldens(*_inputs(dirs[0])), _root(dirs[0]))
        second = score_results(read_results(dirs[1]), load_goldens(*_inputs(dirs[1])), _root(dirs[1]))
        print("\n".join(format_flips(flips(first, second), dirs[0].name, dirs[1].name)))
    if json_out:
        named = {str(d): s for d, s in zip(dirs, summaries, strict=True)}
        write_json(json_out, summaries[0] if len(summaries) == 1 else named)
    return 0


def _inputs(run_dir: Path):
    config = read_json(run_dir / "config.json")
    return Path(config["golden_dir"]), config["tier"]


def _root(run_dir: Path) -> Path:
    return Path(read_json(run_dir / "config.json")["root"])


def git_state() -> dict:
    here = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True, check=True)
        return {"commit": commit.stdout.strip(), "dirty": bool(dirty.stdout.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.try_files:
        return try_main(args, parser)
    if args.json is True:
        parser.error("--json needs a file (a bare --json is for --try).")
    if args.schema or args.instructions or args.overlay:
        parser.error("--schema, --instructions and --overlay are for --try.")
    if args.rescore:
        return rescore(args.rescore, args.json)  # reads files only: nothing from lexer_studio
    modes = [bool(args.parse_only), bool(args.prefix_probe)]
    if sum(modes) > 1:
        parser.error("--parse-only and --prefix-probe don't go together.")
    run_dir, saved = args.resume, None
    if run_dir is not None:
        saved = read_json(run_dir / "config.json")
        for key in ARG_KEYS:
            setattr(args, key, saved["args"].get(key))
    if not args.tier:
        parser.error("--tier is required (or --resume, or --rescore).")
    database_url = args.database_url or _eval_search().EVAL_DB
    if not database_url.rsplit("/", 1)[-1].endswith("_eval"):
        sys.exit("--database-url must name a database ending in _eval.")
    os.environ["LEXER_STUDIO_DATABASE_URL"] = database_url  # before lexer_studio reads its settings

    from lexer_studio.config import settings
    from lexer_studio.db import Base, SessionLocal, engine
    from lexer_studio.gpu import models

    if not engine.url.database.endswith("_eval"):  # lexer_studio was imported (by a caller) before the line above
        sys.exit(f"The database engine names {engine.url.database!r}, not an _eval database: import nothing from "
                 f"lexer_studio before main() runs.")
    if not args.parse_only and not settings.vlm_url:
        sys.exit("Set LEXER_STUDIO_VLM_URL (and the embedding and reranker URLs) first (docs/model-server.md).")
    try:
        items = select_documents(args.tier, args.split, args.docs, args.kinds, lists=bool(args.lists))
    except ValueError as e:
        sys.exit(str(e))
    if not items:
        sys.exit("No documents selected.")
    root = TIER_ROOTS[args.tier]
    if args.parse_only:
        return parse_only(items, root, args.parse_mode)
    Base.metadata.create_all(engine)  # missing tables only: another _eval run may be using this database

    knobs = {"group_size": args.group_size, "budget": args.budget, "reply_tokens": args.reply_tokens,
             "timeout": args.timeout, "hits": args.hits,
             "concurrency": args.concurrency, "repair": args.repair, "strategy": args.strategy,
             "thinking": args.thinking, "instruction": read_instruction(args.instruction),
             "front": args.front}
    apply_knobs(knobs)
    probe = args.prefix_probe
    if run_dir is None:
        run_dir = args.out or root / "runs" / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{args.label or 'run'}"
        if (run_dir / "config.json").exists():
            sys.exit(f"{run_dir} has a run: use --resume.")
        run_dir.mkdir(parents=True, exist_ok=True)
        config = {
            "argv": sys.argv[1:] if argv is None else list(argv), "args": saved_args(args),
            "mode": "probe" if probe else "run", "tier": args.tier, "split": args.split, "root": str(root),
            "golden_dir": str(golden_folder(args.tier, bool(args.lists))), "data_dir": str(FIELD_EVAL),
            "knobs": knobs, "constants": constants_in_effect(knobs), **git_state(),
            "vlm_host": urlparse(settings.vlm_url).hostname, "vlm_model": settings.vlm_model, "started": _now(),
            "resumes": [],
        }
    else:
        config = saved
        config["resumes"].append(_now())
    (run_dir / "results").mkdir(exist_ok=True)
    write_json(run_dir / "config.json", config)
    recorder = CallRecorder(run_dir / "calls.jsonl", args.thinking)
    models._post = recorder.wrap(models._post)
    try:
        if probe:
            code = probe_main(items, root, recorder, run_dir, args)
        else:
            code = run_main(items, root, recorder, run_dir, args, SessionLocal)
    except models.ModelServerUnavailable as e:
        print(f"stopped: the model server is unavailable ({e}); {run_dir} keeps what is written, --resume continues.")
        code = 2
    config["ended"] = _now()
    write_json(run_dir / "config.json", config)
    if code == 0 and not probe:
        summary = summarize_run(run_dir)
        write_json(run_dir / "summary.json", summary)
        print("\n".join(format_report(summary)))
        if args.json:
            write_json(args.json, summary)
    return code


def parse_only(items: list[dict], root: Path, mode: str | None = "fast") -> int:
    for item in items:
        try:
            response, how, seconds = cached_parse(item, root, mode=mode)
        except Exception as e:  # noqa: BLE001  one bad document must not stop the rest
            print(f"{item['stem']}: parse failed ({type(e).__name__})")
            continue
        print(f"{item['stem']}: {how}, {response.usage.num_pages} pages, {seconds}s")
    return 0


def run_main(items, root, recorder, run_dir, args, session_factory) -> int:
    results = run_dir / "results"
    total = len(items) * args.repeat
    done = 0
    for repeat in range(1, args.repeat + 1):
        for item in items:
            done += 1
            if (results / result_name(item["stem"], repeat)).exists():
                continue
            try:
                response, _, _ = cached_parse(item, root, mode=getattr(args, "parse_mode", "fast"))
            except Exception as e:  # noqa: BLE001
                print(f"[{done}/{total}] {item['stem']}: parse failed ({type(e).__name__})")
                continue
            with session_factory() as session:
                result, scored = run_document(
                    item, response, results_dir=results, session=session, root=root, recorder=recorder, repeat=repeat,
                    strategy=args.strategy, repair=args.repair, concurrency=args.concurrency,
                )
            if scored is None:
                print(f"[{done}/{total}] {item['stem']}: skipped, {result['skipped']}")
                continue
            present = [r for r in scored["records"] if r["item"] == "present"]
            usage = result["extraction"]["usage"]
            strategy = result["extraction"]["processing"]["strategy"]
            print(f"[{done}/{total}] {item['stem']}: {result['pages']} pages, {strategy}, {usage['calls']} calls, "
                  f"{result['seconds']}s, covered {sum(r['covered'] for r in present)}/{len(present)}")
    return 0


def probe_main(items, root, recorder, run_dir, args) -> int:
    per_doc = {}
    for item in items:
        response, _, _ = cached_parse(item, root, mode=getattr(args, "parse_mode", "fast"))
        per_doc[item["stem"]] = probe_document(item, response, recorder, args.rounds)
        print(f"{item['stem']}: " + (per_doc[item["stem"]]["skipped"] or f"{args.rounds} rounds"))
    summary = {"probe": probe_summary(per_doc)}
    write_json(run_dir / "summary.json", summary)
    print("\n".join(format_probe(summary["probe"])))
    if args.json:
        write_json(args.json, summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
