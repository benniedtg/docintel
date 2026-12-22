#!/usr/bin/env python3
"""Compare docintel, Reducto and LlamaExtract field values against a hand-made truth, field by field.

Usage: python3 compare.py --truth TRUTH.json --docintel RUN1_RESULTS_DIR --vendors DIR --out REPORT_DIR

TRUTH.json: {stem: {dotted_path: value | null | "UNSURE"}} (UNSURE fields are left out of every count).
--docintel: the try-mode results dir (<stem>.json in the GET /v1/extractions/{id} shape).
--vendors: the --out dir of vendor_extract.py (<vendor>/<stem>.json, vendor in reducto, llama).
--out: REPORT_DIR/fields.md holds VALUES (keep it outside the repo); summary.md and summary.json hold counts only.

Systems: docintel (verified only: the `result` object), docintel_all (fields.<path>.value whatever the status),
reducto, llama. Per field: right, wrong, missed (truth has a value, system null), absent_given (truth null, system
gave a value); null vs null is right. Normalization: numbers to the cent; dates to YYYY-MM-DD (also D/M/Y first,
D Mon Y, ...); strings case-insensitive with punctuation and whitespace collapsed; paths ending in abn or phone by
digits only. A document with no file for a system is left out of that system's counts.
"""

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

SYSTEMS = ["docintel", "docintel_all", "reducto", "llama"]
OUTCOMES = ["right", "wrong", "missed", "absent_given"]
DIGIT_PATHS = {"abn", "phone"}
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d/%m/%y", "%d-%m-%Y", "%d-%m-%y", "%d.%m.%Y", "%d %b %Y", "%d %B %Y",
                "%d %b %y", "%b %d, %Y", "%B %d, %Y", "%d-%b-%Y", "%d-%b-%y", "%Y/%m/%d", "%a %d %b %Y"]


def lookup(tree, path):
    node = tree
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def is_null(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def to_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = re.sub(r"[^\d.,\-()]", "", value)
        neg = text.startswith("(") or text.startswith("-")
        text = text.strip("()-")
        if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", text) or re.fullmatch(r"\d+(\.\d+)?", text):
            n = float(text.replace(",", ""))
        elif re.fullmatch(r"\d+,\d{1,2}", text):
            n = float(text.replace(",", "."))
        else:
            return None
        return -n if neg else n
    return None


def to_date(value):
    if isinstance(value, str):
        text = re.sub(r"\s+", " ", value.strip().replace("Sept", "Sep"))
        text = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text)
        for fmt in DATE_FORMATS:
            try:
                return datetime.strptime(text, fmt).date().isoformat()
            except ValueError:
                pass
        m = re.match(r"\d{4}-\d{2}-\d{2}", text)
        if m:
            return m.group(0)
    return None


def text_key(value, digits=False) -> str:
    text = value if isinstance(value, str) else json.dumps(value) if not isinstance(value, (int, float)) else str(value)
    if digits:
        return re.sub(r"\D", "", text)
    return re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", text.lower())).strip()


def same(truth, value, path) -> bool:
    last = path.split(".")[-1]
    if isinstance(truth, (int, float)) and not isinstance(truth, bool):
        n = to_number(value)
        return n is not None and round(n * 100) == round(float(truth) * 100)
    if isinstance(truth, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", truth.strip()):
        return to_date(value) == truth.strip()
    return text_key(truth, last in DIGIT_PATHS) == text_key(value, last in DIGIT_PATHS)


def outcome(truth, value, path) -> str:
    if is_null(truth):
        return "right" if is_null(value) else "absent_given"
    if is_null(value):
        return "missed"
    return "right" if same(truth, value, path) else "wrong"


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def system_values(stem, docintel_dir, vendors_dir):
    """{system: (lookup function path->value, meta)} for the systems that have a file for this stem."""
    out = {}
    d = load(docintel_dir / f"{stem}.json")
    if d:
        out["docintel"] = (lambda p, d=d: lookup(d.get("result") or {}, p), d)
        out["docintel_all"] = (lambda p, d=d: ((d.get("fields") or {}).get(p) or {}).get("value"), d)
    for vendor in ("reducto", "llama"):
        v = load(vendors_dir / vendor / f"{stem}.json")
        if v and "error" not in v and isinstance(v.get("values"), dict):
            out[vendor] = (lambda p, v=v: lookup(v["values"], p), v)
    return out


def cell(value) -> str:
    text = "null" if value is None else value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = re.sub(r"\s+", " ", text).replace("|", "\\|")
    return text if len(text) <= 40 else text[:37] + "..."


MARK = {"right": "✓", "wrong": "✗", "missed": "✗", "absent_given": "✗"}


def empty():
    return {o: 0 for o in OUTCOMES}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--docintel", type=Path, required=True)
    ap.add_argument("--vendors", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    truth = json.loads(args.truth.read_text())
    args.out.mkdir(parents=True, exist_ok=True)

    overall = {s: empty() for s in SYSTEMS}
    by_path = {s: defaultdict(empty) for s in SYSTEMS}
    by_status = defaultdict(empty)       # docintel_all, split by the field's own status
    by_conf = defaultdict(empty)         # docintel_all, split by high/low confidence
    docs = {s: 0 for s in SYSTEMS}
    seconds = {s: [] for s in SYSTEMS}
    credits = {s: [] for s in SYSTEMS}
    unsure = 0
    md = ["# Field-by-field comparison (holds document values; keep outside the repo)", ""]

    for stem in sorted(truth):
        have = system_values(stem, args.docintel, args.vendors)
        for s in have:
            docs[s] += 1
        d = have.get("docintel", (None, None))[1]
        if d:
            seconds["docintel"].append((d.get("seconds") or 0) + ((d.get("parse") or {}).get("seconds") or 0))
            seconds["docintel_all"].append(seconds["docintel"][-1])
        for s in ("reducto", "llama"):
            if s in have:
                if have[s][1].get("wall_seconds") is not None:
                    seconds[s].append(have[s][1]["wall_seconds"])
                if have[s][1].get("credits") is not None:
                    credits[s].append(have[s][1]["credits"])
        md += [f"## {stem}", "", "| path | truth | docintel | docintel (all) | reducto | llama |", "|---|---|---|---|---|---|"]
        for path, t in truth[stem].items():
            if t == "UNSURE":
                unsure += 1
                md.append(f"| {path} | UNSURE | – | – | – | – |")
                continue
            row = [path, cell(t)]
            for s in SYSTEMS:
                if s not in have:
                    row.append("–")
                    continue
                v = have[s][0](path)
                o = outcome(t, v, path)
                overall[s][o] += 1
                by_path[s][path][o] += 1
                if s == "docintel_all":
                    f = (d.get("fields") or {}).get(path) or {}
                    by_status[f.get("status", "none")][o] += 1
                    by_conf[f.get("confidence", "none")][o] += 1
                row.append(f"{cell(v)} {MARK[o]}")
            md.append("| " + " | ".join(row) + " |")
        md.append("")
    (args.out / "fields.md").write_text("\n".join(md))

    def rate(c):
        n = sum(c.values())
        return round(c["right"] / n, 3) if n else None

    def stats(xs):
        return {"documents": len(xs), "total": round(sum(xs), 2), "mean": round(statistics.mean(xs), 2) if xs else None,
                "median": round(statistics.median(xs), 2) if xs else None}

    summary = {
        "documents": docs, "unsure_fields_left_out": unsure,
        "overall": {s: dict(overall[s], fields=sum(overall[s].values()), right_rate=rate(overall[s])) for s in SYSTEMS},
        "by_path": {s: {p: dict(c) for p, c in by_path[s].items()} for s in SYSTEMS},
        "docintel_by_status": {k: dict(v) for k, v in by_status.items()},
        "docintel_by_confidence": {k: dict(v) for k, v in by_conf.items()},
        "seconds_per_document": {s: stats(seconds[s]) for s in SYSTEMS if s != "docintel_all"},
        "credits": {s: stats(credits[s]) for s in ("reducto", "llama")},
        "notes": {"docintel": "verified values only (result)", "docintel_all": "fields.*.value of every status",
                  "docintel_seconds": "extraction plus parse seconds, parse run on the same machine"},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))

    def line(name, c):
        return f"| {name} | {c['right']} | {c['wrong']} | {c['missed']} | {c['absent_given']} | {rate(c)} |"

    head = ["| | right | wrong | missed | absent given | right rate |", "|---|---|---|---|---|---|"]
    out = ["# Summary (counts only)", "", f"Documents: {docs}. UNSURE truth fields left out: {unsure}.", "", "## Overall", ""] + head
    out += [line(s, overall[s]) for s in SYSTEMS]
    out += ["", "## docintel by its own status (all values)", ""] + head + [line(k, v) for k, v in sorted(by_status.items())]
    out += ["", "## docintel by confidence (all values)", ""] + head + [line(k, v) for k, v in sorted(by_conf.items())]
    high = by_conf.get("high")
    if high:
        out += ["", f"High confidence and wrong: {high['wrong'] + high['absent_given']} of {sum(high.values())} "
                    f"(wrong {high['wrong']}, absent given {high['absent_given']})."]
    paths = sorted({p for s in SYSTEMS for p in by_path[s]})
    out += ["", "## Per field (right / fields)", "", "| path | " + " | ".join(SYSTEMS) + " |", "|---|" + "---|" * len(SYSTEMS)]
    for p in paths:
        out.append(f"| {p} | " + " | ".join(
            f"{by_path[s][p]['right']}/{sum(by_path[s][p].values())}" if p in by_path[s] else "–" for s in SYSTEMS) + " |")
    out += ["", "## Seconds per document and credits", ""]
    for s, v in summary["seconds_per_document"].items():
        out.append(f"- {s}: {v}")
    for s, v in summary["credits"].items():
        out.append(f"- {s} credits: {v}")
    (args.out / "summary.md").write_text("\n".join(out) + "\n")
    print(f"wrote {args.out}/fields.md, summary.md, summary.json", file=sys.stderr)


if __name__ == "__main__":
    main()
