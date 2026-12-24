"""Math and special symbols through the parser, against each paper's LaTeX source.

usage (from backend/):
  uv run python tools/symbol_bench.py DATA_DIR [--limit N] [--ocr-all] [--json OUT]
  uv run python tools/symbol_bench.py DATA_DIR --reference-only [--json OUT]

DATA_DIR holds pdfs/<id>.pdf and src/<id>/ (the paper's LaTeX source, extracted), and optionally meta/chosen.json
(id, field, year per paper). For each paper, symbols are counted three ways:
- reference: the LaTeX source's body, each command mapped to its character (\\alpha -> α, \\pm -> ±, \\leq -> ≤,
  \\mathbb{R} -> ℝ, \\checkmark -> ✓), plus such characters typed directly. Simple macros without arguments are
  expanded first. "tables" counts only inside tabular environments (tabular, tabularx, longtable, ...).
- text layer: the PDF's own text as pypdfium2 reads it, a second reader of the native text (Docling reads it with
  docling-parse, which maps more math glyphs). Its "tables" count takes the text inside the parser's table boxes.
- parser: the parse result as the worker makes it (parse_document): all blocks, and Table blocks. With --ocr-all
  every page is read with full-page OCR and its native text ignored, as a scan of the paper would be. Display
  formulas hold the characters Docling read (its formula model is off); until 2026-11-27 they were empty.

Each count is a bag of symbols: recall is the sum over symbols of min(found, reference) over the sum of
reference, per class (greek, relations, operators, arrows, letterlike, marks). Symbols a source writes but its
PDF never shows (macros defined and not used, figure code) count as reference too, so no reader reaches 1.0.
Also reported: pages whose text came from OCR,
whole (ocr_pages) or in image regions only (mixed_pages).

Numbers and single symbols only: no document text is printed or written.
"""

import argparse
import json
import re
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path

# LaTeX command -> character. One character per command; equivalent forms fold together (FOLD).
COMMANDS = {
    # greek
    **{n: c for n, c in zip(
        "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi varpi "
        "rho varrho sigma varsigma tau upsilon phi varphi chi psi omega".split(),
        "αβγδεεζηθθικλμνξππρρσςτυφφχψω")},
    **{n: c for n, c in zip("Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega".split(), "ΓΔΘΛΞΠΣΥΦΨΩ")},
    # relations
    "leq": "≤", "le": "≤", "leqslant": "≤", "geq": "≥", "ge": "≥", "geqslant": "≥", "neq": "≠", "ne": "≠",
    "approx": "≈", "sim": "∼", "simeq": "≃", "equiv": "≡", "propto": "∝", "ll": "≪", "gg": "≫", "in": "∈",
    "notin": "∉", "subset": "⊂", "subseteq": "⊆", "supset": "⊃", "supseteq": "⊇", "perp": "⊥", "mid": "∣",
    "parallel": "∥", "cong": "≅", "prec": "≺", "succ": "≻",
    # operators
    "pm": "±", "mp": "∓", "times": "×", "cdot": "·", "div": "÷", "sum": "Σ", "prod": "Π", "int": "∫",
    "oint": "∮", "partial": "∂", "nabla": "∇", "infty": "∞", "sqrt": "√", "circ": "∘", "oplus": "⊕",
    "otimes": "⊗", "cup": "∪", "cap": "∩", "forall": "∀", "exists": "∃", "neg": "¬", "lnot": "¬", "land": "∧",
    "wedge": "∧", "lor": "∨", "vee": "∨", "emptyset": "∅", "varnothing": "∅", "setminus": "∖", "star": "⋆",
    "ast": "∗", "bullet": "•", "odot": "⊙", "langle": "⟨", "rangle": "⟩",
    # arrows
    "rightarrow": "→", "to": "→", "leftarrow": "←", "gets": "←", "uparrow": "↑", "downarrow": "↓",
    "Rightarrow": "⇒", "Leftarrow": "⇐", "Leftrightarrow": "⇔", "leftrightarrow": "↔", "mapsto": "↦",
    "longrightarrow": "→", "implies": "⇒", "iff": "⇔", "nearrow": "↗", "searrow": "↘",
    # letterlike
    "ell": "ℓ", "hbar": "ℏ", "Re": "ℜ", "Im": "ℑ", "aleph": "ℵ",
    # marks
    "checkmark": "✓", "dagger": "†", "ddagger": "‡", "S": "§", "textdagger": "†", "textdaggerdbl": "‡",
    "textpm": "±", "texttimes": "×", "textmu": "μ", "textdegree": "°", "degree": "°", "textbullet": "•",
}
BLACKBOARD = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ", "E": "𝔼", "P": "ℙ"}
DING = {"51": "✓", "52": "✓", "55": "✗", "56": "✗"}  # pifont
FOLD = {"ϵ": "ε", "ϕ": "φ", "ϑ": "θ", "ϱ": "ρ", "ϖ": "π", "µ": "μ", "∑": "Σ", "∏": "Π", "✔": "✓", "✘": "✗",
        "⋅": "·", "⟶": "→", "⟹": "⇒", "⟺": "⇔"}
SYMBOLS = set(COMMANDS.values()) | set(BLACKBOARD.values()) | set(DING.values())
GREEK = set("αβγδεζηθικλμνξπρςστυφχψωΓΔΘΛΞΠΣΥΦΨΩ")
RELATIONS = set("≤≥≠≈∼≃≡∝≪≫∈∉⊂⊆⊃⊇⊥∣∥≅≺≻")
ARROWS = set("→←↑↓⇒⇐⇔↔↦↗↘")
LETTERLIKE = set("ℓℏℜℑℵ") | set(BLACKBOARD.values())
MARKS = set("✓✗†‡§°")
CLASSES = ("greek", "relations", "operators", "arrows", "letterlike", "marks")
TABULAR = r"tabular\*?|tabularx|tabulary|longtable|tblr|NiceTabular"


def class_of(ch: str) -> str:
    for name, members in (("greek", GREEK), ("relations", RELATIONS), ("arrows", ARROWS),
                          ("letterlike", LETTERLIKE), ("marks", MARKS)):
        if ch in members:
            return name
    return "operators"


def fold(text: str) -> str:
    """Equivalent forms to one character: math italic and bold letters (U+1D400-1D7FF) to plain ones, variants."""
    out = []
    for ch in text:
        if 0x1D400 <= ord(ch) <= 0x1D7FF and ch != "𝔼":
            ch = unicodedata.normalize("NFKC", ch)
        out.append(FOLD.get(ch, ch))
    return "".join(out)


def count_symbols(text: str) -> Counter:
    return Counter(ch for ch in fold(text) if ch in SYMBOLS)


# --- reference: the LaTeX source -------------------------------------------------------------------------------


def _braced(s: str, i: int) -> tuple[str, int] | None:
    """The {...} group starting at s[i] (after spaces), and the index after it."""
    while i < len(s) and s[i].isspace():
        i += 1
    if i >= len(s) or s[i] != "{":
        return None
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "\\":
            continue
        if s[j] == "{" and s[j - 1] != "\\":
            depth += 1
        elif s[j] == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return None


def _strip_comments(s: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", s)


def _inline(path: Path, root: Path, depth: int = 0) -> str:
    text = _strip_comments(path.read_text(errors="replace"))
    if depth > 8:
        return text

    def include(m: re.Match) -> str:
        name = m.group(2).strip()
        for candidate in (root / name, root / f"{name}.tex", path.parent / name, path.parent / f"{name}.tex"):
            if candidate.is_file() and root in candidate.resolve().parents:
                return _inline(candidate, root, depth + 1)
        return ""

    return re.sub(r"\\(input|include|subfile)\s*\{([^}]*)\}", include, text)


def _macros(text: str) -> dict[str, str]:
    """Macros without arguments: \\newcommand{\\x}{...}, \\newcommand\\x{...}, \\def\\x{...}."""
    found = {}
    for m in re.finditer(r"\\(?:re)?newcommand\*?\s*\{?\\([A-Za-z]+)\}?\s*(\[\d\])?|\\def\\([A-Za-z]+)(?=\s*\{)", text):
        if m.group(2):  # takes arguments
            continue
        body = _braced(text, m.end())
        if body:
            found[m.group(1) or m.group(3)] = body[0]
    return found


def _expand(text: str, macros: dict[str, str]) -> str:
    useful = {k: v for k, v in macros.items() if "\\" in v or any(ch in SYMBOLS for ch in v)}
    if not useful:
        return text
    pattern = re.compile(r"\\(" + "|".join(sorted(map(re.escape, useful), key=len, reverse=True)) + r")(?![A-Za-z])")
    for _ in range(3):
        expanded = pattern.sub(lambda m: useful[m.group(1)], text)
        if expanded == text:
            break
        text = expanded
    return text


def latex_symbols(text: str) -> Counter:
    """Symbols a LaTeX fragment writes: commands mapped to characters, plus the characters typed directly."""
    found = Counter()
    text = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", lambda m: (found.update("°"), " ")[1], text)
    text = re.sub(r"\\mathbb\s*\{?\s*([A-Z])\s*\}?",
                  lambda m: (found.update(BLACKBOARD.get(m.group(1), "")), " ")[1], text)
    text = re.sub(r"\\ding\s*\{(\d+)\}", lambda m: (found.update(DING.get(m.group(1), "")), " ")[1], text)
    for m in re.finditer(r"\\([A-Za-z]+)(?![A-Za-z])", text):
        if m.group(1) in COMMANDS:
            found[COMMANDS[m.group(1)]] += 1
    found.update(count_symbols(re.sub(r"\\[A-Za-z]+", " ", text)))
    return found


def _tables(body: str) -> str:
    """The text of every tabular environment (nested ones once)."""
    parts, depth, start = [], 0, 0
    for m in re.finditer(r"\\(begin|end)\s*\{(" + TABULAR + r")\}", body):
        if m.group(1) == "begin":
            if depth == 0:
                start = m.end()
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                parts.append(body[start:m.start()])
    return "\n".join(parts)


def reference(src: Path) -> dict | None:
    """Symbol counts of a paper's LaTeX source: the body and its tables. None if no main file is found."""
    begins = re.compile(r"\\begin\s*\{document\}")
    mains = [p for p in sorted(src.rglob("*.tex")) if begins.search(p.read_text(errors="replace"))]
    if not mains:
        return None
    root = src.resolve()
    text = _inline(max(mains, key=lambda p: p.stat().st_size).resolve(), root)
    _, _, body = text.partition("\\begin{document}")
    body = _expand(body.split("\\end{document}")[0], _macros(text))
    tables = _tables(body)
    return {"body": latex_symbols(body), "tables": latex_symbols(tables),
            "tabulars": len(re.findall(r"\\begin\s*\{(?:" + TABULAR + r")\}", body))}


# --- measuring -------------------------------------------------------------------------------------------------


def recall(found: Counter, ref: Counter) -> dict:
    """Per class: reference count, how many of them were found (bag match), and recall."""
    out = {}
    for name in CLASSES + ("all",):
        keys = [k for k in ref if name == "all" or class_of(k) == name]
        n = sum(ref[k] for k in keys)
        hit = sum(min(found[k], ref[k]) for k in keys)
        out[name] = {"ref": n, "found": hit, "recall": round(hit / n, 3) if n else None}
    return out


def text_layer(pdf: Path, table_boxes: list) -> tuple[Counter, Counter, list[str]]:
    """Symbols in the text layer, whole and inside the table boxes, and each page's text (kept in memory only)."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf))
    whole, tables, texts = Counter(), Counter(), []
    for i in range(len(doc)):
        page = doc[i]
        textpage = page.get_textpage()
        texts.append(textpage.get_text_range())
        whole.update(count_symbols(texts[-1]))
        width, height = page.get_size()
        for box in table_boxes:
            if box.original_page == i + 1:
                left, right = box.left * width, (box.left + box.width) * width
                top, bottom = height - box.top * height, height - (box.top + box.height) * height
                tables.update(count_symbols(textpage.get_text_bounded(left, bottom, right, top)))
    return whole, tables, texts


def confusions(native: str, ocr: str) -> Counter:
    """What OCR wrote where a page's native text has a symbol: (symbol, replacement) pairs from a character
    alignment of the two texts, whitespace removed. Replacements are cut to 3 characters; "" means dropped."""
    import difflib

    a, b = ("".join(fold(t).split()) for t in (native, ocr))
    if not any(ch in SYMBOLS for ch in a) or max(len(a), len(b)) > 30_000:
        return Counter()
    out = Counter()
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "replace" and i2 - i1 == j2 - j1:  # same length: character for character
            out.update((ch, b[j1 + k]) for k, ch in enumerate(a[i1:i2]) if ch in SYMBOLS)
        elif op in ("replace", "delete") and i2 - i1 <= 3:
            out.update((ch, b[j1:j2][:3]) for ch in a[i1:i2] if ch in SYMBOLS)
        elif op == "equal":
            out.update((ch, ch) for ch in a[i1:i2] if ch in SYMBOLS)
    return out


def watch_formulas() -> Counter:
    """Count display formulas as the adapter reads them, and those Docling left without text ("empty": the
    adapter gives them the characters Docling read, `orig`)."""
    from docling_core.types.doc import DocItemLabel

    from lexer_studio.parse import adapter

    seen, content = Counter(), adapter._content

    def wrapped(item, *a, **kw):
        if getattr(item, "label", None) == DocItemLabel.FORMULA:
            seen["formulas"] += 1
            seen["empty"] += not (item.text or "").strip()
        return content(item, *a, **kw)

    adapter._content = wrapped
    return seen


def force_ocr() -> None:
    """Every page through full-page OCR, as if it had no native text (a scan of the paper)."""
    from lexer_studio.parse import engine

    convert = engine.convert
    engine.convert = lambda pdf, native, *a, **kw: convert(pdf, [False] * len(native), *a, **kw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ocr-all", action="store_true", help="read every page with full-page OCR")
    parser.add_argument("--reference-only", action="store_true", help="count the LaTeX sources only (no parse)")
    parser.add_argument("--json", type=Path, help="also write the numbers here")
    args = parser.parse_args()

    meta = {}
    if (args.data / "meta" / "chosen.json").exists():
        meta = {p["id"].replace("/", "_"): p for p in json.loads((args.data / "meta" / "chosen.json").read_text())}
    if args.reference_only:
        names = sorted(p.name for p in (args.data / "src").iterdir() if p.is_dir())
    else:
        names = sorted(p.stem for p in (args.data / "pdfs").glob("*.pdf"))
    names = names[: args.limit]

    if not args.reference_only:
        from lexer_studio.parse.ingest import sniff
        from lexer_studio.parse.pipeline import parse_document

        if args.ocr_all:
            force_ocr()
        formulas = watch_formulas()

    rows, totals = {}, {k: [Counter(), Counter()] for k in
                        ("text_layer", "text_layer_tables", "parser", "parser_tables")}
    ref_total = {"body": Counter(), "tables": Counter()}
    became = Counter()  # (symbol, what the parser wrote) -> count
    for name in names:
        ref = reference(args.data / "src" / name)
        if ref is None:
            print(json.dumps({"paper": name, "skipped": "no LaTeX main file"}), flush=True)
            continue
        row = {**{k: meta.get(name, {}).get(k) for k in ("field", "year")}, "tabulars": ref["tabulars"],
               "reference": {"body": sum(ref["body"].values()), "tables": sum(ref["tables"].values())}}
        if args.reference_only:
            row["reference_by_class"] = {"body": recall(ref["body"], ref["body"]),
                                         "tables": recall(ref["tables"], ref["tables"])}
            rows[name] = row
            print(json.dumps({"paper": name, **row["reference"], "tabulars": ref["tabulars"]}), flush=True)
            continue

        pdf = args.data / "pdfs" / f"{name}.pdf"
        data = pdf.read_bytes()
        started = time.perf_counter()
        formulas.clear()
        with tempfile.TemporaryDirectory() as workdir:
            response = parse_document(data, sniff(data), Path(workdir), document_id="doc_bench", job_id="job_bench")
        blocks = [b for c in response.result.chunks for b in c.blocks]
        tables = [b for b in blocks if b.type == "Table"]
        parsed = count_symbols(" ".join(b.content for b in blocks))
        parsed_tables = count_symbols(" ".join(
            " ".join(c.text for c in b.cells) if b.cells else b.content for b in tables))
        layer, layer_tables, layer_texts = text_layer(pdf, [b.bbox for b in tables])
        # What the parser wrote in place of each symbol the text layer has (OCR, or Docling's own text reader).
        for page in response.pages:
            if page.original_page and page.original_page <= len(layer_texts):
                page_text = " ".join(b.content for b in blocks if b.bbox.page == page.page)
                became.update(confusions(layer_texts[page.original_page - 1], page_text))
        sources = Counter(p.text_source for p in response.pages)

        row |= {"seconds": round(time.perf_counter() - started, 1), "pages": len(response.pages),
                "ocr_pages": sources["ocr"], "mixed_pages": sources["mixed"], "table_blocks": len(tables),
                "formulas": formulas["formulas"], "formulas_empty": formulas["empty"],
                "text_layer": recall(layer, ref["body"]), "text_layer_tables": recall(layer_tables, ref["tables"]),
                "parser": recall(parsed, ref["body"]), "parser_tables": recall(parsed_tables, ref["tables"])}
        rows[name] = row
        for key, found, r in (("text_layer", layer, ref["body"]), ("text_layer_tables", layer_tables, ref["tables"]),
                              ("parser", parsed, ref["body"]), ("parser_tables", parsed_tables, ref["tables"])):
            totals[key][0].update({k: min(found[k], r[k]) for k in r})
        ref_total["body"].update(ref["body"])
        ref_total["tables"].update(ref["tables"])
        print(json.dumps({"paper": name, "pages": row["pages"], "ocr_pages": row["ocr_pages"],
                          "formulas": row["formulas"], "formulas_empty": row["formulas_empty"],
                          "tables": len(tables), "ref": row["reference"],
                          "recall": {k: row[k]["all"]["recall"] for k in totals}}), flush=True)

    summary = {}
    if not args.reference_only:
        for key, (hits, _) in totals.items():
            ref = ref_total["tables" if key.endswith("tables") else "body"]
            summary[key] = recall(hits, ref)  # hits are already capped at the reference: recall of the totals
        pages = sum(r.get("pages", 0) for r in rows.values())
        summary["pages"] = pages
        summary["ocr_pages"] = sum(r.get("ocr_pages", 0) for r in rows.values())
        summary["mixed_pages"] = sum(r.get("mixed_pages", 0) for r in rows.values())
        summary["formulas"] = sum(r.get("formulas", 0) for r in rows.values())
        summary["formulas_empty"] = sum(r.get("formulas_empty", 0) for r in rows.values())
        print("\nrecall by class (found / reference)")
        print(f"{'':20}" + "".join(f"{c:>12}" for c in CLASSES + ("all",)))
        for key in totals:
            print(f"{key:20}" + "".join(
                f"{summary[key][c]['recall'] if summary[key][c]['recall'] is not None else '-':>12}"
                for c in CLASSES + ("all",)))
        print(f"\npages read with OCR: {summary['ocr_pages']} of {pages} (OCR in image regions only: "
              f"{summary['mixed_pages']}); display formulas {summary['formulas']}, empty {summary['formulas_empty']}")
        if became:
            kept = sum(n for (s, r), n in became.items() if s == r)
            print(f"\naligned symbols: {sum(became.values())}, read right {kept}; most common replacements:")
            top = [(s, r, n) for (s, r), n in became.most_common() if s != r][:30]
            print("  " + ", ".join(f"{s}->{r or '(dropped)'} {n}" for s, r, n in top))
            summary["became"] = [[s, r, n] for (s, r), n in became.most_common()]
    if args.json:
        args.json.write_text(json.dumps({"ocr_all": args.ocr_all, "summary": summary, "papers": rows}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
