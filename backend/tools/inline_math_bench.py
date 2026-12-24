"""Inline math (parse/inline_math.py) against each paper's LaTeX source. Prints numbers only.

usage (from backend/):
  uv run python tools/inline_math_bench.py DATA_DIR RESULTS_DIR [--katex WEB_DIR]

DATA_DIR holds pdfs/<id>.pdf and src/<id>/ (the paper's LaTeX source), as for tools/symbol_bench.py. RESULTS_DIR
holds an earlier parse result of each paper, a<id with _ for .>.json: its blocks say where the text blocks and
tables are. A run of math counts when its centre lies in a block that is not a figure or a display formula.

- Reference: the inline math of the paper's body ($...$, \\(...\\)), macros without arguments expanded; for matching
  only, also its display math, whole and line by line (Docling leaves some display equations in text blocks).
- Matching, per paper: identical after normalization first, then greedily by token edit similarity (at least 0.5).
  Mean similarity of the matched runs is reported against the same characters as Docling has them (symbols as
  commands, no structure): what the run replaces.
- Found: the run's characters located in its block's text (as the parser must, to replace them).
- --katex: the runs typeset with the KaTeX of Studio (WEB_DIR/node_modules/katex), as Studio does; failures counted.
"""

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pypdfium2 as pdfium
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lexer_studio.parse import inline_math as im
from tools.symbol_bench import _expand, _inline, _macros

ENVS = r"equation\*?|align\*?|alignat\*?|gather\*?|multline\*?|eqnarray\*?|displaymath|flalign\*?|math"
STYLE = r"mathcal|mathbb|mathbf|boldsymbol|bm|mathfrak|mathscr|mathrm|mathsf|pmb|mathit|operatorname|text|textrm|rm"
SYNONYMS = (("leq", r"\le"), ("geq", r"\ge"), ("neq", r"\ne"), ("rightarrow", r"\to"), ("dots", r"\ldots"),
            ("cdots", r"\ldots"), ("lvert", "|"), ("rvert", "|"), ("vert", "|"), ("Vert", r"\|"), ("lbrace", r"\{"),
            ("rbrace", r"\}"), ("leqslant", r"\le"), ("geqslant", r"\ge"), ("intercal", r"\top"),
            ("varnothing", r"\emptyset"))
KATEX = """
const katex = require(process.argv[1]);
const runs = JSON.parse(require("fs").readFileSync(0, "utf8"));
let failed = 0;
for (const latex of runs) {
  try { katex.renderToString(latex, { displayMode: false, throwOnError: true, strict: "ignore",
                                      macros: { "\\\\intertext": "\\\\text{#1}\\\\\\\\" } }); }
  catch (e) { failed++; }
}
console.log(failed);
"""


def _body(src: Path) -> str:
    begins = re.compile(r"\\begin\s*\{document\}")
    mains = [p for p in sorted(src.rglob("*.tex")) if begins.search(p.read_text(errors="replace"))]
    if not mains:
        return ""
    text = _inline(max(mains, key=lambda p: p.stat().st_size).resolve(), src.resolve())
    return _expand(text.partition("\\begin{document}")[2].split("\\end{document}")[0], _macros(text))


def display_math(body: str) -> list[str]:
    found = [m.group(2) for m in re.finditer(r"\\begin\s*\{(" + ENVS + r")\}(.*?)\\end\s*\{\1\}", body, re.DOTALL)]
    found += re.findall(r"\\\[(.*?)\\\]", body, re.DOTALL) + re.findall(r"\$\$(.*?)\$\$", body, re.DOTALL)
    return [part for eq in found for part in [eq, *(line for line in re.split(r"\\\\|&", eq) if line.strip())]]


def inline_math(body: str) -> list[str]:
    body = re.sub(r"\\begin\s*\{(" + ENVS + r")\}.*?\\end\s*\{\1\}", " ", body, flags=re.DOTALL)
    body = re.sub(r"\$\$.*?\$\$|\\\[.*?\\\]", " ", body, flags=re.DOTALL).replace("\\$", " ")
    return re.findall(r"\$([^$]+)\$", body) + re.findall(r"\\\((.*?)\\\)", body, re.DOTALL)


def norm(s: str) -> list[str]:
    """LaTeX as tokens, with what does not change the math left out: labels, spacing, sizes of delimiters, upright
    text, braces around one token, the order of a subscript and a superscript."""
    s = re.sub(r"\\(label|tag|eqref|ref|cite\w*)\s*\{[^}]*\}"
               r"|\\(nonumber|notag|displaystyle|textstyle|scriptstyle|limits|nolimits)\b", "", s)
    s = re.sub(r"\\(left|right|big|Big|bigg|Bigg)[lrm]?(?![A-Za-z])", "", s)
    s = re.sub(r"\\(,|;|!|:| |quad|qquad)|~|&", "", s)
    s = re.sub(r"\{\\(cal|bf|rm|it)\s+([^{}]*)\}",
               lambda m: {"cal": r"\mathcal", "bf": r"\mathbf"}.get(m.group(1), "") + "{" + m.group(2) + "}", s)
    s = re.sub(r"\\(bm|boldsymbol|pmb)(?![A-Za-z])", r"\\mathbf", s)
    s = re.sub(r"\\(" + STYLE + r")\s*([A-Za-z0-9]|\\[A-Za-z]+)", r"\\\1{\2}", s)
    s = re.sub(r"\\(mathrm|text|textrm|operatorname|mathit|rm)\s*\{([^{}]*)\}", r"\2", s)
    for name, same in SYNONYMS:
        s = re.sub(r"\\" + name + r"(?![A-Za-z])", lambda _, same=same: same, s)
    s = re.sub(r"\^\s*\{?\\prime\}?", "'", s)
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"([_^])\s*\{\s*(\\?[A-Za-z0-9'])\s*\}", r"\1\2", s)
    s = re.sub(r"\^(\{[^{}]*\}|\\?[A-Za-z0-9'])\s*_(\{[^{}]*\}|\\?[A-Za-z0-9'])", r"_\2^\1", s)
    s = re.sub(r"[\s.,;]+$", "", re.sub(r"\s+", " ", s).strip())
    return re.findall(r"\\[A-Za-z]+|\\.|\S", s)


def sim(a: list[str], b: list[str]) -> float:
    return 1 - Levenshtein.distance(a, b) / max(len(a), len(b), 1)


def _blocks(path: Path) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for chunk in json.loads(path.read_text())["result"]["chunks"]:
        for b in chunk["blocks"]:
            if b["type"] != "Figure" and not (b.get("content") or "").startswith("$$"):
                out.setdefault(b["bbox"]["page"], []).append(b)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("--katex", type=Path, help="Studio's directory, for its node_modules/katex")
    args = ap.parse_args()
    total, sims, before, runs = Counter(), [], [], []
    for pdf_path in sorted((args.data / "pdfs").glob("*.pdf")):
        paper = pdf_path.stem
        body = _body(args.data / "src" / paper)
        reference = [t for t in map(norm, inline_math(body)) if t]
        blocks = _blocks(args.results / f"a{paper.replace('.', '_')}.json")
        pdf = pdfium.PdfDocument(pdf_path)
        ours, found = [], Counter()
        for k in range(len(pdf)):
            page = pdf[k]
            width, height = page.get_size()
            for span in im.page_spans(page):
                x = (span.box[0] + span.box[2]) / 2 / width
                y = 1 - (span.box[1] + span.box[3]) / 2 / height
                hit = next((b for b in blocks.get(k + 1, []) if b["bbox"]["left"] <= x <= b["bbox"]["left"]
                            + b["bbox"]["width"] and b["bbox"]["top"] <= y <= b["bbox"]["top"] + b["bbox"]["height"]),
                           None)
                if hit is None:
                    continue
                where = "table" if hit["type"] == "Table" else "text"
                found[f"{where} runs"] += 1
                found[f"{where} found"] += bool(im.splice(hit["content"] or "", [span])[1])
                plain = norm(im._joined_tokens([im.SYMBOLS.get(ch, ch) for ch in span.chars]))
                ours.append((norm(span.latex), plain))
                runs.append(span.latex)
        left = Counter(tuple(t) for t in reference)
        rest = []
        for tokens, plain in ours:
            if left[tuple(tokens)] > 0:
                left[tuple(tokens)] -= 1
                total["identical"] += 1
                sims.append(1.0)
                before.append(sim(plain, tokens))
            else:
                rest.append((tokens, plain))
        pool = [list(t) for t, n in left.items() for _ in range(n)]
        n_inline = len(pool)
        pool += [t for t in map(norm, display_math(body)) if t]
        pairs = sorted(((sim(o, s), i, j) for i, (o, _) in enumerate(rest) for j, s in enumerate(pool)), reverse=True)
        used_ours, used_ref = set(), set()
        for value, i, j in pairs:
            if value < 0.5:
                break
            if i in used_ours or j in used_ref:
                continue
            used_ours.add(i)
            used_ref.add(j)
            sims.append(value)
            before.append(sim(rest[i][1], pool[j]))
            total["similar"] += 1
            total["similar inline"] += j < n_inline
        total["reference"] += len(reference)
        total["runs"] += len(ours)
        total.update(found)
        print(f"{paper}: inline in source {len(reference)}, runs {len(ours)}, matched "
              f"{len(ours) - len(rest) + len(used_ours)}, found in text {found['text found']}/{found['text runs']}, "
              f"in tables {found['table found']}/{found['table runs']}")
    n = len(sims)
    print(f"all: inline in source {total['reference']}, runs {total['runs']}; matched {n} "
          f"({total['identical']} identical, {total['similar']} similar); source inline math matched "
          f"{(total['identical'] + total['similar inline']) / total['reference']:.3f}")
    print(f"mean similarity of matched runs {sum(sims) / n:.3f} (as Docling has them {sum(before) / n:.3f}); "
          f"found in block text {total['text found']}/{total['text runs']}, "
          f"in tables {total['table found']}/{total['table runs']}")
    if args.katex:
        katex = str(args.katex.resolve() / "node_modules" / "katex")
        out = subprocess.run(["node", "-e", KATEX, katex], input=json.dumps(runs), capture_output=True, text=True,
                             check=True)
        print(f"KaTeX: {out.stdout.strip()} of {len(runs)} runs not typeset")


if __name__ == "__main__":
    main()
