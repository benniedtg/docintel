"use client";

import katex from "katex";
import "katex/dist/katex.min.css";
import { Fragment, useMemo } from "react";

const DISPLAY = /^\$\$([\s\S]+)\$\$$/;
const INLINE = /\\\(([\s\S]+?)\\\)/g;
// amsmath's \intertext (a line of text between aligned rows), which KaTeX lacks.
const MACROS = { "\\intertext": "\\text{#1}\\\\" };
// KaTeX sets math at 1.21em (its CSS, outside Tailwind's layers, wins over a utility): this makes it 1.05em, where its
// letters are as tall as the sans text's beside it.
const KATEX_SIZE = "0.87em";

/** The LaTeX of a display formula block (its content is "$$LaTeX$$", read by the formula model), else null. */
export function formulaLatex(content: string): string | null {
  return DISPLAY.exec(content)?.[1] ?? null;
}

/** A display formula typeset by KaTeX. LaTeX it cannot read (the formula model's typos, a few in a hundred) is shown
 * as its source instead. Commands that reach outside the formula (\href, \includegraphics) stay off, as KaTeX's
 * default `trust: false` has them. */
export function Formula({ latex }: { latex: string }) {
  const typeset = useMemo(() => {
    try {
      return { html: katex.renderToString(latex, { displayMode: true, throwOnError: true, strict: "ignore", macros: { ...MACROS } }) };
    } catch (e) {
      return { error: e instanceof Error ? e.message : String(e) };
    }
  }, [latex]);
  if ("error" in typeset) {
    return (
      <code className="block whitespace-pre-wrap break-all font-mono text-zinc-600" title={`Not typeset: ${typeset.error}`}>
        {latex}
      </code>
    );
  }
  return (
    <div
      className="overflow-x-auto overflow-y-hidden text-zinc-800 [&_.katex-display]:my-1"
      style={{ fontSize: KATEX_SIZE }}
      title={latex}
      dangerouslySetInnerHTML={{ __html: typeset.html }}
    />
  );
}

type Piece = { text: string } | { latex: string; html: string } | { latex: string; error: string };

/** Text with inline math, which the parser writes as \\(LaTeX\\) (read from the PDF's own characters), typeset by
 * KaTeX. Math it cannot read is shown as its source. */
export function MathText({ text }: { text: string }) {
  const pieces = useMemo(() => {
    if (!text.includes("\\(")) return null;
    const out: Piece[] = [];
    let last = 0;
    for (const m of text.matchAll(INLINE)) {
      if (m.index > last) out.push({ text: text.slice(last, m.index) });
      try {
        out.push({
          latex: m[1],
          html: katex.renderToString(m[1], { displayMode: false, throwOnError: true, strict: "ignore", macros: { ...MACROS } }),
        });
      } catch (e) {
        out.push({ latex: m[1], error: e instanceof Error ? e.message : String(e) });
      }
      last = m.index + m[0].length;
    }
    if (last < text.length) out.push({ text: text.slice(last) });
    return out;
  }, [text]);
  if (!pieces) return <>{text}</>;
  return (
    <>
      {pieces.map((p, i) =>
        "text" in p ? (
          <Fragment key={i}>{p.text}</Fragment>
        ) : "html" in p ? (
          <span key={i} style={{ fontSize: KATEX_SIZE }} title={p.latex} dangerouslySetInnerHTML={{ __html: p.html }} />
        ) : (
          <code key={i} className="font-mono text-zinc-600" title={`Not typeset: ${p.error}`}>
            {p.latex}
          </code>
        ),
      )}
    </>
  );
}
