"use client";

import katex from "katex";
import "katex/dist/katex.min.css";
import { useMemo } from "react";

const DISPLAY = /^\$\$([\s\S]+)\$\$$/;
// amsmath's \intertext (a line of text between aligned rows), which KaTeX lacks.
const MACROS = { "\\intertext": "\\text{#1}\\\\" };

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
      <code className="block whitespace-pre-wrap break-all font-mono text-xs text-zinc-600" title={`Not typeset: ${typeset.error}`}>
        {latex}
      </code>
    );
  }
  return (
    <div
      className="overflow-x-auto overflow-y-hidden text-zinc-800 [&_.katex-display]:my-1"
      title={latex}
      dangerouslySetInnerHTML={{ __html: typeset.html }}
    />
  );
}
