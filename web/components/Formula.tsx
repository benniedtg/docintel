"use client";

import katex from "katex";
import "katex/dist/katex.min.css";
import { useMemo } from "react";

const DISPLAY = /^\$\$([\s\S]+)\$\$$/;

/** The LaTeX of a display formula block (its content is "$$LaTeX$$", read by the formula model), else null. */
export function formulaLatex(content: string): string | null {
  return DISPLAY.exec(content)?.[1] ?? null;
}

/** A display formula typeset by KaTeX. LaTeX it cannot read is shown as written, in red, instead of failing; commands
 * that reach outside the formula (\href, \includegraphics) stay off, as KaTeX's default `trust: false` has them. */
export function Formula({ latex, fontSize }: { latex: string; fontSize?: number }) {
  const html = useMemo(
    () => katex.renderToString(latex, { displayMode: true, throwOnError: false, output: "htmlAndMathml" }),
    [latex],
  );
  return (
    <div
      className="overflow-x-auto overflow-y-hidden text-zinc-800 [&_.katex-display]:my-1"
      style={fontSize ? { fontSize } : undefined}
      title={latex}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
