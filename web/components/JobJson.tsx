"use client";

import { type ReactNode, useEffect, useState } from "react";

import { getJobResult } from "@/lib/api";
import type { JobResult } from "@/lib/types";

// Beyond this many pages they start folded: a line is an element, and a long document has several hundred thousand.
const OPEN_PAGES = 50;

/**
 * The JSON tab: a job's result as formatted JSON, every line wrapped to the panel's width and each page foldable.
 * A line break inside a text ("\n") also breaks the line on screen; copying gives the JSON as it is.
 */
export function JobJson({ jobId, parseResultId }: { jobId: string; parseResultId: string }) {
  const [loaded, setLoaded] = useState<{ id: string; result?: JobResult; error?: string } | null>(null);
  useEffect(() => {
    let ignore = false;
    getJobResult(jobId).then(
      (result) => !ignore && setLoaded({ id: parseResultId, result }),
      (e) => !ignore && setLoaded({ id: parseResultId, error: e instanceof Error ? e.message : String(e) }),
    );
    return () => {
      ignore = true;
    };
  }, [jobId, parseResultId]);

  if (loaded?.error) return <p role="alert" className="p-4 text-sm text-red-300">{loaded.error}</p>;
  const result = loaded?.result;
  if (!result) return <p className="p-4 text-sm text-ink-muted">Loading…</p>;
  return (
    <div
      key={loaded.id}
      data-scroll-anchor
      onCopy={(e) => {
        e.clipboardData.setData("text/plain", (window.getSelection()?.toString() ?? "").replaceAll("\\n\n", "\\n"));
        e.preventDefault();
      }}
      className="relative [overflow-anchor:none] min-h-0 flex-1 overflow-y-auto whitespace-pre-wrap p-4 font-mono text-[11px] leading-relaxed wrap-anywhere"
    >
      <Line indent={0}>{"{"}</Line>
      <Fold indent={2} name={'"job": '} value={result.job} comma open />
      <Pages name="markdown" pages={result.markdown?.pages} comma />
      <Pages name="items" pages={result.items?.pages} />
      <Line indent={0}>{"}"}</Line>
    </div>
  );
}

function Pages({ name, pages, comma = false }: { name: string; pages?: { page_number: number }[]; comma?: boolean }) {
  const end = comma ? "," : "";
  if (!pages) return <Line indent={2}>{`"${name}": null${end}`}</Line>;
  return (
    <>
      <Line indent={2}>{`"${name}": {`}</Line>
      <Line indent={4}>{'"pages": ['}</Line>
      {pages.map((page, i) => (
        <Fold
          key={page.page_number}
          indent={6}
          value={page}
          hint={`"page_number": ${page.page_number}, `}
          comma={i < pages.length - 1}
          open={pages.length <= OPEN_PAGES}
        />
      ))}
      <Line indent={4}>]</Line>
      <Line indent={2}>{`}${end}`}</Line>
    </>
  );
}

/** One object, folded to a line or open. `hint`: what a folded one still says. */
function Fold({ indent, name = "", value, hint = "", comma = false, open: initially }: {
  indent: number;
  name?: string;
  value: object;
  hint?: string;
  comma?: boolean;
  open: boolean;
}) {
  const [open, setOpen] = useState(initially);
  const end = comma ? "}," : "}";
  return (
    <div className="[content-visibility:auto] [contain-intrinsic-size:auto_600px]">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        className="block w-full select-text text-left hover:bg-shade/50"
        style={{ paddingLeft: `${indent}ch` }}
      >
        <span aria-hidden className="-ml-[2ch] inline-block w-[2ch] select-none text-ink-muted">{open ? "▾" : "▸"}</span>
        {open ? `${name}{` : `${name}{ ${hint}… ${end}`}
      </button>
      {open && (
        <>
          {JSON.stringify(value, null, 2)
            .split("\n")
            .slice(1, -1)
            .map((line, i) => {
              const text = line.trimStart();
              return (
                <Line key={i} indent={indent + line.length - text.length}>
                  {breakLines(text)}
                </Line>
              );
            })}
          <Line indent={indent}>{end}</Line>
        </>
      )}
    </div>
  );
}

/** A line of JSON; what wraps stays indented under it. */
function Line({ indent, children }: { indent: number; children: ReactNode }) {
  return <div style={{ paddingLeft: `${indent + 2}ch`, textIndent: "-2ch" }}>{children}</div>;
}

/** Starts a new line after each run of \n in a JSON string. Escapes are read in pairs: the n of "\\nu" is not one. */
const breakLines = (json: string) => json.replace(/(\\n)+|\\./g, (match, newline) => (newline ? `${match}\n` : match));
