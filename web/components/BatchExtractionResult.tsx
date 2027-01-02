"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { type EvidenceBox, JsonView, ResultsView } from "@/components/ExtractResults";
import { SpreadsheetSettings } from "@/components/ConfigPanel";
import { ParsedWith } from "@/components/ParseModeField";
import { type RunTab, RunTabs } from "@/components/RunTabs";
import { getExtraction } from "@/lib/api";
import type { ExtractionOut, ParseMode, SpreadsheetConfig } from "@/lib/types";

/** One file of a batch: what its extraction was asked for, and its result. */
export function BatchExtractionResult({ id, parseResultId, mode, spreadsheet, onEvidence }: {
  id: string;
  parseResultId: string;
  /** How the file was parsed for it. */
  mode: ParseMode;
  spreadsheet?: SpreadsheetConfig | null;
  onEvidence: (boxes: EvidenceBox[] | null) => void;
}) {
  const [out, setOut] = useState<ExtractionOut | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<RunTab>("results");
  const [view, setView] = useState<"results" | "json">("results");

  useEffect(() => {
    let live = true;
    getExtraction(id, "context,schema").then(
      (result) => { if (live) setOut(result); },
      (failure: unknown) => { if (live) setError(failure instanceof Error ? failure.message : String(failure)); },
    );
    return () => { live = false; };
  }, [id]);

  if (error) return <p role="alert" className="p-4 text-sm text-red-300">{error}</p>;
  if (!out) return <p className="p-4 text-sm text-ink-muted">Loading extraction…</p>;

  const results = (
    <>
      <div className="flex shrink-0 gap-2 border-b border-edge px-2 pt-1">
        {(["results", "json"] as const).map((v) => (
          <button key={v} type="button" aria-pressed={v === view} onClick={() => setView(v)}
            className={"border-b-2 px-3 py-1.5 text-sm font-medium " + (v === view ? "border-accent text-accent" : "border-transparent text-ink-muted hover:text-ink")}>
            {v === "results" ? "Fields" : "JSON"}
          </button>
        ))}
      </div>
      {out.status === "partial" && <p className="shrink-0 bg-warn/15 p-2 text-sm text-warn">Some fields could not be extracted.</p>}
      <div className="min-h-0 flex-1 overflow-auto">
        {view === "results"
          ? <ResultsView out={out} showConfidence viewerParseId={parseResultId} onEvidence={onEvidence} />
          : <JsonView out={out} showConfidence />}
      </div>
    </>
  );
  const configuration = (
    <div className="min-h-0 flex-1 space-y-4 overflow-auto p-4 text-sm">
      <ParsedWith mode={mode} />
      {spreadsheet && <SpreadsheetSettings value={spreadsheet} />}
      <section className="space-y-2">
        <h3 className="font-medium">JSON Schema</h3>
        <pre className="overflow-x-auto rounded-xl p-3 font-mono text-xs well">{JSON.stringify(out.schema, null, 2)}</pre>
      </section>
      {out.instructions && (
        <section className="space-y-2">
          <h3 className="font-medium">Instructions</h3>
          <p className="whitespace-pre-wrap rounded-xl p-3 well">{out.instructions}</p>
        </section>
      )}
      <Link href={`/extract?document=${encodeURIComponent(out.document_id)}&run=${encodeURIComponent(id)}`}
        className="inline-block rounded-xl px-3 py-1.5 font-medium btn">
        Change and run again
      </Link>
    </div>
  );
  return <RunTabs tab={tab} onTab={setTab} configuration={configuration} results={results} />;
}
