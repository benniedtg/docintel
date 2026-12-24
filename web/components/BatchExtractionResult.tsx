"use client";

import { useEffect, useState } from "react";

import { type EvidenceBox, JsonView, ResultsView } from "@/components/ExtractResults";
import { getExtraction } from "@/lib/api";
import type { ExtractionOut } from "@/lib/types";

export function BatchExtractionResult({ id, parseResultId, onEvidence }: {
  id: string;
  parseResultId: string;
  onEvidence: (boxes: EvidenceBox[] | null) => void;
}) {
  const [out, setOut] = useState<ExtractionOut | null>(null);
  const [error, setError] = useState<string | null>(null);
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

  return (
    <>
      <div className="flex shrink-0 gap-2 border-b border-edge px-2 pt-1">
        {(["results", "json"] as const).map((mode) => (
          <button key={mode} type="button" aria-pressed={mode === view} onClick={() => setView(mode)}
            className={"border-b-2 px-3 py-1.5 text-sm font-medium " + (mode === view ? "border-accent text-accent" : "border-transparent text-ink-muted hover:text-ink")}>
            {mode === "results" ? "Extract result" : "JSON"}
          </button>
        ))}
      </div>
      {out.status === "partial" && <p className="shrink-0 bg-warn/15 p-2 text-sm text-warn">Some fields could not be extracted.</p>}
      {view === "results"
        ? <ResultsView out={out} showConfidence viewerParseId={parseResultId} onEvidence={onEvidence} />
        : <JsonView out={out} showConfidence />}
    </>
  );
}
