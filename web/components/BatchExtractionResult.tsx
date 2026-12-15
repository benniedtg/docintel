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
      <div className="flex shrink-0 gap-2 border-b border-edge p-2">
        {(["results", "json"] as const).map((mode) => (
          <button key={mode} type="button" aria-pressed={mode === view} onClick={() => setView(mode)}
            className={"rounded-xl px-3 py-1 text-sm font-medium " + (mode === view ? "neu-pressed text-accent" : "text-ink-muted hover:text-ink hover:neu-raised-sm")}>
            {mode === "results" ? "Extract result" : "JSON"}
          </button>
        ))}
      </div>
      {out.status === "partial" && <p className="shrink-0 bg-amber-400/15 p-2 text-sm text-amber-200">Some fields could not be extracted.</p>}
      {view === "results"
        ? <ResultsView out={out} showConfidence viewerParseId={parseResultId} onEvidence={onEvidence} />
        : <JsonView out={out} showConfidence />}
    </>
  );
}
