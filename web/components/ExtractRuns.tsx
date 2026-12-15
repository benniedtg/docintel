"use client";

import type { ReactNode } from "react";

import { etaLabel } from "@/lib/api";
import type { ExtractionOut, ExtractionSummary, Job, ModelServer, SchemaIssue } from "@/lib/types";

export const isDone = (status: string) => status !== "queued" && status !== "running";

const label = (key: string) => key.replace(/_/g, " ");
const joined = (counts: Record<string, number>) =>
  Object.entries(counts)
    .map(([k, n]) => `${n} ${label(k)}`)
    .join(" · ");

/** Path-specific problems of a schema (400 invalid_schema and unsupported_schema, or a stored run's). */
export function IssueList({ code, issues }: { code: string; issues: SchemaIssue[] }) {
  return (
    <div className="rounded-lg border border-red-400/30 bg-red-400/15 p-3 text-red-300">
      <p className="font-medium">
        {code === "unsupported_schema" ? "The schema uses something not supported yet" : "The schema is not valid"}
      </p>
      <ul className="mt-1.5 space-y-1.5">
        {issues.map((i, n) => (
          <li key={n} className="leading-snug">
            <code className="rounded bg-well/60 px-1 py-0.5 font-mono text-xs">{i.path || "(root)"}</code>{" "}
            <span className="text-xs text-red-300">{i.keyword}</span>
            {i.code === "unsupported_schema" && (
              <span className="ml-1.5 rounded bg-well/60 px-1.5 py-0.5 text-xs font-medium text-red-300 ring-1 ring-red-400/30">
                not supported yet
              </span>
            )}
            <p>{i.message}</p>
          </li>
        ))}
      </ul>
    </div>
  );
}

const STATUS_STYLE: Record<string, string> = {
  succeeded: "bg-emerald-400/15 text-emerald-300 ring-emerald-400/30",
  partial: "bg-amber-400/15 text-amber-200 ring-amber-400/30",
  failed: "bg-red-400/15 text-red-300 ring-red-400/30",
  queued: "bg-shade text-ink-muted ring-edge",
  running: "bg-sky-400/15 text-sky-300 ring-sky-400/30",
};

export function StatusPill({ status }: { status: string }) {
  return (
    <span className={`rounded px-1.5 py-0.5 text-xs font-medium ring-1 ${STATUS_STYLE[status] ?? STATUS_STYLE.queued}`}>
      {status}
    </span>
  );
}

/** What a run is waiting for. `parseResultId` is read each time the job is: null until the run has its parse. */
export function WaitNotice({
  job,
  parseResultId,
  server,
}: {
  job: Job | null;
  parseResultId: string | null;
  server: ModelServer | null;
}) {
  const status = job?.status ?? "queued";
  const stage = (job?.stage as string | null | undefined) ?? null;
  const [title, detail] =
    status === "running"
      ? [
          "Extracting fields…",
          job?.eta_s != null ? `${etaLabel(job.eta_s)} left` : "Reading the document with the model.",
        ]
      : parseResultId === null
        ? ["Waiting for the document's parse", "The run starts once the document has a final parse result."]
        : ["Queued", stage ? `Waiting to start (${stage}).` : "Waiting for a worker and the model server."];
  return (
    <div className="rounded-lg border border-sky-400/30 bg-sky-400/15 p-3 text-sky-300">
      <p className="flex items-center gap-2 font-medium">
        <span className="size-1.5 animate-pulse rounded-full bg-sky-500" />
        {title}
      </p>
      <p className="mt-0.5">{detail}</p>
      {server?.state === "starting" && (
        <p className="mt-1">Starting the model server ({etaLabel(server.eta_s)}). The run begins once it is ready.</p>
      )}
      {server?.state === "failed" && (
        <p className="mt-1 text-amber-200">
          The model server could not start: {server.error} It is tried again while a run needs it.
        </p>
      )}
      {server?.state === "down" && <p className="mt-1">The model server is stopped and starts for this run.</p>}
    </div>
  );
}

/** Earlier runs, newest first; `origin`: whether this panel's own request started a run or reused one. */
export function RunList({
  runs,
  selectedId,
  origin,
  onSelect,
}: {
  runs: ExtractionSummary[];
  selectedId: string | null;
  origin: Record<string, "new" | "reused">;
  onSelect: (id: string) => void;
}) {
  if (runs.length === 0) return null;
  return (
    <section className="space-y-1.5">
      <h3 className="text-xs font-medium text-ink-muted">Earlier runs ({runs.length})</h3>
      <ul className="divide-y divide-edge overflow-hidden rounded-xl neu-inset">
        {runs.map((r) => {
          const c = r.counts as { fields?: { total?: number; status?: Record<string, number> }; lists?: { total: number; items: number } } | null;
          const fields = c?.fields;
          const lists = c?.lists;
          return (
            <li key={r.extraction_id}>
              <button
                type="button"
                onClick={() => onSelect(r.extraction_id)}
                className={`flex w-full flex-wrap items-center gap-x-2 gap-y-1 px-2.5 py-1.5 text-left text-xs hover:bg-shade/60 ${
                  r.extraction_id === selectedId ? "bg-amber-400/15" : ""
                }`}
              >
                <span className="tabular-nums text-ink">{new Date(r.created_at).toLocaleString()}</span>
                <StatusPill status={r.status} />
                {fields?.status && <span className="text-ink-muted">{joined(fields.status)}</span>}
                {lists && lists.total > 0 && (
                  <span className="text-ink-muted">
                    {lists.total} {lists.total === 1 ? "list" : "lists"}, {lists.items} {lists.items === 1 ? "item" : "items"}
                  </span>
                )}
                <span className="ml-auto flex gap-1">
                  {origin[r.extraction_id] && (
                    <span className="rounded bg-shade px-1.5 py-0.5 text-ink-muted">{origin[r.extraction_id]}</span>
                  )}
                  {r.stale && (
                    <span className="rounded bg-amber-400/15 px-1.5 py-0.5 font-medium text-amber-200 ring-1 ring-amber-400/30">
                      stale
                    </span>
                  )}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

/** The stored run's status (when it did not succeed), errors and its two result views. */
export function ResultSummary({
  out,
  view,
  onView,
  results,
  json,
}: {
  results: ReactNode;
  json: ReactNode;
  out: ExtractionOut;
  view: "results" | "json";
  onView: (v: "results" | "json") => void;
}) {
  const issues = out.schema_issues ?? [];
  return (
    <section className="space-y-3">
      {out.status !== "succeeded" && (
        <div className="flex flex-wrap items-center gap-2">
          <StatusPill status={out.status} />
        </div>
      )}
      {out.error && (
        <div className="rounded-lg border border-red-400/30 bg-red-400/15 p-3 text-red-300">
          <p className="font-medium">{out.error.code}</p>
          <p className="mt-0.5">{out.error.message}</p>
        </div>
      )}
      {issues.length > 0 && <IssueList code={issues.every((i) => i.code === "unsupported_schema") ? "unsupported_schema" : "invalid_schema"} issues={issues} />}
      <div>
        <div role="radiogroup" aria-label="Result view" className="inline-flex gap-0.5 rounded-xl p-1 text-xs neu-raised-sm">
          {(["results", "json"] as const).map((v) => (
            <button
              key={v}
              type="button"
              role="radio"
              aria-checked={view === v}
              onClick={() => onView(v)}
              className={`rounded-lg px-2.5 py-1 font-medium ${
                view === v ? "text-accent neu-pressed" : "text-ink-muted hover:text-ink"
              }`}
            >
              {v === "results" ? "Fields" : "JSON"}
            </button>
          ))}
        </div>
        <div className="mt-2">
          {view === "results" ? (
            results
          ) : (
            json
          )}
        </div>
      </div>
    </section>
  );
}
