"use client";

import type { ReactNode } from "react";

import { etaLabel } from "@/lib/api";
import type { ExtractionOut, ExtractionSummary, Job, ModelServer, SchemaIssue } from "@/lib/types";

export const isDone = (status: string) => status !== "queued" && status !== "running";

/** Field counts by status and by confidence, from the extraction's own fields. */
export function fieldCounts(fields: ExtractionOut["fields"]) {
  const status: Record<string, number> = {};
  const confidence: Record<string, number> = {};
  for (const f of Object.values(fields ?? {})) {
    status[f.status] = (status[f.status] ?? 0) + 1;
    confidence[f.confidence] = (confidence[f.confidence] ?? 0) + 1;
  }
  return { status, confidence, total: Object.keys(fields ?? {}).length };
}

const label = (key: string) => key.replace(/_/g, " ");
const joined = (counts: Record<string, number>) =>
  Object.entries(counts)
    .map(([k, n]) => `${n} ${label(k)}`)
    .join(" · ");

/** Path-specific problems of a schema (400 invalid_schema and unsupported_schema, or a stored run's). */
export function IssueList({ code, issues }: { code: string; issues: SchemaIssue[] }) {
  return (
    <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-red-900">
      <p className="font-medium">
        {code === "unsupported_schema" ? "The schema uses something not supported yet" : "The schema is not valid"}
      </p>
      <ul className="mt-1.5 space-y-1.5">
        {issues.map((i, n) => (
          <li key={n} className="leading-snug">
            <code className="rounded bg-white/70 px-1 py-0.5 font-mono text-xs">{i.path || "(root)"}</code>{" "}
            <span className="text-xs text-red-700">{i.keyword}</span>
            {i.code === "unsupported_schema" && (
              <span className="ml-1.5 rounded bg-white/70 px-1.5 py-0.5 text-xs font-medium text-red-700 ring-1 ring-red-200">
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
  succeeded: "bg-emerald-50 text-emerald-800 ring-emerald-200",
  partial: "bg-amber-50 text-amber-900 ring-amber-200",
  failed: "bg-red-50 text-red-800 ring-red-200",
  queued: "bg-zinc-100 text-zinc-600 ring-zinc-200",
  running: "bg-sky-50 text-sky-800 ring-sky-200",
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
    <div className="rounded-lg border border-sky-200 bg-sky-50 p-3 text-sky-900">
      <p className="flex items-center gap-2 font-medium">
        <span className="size-1.5 animate-pulse rounded-full bg-sky-500" />
        {title}
      </p>
      <p className="mt-0.5">{detail}</p>
      {server?.state === "starting" && (
        <p className="mt-1">Starting the model server ({etaLabel(server.eta_s)}). The run begins once it is ready.</p>
      )}
      {server?.state === "failed" && (
        <p className="mt-1 text-amber-900">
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
      <h3 className="text-xs font-medium text-zinc-600">Earlier runs ({runs.length})</h3>
      <ul className="divide-y divide-zinc-100 rounded-md border border-zinc-200">
        {runs.map((r) => {
          const c = r.counts as { fields?: { total?: number; status?: Record<string, number> }; lists?: { total: number; items: number } } | null;
          const fields = c?.fields;
          const lists = c?.lists;
          return (
            <li key={r.extraction_id}>
              <button
                type="button"
                onClick={() => onSelect(r.extraction_id)}
                className={`flex w-full flex-wrap items-center gap-x-2 gap-y-1 px-2.5 py-1.5 text-left text-xs hover:bg-zinc-50 ${
                  r.extraction_id === selectedId ? "bg-amber-50" : ""
                }`}
              >
                <span className="tabular-nums text-zinc-700">{new Date(r.created_at).toLocaleString()}</span>
                <StatusPill status={r.status} />
                {fields?.status && <span className="text-zinc-500">{joined(fields.status)}</span>}
                {lists && lists.total > 0 && (
                  <span className="text-zinc-500">
                    {lists.total} {lists.total === 1 ? "list" : "lists"}, {lists.items} {lists.items === 1 ? "item" : "items"}
                  </span>
                )}
                <span className="ml-auto flex gap-1">
                  {origin[r.extraction_id] && (
                    <span className="rounded bg-zinc-100 px-1.5 py-0.5 text-zinc-600">{origin[r.extraction_id]}</span>
                  )}
                  {r.stale && (
                    <span className="rounded bg-amber-50 px-1.5 py-0.5 font-medium text-amber-900 ring-1 ring-amber-200">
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

/** The stored run's status, errors and counts. The two result views are filled in by later tasks. */
export function ResultSummary({
  out,
  view,
  onView,
  showConfidence,
  results,
  json,
}: {
  showConfidence: boolean;
  results: ReactNode;
  json: ReactNode;
  out: ExtractionOut;
  view: "results" | "json";
  onView: (v: "results" | "json") => void;
}) {
  const counts = fieldCounts(out.fields);
  const listEntries = Object.entries(out.lists ?? {});
  const lists = listEntries.filter(([path]) => !path.includes("[]")).map(([, l]) => l); // lists inside items count apart
  const listItems = lists.reduce((n, l) => n + l.items, 0);
  const innerItems = listEntries.reduce((n, [path, l]) => n + (path.includes("[]") ? l.items : 0), 0);
  const issues = out.schema_issues ?? [];
  return (
    <section className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <StatusPill status={out.status} />
        <span className="text-xs text-zinc-500">{out.model}</span>
        {out.schema_valid !== null && (
          <span
            className={`rounded px-1.5 py-0.5 text-xs font-medium ring-1 ${
              out.schema_valid ? "bg-emerald-50 text-emerald-800 ring-emerald-200" : "bg-red-50 text-red-800 ring-red-200"
            }`}
          >
            {out.schema_valid ? "Schema valid" : "Schema issues"}
          </span>
        )}
      </div>
      {out.error && (
        <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-red-900">
          <p className="font-medium">{out.error.code}</p>
          <p className="mt-0.5">{out.error.message}</p>
        </div>
      )}
      {issues.length > 0 && <IssueList code={issues.every((i) => i.code === "unsupported_schema") ? "unsupported_schema" : "invalid_schema"} issues={issues} />}
      {counts.total > 0 && (
        <dl className="grid gap-1 text-xs sm:grid-cols-2">
          <div className="rounded-md border border-zinc-200 px-2.5 py-1.5">
            <dt className="text-zinc-500">{counts.total} fields by status</dt>
            <dd className="text-zinc-800">{joined(counts.status)}</dd>
          </div>
          {lists.length > 0 && (
            <div className="rounded-md border border-zinc-200 px-2.5 py-1.5">
              <dt className="text-zinc-500">{lists.length === 1 ? "1 list" : `${lists.length} lists`}</dt>
              <dd className="text-zinc-800">
                {listItems} {listItems === 1 ? "item" : "items"}
                {innerItems > 0 && `, ${innerItems} inside items`}
              </dd>
            </div>
          )}
          {showConfidence && (
            <div className="rounded-md border border-zinc-200 px-2.5 py-1.5">
              <dt className="text-zinc-500">By confidence</dt>
              <dd className="text-zinc-800">{joined(counts.confidence)}</dd>
            </div>
          )}
        </dl>
      )}
      <div>
        <div role="radiogroup" aria-label="Result view" className="inline-flex rounded-md bg-zinc-100 p-0.5 text-xs">
          {(["results", "json"] as const).map((v) => (
            <button
              key={v}
              type="button"
              role="radio"
              aria-checked={view === v}
              onClick={() => onView(v)}
              className={`rounded px-2.5 py-1 font-medium ${
                view === v ? "bg-white text-zinc-900 shadow-sm" : "text-zinc-500 hover:text-zinc-800"
              }`}
            >
              {v === "results" ? "Extract Result" : "JSON"}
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
