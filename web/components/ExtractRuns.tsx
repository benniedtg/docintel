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

/** Path-specific problems of a schema (400 invalid_schema and unsupported_schema). */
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

/** A JSON Pointer into the result, as `fields` names it: /items/1/name is items[1].name. */
const fieldPath = (pointer: string) =>
  pointer
    .split("/")
    .slice(1)
    .map((s) => s.replace(/~1/g, "/").replace(/~0/g, "~"))
    .reduce((path, s) => (/^\d+$/.test(s) ? `${path}[${s}]` : path ? `${path}.${s}` : s), "");

const WHY_EMPTY: Record<string, string> = {
  unverified: "found, but not confirmed against the document",
  not_found: "not found in the document",
  error: "could not be extracted",
};

/** Where a stored result breaks its schema: nearly always a required value that is null, shown with why it is. */
function ResultIssues({ out, issues }: { out: ExtractionOut; issues: SchemaIssue[] }) {
  const rows = issues.map((i) => {
    const path = fieldPath(i.path);
    return { path, status: out.fields?.[path]?.status, message: i.message };
  });
  const empty = issues.every((i) => i.code === "missing_required_value");
  return (
    <div className="rounded-lg border border-warn/30 bg-warn/15 p-3 text-warn">
      <p className="font-medium">
        {empty ? "Some required values are empty in the result" : "The result does not match the schema"}
      </p>
      {rows.some((r) => r.status === "unverified") && (
        <p className="mt-0.5 text-xs text-ink">
          The schema is fine. The result only holds values confirmed against the document; the unconfirmed ones are under
          Fields.
        </p>
      )}
      <ul className="mt-1.5 space-y-1 text-xs">
        {rows.map((r, n) => (
          <li key={n} className="leading-snug">
            <code className="rounded bg-well/60 px-1 py-0.5 font-mono">{r.path || "(root)"}</code>{" "}
            {WHY_EMPTY[r.status ?? ""] ?? r.message}
          </li>
        ))}
      </ul>
    </div>
  );
}

const STATUS_STYLE: Record<string, string> = {
  succeeded: "bg-shade text-ink ring-edge-strong",
  partial: "bg-warn/15 text-warn ring-warn/30",
  failed: "bg-red-400/15 text-red-300 ring-red-400/30",
  queued: "bg-shade text-ink-muted ring-edge",
  running: "bg-shade text-ink ring-edge-strong",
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
    <div className="rounded-lg border border-edge-strong bg-shade p-3 text-ink">
      <p className="flex items-center gap-2 font-medium">
        <span className="size-1.5 animate-pulse rounded-full bg-ink" />
        {title}
      </p>
      <p className="mt-0.5">{detail}</p>
      {server?.state === "starting" && (
        <p className="mt-1">Starting the model server ({etaLabel(server.eta_s)}). The run begins once it is ready.</p>
      )}
      {server?.state === "failed" && (
        <p className="mt-1 text-warn">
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
      <ul className="divide-y divide-edge overflow-hidden rounded-xl well">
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
                  r.extraction_id === selectedId ? "bg-accent/10" : ""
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
                    <span className="rounded bg-warn/15 px-1.5 py-0.5 font-medium text-warn ring-1 ring-warn/30">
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
      {issues.length > 0 && <ResultIssues out={out} issues={issues} />}
      <div>
        <div role="radiogroup" aria-label="Result view" className="inline-flex gap-0.5 rounded-xl p-1 text-xs edged">
          {(["results", "json"] as const).map((v) => (
            <button
              key={v}
              type="button"
              role="radio"
              aria-checked={view === v}
              onClick={() => onView(v)}
              className={`rounded-lg px-2.5 py-1 font-medium ${
                view === v ? "bg-accent/15 text-accent" : "text-ink-muted hover:text-ink"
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
