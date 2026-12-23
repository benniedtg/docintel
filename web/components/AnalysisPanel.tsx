"use client";

import { type ReactNode, useEffect, useState } from "react";

import { StatusBadge } from "@/components/StatusBadge";
import { api, isActive, jobProgress } from "@/lib/api";
import { pageRanges, STEP_NAMES } from "@/lib/passes";
import type { DocumentInfo, Job, ParseResponse } from "@/lib/types";

type Entry = { level: "ok" | "warning" | "error"; text: string };

function seconds(s: number): string {
  if (s < 60) return `${s.toFixed(1)} s`;
  const whole = Math.round(s);
  return whole < 3600
    ? `${Math.floor(whole / 60)} min ${whole % 60} s`
    : `${Math.floor(whole / 3600)} h ${Math.floor((whole % 3600) / 60)} min`;
}

const between = (from: string, to: string) => (new Date(to).getTime() - new Date(from).getTime()) / 1000;
const pages = ([first, last]: [number, number]) => (first === last ? `Page ${first}` : `Pages ${first}–${last}`);

const lowerFirst = (text: string) => text[0].toLowerCase() + text.slice(1);

/** Each step's time. A long document is read in parts, some at once: their times are given, never added up. */
function steps(parse: ParseResponse | null): [string, string][] {
  const byStage = new Map<string, number[]>();
  for (const p of parse?.processing?.passes ?? []) {
    if (p.elapsed_s >= 0.05) byStage.set(p.stage, [...(byStage.get(p.stage) ?? []), p.elapsed_s]);
  }
  const rows = [...byStage].map(([stage, times]): [string, string] => [
    STEP_NAMES[stage] ?? stage,
    times.length === 1
      ? seconds(times[0])
      : `${times.length} parts, ${seconds(Math.min(...times))} to ${seconds(Math.max(...times))} each`,
  ]);
  const preparation = parse?.processing?.preparation_s;
  return preparation ? [["Preparing pages", seconds(preparation)], ...rows] : rows;
}

/** What happened, in order, from what is recorded about the job and its result. */
function log(job: Job, parse: ParseResponse | null): Entry[] {
  const entries: Entry[] = [];
  if (job.attempts > 1) entries.push({ level: "warning", text: `Started again after an interruption: attempt ${job.attempts}.` });
  if (job.stats?.reused_from) {
    entries.push({ level: "ok", text: "Same file as an earlier upload: that result was copied, not parsed again." });
  } else {
    for (const p of parse?.processing?.passes ?? []) {
      const step = `${pages(p.pages)}: ${lowerFirst(STEP_NAMES[p.stage] ?? p.stage)}`;
      if (p.timed_out) {
        entries.push({ level: "warning", text: `${step} ran out of time after ${p.completed_pages} of ${p.pages[1] - p.pages[0] + 1} pages.` });
      } else if (p.elapsed_s >= 0.05) entries.push({ level: "ok", text: `${step} took ${seconds(p.elapsed_s)}.` });
    }
  }
  for (const e of parse?.errors ?? []) {
    entries.push({ level: "error", text: `${pages(e.pages)}: ${e.message} (${e.code})` });
  }
  const failed = new Map<string, number[]>();
  for (const { page, error } of parse?.pages ?? []) {
    if (!error) continue;
    const reason = `${error.message} (${error.code})`;
    failed.set(reason, [...(failed.get(reason) ?? []), page]);
  }
  for (const [reason, list] of failed) entries.push({ level: "error", text: `Not finished: ${list.length === 1 ? "page" : "pages"} ${pageRanges(list)}. ${reason}` });
  if (job.error) entries.push({ level: "error", text: `${job.error.message} (${job.error.code})` });
  return entries;
}

/** The "Analysis" side panel: one parse job's status, times, settings and log. Beside the document, or over its
 *  right edge when the window is too narrow for both. */
export function AnalysisPanel({ doc, jobId, parse, onClose }: {
  doc: DocumentInfo;
  jobId: string;
  /** The job's result, once it has one. */
  parse: ParseResponse | null;
  onClose: () => void;
}) {
  const [other, setOther] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  // The viewer keeps the document's latest job up to date; an older result's job is read here.
  const latest = doc.job?.id === jobId ? doc.job : null;
  const isLatest = latest !== null;
  useEffect(() => {
    if (isLatest) return;
    let ignore = false;
    api<Job>(`/jobs/${jobId}`).then(
      (j) => !ignore && setOther(j),
      (e) => !ignore && setError(e instanceof Error ? e.message : String(e)),
    );
    return () => {
      ignore = true;
    };
  }, [jobId, isLatest]);
  const job = latest ?? other;

  return (
    <aside
      aria-labelledby="analysis-title"
      onKeyDown={(e) => e.key === "Escape" && onClose()}
      className="absolute inset-y-0 right-0 z-20 flex w-80 max-w-full shrink-0 flex-col border-l border-edge bg-panel xl:static"
    >
      <div className="flex shrink-0 items-start gap-3 border-b border-edge px-4 py-3">
        <div className="min-w-0 flex-1">
          <h2 id="analysis-title" className="font-semibold">Analysis</h2>
          <p className="break-all text-xs text-ink-muted">{doc.filename}</p>
        </div>
        <button type="button" autoFocus onClick={onClose} className="rounded-xl px-3 py-1.5 text-sm font-medium neu-btn">
          Close
        </button>
      </div>
      <div className="min-h-0 flex-1 space-y-5 overflow-y-auto px-4 py-4 text-sm">
        {error && <p role="alert" className="text-red-300">{error}</p>}
        {!job && !error && <p className="text-ink-muted">Loading…</p>}
        {job && <Details doc={doc} job={job} parse={parse?.job_id === job.id ? parse : null} isLatest={isLatest} />}
      </div>
    </aside>
  );
}

function Details({ doc, job, parse, isLatest }: { doc: DocumentInfo; job: Job; parse: ParseResponse | null; isLatest: boolean }) {
  const active = isActive(job.status);
  const mode = parse?.processing?.mode ?? job.mode;
  const reader = parse?.processing?.passes?.find((p) => p.model)?.model?.split("@")[0];
  const reused = !!job.stats?.reused_from;
  const entries = log(job, parse);
  const problems = entries.filter((e) => e.level !== "ok").length;
  const { retrieval } = doc;
  return (
    <>
      <Section title="Job">
        <Row name="Status">
          <StatusBadge status={job.status} />
        </Row>
        {active && <Row name="Now">{jobProgress(job)}</Row>}
        <Row name="Job ID">
          <span className="select-all break-all font-mono text-xs">{job.id}</span>
        </Row>
        {job.stats && (
          <>
            <Row name="Pages">{job.stats.pages}</Row>
            <Row name="Blocks">
              {job.stats.blocks}
              {job.stats.low_confidence_blocks > 0 && ` (${job.stats.low_confidence_blocks} low confidence)`}
            </Row>
          </>
        )}
      </Section>
      <Section title="Timing">
        <Row name="Created">{new Date(job.created_at).toLocaleString()}</Row>
        {job.started_at && <Row name="Waited in queue">{seconds(between(job.created_at, job.started_at))}</Row>}
        {!reused && steps(parse).map(([name, time]) => <Row key={name} name={name}>{time}</Row>)}
        {job.started_at && job.finished_at && (
          <Row name="Total, start to finish">{seconds(between(job.started_at, job.finished_at))}</Row>
        )}
      </Section>
      <Section title="Settings">
        <Row name="Parse mode">
          {mode === "vision" ? "Vision" : "Fast"}
          {reader && ` (${reader})`}
        </Row>
        {/* Only the document's current settings are kept, and those are its latest job's. */}
        {isLatest && (
          <>
            <Row name="Retrieval (RAG)">
              {retrieval.enabled ? `On, chunks of about ${retrieval.chunking.size.toLocaleString()} characters` : "Off"}
            </Row>
            {retrieval.enabled && <Row name="Table summaries">{retrieval.table_summaries ? "On" : "Off"}</Row>}
          </>
        )}
      </Section>
      <section>
        <h3 className="mb-2 text-xs font-semibold text-ink-muted">Log</h3>
        <ul className="space-y-1.5">
          {entries.map((e, i) => (
            <li key={i} className={e.level === "error" ? "text-red-300" : e.level === "warning" ? "text-amber-200" : "text-ink"}>
              {e.level !== "ok" && <span className="font-medium">{e.level === "error" ? "Error" : "Warning"}: </span>}
              <span className="wrap-anywhere">{e.text}</span>
            </li>
          ))}
          {problems === 0 && <li className="text-ink-muted">{active ? "No errors or warnings so far." : "No errors or warnings."}</li>}
        </ul>
      </section>
    </>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section>
      <h3 className="mb-2 text-xs font-semibold text-ink-muted">{title}</h3>
      <dl className="space-y-1.5">{children}</dl>
    </section>
  );
}

function Row({ name, children }: { name: string; children: ReactNode }) {
  return (
    <div className="flex justify-between gap-6">
      <dt className="shrink-0 text-ink-muted">{name}</dt>
      <dd className="min-w-0 text-right">{children}</dd>
    </div>
  );
}
