"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { RunAnalysis } from "@/components/AnalysisPanel";
import { DeleteDialog } from "@/components/DeleteDialog";
import { DocumentActions } from "@/components/DocumentActions";
import { FEATURES } from "@/components/features";
import { StatusBadge } from "@/components/StatusBadge";
import { isActive, listRuns, stageLabel } from "@/lib/api";
import { downloadsOf } from "@/lib/runs";
import { isSpreadsheetName } from "@/lib/sheets";
import type { Feature, Run } from "@/lib/types";
import { useCanDelete } from "@/lib/useCanDelete";

const PAGE = 50;

/** "in 36 h": the time left until a run is deleted with its document. */
function timeLeft(expires: string) {
  const minutes = Math.floor((new Date(expires).getTime() - Date.now()) / 60_000);
  if (minutes < 1) return "now";
  return minutes < 60 ? `in ${minutes} min` : `in ${Math.floor(minutes / 60)} h`;
}

/** Where a run's result opens; null while it has none of its own, waiting for its turn in a batch. */
function hrefOf(feature: Feature, run: Run) {
  if (run.job_id === null) return null;
  const id = encodeURIComponent(run.document_id);
  if (feature === "parse") return `/documents/${id}${run.latest ? "" : `?result=${run.result_id}`}`;
  return `/${feature}?document=${id}${run.result_id ? `&run=${run.result_id}` : ""}`;
}

/** Everything run in one feature that is still stored, newest first. */
export function HistoryView({ feature }: { feature: Feature }) {
  const { label } = FEATURES[feature];
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [hasMore, setHasMore] = useState(false);
  const [size, setSize] = useState(PAGE); // how many are shown; a refresh reads them all again
  const [version, setVersion] = useState(0); // bump to refetch
  const [loadError, setLoadError] = useState<string | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);
  const [analyzedId, setAnalyzedId] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<Run | null>(null);
  const canDelete = useCanDelete();
  const analyzed = runs?.find((r) => r.id === analyzedId);

  useEffect(() => {
    let ignore = false;
    listRuns(feature, size)
      .then((page) => {
        if (ignore) return;
        setRuns(page.runs);
        setHasMore(page.more);
        setLoadError(null);
      })
      .catch((e) => !ignore && setLoadError(e instanceof Error ? e.message : String(e)));
    return () => {
      ignore = true;
    };
  }, [feature, size, version]);

  // Look again soon while something runs; slowly otherwise, so runs started elsewhere still appear.
  const active = runs?.some((r) => isActive(r.status)) ?? false;
  useEffect(() => {
    const timer = setInterval(() => setVersion((v) => v + 1), active ? 2000 : 10000);
    return () => clearInterval(timer);
  }, [active]);

  const download = (save: () => Promise<void>) => {
    setDownloadError(null);
    save().catch((e) => setDownloadError(e instanceof Error ? e.message : String(e)));
  };

  return (
    <div className="relative flex h-full">
      <main className="min-w-0 flex-1 overflow-auto px-6 py-8">
        <div className="mx-auto max-w-6xl">
          <Link href={`/${feature}`} className="text-sm text-ink-muted hover:text-ink">← {label}</Link>
          <h1 className="mt-2 text-xl font-semibold tracking-tight">{label} history</h1>
          <p className="mb-6 text-sm text-ink-muted">
            Every {feature} job in this project. Results are stored for 48 hours, then permanently deleted.
          </p>

          {loadError && <p role="alert" className="mb-4 rounded-lg border border-red-400/30 bg-red-400/15 p-4 text-sm text-red-300">Could not load the history: {loadError}</p>}
          {downloadError && <p role="alert" className="mb-4 rounded-lg border border-red-400/30 bg-red-400/15 p-4 text-sm text-red-300">The download failed: {downloadError}</p>}
          {!loadError && runs === null && <p className="text-sm text-ink-muted">Loading…</p>}
          {runs?.length === 0 && (
            <div className="rounded-2xl p-10 text-center text-sm text-ink-muted well">
              Nothing here yet. <Link href={`/${feature}`} className="font-medium text-accent hover:underline">Start with {label}</Link>.
            </div>
          )}
          {runs && runs.length > 0 && (
            <div className="overflow-x-auto rounded-2xl bg-panel edged">
              <table className="w-full text-sm">
                <thead className="border-b border-edge text-left text-xs text-ink-muted">
                  <tr>
                    {["Name", "Date", "Status", "Job ID", "Expires", "Result"].map((name) => (
                      <th key={name} className="whitespace-nowrap px-4 py-2 font-medium">{name}</th>
                    ))}
                    <th className="w-10 px-2 py-2" aria-label="Actions" />
                  </tr>
                </thead>
                <tbody className="divide-y divide-edge">
                  {runs.map((run) => {
                    const href = hrefOf(feature, run);
                    const downloads = downloadsOf(feature, run);
                    return (
                      <tr key={run.id} className={run.id === analyzedId ? "bg-shade" : "hover:bg-shade/50"}>
                        <td className="min-w-40 px-4 py-2.5">
                          {href ? (
                            <Link href={href} className="font-medium wrap-anywhere hover:text-accent">{run.filename}</Link>
                          ) : (
                            <span className="font-medium wrap-anywhere">{run.filename}</span>
                          )}
                          {run.pages !== null && <div className="text-xs text-ink-muted">{run.pages} {isSpreadsheetName(run.filename) ? "sheet" : "page"}{run.pages === 1 ? "" : "s"}</div>}
                        </td>
                        <td className="whitespace-nowrap px-4 py-2.5 text-ink-muted">
                          {new Date(run.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}
                        </td>
                        <td className="min-w-44 px-4 py-2.5">
                          <StatusBadge status={run.status} />
                          {isActive(run.status) && run.stage && (
                            <div className="mt-1 text-xs text-ink-muted">{stageLabel(run.stage, run.eta_s)}</div>
                          )}
                          {run.error && <div className="mt-1 min-w-40 max-w-xs text-xs text-red-300">{run.error.message}</div>}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-xs text-ink-muted">
                          {run.job_id ? <span className="block w-32 select-all truncate" title={run.job_id}>{run.job_id}</span> : "–"}
                        </td>
                        <td className="whitespace-nowrap px-4 py-2.5 text-ink-muted" title={run.expires_at ? new Date(run.expires_at).toLocaleString() : undefined}>
                          {run.expires_at ? timeLeft(run.expires_at) : run.kept ? "Kept" : "–"}
                        </td>
                        <td className="px-4 py-2.5">
                          {downloads.length > 0 ? (
                            <DocumentActions
                              label={run.filename}
                              text="Download"
                              actions={downloads.map((d) => ({ label: d.label, onSelect: () => download(d.save) }))}
                            />
                          ) : (
                            <span className="text-ink-muted">–</span>
                          )}
                        </td>
                        <td className="px-2 py-2.5 text-right">
                          <DocumentActions
                            label={run.filename}
                            actions={[{ label: "Analysis", onSelect: () => setAnalyzedId(run.id) }]}
                            onDelete={canDelete ? () => setDeleting(run) : undefined}
                          />
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
          {hasMore && (
            <div className="mt-4 text-center">
              <button type="button" onClick={() => setSize((n) => n + PAGE)} className="h-9 rounded-xl px-4 text-sm font-medium btn">
                Load more
              </button>
            </div>
          )}
        </div>
      </main>
      {analyzed && <RunAnalysis key={analyzed.id} feature={feature} run={analyzed} onClose={() => setAnalyzedId(null)} />}
      {deleting && (
        <DeleteDialog doc={{ id: deleting.document_id, filename: deleting.filename }} returnTo={`/${feature}/history`} onClose={() => setDeleting(null)} />
      )}
    </div>
  );
}
