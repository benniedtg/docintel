"use client";

import Image from "next/image";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { CreateProcessMenu } from "@/components/CreateProcessMenu";
import { DeleteDialog } from "@/components/DeleteDialog";
import { DocumentActions } from "@/components/DocumentActions";
import { StatusBadge } from "@/components/StatusBadge";
import { api, isActive, jobProgress, pageImageUrl } from "@/lib/api";
import type { DocumentInfo, ListedDocument } from "@/lib/types";
import { useCanDelete } from "@/lib/useCanDelete";

type ViewMode = "list" | "grid";
const VIEW_KEY = "docintel.documents.view";

function formatSize(bytes: number) {
  return bytes < 1024 * 1024 ? `${Math.round(bytes / 1024)} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function formatAge(iso: string) {
  const s = Math.round((Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString();
}

const typeLabel = (d: DocumentInfo) => d.content_type.replace("application/", "").replace("image/", "");
/** The result of the document's last process. */
const resultHref = (d: ListedDocument) => (d.last_process === "extract" ? `/extract?document=${d.id}` : `/documents/${d.id}`);
const hasPages = (d: DocumentInfo) => d.job?.status === "succeeded" || d.job?.status === "partial";

function readView(): ViewMode {
  try {
    return localStorage.getItem(VIEW_KEY) === "grid" ? "grid" : "list";
  } catch {
    return "list";
  }
}

export function DocumentsView() {
  const router = useRouter();
  const [docs, setDocs] = useState<ListedDocument[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [version, setVersion] = useState(0); // bump to refetch
  const [view, setView] = useState<ViewMode>("list");
  const [deleting, setDeleting] = useState<DocumentInfo | null>(null);
  const canDelete = useCanDelete();
  const onDelete = canDelete ? setDeleting : undefined;

  useEffect(() => {
    let ignore = false;
    api<{ documents: ListedDocument[] }>("/documents?limit=200")
      .then((res) => {
        if (ignore) return;
        setDocs(res.documents);
        setLoadError(null);
      })
      .catch((e) => !ignore && setLoadError(e instanceof Error ? e.message : String(e)));
    return () => {
      ignore = true;
    };
  }, [version]);

  // Poll fast while jobs run; slowly otherwise, so uploads from API clients or teammates still appear.
  const active = docs?.some((d) => isActive(d.job?.status)) ?? false;
  useEffect(() => {
    const timer = setTimeout(() => setVersion((v) => v + 1), active ? 2000 : 10000);
    return () => clearTimeout(timer);
  }, [active, docs]);

  // The saved view mode is read after mount: localStorage does not exist during server rendering.
  useEffect(() => {
    const saved = readView();
    if (saved !== "list") setTimeout(() => setView(saved), 0);
  }, []);

  function changeView(mode: ViewMode) {
    setView(mode);
    try {
      localStorage.setItem(VIEW_KEY, mode);
    } catch {
      // private mode or blocked storage: the choice just isn't remembered
    }
  }

  return (
    <div className="flex h-full">
      <main className="min-w-0 flex-1 overflow-auto px-6 py-8">
        <div className="mx-auto max-w-5xl">
          <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
            <div>
              <h1 className="text-xl font-semibold tracking-tight">Documents</h1>
              <p className="text-sm text-ink-muted">Create a process, upload files, then inspect every block against its page.</p>
            </div>
            <div className="flex items-center gap-2">
              <ViewToggle view={view} onChange={changeView} />
              {/* Parse and Extract each open their own start page. */}
              <CreateProcessMenu onPick={(kind) => router.push(kind === "extract" ? "/extract" : "/process")} />
            </div>
          </div>

          {loadError && <p className="rounded-lg border border-red-400/30 bg-red-400/15 p-4 text-sm text-red-300">Could not load documents: {loadError}</p>}
          {!loadError && docs === null && <p className="text-sm text-ink-muted">Loading…</p>}
          {docs?.length === 0 && (
            <div className="rounded-2xl p-10 text-center text-sm text-ink-muted neu-inset">
              No documents yet. Use <span className="font-medium text-ink">Create process</span> to upload your first files.
            </div>
          )}
          {docs && docs.length > 0 &&
            (view === "list" ? <ListView docs={docs} onDelete={onDelete} /> : <GridView docs={docs} onDelete={onDelete} />)}
        </div>
      </main>
      {deleting && <DeleteDialog doc={deleting} onClose={() => setDeleting(null)} />}
    </div>
  );
}

function ViewToggle({ view, onChange }: { view: ViewMode; onChange: (v: ViewMode) => void }) {
  const option = (mode: ViewMode, label: string, icon: React.ReactNode) => (
    <button
      type="button"
      onClick={() => onChange(mode)}
      aria-label={label}
      aria-pressed={view === mode}
      title={label}
      className={`grid size-7 place-items-center rounded-lg ${view === mode ? "text-accent neu-pressed" : "text-ink-muted hover:text-ink"}`}
    >
      {icon}
    </button>
  );
  return (
    <div className="flex h-9 items-center gap-0.5 rounded-xl p-1 neu-raised-sm">
      {option(
        "list",
        "List view",
        <svg viewBox="0 0 16 16" className="size-4" fill="none" stroke="currentColor" strokeWidth="1.5">
          <path d="M2 4h12M2 8h12M2 12h12" />
        </svg>,
      )}
      {option(
        "grid",
        "Grid view",
        <svg viewBox="0 0 16 16" className="size-4" fill="none" stroke="currentColor" strokeWidth="1.5">
          <rect x="2" y="2" width="5" height="5" rx="1" />
          <rect x="9" y="2" width="5" height="5" rx="1" />
          <rect x="2" y="9" width="5" height="5" rx="1" />
          <rect x="9" y="9" width="5" height="5" rx="1" />
        </svg>,
      )}
    </div>
  );
}

function Status({ doc }: { doc: DocumentInfo }) {
  return (
    <>
      <StatusBadge status={doc.job?.status ?? "uploaded"} />
      {jobProgress(doc.job) && <div className="mt-1 text-xs text-ink-muted">{jobProgress(doc.job)}</div>}
      {doc.job?.error && (
        <div className="mt-1 max-w-xs text-xs text-red-300">
          <span className="font-mono">{doc.job.error.code}</span>: {doc.job.error.message}
        </div>
      )}
    </>
  );
}

type OnDelete = ((doc: DocumentInfo) => void) | undefined;

function ListView({ docs, onDelete }: { docs: ListedDocument[]; onDelete: OnDelete }) {
  return (
    <div className="overflow-x-auto rounded-2xl bg-panel neu-raised">
      <table className="w-full text-sm">
        <thead className="border-b border-edge text-left text-xs text-ink-muted">
          <tr>
            <th className="px-4 py-2 font-medium">Document</th>
            <th className="px-4 py-2 font-medium">Status</th>
            <th className="px-4 py-2 text-right font-medium">Pages</th>
            <th className="px-4 py-2 text-right font-medium">Blocks</th>
            <th className="px-4 py-2 text-right font-medium">Uploaded</th>
            {onDelete && <th className="w-10 px-2 py-2" aria-label="Actions" />}
          </tr>
        </thead>
        <tbody className="divide-y divide-edge">
          {docs.map((d) => {
            const stats = d.job?.stats;
            return (
              <tr key={d.id} className="hover:bg-shade/50">
                <td className="px-4 py-2.5">
                  <Link href={resultHref(d)} className="font-medium text-ink hover:text-accent">
                    {d.filename}
                  </Link>
                  <div className="text-xs text-ink-muted">
                    {typeLabel(d)} · {formatSize(d.size_bytes)}
                  </div>
                </td>
                <td className="px-4 py-2.5">
                  <Status doc={d} />
                </td>
                <td className="px-4 py-2.5 text-right tabular-nums">{d.page_count ?? "–"}</td>
                <td className="px-4 py-2.5 text-right tabular-nums">
                  {stats ? (
                    <>
                      {stats.blocks}
                      {stats.low_confidence_blocks > 0 && (
                        <span className="ml-1 text-xs text-amber-300">({stats.low_confidence_blocks} low)</span>
                      )}
                    </>
                  ) : (
                    "–"
                  )}
                </td>
                <td className="px-4 py-2.5 text-right text-ink-muted">{formatAge(d.created_at)}</td>
                {onDelete && (
                  <td className="px-2 py-2.5 text-right">
                    <DocumentActions label={d.filename} onDelete={() => onDelete(d)} />
                  </td>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function GridView({ docs, onDelete }: { docs: ListedDocument[]; onDelete: OnDelete }) {
  return (
    <ul className="grid grid-cols-[repeat(auto-fill,minmax(180px,1fr))] gap-4">
      {docs.map((d) => (
        <li key={d.id} className="relative">
          {onDelete && (
            <div className="absolute right-4 top-4 z-10 rounded-lg bg-surface/90 neu-raised-sm">
              <DocumentActions label={d.filename} onDelete={() => onDelete(d)} />
            </div>
          )}
          <Link
            href={resultHref(d)}
            className="group block overflow-hidden rounded-2xl bg-panel p-2.5 neu-raised transition active:neu-pressed"
          >
            <div className="relative aspect-[3/4] overflow-hidden rounded-xl neu-inset">
              {hasPages(d) ? (
                <Image src={pageImageUrl(d.id, 1)} alt="" fill unoptimized sizes="240px" className="object-cover object-top" />
              ) : (
                <div className="grid h-full place-items-center">
                  <span className="rounded-md px-2 py-1 text-xs font-medium uppercase text-ink-muted neu-raised-sm">
                    {typeLabel(d)}
                  </span>
                </div>
              )}
            </div>
            <div className="space-y-1.5 px-0.5 pb-0.5 pt-3">
              <p className="truncate text-sm font-medium text-ink group-hover:text-accent" title={d.filename}>
                {d.filename}
              </p>
              <Status doc={d} />
              <p className="text-xs text-ink-muted">
                {d.page_count ? `${d.page_count} pages` : formatSize(d.size_bytes)}
                {d.job?.stats ? ` · ${d.job.stats.blocks} blocks` : ""} · {formatAge(d.created_at)}
              </p>
            </div>
          </Link>
        </li>
      ))}
    </ul>
  );
}
