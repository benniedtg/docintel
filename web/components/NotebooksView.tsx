"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { NotebookActions } from "@/components/NotebookActions";
import { listNotebooks } from "@/lib/api";
import { processing, STATUS_LABEL, STATUS_STYLE, totalFiles } from "@/lib/notebook";
import type { FileStatus, Notebook } from "@/lib/types";
import { useCanDelete } from "@/lib/useCanDelete";

export function formatAge(iso: string) {
  const s = Math.round((Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString();
}

export function NotebooksView() {
  const router = useRouter();
  const canDelete = useCanDelete();
  const [first, setFirst] = useState<Notebook[] | null>(null); // the newest page, refreshed while files are processing
  const [firstCursor, setFirstCursor] = useState<string | null>(null);
  const [more, setMore] = useState<Notebook[]>([]); // pages loaded after it
  const [moreCursor, setMoreCursor] = useState<string | null | undefined>(undefined); // undefined: none loaded yet
  const [loadError, setLoadError] = useState<string | null>(null);
  const [version, setVersion] = useState(0); // bump to refetch
  const [failures, setFailures] = useState(0); // counts failed refreshes, so polling goes on after one
  const [loadingMore, setLoadingMore] = useState(false);

  useEffect(() => {
    let ignore = false;
    listNotebooks()
      .then((page) => {
        if (ignore) return;
        setFirst(page.notebooks);
        setFirstCursor(page.next_cursor);
        setLoadError(null);
      })
      .catch((e) => {
        if (ignore) return;
        setLoadError(e instanceof Error ? e.message : String(e));
        setFailures((n) => n + 1);
      });
    return () => {
      ignore = true;
    };
  }, [version]);

  const cursor = moreCursor === undefined ? firstCursor : moreCursor;
  const notebooks = first && [...first, ...more.filter((n) => !first.some((f) => f.id === n.id))];

  // Poll while any notebook still has files in progress.
  const active = first?.some((n) => processing(n.file_counts) > 0) ?? false;
  useEffect(() => {
    if (!active && !loadError) return;
    const timer = setTimeout(() => setVersion((v) => v + 1), 2000);
    return () => clearTimeout(timer);
  }, [active, first, loadError, failures]);

  // After a rename or a deletion: the first page again, without the later ones, whose rows and cursor may be out of date.
  function reload() {
    setMore([]);
    setMoreCursor(undefined);
    setVersion((v) => v + 1);
  }

  async function loadMore() {
    if (!cursor) return;
    setLoadingMore(true);
    try {
      const page = await listNotebooks(cursor);
      setMore((old) => [...old, ...page.notebooks]);
      setMoreCursor(page.next_cursor);
    } catch (e) {
      setLoadError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoadingMore(false);
    }
  }

  return (
    <main className="h-full overflow-auto px-6 py-8">
      <div className="mx-auto max-w-5xl">
        <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-xl font-semibold tracking-tight">Notebooks</h1>
            <p className="text-sm text-ink-muted">A folder of files, parsed and indexed once, that you can search and chat with.</p>
          </div>
          <Link href="/notebooks/new" className="inline-flex h-9 items-center rounded-xl px-4 text-sm font-medium neu-btn-primary">
            New notebook
          </Link>
        </div>

        {loadError && <p role="alert" className="mb-4 rounded-lg border border-red-400/30 bg-red-400/15 p-4 text-sm text-red-300">Could not load notebooks: {loadError}</p>}
        {!loadError && notebooks === null && <p className="text-sm text-ink-muted">Loading…</p>}
        {notebooks?.length === 0 && (
          <div className="rounded-2xl p-10 text-center text-sm text-ink-muted neu-inset">
            No notebooks yet. Use <span className="font-medium text-ink">New notebook</span> to make one from a folder of files.
          </div>
        )}
        {notebooks && notebooks.length > 0 && (
          <div className="overflow-x-auto rounded-2xl bg-panel neu-raised">
            <table className="w-full text-sm">
              <thead className="border-b border-edge text-left text-xs text-ink-muted">
                <tr>
                  <th className="px-4 py-2 font-medium">Notebook</th>
                  <th className="px-4 py-2 text-right font-medium">Files</th>
                  <th className="px-4 py-2 font-medium">Status</th>
                  <th className="px-4 py-2 text-right font-medium">Updated</th>
                  <th className="w-12 px-2 py-2"><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody className="divide-y divide-edge">
                {notebooks.map((n) => (
                  <tr key={n.id} className="hover:bg-shade/50">
                    <td className="px-4 py-2.5">
                      <Link href={`/notebooks/${n.id}`} className="font-medium text-ink hover:text-accent">
                        {n.name}
                      </Link>
                      <div className="text-xs text-ink-muted">{n.config.parsing.mode === "vision" ? "Vision" : "Fast"} parsing</div>
                    </td>
                    <td className="px-4 py-2.5 text-right tabular-nums">{totalFiles(n.file_counts)}</td>
                    <td className="px-4 py-2.5">
                      <div className="flex flex-wrap gap-1">
                        {(Object.keys(STATUS_LABEL) as FileStatus[])
                          .filter((s) => n.file_counts[s] > 0)
                          .map((s) => (
                            <span key={s} className={`rounded-full px-2 py-0.5 text-xs font-medium ${STATUS_STYLE[s]}`}>
                              {n.file_counts[s]} {STATUS_LABEL[s].toLowerCase()}
                            </span>
                          ))}
                        {totalFiles(n.file_counts) === 0 && <span className="text-xs text-ink-muted">No files</span>}
                      </div>
                    </td>
                    <td className="px-4 py-2.5 text-right text-ink-muted">{formatAge(n.updated_at)}</td>
                    <td className="px-2 py-2.5">
                      <NotebookActions notebook={n} canDelete={canDelete} onAdd={() => router.push(`/notebooks/${n.id}?add=1`)}
                        onRenamed={reload} onDeleted={reload} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {cursor && (
          <div className="mt-4 text-center">
            <button type="button" onClick={loadMore} disabled={loadingMore} className="h-9 rounded-xl px-4 text-sm font-medium neu-btn">
              {loadingMore ? "Loading…" : "Load more"}
            </button>
          </div>
        )}
      </div>
    </main>
  );
}
