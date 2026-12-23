"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useState } from "react";

import { AddFiles } from "@/components/AddFiles";
import { NotebookActions } from "@/components/NotebookActions";
import { NotebookChat, type OpenedCitation } from "@/components/NotebookChat";
import { NotebookFilterBar } from "@/components/NotebookFilterBar";
import { NotebookSettings } from "@/components/NotebookSettings";
import { NotebookSources } from "@/components/NotebookSources";
import { Viewer } from "@/components/Viewer";
import { ApiError, getNotebook, getNotebookTags, listNotebookFiles } from "@/lib/api";
import {
  type Chip,
  chipFilter,
  chipId,
  chipKey,
  chipMatches,
  chipOptions,
  isBusy,
  processing,
  STATUS_LABEL,
  STATUS_STYLE,
} from "@/lib/notebook";
import type { FileStatus, Notebook, NotebookFile, NotebookScope, TagCount } from "@/lib/types";
import { useCanDelete } from "@/lib/useCanDelete";

const POLL_MS = 2000;

/** A notebook: its sources, a filter bar over a chat, a viewer that a citation opens, and its settings. */
export function NotebookView({ id }: { id: string }) {
  const searchParams = useSearchParams();
  const canDelete = useCanDelete();
  const [notebook, setNotebook] = useState<Notebook | null>(null);
  const [files, setFiles] = useState<NotebookFile[] | null>(null);
  const [tags, setTags] = useState<TagCount[]>([]);
  const [error, setError] = useState<{ status: number; message: string } | null>(null);
  const [version, setVersion] = useState(0); // bump to refetch
  const [ticks, setTicks] = useState<Set<string>>(new Set()); // paths: a replaced file keeps its tick
  const [chips, setChips] = useState<Chip[]>([]);
  const [asked, setAsked] = useState<{ scope: NotebookScope; key: string } | null>(null);
  const [adding, setAdding] = useState<"add" | "sync" | null>(() => (searchParams.get("add") === "1" ? "add" : null));
  const [settings, setSettings] = useState(false);
  const [opened, setOpened] = useState<OpenedCitation | null>(null);

  useEffect(() => {
    let ignore = false;
    Promise.all([getNotebook(id), listNotebookFiles(id), getNotebookTags(id)])
      .then(([n, f, t]) => {
        if (ignore) return;
        setNotebook(n);
        setFiles(f.files);
        setTags(t.tags);
        setError(null);
      })
      .catch((e) => !ignore && setError({ status: e instanceof ApiError ? e.status : 0, message: e instanceof Error ? e.message : String(e) }));
    return () => {
      ignore = true;
    };
  }, [id, version]);

  // Poll while any file is not ready or failed, and keep trying after a refresh that failed.
  const active = (files?.some((f) => isBusy(f.status)) ?? false) || (notebook ? processing(notebook.file_counts) > 0 : false);
  useEffect(() => {
    if (!active && (!error || error.status === 404)) return;
    const timer = setTimeout(() => setVersion((v) => v + 1), POLL_MS);
    return () => clearTimeout(timer);
  }, [active, files, error]);
  const refresh = useCallback(() => setVersion((v) => v + 1), []);

  // Files added elsewhere show up when the window is back in front.
  useEffect(() => {
    const back = () => document.visibilityState === "visible" && refresh();
    window.addEventListener("focus", back);
    document.addEventListener("visibilitychange", back);
    return () => {
      window.removeEventListener("focus", back);
      document.removeEventListener("visibilitychange", back);
    };
  }, [refresh]);

  const all = useMemo(() => files ?? [], [files]);
  const options = useMemo(() => chipOptions(all, tags), [all, tags]);
  // A chip whose tag or folder is gone is dropped, not left filtering unseen.
  const activeChips = useMemo(
    () => chips.filter((c) => options.some((o) => chipId(o.chip) === chipId(c))),
    [chips, options],
  );
  const ticked = useMemo(() => new Set(all.filter((f) => ticks.has(f.path)).map((f) => f.document_id)), [all, ticks]);
  const documentIds = useMemo(() => [...ticked].sort(), [ticked]);
  const filters = useMemo(() => activeChips.map(chipFilter), [activeChips]);
  const scopeKey = useMemo(() => JSON.stringify([documentIds, filters]), [documentIds, filters]);
  const inScope = all.filter((f) => (ticked.size === 0 || ticked.has(f.document_id)) && activeChips.every((c) => chipMatches(c, f))).length;

  const onScope = useCallback((scope: NotebookScope, key: string) => setAsked({ scope, key }), []);
  const highlight = useMemo(() => (opened ? { blocks: opened.blocks } : null), [opened]);

  const onTick = (ids: string[], on: boolean) =>
    setTicks((old) => {
      const next = new Set(old);
      for (const f of all) {
        if (!ids.includes(f.document_id)) continue;
        if (on) next.add(f.path);
        else next.delete(f.path);
      }
      return next;
    });
  const toggleChip = (chip: Chip) =>
    setChips(() => {
      const rest = activeChips.filter((c) => chipKey(c) !== chipKey(chip));
      const was = activeChips.some((c) => chipId(c) === chipId(chip));
      return was ? rest : [...rest, chip];
    });

  function closeAdd() {
    setAdding(null);
    if (searchParams.get("add")) window.history.replaceState(null, "", window.location.pathname);
  }

  if (error && !notebook) {
    return (
      <div className="p-6 text-sm">
        <p role="alert" className="text-red-300">{error.status === 404 ? "This notebook does not exist or was deleted." : error.message}</p>
        <Link href="/notebooks" className="mt-3 inline-block text-accent hover:underline">← Notebooks</Link>
      </div>
    );
  }
  if (!notebook || !files) return <p className="p-6 text-sm text-ink-muted">Loading…</p>;

  return (
    <main className="flex h-full flex-col">
      <header className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 border-b border-edge px-4 py-2.5">
        <Link href="/notebooks" className="text-sm text-ink-muted hover:text-ink">← Notebooks</Link>
        <h1 className="min-w-0 break-words font-semibold">{notebook.name}</h1>
        <span className="text-xs text-ink-muted">{notebook.config.parsing.mode === "vision" ? "Vision" : "Fast"} parsing</span>
        <span className="flex flex-wrap gap-1">
          {(Object.keys(STATUS_LABEL) as FileStatus[]).filter((s) => notebook.file_counts[s] > 0).map((s) => (
            <span key={s} className={`rounded-full px-2 py-0.5 text-xs font-medium ${STATUS_STYLE[s]}`}>{notebook.file_counts[s]} {STATUS_LABEL[s].toLowerCase()}</span>
          ))}
        </span>
        {error && <span role="alert" className="text-xs text-amber-200">Could not refresh: {error.message}</span>}
        <button type="button" onClick={() => setSettings(true)} className="ml-auto h-8 rounded-xl px-3 text-sm font-medium neu-btn">Settings</button>
        {/* A full load after deleting, as in NotebookSettings: the page of a deleted notebook must not stay in memory. */}
        <NotebookActions notebook={notebook} canDelete={canDelete} onAdd={() => setAdding("add")} onRenamed={refresh}
          onDeleted={() => window.location.replace("/notebooks")} />
      </header>

      <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
        <div className="flex max-h-80 min-h-0 shrink-0 flex-col border-b border-edge lg:max-h-none lg:w-80 lg:border-b-0 lg:border-r">
          <NotebookSources
            notebookId={id}
            files={all}
            ticked={ticked}
            onTick={onTick}
            canDelete={canDelete}
            onChanged={refresh}
            onAdd={setAdding}
          />
        </div>

        <div className={`min-h-96 min-w-0 flex-1 flex-col lg:min-h-0 ${opened ? "hidden xl:flex" : "flex"}`}>
          <NotebookFilterBar
            options={options}
            chips={activeChips}
            onToggle={toggleChip}
            onClear={() => setChips([])}
            inScope={inScope}
            total={all.length}
            serverScope={asked?.key === scopeKey ? asked.scope : null}
          />
          <NotebookChat
            notebookId={id}
            files={all}
            documentIds={documentIds}
            filters={filters}
            scopeKey={scopeKey}
            onScope={onScope}
            activeCitation={opened?.key ?? null}
            onOpen={setOpened}
          />
        </div>

        {opened && (
          <section aria-label="Document viewer" className="flex min-h-96 min-w-0 flex-1 flex-col border-t border-edge lg:min-h-0 lg:border-l lg:border-t-0 xl:flex-[1.2]">
            <div className="flex shrink-0 items-center justify-between gap-2 border-b border-edge px-3 py-1.5">
              <span className="text-xs text-ink-muted">Cited page</span>
              <button type="button" onClick={() => setOpened(null)} className="rounded-lg px-2.5 py-1 text-xs font-medium neu-btn">Close viewer</button>
            </div>
            <div className="min-h-0 flex-1">
              <Viewer
                key={opened.parseResultId}
                id={opened.documentId}
                pinned={{ parseResultId: opened.parseResultId, extractionId: null }}
                highlight={highlight}
              />
            </div>
          </section>
        )}
      </div>

      {adding && (
        <AddFiles
          key={adding}
          notebookId={id}
          files={all}
          mode={adding}
          canDelete={canDelete}
          onChanged={refresh}
          onClose={closeAdd}
        />
      )}
      {settings && (
        <NotebookSettings notebook={notebook} files={all} canDelete={canDelete} onChanged={refresh} onClose={() => setSettings(false)} />
      )}
    </main>
  );
}
