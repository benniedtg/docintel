"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { Viewer } from "@/components/Viewer";
import { ApiError, batchExportUrl, getBatch, retryBatchItem, saveExcel } from "@/lib/api";
import type { BatchItem, BatchItemStatus, BatchProcess } from "@/lib/types";

const PAGE_SIZE = 50;
const POLL_MS = 1500;
const STATUS: Record<BatchItemStatus, string> = {
  queued: "Queued",
  processing: "Processing",
  succeeded: "Complete",
  partial: "Partial",
  failed: "Failed",
  unavailable: "Unavailable",
};
const STAGE: Record<string, string> = {
  parse: "Parsing",
  extract: "Extracting",
  queued: "Waiting for a worker",
  preparing: "Preparing pages",
  reading: "Reading pages",
  tables: "Reading tables",
  ocr: "Running OCR",
  vlm: "Enhancing results",
  finishing: "Finishing",
};

const errorMessage = (error: unknown) => error instanceof Error ? error.message : String(error);

function itemStatus(item: BatchItem) {
  return item.status === "processing" && item.stage ? STAGE[item.stage] ?? STATUS.processing : STATUS[item.status];
}

export function BatchProcessView({ id }: { id: string }) {
  const [offset, setOffset] = useState(0);
  const [version, setVersion] = useState(0);
  const [loaded, setLoaded] = useState<{ offset: number; batch: BatchProcess } | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [retryError, setRetryError] = useState<string | null>(null);
  const [retrying, setRetrying] = useState<string | null>(null);
  const [excel, setExcel] = useState<{ saving: boolean; error: string | null }>({ saving: false, error: null });

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    async function refresh() {
      try {
        const batch = await getBatch(id, offset, PAGE_SIZE, controller.signal);
        if (controller.signal.aborted) return;
        setLoaded({ offset, batch });
        setLoadError(null);
        if (batch.counts.queued || batch.counts.processing) timer = setTimeout(refresh, POLL_MS);
      } catch (error) {
        if (controller.signal.aborted) return;
        setLoadError(errorMessage(error));
        if (!(error instanceof ApiError) || error.status >= 500 || error.status === 429) {
          timer = setTimeout(refresh, POLL_MS * 2);
        }
      }
    }
    void refresh();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [id, offset, version]);

  function changePage(next: number) {
    setPicked(null);
    setRetryError(null);
    setOffset(next);
  }

  async function retry(item: BatchItem) {
    if (retrying || !item.failed_job_id) return;
    setRetrying(item.id);
    setRetryError(null);
    try {
      await retryBatchItem(id, item.id, item.failed_job_id);
      setVersion((value) => value + 1);
    } catch (error) {
      setRetryError(errorMessage(error));
      if (error instanceof ApiError && error.status === 409) setVersion((value) => value + 1);
    } finally {
      setRetrying(null);
    }
  }

  async function downloadExcel() {
    setExcel({ saving: true, error: null });
    try {
      await saveExcel("processes", id);
      setExcel({ saving: false, error: null });
    } catch (error) {
      setExcel({ saving: false, error: errorMessage(error) });
    }
  }

  const batch = loaded?.batch;
  const items = loaded?.offset === offset ? loaded.batch.items : [];
  const selected = items.find((item) => item.id === picked) ?? items[0];
  const extract = batch?.kind === "extract";
  const canView = selected && selected.document_id && selected.parse_result_id &&
    (selected.status === "succeeded" || selected.status === "partial") && (!extract || selected.extraction_id);

  return (
    <div className="flex h-full flex-col">
      <header className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 border-b border-edge px-4 py-2.5">
        {batch && (
          <Link href={`/${batch.kind}`} className="text-sm text-ink-muted hover:text-ink">← {extract ? "Extract" : "Parse"}</Link>
        )}
        <h1 className="font-semibold">{batch ? (extract ? "Extract batch" : "Parse batch") : "Batch"}</h1>
        {batch && (
          <>
            <p className="text-xs text-ink-muted" aria-live="polite">
              {(Object.entries(STATUS) as [BatchItemStatus, string][])
                .filter(([status]) => batch.counts[status] > 0)
                .map(([status, label]) => String(batch.counts[status]) + " " + label.toLowerCase())
                .join(" · ")}
            </p>
            <div className="ml-auto flex flex-wrap items-center gap-2">
              {excel.error && <p role="alert" className="text-xs text-red-300">{excel.error}</p>}
              {extract && (
                <button type="button" onClick={downloadExcel} disabled={excel.saving} className="rounded-xl px-3 py-1.5 text-sm font-medium btn">
                  {excel.saving ? "Preparing Excel…" : "Download Excel"}
                </button>
              )}
              <a href={batchExportUrl(id)} download className="rounded-xl px-3 py-1.5 text-sm font-medium btn">
                Download batch JSON
              </a>
            </div>
          </>
        )}
      </header>
      {loadError && (
        <div role="alert" className="flex items-center gap-3 border-b border-red-400/30 bg-red-400/15 px-4 py-2 text-sm text-red-300">
          {loadError}
          <button type="button" onClick={() => setVersion((value) => value + 1)} className="font-medium underline">Refresh</button>
        </div>
      )}
      {batch ? (
        <div className="grid min-h-0 flex-1 grid-rows-[minmax(7rem,30%)_minmax(0,1fr)] md:grid-cols-[minmax(13rem,18rem)_minmax(0,1fr)] md:grid-rows-1">
          <aside aria-label="Batch documents" className="flex min-h-0 min-w-0 flex-col border-b border-edge bg-panel md:border-b-0 md:border-r">
            <h2 className="border-b border-edge px-3 py-2 text-sm font-medium">Files ({batch.total})</h2>
            <ol start={offset + 1} className="min-h-0 flex-1 space-y-1.5 overflow-auto p-2">
              {items.map((item) => (
                <li key={item.id}>
                  <button type="button" aria-current={selected?.id === item.id || undefined}
                    onClick={() => { setPicked(item.id); setRetryError(null); }}
                    className={"block w-full rounded-xl px-3 py-2 text-left " + (selected?.id === item.id ? "selected" : "hover:bg-shade")}>
                    <span className="block truncate text-sm font-medium">{item.filename ?? "Unavailable file"}</span>
                    <span className={"block text-xs " + (item.status === "failed" ? "text-red-300" : "text-ink-muted")}>{itemStatus(item)}</span>
                  </button>
                </li>
              ))}
            </ol>
            {batch.total > PAGE_SIZE && (
              <div className="flex justify-between border-t border-edge p-2 text-xs">
                <button type="button" disabled={offset === 0} onClick={() => changePage(Math.max(0, offset - PAGE_SIZE))}
                  className="px-2 py-1 text-accent disabled:text-ink-muted">Previous</button>
                <span className="p-1 text-ink-muted">{offset + 1}–{Math.min(offset + PAGE_SIZE, batch.total)}</span>
                <button type="button" disabled={offset + PAGE_SIZE >= batch.total} onClick={() => changePage(offset + PAGE_SIZE)}
                  className="px-2 py-1 text-accent disabled:text-ink-muted">Next</button>
              </div>
            )}
          </aside>
          <section aria-label="Selected document" className="min-h-0 min-w-0">
            {canView && selected.document_id && selected.parse_result_id ? (
              <Viewer key={selected.id + ":" + selected.parse_result_id + ":" + selected.extraction_id}
                id={selected.document_id} process={!extract} extract={extract}
                pinned={{ parseResultId: selected.parse_result_id, extractionId: selected.extraction_id }} />
            ) : (
              <div className="space-y-2 p-6 text-sm text-ink-muted">
                {selected ? (
                  <>
                    <h2 className="break-all font-medium text-ink">{selected.filename ?? "Unavailable file"}</h2>
                    <p>{itemStatus(selected)}</p>
                    {selected.error && <p className="text-red-300">{selected.error.message}</p>}
                    {selected.status === "failed" && selected.failed_job_id && (
                      <button type="button" disabled={retrying !== null} onClick={() => retry(selected)}
                        className="rounded-xl px-3 py-1.5 text-sm font-medium text-ink btn disabled:opacity-50">
                        {retrying === selected.id ? "Queuing…" : selected.failed_stage === "extract" ? "Retry extract" : "Retry parse"}
                      </button>
                    )}
                    {retryError && <p role="alert" className="text-red-300">{retryError}</p>}
                  </>
                ) : <p>{loadError ? "Could not load these files." : "Loading files…"}</p>}
              </div>
            )}
          </section>
        </div>
      ) : !loadError && <p className="p-6 text-sm text-ink-muted">Loading batch…</p>}
    </div>
  );
}
