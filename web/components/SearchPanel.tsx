"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError, etaLabel, searchDocument } from "@/lib/api";
import type { DocumentInfo, SearchHit } from "@/lib/types";

type State =
  | { kind: "idle" }
  | { kind: "searching" }
  | { kind: "done"; hits: SearchHit[] }
  | { kind: "error"; code: string; message: string; jobId: string | null; etaS: number | null; query: string };

const RETRY_MS = 15_000; // while the search server starts

/** [3] -> "p. 3", [3, 4] -> "pp. 3–4" */
function pagesLabel(pages: number[]) {
  if (pages.length === 1) return `p. ${pages[0]}`;
  return `pp. ${pages[0]}–${pages[pages.length - 1]}`;
}

/** HTML tables (table parts keep the block's format) read as tags in a snippet: write their rows as "a | b". */
function snippet(content: string) {
  return content.replace(/<table[\s\S]*?<\/table>/g, (html) =>
    [...new DOMParser().parseFromString(html, "text/html").querySelectorAll("tr")]
      .map((tr) => [...tr.children].map((td) => td.textContent?.trim()).join(" | "))
      .join("\n"),
  );
}

interface Props {
  doc: DocumentInfo;
  selected: SearchHit | null;
  onSelect: (hit: SearchHit | null) => void;
}

/** The query and its outcome; a search selects its first hit. While the search server starts, it runs again on
 *  its own every 15 s. */
function useSearch(doc: DocumentInfo, onSelect: Props["onSelect"]) {
  const [query, setQuery] = useState("");
  const [state, setState] = useState<State>({ kind: "idle" });

  /** `again`: an automatic retry, which keeps the "starting" message up until there is an answer. */
  const search = useCallback(
    async (q: string, again = false) => {
      if (!again) {
        setState({ kind: "searching" });
        onSelect(null);
      }
      try {
        const out = await searchDocument(doc.id, q);
        setState({ kind: "done", hits: out.hits });
        if (out.hits.length) onSelect(out.hits[0]);
      } catch (e) {
        setState(
          e instanceof ApiError
            ? { kind: "error", code: e.code, message: e.message, jobId: e.jobId, etaS: e.etaS, query: q }
            : { kind: "error", code: "error", message: String(e), jobId: null, etaS: null, query: q },
        );
      }
    },
    [doc.id, onSelect],
  );

  useEffect(() => {
    if (state.kind !== "error" || state.code !== "model_server_starting") return;
    const timer = setTimeout(() => search(state.query, true), RETRY_MS);
    return () => clearTimeout(timer);
  }, [state, search]);

  const run = () => {
    const q = query.trim();
    if (q) search(q);
  };
  return { query, setQuery, state, run };
}

/** Search inside the document; selecting a hit highlights the blocks (and table cells) it cites. */
export function SearchPanel({ doc, selected, onSelect }: Props) {
  const { query, setQuery, state, run } = useSearch(doc, onSelect);
  const { enabled, chunking } = doc.retrieval;

  if (!enabled) {
    return (
      <div className="m-3 rounded-lg border border-zinc-200 bg-zinc-50 p-4 text-sm text-zinc-600">
        <p className="font-medium text-zinc-800">Retrieval is off for this document</p>
        <p className="mt-1">
          It was parsed without indexing, so it cannot be searched. Turn on <span className="font-medium">Enable
          retrieval</span> in the Configuration panel when you upload and start a parse.
        </p>
      </div>
    );
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <form
        className="shrink-0 space-y-1.5 border-b border-zinc-100 p-3"
        onSubmit={(e) => {
          e.preventDefault();
          run();
        }}
      >
        <div className="flex gap-2">
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            maxLength={1000}
            placeholder="Ask or search this document…"
            className="h-9 min-w-0 flex-1 rounded-md border border-zinc-300 bg-white px-3 text-sm"
          />
          <button
            type="submit"
            disabled={!query.trim() || state.kind === "searching"}
            className="h-9 rounded-md bg-indigo-600 px-3 text-sm font-medium text-white hover:bg-indigo-500 disabled:bg-zinc-200 disabled:text-zinc-500"
          >
            {state.kind === "searching" ? "Searching…" : "Search"}
          </button>
        </div>
        <p className="text-xs text-zinc-500">
          Hybrid keyword and semantic search, reranked · {chunking.mode} chunks of about{" "}
          {chunking.size.toLocaleString()} characters
        </p>
      </form>

      <div data-scroll-anchor className="relative min-h-0 flex-1 overflow-auto p-3">
        <SearchResults state={state} selected={selected} onSelect={onSelect} onRetry={run} />
      </div>
    </div>
  );
}

/** A search's error, "No matches", or its hits. Nothing while idle or searching. */
function SearchResults({
  state,
  selected,
  onSelect,
  onRetry,
}: {
  state: State;
  selected: SearchHit | null;
  onSelect: (hit: SearchHit) => void;
  onRetry: () => void;
}) {
  return (
    <>
      {state.kind === "error" && <SearchError state={state} onRetry={onRetry} />}
      {state.kind === "done" && state.hits.length === 0 && <p className="text-sm text-zinc-500">No matches.</p>}
      {state.kind === "done" && state.hits.length > 0 && (
        <ol className="space-y-1.5">
          {state.hits.map((hit, i) => {
            const active = hit.chunk_id === selected?.chunk_id;
            return (
              <li key={hit.chunk_id}>
                <button
                  type="button"
                  onClick={() => onSelect(hit)}
                  className={`w-full rounded-md border p-2.5 text-left text-sm transition ${
                    active ? "border-amber-500 ring-2 ring-amber-200" : "border-zinc-200 hover:border-zinc-300 hover:bg-zinc-50"
                  }`}
                >
                  <div className="mb-1 flex items-center gap-2 text-xs text-zinc-500">
                    <span className="font-medium tabular-nums text-zinc-700">{i + 1}</span>
                    <span className="rounded bg-zinc-100 px-1.5 py-0.5 text-zinc-600">
                      {hit.kind === "table_row" ? "Table row" : "Chunk"}
                    </span>
                    <span>{pagesLabel(hit.pages)}</span>
                    <span className="ml-auto tabular-nums" title="Reranker relevance, 0–1">
                      {hit.score.toFixed(2)}
                    </span>
                  </div>
                  <p className="line-clamp-3 whitespace-pre-line leading-snug text-zinc-700">{snippet(hit.content)}</p>
                </button>
              </li>
            );
          })}
        </ol>
      )}
    </>
  );
}

/**
 * A round search button in a corner of the result; it widens into a search field on hover or focus, and stays
 * wide while it holds a query. Hits open in a card above it. Its parent must be positioned.
 */
export function SearchPill({ doc, selected, onSelect }: Props) {
  const { query, setQuery, state, run } = useSearch(doc, onSelect);
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);

  // The card closes on Escape or a click outside it; the selected hit stays highlighted.
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    const onDown = (e: MouseEvent) => root.current?.contains(e.target as Node) || setOpen(false);
    window.addEventListener("keydown", onKey);
    window.addEventListener("mousedown", onDown);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("mousedown", onDown);
    };
  }, [open]);

  return (
    <div ref={root} className="absolute bottom-4 right-4 z-10 flex max-w-[calc(100%-2rem)] flex-col items-end gap-2">
      {open && state.kind !== "idle" && (
        <div className="max-h-[60vh] w-96 max-w-full overflow-auto rounded-xl border border-zinc-200 bg-white p-2 shadow-lg">
          {state.kind === "searching" && <p className="p-2 text-sm text-zinc-500">Searching…</p>}
          <SearchResults state={state} selected={selected} onSelect={onSelect} onRetry={run} />
        </div>
      )}
      <form
        role="search"
        className="max-w-full"
        onSubmit={(e) => {
          e.preventDefault();
          if (!query.trim()) return;
          setOpen(true);
          run();
        }}
      >
        <div
          className={`group relative h-14 max-w-full overflow-hidden rounded-full border border-slate-200 bg-white shadow-sm transition-[width,box-shadow] duration-300 ease-out hover:w-80 hover:shadow-lg focus-within:w-80 focus-within:ring-2 focus-within:ring-indigo-500 motion-reduce:transition-none ${
            query ? "w-80" : "w-14"
          }`}
        >
          <input
            id="document-search"
            name="q"
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onFocus={() => state.kind !== "idle" && setOpen(true)}
            maxLength={1000}
            aria-label="Search this document"
            placeholder="What are you looking for?"
            className="h-full w-full min-w-0 rounded-full bg-transparent pl-14 pr-4 text-sm text-slate-800 outline-none placeholder:text-slate-400"
          />
          <label
            htmlFor="document-search"
            className="absolute inset-y-0 left-0 flex w-14 cursor-text items-center justify-center text-slate-500 group-hover:text-indigo-600 group-focus-within:text-indigo-600"
          >
            <span className="sr-only">Open search</span>
            <svg aria-hidden="true" className="h-5 w-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
              <circle cx="10.75" cy="10.75" r="6.75" />
              <path d="m16 16 4.5 4.5" />
            </svg>
          </label>
        </div>
      </form>
    </div>
  );
}

function SearchError({
  state,
  onRetry,
}: {
  state: { code: string; message: string; jobId: string | null; etaS: number | null };
  onRetry: () => void;
}) {
  const [title, detail] =
    state.code === "model_server_starting"
      ? [`Starting the search server (${etaLabel(state.etaS ?? 0)})…`, "This search runs again on its own."]
      : state.code === "not_indexed" && state.jobId
      ? ["Indexing…", "The document is being indexed for search. Try again shortly."]
      : state.code === "not_indexed"
        ? ["Not indexed", "Indexing failed or did not run. Re-parse the document to index it."]
        : state.code === "model_server_unavailable"
          ? ["Search unavailable", state.message]
          : ["Search failed", state.message];
  return (
    <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
      <p className="font-medium">{title}</p>
      <p className="mt-0.5">{detail}</p>
      <button
        type="button"
        onClick={onRetry}
        className="mt-2 rounded-md border border-amber-300 bg-white px-2.5 py-1 text-xs font-medium hover:bg-amber-100"
      >
        Retry
      </button>
    </div>
  );
}
