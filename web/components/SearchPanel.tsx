"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError, askDocument, etaLabel, searchDocument } from "@/lib/api";
import type { AskOut, DocumentInfo, SearchHit } from "@/lib/types";

type Failed = { kind: "error"; code: string; message: string; jobId: string | null; etaS: number | null; query: string };
type State = { kind: "idle" } | { kind: "searching" } | { kind: "done"; hits: SearchHit[]; query: string } | Failed;
/** `hits`: per citation, the passage with the citation's blocks to highlight; null when it is not verified. */
type AskState =
  | { kind: "idle" }
  | { kind: "asking" }
  | { kind: "done"; out: AskOut; query: string; hits: (SearchHit | null)[] }
  | Failed;
type Mode = "search" | "ask";

const RETRY_MS = 15_000; // while the model server starts

function failed(e: unknown, query: string): Failed {
  return e instanceof ApiError
    ? { kind: "error", code: e.code, message: e.message, jobId: e.jobId, etaS: e.etaS, query }
    : { kind: "error", code: "error", message: String(e), jobId: null, etaS: null, query };
}

/** [3] -> "p. 3", [3, 4] -> "pp. 3–4" */
function pagesLabel(pages: number[]) {
  if (pages.length === 1) return `p. ${pages[0]}`;
  return `pp. ${pages[0]}–${pages[pages.length - 1]}`;
}

const SNIPPET_LINES = 3;
const LONG_LINE = 200; // characters: a longer first line starts near its first query word instead
const LEAD = 60; // characters kept before that word
// Words too common to say where a hit's answer is.
const COMMON = new Set(
  "the and for are was were has have had does did can could would should will what when where which who whom whose why how many much with from into this that these those there their they them our your you not any all per"
    .split(" "),
);

/** Words of a query worth matching: three letters or more, lowercased, common words left out. */
function queryWords(query: string) {
  return [...new Set(query.toLowerCase().match(/[\p{L}\p{N}]{3,}/gu) ?? [])].filter((w) => !COMMON.has(w));
}

/**
 * A hit as plain text from its line holding the most query words (the first such line on a tie); the panel shows
 * three lines of it. HTML tables (table parts keep the block's format) read as tags: their rows are written as
 * "a | b".
 */
function snippet(content: string, query: string) {
  const text = content.replace(/<table[\s\S]*?<\/table>/g, (html) =>
    [...new DOMParser().parseFromString(html, "text/html").querySelectorAll("tr")]
      .map((tr) => [...tr.children].map((td) => td.textContent?.trim()).join(" | "))
      .join("\n"),
  );
  const words = queryWords(query);
  const lines = text.split("\n").filter((l) => l.trim());
  if (!words.length || lines.length === 0) return text;
  const found = lines.map((line) => words.filter((w) => line.toLowerCase().includes(w)).length);
  const best = found.indexOf(Math.max(...found));
  const shown = lines.slice(best, best + SNIPPET_LINES);
  let cut = best > 0;
  const lower = shown[0].toLowerCase();
  const at = Math.min(...words.map((w) => lower.indexOf(w)).filter((i) => i >= 0));
  if (shown[0].length > LONG_LINE && Number.isFinite(at) && at > LEAD * 2) {
    shown[0] = shown[0].slice(shown[0].lastIndexOf(" ", at - LEAD) + 1);
    cut = true;
  }
  return (cut ? "…" : "") + shown.join("\n");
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
        setState({ kind: "done", hits: out.hits, query: q });
        if (out.hits.length) onSelect(out.hits[0]);
      } catch (e) {
        setState(failed(e, q));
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

/** A question and its answer; an answer selects its first verified citation. While the model server starts, the
 *  question is asked again on its own every 15 s. */
function useAsk(doc: DocumentInfo, onSelect: Props["onSelect"]) {
  const [state, setState] = useState<AskState>({ kind: "idle" });

  const ask = useCallback(
    async (q: string, again = false) => {
      if (!again) {
        setState({ kind: "asking" });
        onSelect(null);
      }
      try {
        const out = await askDocument(doc.id, q);
        const hits = out.citations.map((c) => {
          const passage = out.passages[c.passage - 1];
          return c.match && c.blocks.length && passage ? { ...passage, blocks: c.blocks } : null;
        });
        setState({ kind: "done", out, query: q, hits });
        const first = hits.find((h) => h !== null);
        if (first) onSelect(first);
      } catch (e) {
        setState(failed(e, q));
      }
    },
    [doc.id, onSelect],
  );

  useEffect(() => {
    if (state.kind !== "error" || state.code !== "model_server_starting") return;
    const timer = setTimeout(() => ask(state.query, true), RETRY_MS);
    return () => clearTimeout(timer);
  }, [state, ask]);

  return { state, ask };
}

const MODES: { mode: Mode; label: string }[] = [
  { mode: "search", label: "Find passages" },
  { mode: "ask", label: "Ask a question" },
];

/**
 * Search inside the document, or ask it a question; a toggle picks which, and each keeps its own results. Selecting
 * a hit or a verified citation highlights the blocks (and table cells) it cites.
 */
export function SearchPanel({ doc, selected, onSelect }: Props) {
  const { query, setQuery, state, run } = useSearch(doc, onSelect);
  const asking = useAsk(doc, onSelect);
  const [mode, setMode] = useState<Mode>("search");
  const { enabled, chunking } = doc.retrieval;

  if (!enabled) {
    return (
      <div className="m-3 rounded-lg border border-zinc-200 bg-zinc-50 p-4 text-sm text-zinc-600">
        <p className="font-medium text-zinc-800">Retrieval is off for this document</p>
        <p className="mt-1">
          It was parsed without indexing, so it cannot be searched or asked about. Turn on{" "}
          <span className="font-medium">Enable retrieval</span> in the Configuration panel when you upload and start
          a parse.
        </p>
      </div>
    );
  }

  const busy = mode === "search" ? state.kind === "searching" : asking.state.kind === "asking";
  const submit = () => {
    const q = query.trim();
    if (!q) return;
    if (mode === "search") run();
    else asking.ask(q);
  };
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <form
        className="shrink-0 space-y-2 border-b border-zinc-100 p-3"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <div role="radiogroup" aria-label="Search or ask" className="inline-flex rounded-md bg-zinc-100 p-0.5 text-xs">
          {MODES.map((m) => (
            <button
              key={m.mode}
              type="button"
              role="radio"
              aria-checked={mode === m.mode}
              onClick={() => setMode(m.mode)}
              className={`rounded px-2.5 py-1 font-medium ${
                mode === m.mode ? "bg-white text-zinc-900 shadow-sm" : "text-zinc-500 hover:text-zinc-800"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
        <div className="flex gap-2">
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            maxLength={1000}
            placeholder={mode === "search" ? "Search this document…" : "Ask a question about this document…"}
            className="h-9 min-w-0 flex-1 rounded-md border border-zinc-300 bg-white px-3 text-sm"
          />
          <button
            type="submit"
            disabled={!query.trim() || busy}
            className="h-9 rounded-md bg-indigo-600 px-3 text-sm font-medium text-white hover:bg-indigo-500 disabled:bg-zinc-200 disabled:text-zinc-500"
          >
            {mode === "search" ? (busy ? "Searching…" : "Search") : busy ? "Asking…" : "Ask"}
          </button>
        </div>
        <p className="text-xs text-zinc-500">
          {mode === "search"
            ? `Hybrid keyword and semantic search, reranked · ${chunking.mode} chunks of about ${chunking.size.toLocaleString()} characters`
            : "Answered from this document's own text; each quote is checked against it"}
        </p>
      </form>

      <div data-scroll-anchor className="relative min-h-0 flex-1 overflow-auto p-3">
        {mode === "search" ? (
          <SearchResults state={state} selected={selected} onSelect={onSelect} onRetry={run} />
        ) : (
          <Answer state={asking.state} selected={selected} onSelect={onSelect} onRetry={() => submit()} />
        )}
      </div>
    </div>
  );
}

const STATUS: Record<AskOut["status"], { label: string; style: string }> = {
  verified: { label: "Verified", style: "border-emerald-200 bg-emerald-50 text-emerald-800" },
  unverified: { label: "Not verified: check the quotes", style: "border-amber-200 bg-amber-50 text-amber-900" },
  not_found: { label: "Not found in this document", style: "border-zinc-200 bg-zinc-50 text-zinc-700" },
};

const MATCH = { exact: "Exact quote", fuzzy: "Close match" } as const;

/** An answer, its status and its numbered citations; for "not found", the passages that were read. */
function Answer({
  state,
  selected,
  onSelect,
  onRetry,
}: {
  state: AskState;
  selected: SearchHit | null;
  onSelect: (hit: SearchHit) => void;
  onRetry: () => void;
}) {
  if (state.kind === "asking") return <p className="text-sm text-zinc-500">Reading the document…</p>;
  if (state.kind === "error") return <SearchError state={state} onRetry={onRetry} what="question" />;
  if (state.kind !== "done") return null;
  const { out, hits } = state;
  const status = STATUS[out.status];
  return (
    <div className="space-y-3 text-sm">
      <div className={`flex items-center gap-2 rounded-md border px-2.5 py-1.5 font-medium ${status.style}`}>
        {status.label}
        {out.status !== "not_found" && out.confidence === "low" && (
          <span
            className="ml-auto rounded bg-white/70 px-1.5 py-0.5 text-xs font-medium text-red-700 ring-1 ring-red-200"
            title="Some quote is not verified, or a cited block has low parse confidence"
          >
            Low confidence
          </span>
        )}
      </div>

      {out.answer && (
        <p className="whitespace-pre-line leading-relaxed text-zinc-800">
          {out.answer}
          {out.citations.map((_, i) => (
            <Marker key={i} n={i + 1} hit={hits[i]} active={hits[i] !== null && hits[i] === selected} onSelect={onSelect} />
          ))}
        </p>
      )}

      {out.citations.length > 0 && (
        <ol className="space-y-1.5">
          {out.citations.map((c, i) => {
            const hit = hits[i];
            const pages = [...new Set(c.blocks.map((b) => b.page))].sort((a, b) => a - b);
            const passagePages = out.passages[c.passage - 1]?.pages ?? [];
            const where = pages.length ? pages : passagePages;
            const body = (
              <>
                <div className="mb-1 flex items-center gap-2 text-xs text-zinc-500">
                  <span className="font-medium tabular-nums text-zinc-700">[{i + 1}]</span>
                  {where.length > 0 && <span>{pagesLabel(where)}</span>}
                  <span className={`ml-auto ${c.match ? "text-emerald-700" : "text-amber-700"}`}>
                    {c.match ? MATCH[c.match] : "Not found in the passage"}
                  </span>
                </div>
                <p className={`leading-snug text-zinc-700 ${hit && hit === selected ? "" : "line-clamp-4"}`}>
                  “{c.quote}”
                </p>
              </>
            );
            return (
              <li key={i}>
                {hit ? (
                  <button
                    type="button"
                    onClick={() => onSelect(hit)}
                    className={`w-full rounded-md border p-2.5 text-left transition ${
                      hit === selected
                        ? "border-amber-500 ring-2 ring-amber-200"
                        : "border-zinc-200 hover:border-zinc-300 hover:bg-zinc-50"
                    }`}
                  >
                    {body}
                  </button>
                ) : (
                  <div className="rounded-md border border-dashed border-zinc-200 p-2.5" title="No highlight: the quote was not found in the document">
                    {body}
                  </div>
                )}
              </li>
            );
          })}
        </ol>
      )}

      {out.status === "not_found" && out.passages.length > 0 && (
        <div className="space-y-1.5">
          <p className="text-xs text-zinc-500">The passages that were read:</p>
          <SearchResults
            state={{ kind: "done", hits: out.passages, query: state.query }}
            selected={selected}
            onSelect={onSelect}
            onRetry={onRetry}
          />
        </div>
      )}

      <p className="text-xs text-zinc-400">
        {out.context === "document"
          ? "Read the whole document"
          : `Read ${out.passages.length} passage${out.passages.length === 1 ? "" : "s"} found by search`}{" "}
        · {out.model}
      </p>
    </div>
  );
}

/** A citation's number after the answer; it highlights the quote's blocks when the quote is verified. */
function Marker({
  n,
  hit,
  active,
  onSelect,
}: {
  n: number;
  hit: SearchHit | null;
  active: boolean;
  onSelect: (hit: SearchHit) => void;
}) {
  if (!hit) return <sup className="ml-0.5 text-zinc-400">[{n}]</sup>;
  return (
    <sup className="ml-0.5">
      <button
        type="button"
        onClick={() => onSelect(hit)}
        className={`rounded px-0.5 font-medium ${active ? "bg-amber-200 text-amber-900" : "text-indigo-600 hover:bg-indigo-50"}`}
      >
        [{n}]
      </button>
    </sup>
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
      {state.kind === "error" && <SearchError state={state} onRetry={onRetry} what="search" />}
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
                  <p className="line-clamp-3 whitespace-pre-line leading-snug text-zinc-700">
                    {snippet(hit.content, state.query)}
                  </p>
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

/** A search's or a question's error. `what`: which of the two failed, for the wording. */
function SearchError({
  state,
  onRetry,
  what,
}: {
  state: { code: string; message: string; jobId: string | null; etaS: number | null };
  onRetry: () => void;
  what: "search" | "question";
}) {
  const [Feature, runs] = what === "search" ? ["Search", "This search runs"] : ["Answers", "This question is asked"];
  const [title, detail] =
    state.code === "model_server_starting"
      ? [`Starting the model server (${etaLabel(state.etaS ?? 0)})…`, `${runs} again on its own.`]
      : state.code === "not_indexed" && state.jobId
      ? ["Indexing…", "The document is being indexed. Try again shortly."]
      : state.code === "not_indexed"
        ? ["Not indexed", "Indexing failed or did not run. Re-parse the document to index it."]
        : state.code === "model_server_unavailable"
          ? [`${Feature} unavailable`, state.message]
          : state.code === "answer_failed"
            ? ["No answer", state.message]
            : [`${what === "search" ? "Search" : "The question"} failed`, state.message];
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
