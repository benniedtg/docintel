"use client";

import { useId, useState } from "react";

import { CHUNK_SIZE } from "@/lib/api";
import type { EnhanceConfig, RetrievalConfig } from "@/lib/types";

const MODES: { value: string; label: string; available: boolean }[] = [
  { value: "variable", label: "Variable", available: true },
  { value: "page", label: "Page", available: false },
  { value: "section", label: "Section", available: false },
  { value: "block", label: "Block", available: false },
];

export function retrievalValid(config: RetrievalConfig) {
  const { size } = config.chunking;
  return !config.enabled || (Number.isInteger(size) && size >= CHUNK_SIZE.min && size <= CHUNK_SIZE.max);
}

/** The settings a document was parsed with: one line, expanding to the read-only panel. */
export function ConfigSummary({ value, enhance }: { value: RetrievalConfig; enhance?: EnhanceConfig }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="shrink-0 border-b border-zinc-200">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full items-center gap-3 px-4 py-2.5 text-left hover:bg-zinc-50"
      >
        <span className="text-sm font-semibold">Configuration</span>
        <span className="min-w-0 flex-1 truncate text-xs text-zinc-500">
          {value.enabled
            ? `Retrieval on · ${value.chunking.mode} chunks of about ${value.chunking.size.toLocaleString()} characters` +
              (value.table_summaries ? " · table summaries" : "")
            : "Retrieval off"}
        </span>
        <svg viewBox="0 0 16 16" className={`size-4 shrink-0 text-zinc-400 transition ${open ? "rotate-180" : ""}`} fill="none" stroke="currentColor" strokeWidth="1.5">
          <path d="M4 6l4 4 4-4" />
        </svg>
      </button>
      {open && (
        <div className="max-h-[50vh] overflow-auto border-t border-zinc-100">
          <ConfigPanel value={value} />
          {enhance && <EnhancementPanel value={enhance} />}
        </div>
      )}
    </div>
  );
}

export function EnhancementPanel({ value, onChange }: { value: EnhanceConfig; onChange?: (v: EnhanceConfig) => void }) {
  const figureLabel = useId();
  const correctionLabel = useId();
  return (
    <section aria-label="VLM enhancement" className="border-b border-zinc-200 px-4 py-3">
      <h3 className="mb-3 text-sm font-medium">VLM enhancement</h3>
      <fieldset disabled={!onChange} className="min-w-0 space-y-3">
        <div className="flex items-center justify-between gap-3">
          <span id={figureLabel} className="text-sm text-zinc-800">Summarize figures</span>
          <Switch on={value.summarize_figures} labelledBy={figureLabel}
            onToggle={() => onChange?.({ ...value, summarize_figures: !value.summarize_figures })} />
        </div>
        <div className="flex items-center justify-between gap-3">
          <span id={correctionLabel} className="text-sm text-zinc-800">Re-read low-confidence blocks</span>
          <Switch on={value.correct.length > 0} labelledBy={correctionLabel}
            onToggle={() => onChange?.({ ...value, correct: value.correct.length ? [] : ["text", "table", "figure"] })} />
        </div>
      </fieldset>
    </section>
  );
}

/** The settings applied to a file when its process starts. Without `onChange`, they are shown read-only. */
export function ConfigPanel({ value, onChange }: { value: RetrievalConfig; onChange?: (v: RetrievalConfig) => void }) {
  const [open, setOpen] = useState(true);
  const size = value.chunking.size;
  const sizeError = value.enabled && !retrievalValid(value);
  const change = onChange ?? (() => {});
  const setSize = (n: number) => change({ ...value, chunking: { ...value.chunking, size: n } });

  return (
    <section className="border-b border-zinc-200">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full items-center justify-between px-4 py-3 text-sm font-medium hover:bg-zinc-50"
      >
        Retrieval
        <svg viewBox="0 0 16 16" className={`size-4 text-zinc-400 transition ${open ? "rotate-180" : ""}`} fill="none" stroke="currentColor" strokeWidth="1.5">
          <path d="M4 6l4 4 4-4" />
        </svg>
      </button>

      {open && (
        <fieldset disabled={!onChange} className="min-w-0 space-y-4 px-4 pb-4">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p id="rag-label" className="text-sm text-zinc-800">
                Enable retrieval (RAG)
              </p>
              <p className="text-xs text-zinc-500">
                {value.enabled
                  ? "Each document is chunked, embedded and indexed, so it can be searched."
                  : "Off: documents are parsed only, and cannot be searched."}
              </p>
            </div>
            <Switch on={value.enabled} labelledBy="rag-label" onToggle={() => change({ ...value, enabled: !value.enabled })} />
          </div>

          {value.enabled && (
            <div className="flex items-start justify-between gap-3">
              <div>
                <p id="summaries-label" className="text-sm text-zinc-800">
                  Table summaries
                </p>
                <p className="text-xs text-zinc-500">
                  {value.table_summaries
                    ? "Each table is summarized in a few sentences, so searches can find it by what it shows."
                    : "Off: tables are searched by their caption, column names and rows."}
                </p>
              </div>
              <Switch
                on={value.table_summaries}
                labelledBy="summaries-label"
                onToggle={() => change({ ...value, table_summaries: !value.table_summaries })}
              />
            </div>
          )}

          {value.enabled && (
            <fieldset className="space-y-3 rounded-md border border-zinc-200 p-3">
              <legend className="px-1 text-xs font-medium uppercase tracking-wide text-zinc-500">Chunking</legend>
              <label className="block text-sm">
                <span className="mb-1 block text-zinc-700">Mode</span>
                <select
                  value={value.chunking.mode}
                  onChange={(e) =>
                    change({ ...value, chunking: { ...value.chunking, mode: e.target.value as RetrievalConfig["chunking"]["mode"] } })
                  }
                  className="h-8 w-full rounded-md border border-zinc-300 bg-white px-2 text-sm disabled:bg-zinc-50 disabled:text-zinc-600"
                >
                  {MODES.map((m) => (
                    <option key={m.value} value={m.value} disabled={!m.available}>
                      {m.label}
                      {m.available ? "" : " (coming soon)"}
                    </option>
                  ))}
                </select>
                <span className="mt-1 block text-xs text-zinc-500">
                  Groups blocks by section, keeps tables, lists and figure captions together.
                </span>
              </label>
              <label className="block text-sm">
                <span className="mb-1 block text-zinc-700">Size (characters)</span>
                <input
                  type="number"
                  inputMode="numeric"
                  min={CHUNK_SIZE.min}
                  max={CHUNK_SIZE.max}
                  step={CHUNK_SIZE.step}
                  value={Number.isNaN(size) ? "" : size}
                  onChange={(e) => setSize(e.target.value === "" ? NaN : Number(e.target.value))}
                  aria-invalid={sizeError}
                  className={`h-8 w-full rounded-md border bg-white px-2 text-sm tabular-nums disabled:bg-zinc-50 disabled:text-zinc-600 ${
                    sizeError ? "border-red-400 ring-1 ring-red-200" : "border-zinc-300"
                  }`}
                />
                <span className={`mt-1 block text-xs ${sizeError ? "text-red-700" : "text-zinc-500"}`}>
                  {sizeError
                    ? `Enter a whole number from ${CHUNK_SIZE.min.toLocaleString()} to ${CHUNK_SIZE.max.toLocaleString()}.`
                    : `Chunks of ${Math.round(size * 0.75).toLocaleString()}–${Math.round(size * 1.25).toLocaleString()} characters`}
                </span>
              </label>
            </fieldset>
          )}
        </fieldset>
      )}
    </section>
  );
}

function Switch({ on, labelledBy, onToggle }: { on: boolean; labelledBy: string; onToggle: () => void }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      aria-labelledby={labelledBy}
      onClick={onToggle}
      className={`relative mt-0.5 h-5 w-9 shrink-0 rounded-full transition disabled:opacity-60 ${on ? "bg-indigo-600" : "bg-zinc-300"}`}
    >
      <span className={`absolute top-0.5 size-4 rounded-full bg-white shadow transition-all ${on ? "left-[18px]" : "left-0.5"}`} />
    </button>
  );
}
