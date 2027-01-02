"use client";

import { useId, useState } from "react";

import { ParsedWith } from "@/components/ParseModeField";
import { CHUNK_SIZE } from "@/lib/api";
import type { ParseMode, RetrievalConfig, SpreadsheetConfig } from "@/lib/types";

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

/** The settings a document was parsed with, for reading only. `retrieval`: null for an older parse, which kept none. */
export function ParseSettings({ mode, spreadsheet, retrieval }: {
  mode: ParseMode;
  /** The switches a spreadsheet was read with; nothing for any other file. */
  spreadsheet?: SpreadsheetConfig | null;
  retrieval: RetrievalConfig | null;
}) {
  return (
    <div className="min-h-0 flex-1 overflow-auto text-sm">
      <div className="space-y-4 p-4">
        <ParsedWith mode={mode} />
        {spreadsheet && <SpreadsheetSettings value={spreadsheet} />}
      </div>
      <div className="border-t border-edge">
        {retrieval
          ? <ConfigPanel value={retrieval} />
          : <p className="p-4 text-xs text-ink-muted">The document was parsed again since, so the retrieval settings of this parse are not known.</p>}
      </div>
    </div>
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
    <section className="border-b border-edge">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex w-full items-center justify-between px-4 py-3 text-sm font-medium hover:bg-shade/50"
      >
        Retrieval
        <svg viewBox="0 0 16 16" className={`size-4 text-ink-muted transition ${open ? "rotate-180" : ""}`} fill="none" stroke="currentColor" strokeWidth="1.5">
          <path d="M4 6l4 4 4-4" />
        </svg>
      </button>

      {open && (
        <fieldset disabled={!onChange} className="min-w-0 space-y-4 px-4 pb-4">
          <SwitchRow
            id="rag-label"
            title="Enable retrieval (RAG)"
            description={
              value.enabled
                ? "Each document is chunked, embedded and indexed, so it can be searched."
                : "Off: documents are parsed only, and cannot be searched."
            }
            on={value.enabled}
            onToggle={() => change({ ...value, enabled: !value.enabled })}
          />

          {value.enabled && <TableSummariesRow on={value.table_summaries} onToggle={() => change({ ...value, table_summaries: !value.table_summaries })} />}

          {value.enabled && (
            <fieldset className="space-y-3 rounded-xl border border-edge p-3">
              <legend className="px-1 text-xs font-medium uppercase tracking-wide text-ink-muted">Chunking</legend>
              <label className="block text-sm">
                <span className="mb-1 block text-ink">Mode</span>
                <select
                  value={value.chunking.mode}
                  onChange={(e) =>
                    change({ ...value, chunking: { ...value.chunking, mode: e.target.value as RetrievalConfig["chunking"]["mode"] } })
                  }
                  className="h-8 w-full rounded-lg px-2 text-sm field disabled:text-ink-muted"
                >
                  {MODES.map((m) => (
                    <option key={m.value} value={m.value} disabled={!m.available}>
                      {m.label}
                      {m.available ? "" : " (coming soon)"}
                    </option>
                  ))}
                </select>
                <span className="mt-1 block text-xs text-ink-muted">
                  Groups blocks by section, keeps tables, lists and figure captions together.
                </span>
              </label>
              <ChunkSizeField size={size} error={sizeError} onChange={setSize} />
            </fieldset>
          )}
        </fieldset>
      )}
    </section>
  );
}

export function Switch({ on, labelledBy, label, onToggle }: { on: boolean; labelledBy: string; label?: string; onToggle: () => void }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      aria-labelledby={labelledBy}
      aria-label={label}
      onClick={onToggle}
      className={`relative mt-0.5 h-5 w-9 shrink-0 rounded-full transition disabled:opacity-60 ${on ? "bg-accent" : "field"}`}
    >
      <span className={`absolute top-0.5 size-4 rounded-full transition-all ${on ? "left-[18px] bg-on-accent" : "left-0.5 bg-ink-muted"}`} />
    </button>
  );
}

/** A titled switch with its description beside it. */
export function SwitchRow({ id, title, description, on, onToggle }: {
  id: string;
  title: string;
  description: string;
  on: boolean;
  onToggle: () => void;
}) {
  return (
    <div className="flex items-start justify-between gap-3">
      <div>
        <p id={id} className="text-sm text-ink">
          {title}
        </p>
        <p className="text-xs text-ink-muted">{description}</p>
      </div>
      <Switch on={on} labelledBy={id} label={title} onToggle={onToggle} />
    </div>
  );
}

/** How a spreadsheet is read. Without `onChange`, for reading only; `loaded`: whether there is a file to use it on. */
export function SpreadsheetSettings({ value, loaded = true, onChange }: {
  value: SpreadsheetConfig;
  loaded?: boolean;
  onChange?: (value: SpreadsheetConfig) => void;
}) {
  const toggle = (name: keyof SpreadsheetConfig) => () => onChange?.({ ...value, [name]: !value[name] });
  return (
    <fieldset disabled={!loaded || !onChange} className="min-w-0 space-y-4">
      <legend className="mb-2 font-medium">Spreadsheets</legend>
      {!loaded && <p className="text-xs text-ink-muted">Only for Excel and CSV files. Add one to use these.</p>}
      <SwitchRow
        id="subtables-label"
        title="Detect subtables"
        description={value.detect_subtables
          ? "A sheet with several tables on it gives one table for each."
          : "Off: each sheet is read as one table."}
        on={value.detect_subtables}
        onToggle={toggle("detect_subtables")}
      />
      <SwitchRow
        id="hidden-label"
        title="Include hidden sheets"
        description={value.include_hidden
          ? "Hidden sheets, rows and columns are read too."
          : "Off: hidden sheets, rows and columns are left out."}
        on={value.include_hidden}
        onToggle={toggle("include_hidden")}
      />
    </fieldset>
  );
}

export function TableSummariesRow({ on, onToggle, id = "summaries-label" }: { on: boolean; onToggle: () => void; id?: string }) {
  return (
    <SwitchRow
      id={id}
      title="Table summaries"
      description={
        on
          ? "Each table is summarized in a few sentences, so searches can find it by what it shows."
          : "Off: tables are searched by their caption, column names and rows."
      }
      on={on}
      onToggle={onToggle}
    />
  );
}

/** The chunk size in characters, with the range chunks fall within. `error`: not a whole number in range. */
export function ChunkSizeField({ size, error, onChange }: { size: number; error: boolean; onChange: (n: number) => void }) {
  const labelId = useId();
  const hintId = useId();
  return (
    <label className="block text-sm">
      <span id={labelId} className="mb-1 block text-ink">Size (characters)</span>
      <input
        aria-labelledby={labelId}
        aria-describedby={hintId}
        type="number"
        inputMode="numeric"
        min={CHUNK_SIZE.min}
        max={CHUNK_SIZE.max}
        step={CHUNK_SIZE.step}
        value={Number.isNaN(size) ? "" : size}
        onChange={(e) => onChange(e.target.value === "" ? NaN : Number(e.target.value))}
        aria-invalid={error}
        className={`h-8 w-full rounded-lg px-2 text-sm tabular-nums field disabled:text-ink-muted ${
          error ? "ring-2 ring-red-400" : ""
        }`}
      />
      <span id={hintId} className={`mt-1 block text-xs ${error ? "text-red-300" : "text-ink-muted"}`}>
        {error
          ? `Enter a whole number from ${CHUNK_SIZE.min.toLocaleString()} to ${CHUNK_SIZE.max.toLocaleString()}.`
          : `Chunks of ${Math.round(size * 0.75).toLocaleString()}–${Math.round(size * 1.25).toLocaleString()} characters`}
      </span>
    </label>
  );
}
