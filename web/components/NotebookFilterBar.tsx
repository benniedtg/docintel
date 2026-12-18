"use client";

import { type Chip, chipId, chipLabel } from "@/lib/notebook";

const GROUP_NAME = (c: Chip) => (c.kind === "folder" ? "Folder" : c.kind === "type" ? "Type" : c.key);

/** Chips for folder, type and `tag = value`, with their file counts. One chip per group (a folder, a type, a value of
 *  each tag key) can be on; the chosen ones combine with AND, and with the ticked files. */
export function NotebookFilterBar({ options, chips, onToggle, onClear, inScope, total, serverScope }: {
  options: { chip: Chip; files: number }[];
  chips: Chip[];
  onToggle: (chip: Chip) => void;
  onClear: () => void;
  /** Files in scope by the ticks and chips here, before any question. */
  inScope: number;
  total: number;
  /** What the server counted for the last question, while the ticks and chips are as they were then. */
  serverScope: { files: number; ready: number } | null;
}) {
  const groups = new Map<string, typeof options>();
  for (const o of options) groups.set(GROUP_NAME(o.chip), [...(groups.get(GROUP_NAME(o.chip)) ?? []), o]);
  const on = (c: Chip) => chips.some((x) => chipId(x) === chipId(c));
  const scope = serverScope ?? { files: inScope, ready: null };

  return (
    <section aria-label="Filters" className="shrink-0 space-y-2 border-b border-edge px-4 py-2.5">
      {groups.size > 0 && (
        <div className="max-h-40 space-y-1.5 overflow-y-auto p-1">
          {[...groups].map(([name, list]) => (
            <div key={name} role="group" aria-label={`Filter by ${name}`} className="flex flex-wrap items-center gap-1.5">
              <span className="w-14 shrink-0 truncate text-xs text-ink-muted" title={name}>{name}</span>
              {list.map(({ chip, files: n }) => (
                <button
                  key={chipId(chip)}
                  type="button"
                  aria-pressed={on(chip)}
                  onClick={() => onToggle(chip)}
                  className={`rounded-full px-2.5 py-0.5 text-xs ${on(chip) ? "text-accent neu-pressed" : "text-ink neu-raised-sm"}`}
                >
                  {chipLabel(chip)} <span className="text-ink-muted">({n})</span>
                </button>
              ))}
            </div>
          ))}
        </div>
      )}
      <div className="flex items-center justify-between gap-2 text-xs text-ink-muted" aria-live="polite">
        <span>
          <span className="font-medium text-ink">{scope.files} of {total}</span> file{total === 1 ? "" : "s"} in scope
          {scope.ready !== null && scope.ready < scope.files ? ` · ${scope.ready} ready` : ""}
        </span>
        {chips.length > 0 && (
          <button type="button" onClick={onClear} className="rounded-lg px-2 py-0.5 neu-btn">Clear filters</button>
        )}
      </div>
    </section>
  );
}
