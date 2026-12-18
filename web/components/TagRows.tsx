"use client";

import { parseTagValue } from "@/lib/api";
import { TAG_KEY, tagText, type TagRow } from "@/lib/notebook";
import type { Tags } from "@/lib/types";

/** Rows to the tags they say: a blank row is left out; an edited value is typed from its text. */
export function rowsToTags(rows: TagRow[]): Tags {
  const tags: Tags = {};
  for (const r of rows) if (r.key.trim()) {
      // A value left as it was keeps its type: `"1"` stays text and `1` a number.
      tags[r.key.trim()] = r.orig !== undefined && r.value === tagText(r.orig) ? r.orig : parseTagValue(r.value);
    }
  return tags;
}

/** Key/value rows for a file's tags. The server has the final say on keys and values: its message is shown by the
 *  caller; the key check here only marks an obvious slip. */
export function TagRows({ rows, onChange, label }: { rows: TagRow[]; onChange: (rows: TagRow[]) => void; label: string }) {
  const set = (i: number, patch: Partial<TagRow>) => onChange(rows.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  return (
    <div className="space-y-1.5">
      {rows.map((r, i) => {
        const bad = r.key.trim() !== "" && !TAG_KEY.test(r.key.trim());
        return (
          <div key={i} className="flex items-center gap-1.5">
            <input
              value={r.key}
              onChange={(e) => set(i, { key: e.target.value })}
              aria-label={`${label}: tag ${i + 1} key`}
              aria-invalid={bad}
              placeholder="key"
              className={`h-8 min-w-0 flex-1 rounded-lg px-2 text-sm neu-inset ${bad ? "ring-2 ring-red-400" : ""}`}
            />
            <span aria-hidden className="text-ink-muted">=</span>
            <input
              value={r.value}
              onChange={(e) => set(i, { value: e.target.value })}
              aria-label={`${label}: tag ${i + 1} value`}
              maxLength={200}
              placeholder="value"
              className="h-8 min-w-0 flex-1 rounded-lg px-2 text-sm neu-inset"
            />
            <button
              type="button"
              onClick={() => onChange(rows.filter((_, j) => j !== i))}
              aria-label={`${label}: remove tag ${i + 1}`}
              className="grid size-7 shrink-0 place-items-center rounded-lg text-ink-muted neu-btn"
            >
              <svg viewBox="0 0 16 16" className="size-3.5" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden>
                <path d="M4 4l8 8M12 4l-8 8" />
              </svg>
            </button>
          </div>
        );
      })}
      <button type="button" onClick={() => onChange([...rows, { key: "", value: "" }])} className="rounded-lg px-2.5 py-1 text-xs font-medium neu-btn">
        Add a tag
      </button>
      {rows.some((r) => r.key.trim() !== "" && !TAG_KEY.test(r.key.trim())) && (
        <p className="text-xs text-red-300">Keys use lowercase letters, digits and underscores, up to 40.</p>
      )}
    </div>
  );
}
