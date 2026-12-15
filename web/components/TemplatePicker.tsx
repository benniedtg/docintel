"use client";

import { useEffect, useMemo, useState } from "react";

import { EXTRACT_TEMPLATES, type ExtractTemplate, leafCount, TEMPLATE_CATEGORIES } from "@/lib/extractTemplates";

/** A dialog listing the schema templates by category; picking one hands it back. Escape or the backdrop cancels. */
export function TemplatePicker({ onPick, onClose }: { onPick: (t: ExtractTemplate) => void; onClose: () => void }) {
  const [query, setQuery] = useState("");

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const groups = useMemo(() => {
    const q = query.trim().toLowerCase();
    const shown = EXTRACT_TEMPLATES.filter((t) => !q || `${t.name} ${t.description}`.toLowerCase().includes(q));
    return TEMPLATE_CATEGORIES.map((category) => ({
      category,
      items: shown.filter((t) => t.category === category).map((t) => ({ t, leaves: leafCount(t.schema) })),
    })).filter((g) => g.items.length > 0);
  }, [query]);

  return (
    <div
      className="fixed inset-0 z-50 grid place-items-center bg-surface/70 p-4 backdrop-blur-sm"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="template-title"
        className="flex max-h-[85vh] w-full max-w-lg flex-col rounded-2xl bg-panel neu-raised"
      >
        <div className="space-y-3 border-b border-edge p-4">
          <div className="flex items-center gap-2">
            <h2 id="template-title" className="text-base font-semibold">
              Browse templates
            </h2>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close"
              className="ml-auto h-8 rounded-xl px-3 text-sm font-medium neu-btn"
            >
              Close
            </button>
          </div>
          <input
            type="search"
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search templates"
            aria-label="Search templates"
            className="h-9 w-full rounded-xl px-3 text-sm neu-inset"
          />
          <p className="text-xs text-ink-muted">
            Templates with lists (line items, transactions) read them as tables, one row per item.
          </p>
        </div>
        <div className="min-h-0 flex-1 space-y-4 overflow-auto p-4">
          {groups.length === 0 && <p className="text-sm text-ink-muted">No template matches.</p>}
          {groups.map(({ category, items }) => (
            <section key={category} className="space-y-1.5">
              <h3 className="text-xs font-medium text-ink-muted">{category}</h3>
              <ul className="divide-y divide-edge rounded-xl neu-inset">
                {items.map(({ t, leaves }) => (
                  <li key={t.id} className="flex items-center gap-3 px-3 py-2">
                    <div className="min-w-0 flex-1">
                      <p className="text-sm font-medium text-ink">{t.name}</p>
                      <p className="text-xs text-ink-muted">{t.description}</p>
                      <p className="text-xs text-ink-muted">
                        {leaves} field{leaves === 1 ? "" : "s"}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => onPick(t)}
                      className="shrink-0 rounded-lg px-2.5 py-1 text-xs font-medium text-ink neu-btn"
                    >
                      Use template
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
      </div>
    </div>
  );
}
