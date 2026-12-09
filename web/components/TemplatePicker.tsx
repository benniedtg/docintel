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
      className="fixed inset-0 z-50 grid place-items-center bg-zinc-900/40 p-4"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="template-title"
        className="flex max-h-[85vh] w-full max-w-lg flex-col rounded-lg bg-white shadow-xl"
      >
        <div className="space-y-2 border-b border-zinc-100 p-4">
          <div className="flex items-center gap-2">
            <h2 id="template-title" className="text-base font-semibold">
              Browse templates
            </h2>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close"
              className="ml-auto h-8 rounded-md border border-zinc-300 px-2.5 text-sm font-medium hover:bg-zinc-50"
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
            className="h-9 w-full rounded-md border border-zinc-300 px-3 text-sm"
          />
          <p className="text-xs text-zinc-500">
            Lists and tables (line items, transactions) come with array support; these templates cover single values.
          </p>
        </div>
        <div className="min-h-0 flex-1 space-y-4 overflow-auto p-4">
          {groups.length === 0 && <p className="text-sm text-zinc-500">No template matches.</p>}
          {groups.map(({ category, items }) => (
            <section key={category} className="space-y-1.5">
              <h3 className="text-xs font-medium text-zinc-600">{category}</h3>
              <ul className="divide-y divide-zinc-100 rounded-md border border-zinc-200">
                {items.map(({ t, leaves }) => (
                  <li key={t.id} className="flex items-center gap-3 px-3 py-2">
                    <div className="min-w-0 flex-1">
                      <p className="text-sm font-medium text-zinc-900">{t.name}</p>
                      <p className="text-xs text-zinc-500">{t.description}</p>
                      <p className="text-xs text-zinc-400">
                        {leaves} field{leaves === 1 ? "" : "s"}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => onPick(t)}
                      className="shrink-0 rounded-md border border-zinc-300 bg-white px-2.5 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-50"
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
