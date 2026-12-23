"use client";

import { useEffect, useRef, useState } from "react";

const MENU_WIDTH = 192;

/** "⋯" menu for one document: what can be done with it, then its permanent deletion. */
export function DocumentActions({ label, actions = [], onDelete }: {
  label: string;
  actions?: { label: string; onSelect: () => void }[];
  onDelete?: () => void;
}) {
  // Fixed position from the button's rect, so scrolling containers (the documents table) never clip the menu.
  const [open, setOpen] = useState<{ top: number; left: number } | null>(null);
  const root = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const close = () => setOpen(null);
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && close();
    const onClick = (e: MouseEvent) => root.current && !root.current.contains(e.target as Node) && close();
    window.addEventListener("keydown", onKey);
    window.addEventListener("mousedown", onClick);
    window.addEventListener("scroll", close, true);
    window.addEventListener("resize", close);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("mousedown", onClick);
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("resize", close);
    };
  }, [open]);

  return (
    <div ref={root} className="relative inline-block text-left">
      <button
        type="button"
        onClick={(e) => {
          e.preventDefault(); // inside a link card: open the menu, don't follow the link
          const r = e.currentTarget.getBoundingClientRect();
          setOpen((v) => (v ? null : { top: r.bottom + 4, left: Math.max(8, r.right - MENU_WIDTH) }));
        }}
        aria-haspopup="menu"
        aria-expanded={open !== null}
        aria-label={`Actions for ${label}`}
        className="grid size-7 place-items-center rounded-lg text-ink-muted hover:text-ink hover:neu-raised-sm aria-expanded:neu-pressed"
      >
        <svg viewBox="0 0 16 16" className="size-4" fill="currentColor" aria-hidden>
          <circle cx="3" cy="8" r="1.4" />
          <circle cx="8" cy="8" r="1.4" />
          <circle cx="13" cy="8" r="1.4" />
        </svg>
      </button>
      {open && (
        <div
          role="menu"
          style={{ position: "fixed", top: open.top, left: open.left, width: MENU_WIDTH }}
          className="z-30 rounded-xl bg-panel p-1.5 neu-raised"
        >
          {[...actions, ...(onDelete ? [{ label: "Delete permanently", onSelect: onDelete, danger: true }] : [])].map((action) => (
            <button
              key={action.label}
              type="button"
              role="menuitem"
              onClick={(e) => {
                e.preventDefault();
                setOpen(null);
                action.onSelect();
              }}
              className={`w-full rounded-lg px-3 py-1.5 text-left text-sm hover:neu-inset ${"danger" in action ? "text-red-300" : "text-ink"}`}
            >
              {action.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
