"use client";

import { useEffect, useRef, useState } from "react";

export type ProcessKind = "parse" | "extract" | "split";

const PROCESSES: { kind: ProcessKind; label: string; shortcut: string; description: string; available: boolean }[] = [
  { kind: "parse", label: "Parse", shortcut: "P", description: "Layout, text, tables and positions", available: true },
  { kind: "extract", label: "Extract", shortcut: "E", description: "Schema fields with evidence", available: true },
  { kind: "split", label: "Split", shortcut: "S", description: "Separate a packet into documents", available: false },
];

const OPEN_SHORTCUT = "C";

function isTyping(target: EventTarget | null) {
  return target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement;
}

/** "Create process" button. Press C to open; in the menu, P / E / S pick a process. */
export function CreateProcessMenu({ onPick }: { onPick: (kind: ProcessKind) => void }) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (isTyping(e.target) || e.metaKey || e.ctrlKey || e.altKey) return;
      const key = e.key.toUpperCase();
      if (!open && key === OPEN_SHORTCUT) {
        e.preventDefault();
        setOpen(true);
        return;
      }
      if (!open) return;
      if (e.key === "Escape") setOpen(false);
      const match = PROCESSES.find((p) => p.shortcut === key && p.available);
      if (match) {
        e.preventDefault();
        setOpen(false);
        onPick(match.kind);
      }
    }
    function onClick(e: MouseEvent) {
      if (root.current && !root.current.contains(e.target as Node)) setOpen(false);
    }
    window.addEventListener("keydown", onKey);
    window.addEventListener("mousedown", onClick);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("mousedown", onClick);
    };
  }, [open, onPick]);

  return (
    <div ref={root} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="menu"
        aria-expanded={open}
        className="flex h-9 items-center gap-2 rounded-xl px-3.5 text-sm font-medium neu-btn-primary"
      >
        <span className="text-base leading-none">+</span>
        Create process
        <kbd className="rounded bg-white/20 px-1 font-sans text-[11px]">{OPEN_SHORTCUT}</kbd>
      </button>
      {open && (
        <div
          role="menu"
          className="absolute left-0 z-20 mt-2 w-72 rounded-2xl bg-panel p-1.5 neu-raised md:left-auto md:right-0"
        >
          {PROCESSES.map((p) => (
            <button
              key={p.kind}
              type="button"
              role="menuitem"
              disabled={!p.available}
              onClick={() => {
                setOpen(false);
                onPick(p.kind);
              }}
              className="flex w-full items-start gap-3 rounded-xl px-3 py-2 text-left hover:neu-inset disabled:cursor-not-allowed disabled:hover:neu-flat"
            >
              <span className="min-w-0 flex-1">
                <span className={`block text-sm font-medium ${p.available ? "text-ink" : "text-ink-muted"}`}>
                  {p.label}
                  {!p.available && <span className="ml-2 text-xs font-normal">coming soon</span>}
                </span>
                <span className="block text-xs text-ink-muted">{p.description}</span>
              </span>
              <kbd className="mt-0.5 rounded-md px-1.5 font-sans text-[11px] text-ink-muted neu-raised-sm">
                {p.shortcut}
              </kbd>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
