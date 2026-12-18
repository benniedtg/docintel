"use client";

import { type KeyboardEvent, type ReactNode, type RefObject, useEffect, useId, useRef, useState } from "react";

const FOCUSABLE = 'a[href], button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex="-1"])';

/** Focus goes into the dialog when it opens (unless it is already there), Tab stays inside it, and focus returns to
 *  what had it before when it closes. Returns the keydown handler for the dialog's element. */
function useFocusTrap(dialog: RefObject<HTMLDivElement | null>) {
  const [before] = useState(() => document.activeElement as HTMLElement | null); // read before autoFocus moves it
  useEffect(() => {
    const el = dialog.current;
    if (el && !el.contains(document.activeElement)) (el.querySelector<HTMLElement>(FOCUSABLE) ?? el).focus();
    return () => before?.focus();
  }, [dialog, before]);
  return (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key !== "Tab" || !dialog.current) return;
    const items = [...dialog.current.querySelectorAll<HTMLElement>(FOCUSABLE)];
    if (!items.length) return e.preventDefault();
    const first = items[0];
    const last = items[items.length - 1];
    if (e.shiftKey && (document.activeElement === first || document.activeElement === dialog.current)) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  };
}

/** A modal question with Cancel and a confirm button, in DeleteDialog's style. The caller runs the action and says
 *  when it is `busy`, or what `error` it ended with. */
export function ConfirmDialog({ title, children, confirmLabel, danger = false, busy = false, error = null, onConfirm, onClose }: {
  title: string;
  children: ReactNode;
  confirmLabel: string;
  danger?: boolean;
  busy?: boolean;
  error?: string | null;
  onConfirm: () => void;
  onClose: () => void;
}) {
  const titleId = useId();
  const box = useRef<HTMLDivElement>(null);
  const trap = useFocusTrap(box);
  useEffect(() => {
    const onKey = (e: globalThis.KeyboardEvent) => e.key === "Escape" && !busy && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [busy, onClose]);

  return (
    <div
      className="fixed inset-0 z-50 grid place-items-center bg-surface/70 p-4 backdrop-blur-sm"
      onMouseDown={(e) => e.target === e.currentTarget && !busy && onClose()}
    >
      <div ref={box} onKeyDown={trap} role="alertdialog" aria-modal="true" aria-labelledby={titleId} className="max-h-full w-full max-w-md overflow-auto rounded-2xl bg-panel p-6 neu-raised">
        <h2 id={titleId} className="text-base font-semibold">{title}</h2>
        <div className="mt-2 space-y-2 text-sm text-ink-muted">{children}</div>
        {error && <p role="alert" className="mt-3 rounded-lg bg-red-400/15 px-3 py-2 text-sm text-red-300">{error}</p>}
        <div className="mt-5 flex justify-end gap-2">
          <button type="button" autoFocus onClick={onClose} disabled={busy} className="h-9 rounded-xl px-4 text-sm font-medium neu-btn disabled:opacity-50">
            Cancel
          </button>
          <button
            type="button"
            onClick={onConfirm}
            disabled={busy}
            className={`h-9 rounded-xl px-4 text-sm font-medium disabled:opacity-60 ${
              danger ? "bg-red-600 text-white neu-raised-sm hover:bg-red-500" : "neu-btn-primary"
            }`}
          >
            {busy ? "Working…" : confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}

/** A modal that holds a form or a panel, closed by its button or Escape. */
export function Modal({ title, children, onClose, wide = false }: {
  title: string;
  children: ReactNode;
  onClose: () => void;
  wide?: boolean;
}) {
  const titleId = useId();
  const box = useRef<HTMLDivElement>(null);
  const trap = useFocusTrap(box);
  useEffect(() => {
    const onKey = (e: globalThis.KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-40 grid place-items-center bg-surface/70 p-4 backdrop-blur-sm"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div
        ref={box}
        onKeyDown={trap}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className={`flex max-h-full w-full flex-col rounded-2xl bg-panel neu-raised ${wide ? "max-w-2xl" : "max-w-lg"}`}
      >
        <div className="flex shrink-0 items-center justify-between gap-3 border-b border-edge px-5 py-3">
          <h2 id={titleId} className="text-base font-semibold">{title}</h2>
          <button type="button" onClick={onClose} aria-label="Close" className="grid size-7 place-items-center rounded-lg text-ink-muted neu-btn">
            <svg viewBox="0 0 16 16" className="size-4" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden>
              <path d="M4 4l8 8M12 4l-8 8" />
            </svg>
          </button>
        </div>
        <div className="min-h-0 flex-1 overflow-auto p-5">{children}</div>
      </div>
    </div>
  );
}
