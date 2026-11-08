"use client";

import { useEffect, useState } from "react";

import { deleteDocument } from "@/lib/api";

/** Confirms a permanent deletion, then returns to the document list. Cleanup progress is an operator concern:
 *  the API serves it as JSON (GET /v1/deletions/{id}), Studio doesn't show it. */
export function DeleteDialog({ doc, onClose }: { doc: { id: string; filename: string }; onClose: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && !busy && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [busy, onClose]);

  async function confirm() {
    setBusy(true);
    setError(null);
    try {
      await deleteDocument(doc.id);
      // A full page load, not a client-side push: the router keeps previous pages mounted (hidden) for Back,
      // which would keep the deleted document's content in memory. replace() also drops it from history.
      window.location.replace("/");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  }

  return (
    <div
      className="fixed inset-0 z-50 grid place-items-center bg-zinc-900/40 p-4"
      onMouseDown={(e) => e.target === e.currentTarget && !busy && onClose()}
    >
      <div role="alertdialog" aria-modal="true" aria-labelledby="delete-title" className="w-full max-w-md rounded-lg bg-white p-5 shadow-xl">
        <h2 id="delete-title" className="text-base font-semibold">
          Delete permanently?
        </h2>
        <p className="mt-2 text-sm text-zinc-600">
          Are you sure you want to delete <span className="break-all font-medium text-zinc-900">{doc.filename}</span>? This
          cannot be undone. The document becomes unavailable immediately.
        </p>
        {error && <p className="mt-3 rounded bg-red-50 px-3 py-2 text-sm text-red-800">{error}</p>}
        <div className="mt-5 flex justify-end gap-2">
          <button
            type="button"
            autoFocus
            onClick={onClose}
            disabled={busy}
            className="h-9 rounded-md border border-zinc-300 px-3 text-sm font-medium hover:bg-zinc-50 disabled:opacity-50"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={confirm}
            disabled={busy}
            className="h-9 rounded-md bg-red-600 px-3 text-sm font-medium text-white hover:bg-red-500 disabled:opacity-60"
          >
            {busy ? "Deleting…" : "Delete permanently"}
          </button>
        </div>
      </div>
    </div>
  );
}
