"use client";

import { useState } from "react";

import { ConfirmDialog, Modal } from "@/components/ConfirmDialog";
import { DocumentActions } from "@/components/DocumentActions";
import { deleteNotebook, patchNotebook } from "@/lib/api";
import { totalFiles } from "@/lib/notebook";
import type { Notebook } from "@/lib/types";

const errorMessage = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** A notebook's "⋯" menu: add files, rename, and delete where the key allows it. */
export function NotebookActions({ notebook, canDelete, onAdd, onRenamed, onDeleted }: {
  notebook: Notebook;
  canDelete: boolean;
  onAdd: () => void;
  onRenamed: () => void;
  onDeleted: () => void;
}) {
  const [dialog, setDialog] = useState<"rename" | "delete" | null>(null);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const files = totalFiles(notebook.file_counts);
  const renamable = name.trim() !== "" && name.trim() !== notebook.name;

  function show(next: "rename" | "delete") {
    setName(notebook.name);
    setError(null);
    setDialog(next);
  }

  async function run(action: () => Promise<unknown>, done: () => void) {
    setBusy(true);
    setError(null);
    try {
      await action();
      setDialog(null);
      done();
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <DocumentActions
        label={notebook.name}
        actions={[{ label: "Add files", onSelect: onAdd }, { label: "Rename", onSelect: () => show("rename") }]}
        onDelete={canDelete ? () => show("delete") : undefined}
      />
      {dialog === "rename" && (
        <Modal title="Rename notebook" onClose={busy ? () => {} : () => setDialog(null)}>
          <form
            className="space-y-4 text-sm"
            onSubmit={(e) => {
              e.preventDefault();
              if (renamable && !busy) void run(() => patchNotebook(notebook.id, { name: name.trim() }), onRenamed);
            }}
          >
            <input value={name} onChange={(e) => setName(e.target.value)} onFocus={(e) => e.target.select()} autoFocus maxLength={200}
              aria-label="Name" className="h-9 w-full rounded-xl px-3 neu-inset" />
            {error && <p role="alert" className="text-xs text-red-300">{error}</p>}
            <div className="flex justify-end gap-2">
              <button type="button" onClick={() => setDialog(null)} disabled={busy} className="h-9 rounded-xl px-4 font-medium neu-btn">Cancel</button>
              <button type="submit" disabled={busy || !renamable} className="h-9 rounded-xl px-4 font-medium neu-btn-primary">
                {busy ? "Saving…" : "Rename"}
              </button>
            </div>
          </form>
        </Modal>
      )}
      {dialog === "delete" && (
        <ConfirmDialog title="Delete this notebook?" confirmLabel="Delete permanently" danger busy={busy} error={error}
          onConfirm={() => run(() => deleteNotebook(notebook.id), onDeleted)} onClose={() => setDialog(null)}>
          <p>
            <span className="break-all font-medium text-ink">{notebook.name}</span> and its {files.toLocaleString()} file{files === 1 ? "" : "s"} will
            be deleted, with their indexes and conversations. This cannot be undone.
          </p>
        </ConfirmDialog>
      )}
    </>
  );
}
