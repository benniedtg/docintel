"use client";

import { useState } from "react";

import { ConfirmDialog, Modal } from "@/components/ConfirmDialog";
import { NotebookConfigFields, sizeValid } from "@/components/NotebookConfigFields";
import { ApiError, deleteNotebook, patchNotebook } from "@/lib/api";
import type { Notebook, NotebookConfig, NotebookFile } from "@/lib/types";

const errorMessage = (e: unknown) => (e instanceof Error ? e.message : String(e));
const plural = (n: number, word: string) => `${n.toLocaleString()} ${word}${n === 1 ? "" : "s"}`;

/** What saving a config re-processes: a re-parse when the parse mode or the enhancement changed (it takes the index
 *  with it), otherwise a re-index when only chunking or table summaries changed; null when nothing changed. */
function impact(before: NotebookConfig, after: NotebookConfig, files: NotebookFile[]) {
  const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
  const kind = !same(before.parsing, after.parsing) || !same(before.enhance, after.enhance)
    ? "re-parsed"
    : !same(before.retrieval, after.retrieval) ? "re-indexed" : null;
  const pages = files.reduce((sum, f) => sum + (f.file.pages ?? 0), 0);
  return { kind, files: files.length, pages, unknownPages: files.filter((f) => f.file.pages === null).length };
}

/** Rename, change the configuration (after a confirmation that says what it re-processes) and delete. */
export function NotebookSettings({ notebook, files, canDelete, onChanged, onClose }: {
  notebook: Notebook;
  files: NotebookFile[];
  canDelete: boolean;
  onChanged: () => void;
  onClose: () => void;
}) {
  const [name, setName] = useState(notebook.name);
  const [config, setConfig] = useState<NotebookConfig>(notebook.config);
  const [visionUnavailable, setVisionUnavailable] = useState<string | null>(null);
  const [busy, setBusy] = useState<"name" | "config" | "delete" | null>(null);
  const [nameError, setNameError] = useState<string | null>(null);
  const [nameSaved, setNameSaved] = useState(false);
  const [confirm, setConfirm] = useState<"config" | "delete" | null>(null);
  const [confirmError, setConfirmError] = useState<string | null>(null);

  const change = impact(notebook.config, config, files);
  const configValid = sizeValid(config.retrieval.chunking.size);

  async function rename() {
    setBusy("name");
    setNameError(null);
    setNameSaved(false);
    try {
      await patchNotebook(notebook.id, { name: name.trim() });
      setNameSaved(true);
      onChanged();
    } catch (e) {
      setNameError(errorMessage(e));
    } finally {
      setBusy(null);
    }
  }

  async function saveConfig() {
    setBusy("config");
    setConfirmError(null);
    try {
      await patchNotebook(notebook.id, { config });
      setConfirm(null);
      onChanged();
      onClose();
    } catch (e) {
      if (e instanceof ApiError && e.code === "config_change_running") {
        setConfirmError("Files are still being processed, so the configuration cannot change yet. Try again when they are all ready or failed.");
      } else if (e instanceof ApiError && e.code === "vision_unavailable") {
        setVisionUnavailable(e.message);
        setConfig((c) => ({ ...c, parsing: { ...c.parsing, mode: "fast" } }));
        setConfirm(null);
      } else setConfirmError(errorMessage(e));
    } finally {
      setBusy(null);
    }
  }

  async function remove() {
    setBusy("delete");
    setConfirmError(null);
    try {
      await deleteNotebook(notebook.id);
      // A full load, as deleting a document does: the page of a deleted notebook must not stay in memory.
      window.location.replace("/notebooks");
    } catch (e) {
      setConfirmError(errorMessage(e));
      setBusy(null);
    }
  }

  return (
    <>
    <Modal title="Notebook settings" onClose={busy || confirm ? () => {} : onClose}>
      <div className="space-y-6 text-sm">
        <form
          className="space-y-2"
          onSubmit={(e) => {
            e.preventDefault();
            if (name.trim() && name.trim() !== notebook.name) void rename();
          }}
        >
          <label htmlFor="nb-name" className="block font-medium">Name</label>
          <div className="flex gap-2">
            <input id="nb-name" value={name} onChange={(e) => { setName(e.target.value); setNameSaved(false); }} maxLength={200}
              className="h-9 min-w-0 flex-1 rounded-xl px-3 neu-inset" />
            <button type="submit" disabled={busy !== null || !name.trim() || name.trim() === notebook.name} className="h-9 rounded-xl px-4 font-medium neu-btn">
              {busy === "name" ? "Saving…" : "Rename"}
            </button>
          </div>
          {nameError && <p role="alert" className="text-xs text-red-300">{nameError}</p>}
          {nameSaved && <p role="status" className="text-xs text-ink-muted">Renamed.</p>}
        </form>

        <section aria-labelledby="nb-config-title" className="space-y-3">
          <h3 id="nb-config-title" className="font-medium">Configuration</h3>
          <NotebookConfigFields config={config} onChange={setConfig} visionUnavailable={visionUnavailable} idPrefix="nb-settings" />
          <button type="button" disabled={busy !== null || !configValid || change.kind === null} onClick={() => { setConfirmError(null); setConfirm("config"); }}
            className="h-9 rounded-xl px-4 font-medium neu-btn-primary">
            Save configuration…
          </button>
        </section>

        {canDelete && (
          <section aria-labelledby="nb-delete-title" className="space-y-2 border-t border-edge pt-4">
            <h3 id="nb-delete-title" className="font-medium text-red-300">Delete this notebook</h3>
            <p className="text-xs text-ink-muted">Deletes the notebook, all its files and their indexes, and its conversations.</p>
            <button type="button" disabled={busy !== null} onClick={() => { setConfirmError(null); setConfirm("delete"); }}
              className="h-9 rounded-xl bg-red-600 px-4 font-medium text-white neu-raised-sm hover:bg-red-500 disabled:opacity-60">
              Delete notebook…
            </button>
          </section>
        )}
      </div>
    </Modal>

      {confirm === "config" && change.kind && (
        <ConfirmDialog title="Change the configuration?" confirmLabel="Change configuration" busy={busy === "config"} error={confirmError}
          onConfirm={saveConfig} onClose={() => setConfirm(null)}>
          <p>
            {change.files === 0
              ? "The notebook has no files yet, so nothing is re-processed."
              : <>This re-{change.kind === "re-parsed" ? "parses" : "indexes"}{" "}
                <span className="font-medium text-ink">{plural(change.files, "file")}</span>
                {" "}({plural(change.pages, "page")}{change.unknownPages > 0 ? `, ${plural(change.unknownPages, "file")} of unknown length not counted` : ""}).
                {change.kind === "re-parsed" ? " The parse mode or figure summaries changed, so every page is read again." : " Only chunking or table summaries changed, so the pages are not read again."}</>}
          </p>
          {change.files > 0 && <p>Each file keeps answering from its old index until its new one is ready.</p>}
        </ConfirmDialog>
      )}
      {confirm === "delete" && (
        <ConfirmDialog title="Delete this notebook?" confirmLabel="Delete permanently" danger busy={busy === "delete"} error={confirmError}
          onConfirm={remove} onClose={() => setConfirm(null)}>
          <p>
            <span className="break-all font-medium text-ink">{notebook.name}</span> and its {plural(files.length, "file")} will be deleted, with their
            indexes and conversations. This cannot be undone.
          </p>
        </ConfirmDialog>
      )}
    </>
  );
}
