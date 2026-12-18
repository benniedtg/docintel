"use client";

import { useRef, useState } from "react";

import { ConfirmDialog, Modal } from "@/components/ConfirmDialog";
import { rowsToTags, TagRows } from "@/components/TagRows";
import { ApiError, bulkFileTags, deleteNotebookFile, patchFileTags, startParse, uploadNotebookFile } from "@/lib/api";
import { dirOf, fileProgress, STATUS_LABEL, STATUS_STYLE, tagText, toRows, type TagRow } from "@/lib/notebook";
import type { NotebookFile } from "@/lib/types";

const errorMessage = (e: unknown) => (e instanceof Error ? e.message : String(e));
const baseName = (path: string) => path.slice(path.lastIndexOf("/") + 1);

interface Props {
  notebookId: string;
  files: NotebookFile[];
  /** Ids of the ticked files; none ticked means every file is asked about. */
  ticked: Set<string>;
  onTick: (ids: string[], on: boolean) => void;
  canDelete: boolean;
  onChanged: () => void;
  onAdd: (mode: "add" | "sync") => void;
}

/** The notebook's files by folder: status, pages, tags, a tick to scope questions, Replace and Remove. */
export function NotebookSources({ notebookId, files, ticked, onTick, canDelete, onChanged, onAdd }: Props) {
  const [bulk, setBulk] = useState(false);
  const groups = new Map<string, NotebookFile[]>();
  for (const f of [...files].sort((a, b) => a.path.localeCompare(b.path))) {
    const dir = dirOf(f.path);
    groups.set(dir, [...(groups.get(dir) ?? []), f]);
  }
  const ids = files.map((f) => f.document_id);

  return (
    <section aria-label="Sources" className="flex min-h-0 flex-col bg-panel">
      <div className="shrink-0 space-y-2 border-b border-edge p-3">
        <div className="flex items-center justify-between gap-2">
          <h2 className="font-semibold">Sources <span className="font-normal text-ink-muted">({files.length})</span></h2>
          <div className="flex gap-1 text-xs">
            <button type="button" onClick={() => onTick(ids, true)} disabled={!files.length} className="rounded-lg px-2 py-1 neu-btn">Select all</button>
            <button type="button" onClick={() => onTick(ids, false)} disabled={!ticked.size} className="rounded-lg px-2 py-1 neu-btn">Select none</button>
          </div>
        </div>
        <div className="flex flex-wrap gap-1.5 text-xs">
          <button type="button" onClick={() => onAdd("add")} className="rounded-lg px-2.5 py-1.5 font-medium neu-btn-primary">Add files</button>
          <button type="button" onClick={() => onAdd("sync")} className="rounded-lg px-2.5 py-1.5 font-medium neu-btn">Re-sync folder</button>
          <button type="button" onClick={() => setBulk(true)} disabled={!ticked.size} className="rounded-lg px-2.5 py-1.5 font-medium neu-btn">
            Tag {ticked.size ? `${ticked.size} selected` : "selected"}
          </button>
        </div>
        <p className="text-xs text-ink-muted" aria-live="polite">
          {ticked.size ? `Questions use the ${ticked.size} ticked file${ticked.size === 1 ? "" : "s"}.` : "No file ticked: questions use every file."}
        </p>
      </div>

      <div className="min-h-0 flex-1 overflow-auto p-3">
        {files.length === 0 && <p className="rounded-xl p-4 text-sm text-ink-muted neu-inset">No files yet. Use Add files to put some in.</p>}
        {[...groups].map(([dir, list]) => (
          <div key={dir} className="mb-4">
            <h3 className="mb-1.5 break-all text-xs font-medium text-ink-muted">{dir ? `${dir}/` : "Top level"}</h3>
            <ul className="space-y-2">
              {list.map((f) => (
                <FileRow
                  key={f.document_id}
                  notebookId={notebookId}
                  file={f}
                  ticked={ticked.has(f.document_id)}
                  onTick={(on) => onTick([f.document_id], on)}
                  canDelete={canDelete}
                  onChanged={onChanged}
                />
              ))}
            </ul>
          </div>
        ))}
      </div>

      {bulk && <BulkTags notebookId={notebookId} ids={[...ticked]} onClose={() => setBulk(false)} onChanged={onChanged} />}
    </section>
  );
}

function FileRow({ notebookId, file, ticked, onTick, canDelete, onChanged }: {
  notebookId: string;
  file: NotebookFile;
  ticked: boolean;
  onTick: (on: boolean) => void;
  canDelete: boolean;
  onChanged: () => void;
}) {
  const picker = useRef<HTMLInputElement>(null);
  const [rows, setRows] = useState<TagRow[] | null>(null); // the tag editor, while open
  const [saving, setSaving] = useState(false);
  const [tagError, setTagError] = useState<string | null>(null);
  const [replace, setReplace] = useState<{ progress: number; error?: string; note?: string } | null>(null);
  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState<string | null>(null);
  const [confirmRemove, setConfirmRemove] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [removeError, setRemoveError] = useState<string | null>(null);
  const progress = fileProgress(file);
  const replacing = replace !== null && replace.error === undefined && replace.note === undefined;

  async function saveTags() {
    if (!rows) return;
    setSaving(true);
    setTagError(null);
    try {
      await patchFileTags(notebookId, file.document_id, rowsToTags(rows));
      setRows(null);
      onChanged();
    } catch (e) {
      setTagError(errorMessage(e)); // the server's message for invalid_tags
    } finally {
      setSaving(false);
    }
  }

  async function replaceWith(next: File) {
    setReplace({ progress: 0 });
    try {
      const out = await uploadNotebookFile(notebookId, next, file.path, null, (p) => setReplace({ progress: p }));
      setReplace({ progress: 100, note: out.unchanged ? "Same content as the current file: nothing to replace." : "Replacement uploaded. The current file keeps answering until it is ready." });
      onChanged();
    } catch (e) {
      setReplace({ progress: 0, error: errorMessage(e) });
    }
  }

  async function retry() {
    setRetrying(true);
    setRetryError(null);
    try {
      await startParse(file.document_id); // no settings body: the file keeps the notebook's
      onChanged();
    } catch (e) {
      setRetryError(errorMessage(e));
    } finally {
      setRetrying(false);
    }
  }

  async function remove() {
    setRemoving(true);
    setRemoveError(null);
    try {
      await deleteNotebookFile(notebookId, file.document_id);
      setConfirmRemove(false);
      onChanged();
    } catch (e) {
      setRemoveError(errorMessage(e));
    } finally {
      setRemoving(false);
    }
  }

  const tags = Object.entries(file.tags);
  return (
    <li className="rounded-xl p-2.5 text-sm neu-raised-sm">
      <div className="flex items-start gap-2">
        <input
          type="checkbox"
          checked={ticked}
          onChange={(e) => onTick(e.target.checked)}
          aria-label={`Ask about ${file.title}`}
          className="mt-1 size-4 shrink-0 accent-accent"
        />
        <div className="min-w-0 flex-1 space-y-1.5">
          <div>
            <p className="break-words font-medium leading-snug">{file.title}</p>
            <p className="break-all text-xs text-ink-muted">{file.filename === baseName(file.path) ? baseName(file.path) : `${file.filename} · ${baseName(file.path)}`}</p>
          </div>
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs">
            <span className={`rounded-full px-2 py-0.5 font-medium ${STATUS_STYLE[file.status]}`}>{STATUS_LABEL[file.status]}</span>
            {progress && <span className="text-ink-muted">{progress}</span>}
            {file.status === "failed" && file.error_code && <span className="font-mono text-red-300">{file.error_code}</span>}
            <span className="text-ink-muted">{file.file.pages != null ? `${file.file.pages} page${file.file.pages === 1 ? "" : "s"}` : "pages unknown"}</span>
          </div>
          {file.update_error && (
            <p className="text-xs text-amber-200">
              Update failed{file.update_error.error_code ? <> (<span className="font-mono">{file.update_error.error_code}</span>)</> : ""}. The file still answers from its earlier version.
            </p>
          )}
          {file.replacement && (
            <p className={`text-xs ${file.replacement.status === "failed" ? "text-amber-200" : "text-sky-300"}`}>
              {file.replacement.status === "failed"
                ? <>Replacement failed{file.replacement.error_code ? <> (<span className="font-mono">{file.replacement.error_code}</span>)</> : ""}. The current file stays.</>
                : `Replacement ${STATUS_LABEL[file.replacement.status as keyof typeof STATUS_LABEL]?.toLowerCase() ?? file.replacement.status}…`}
            </p>
          )}
          {tags.length > 0 && (
            <ul aria-label="Tags" className="flex flex-wrap gap-1">
              {tags.map(([k, v]) => (
                <li key={k} className="rounded-full bg-shade px-2 py-0.5 text-xs text-ink">{k}: {tagText(v)}</li>
              ))}
            </ul>
          )}

          {rows && (
            <div className="space-y-2 rounded-xl p-2 neu-inset">
              <TagRows rows={rows} onChange={setRows} label={file.title} />
              {tagError && <p role="alert" className="text-xs text-red-300">{tagError}</p>}
              <div className="flex gap-2 text-xs">
                <button type="button" onClick={saveTags} disabled={saving} className="rounded-lg px-2.5 py-1 font-medium neu-btn-primary">{saving ? "Saving…" : "Save tags"}</button>
                <button type="button" onClick={() => { setRows(null); setTagError(null); }} disabled={saving} className="rounded-lg px-2.5 py-1 neu-btn">Cancel</button>
              </div>
            </div>
          )}

          {replacing && <progress max={100} value={replace.progress} aria-label={`Uploading the replacement for ${file.title}`} className="w-full accent-accent" />}
          {retryError && <p role="alert" className="text-xs text-red-300">{retryError}</p>}
          {replace?.error && <p role="alert" className="text-xs text-red-300">{replace.error}</p>}
          {replace?.note && <p className="text-xs text-ink-muted">{replace.note}</p>}

          <div className="flex flex-wrap gap-1.5 text-xs">
            <button type="button" onClick={() => { setRows(toRows(file.tags)); setTagError(null); }} disabled={rows !== null}
              aria-label={`Edit tags of ${file.title}`} className="rounded-lg px-2 py-1 neu-btn">Tags</button>
            {file.status === "failed" && (
              <button type="button" onClick={retry} disabled={retrying} aria-label={`Retry ${file.title}`} className="rounded-lg px-2 py-1 neu-btn">
                {retrying ? "Retrying…" : "Retry"}
              </button>
            )}
            <button type="button" onClick={() => picker.current?.click()} disabled={replacing}
              aria-label={`Replace ${file.title}`} className="rounded-lg px-2 py-1 neu-btn">Replace</button>
            <input ref={picker} type="file" accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff" hidden aria-label={`Choose the replacement for ${file.title}`}
              onChange={(e) => {
                const next = e.target.files?.[0];
                e.target.value = "";
                if (next) void replaceWith(next);
              }} />
            {canDelete && (
              <button type="button" onClick={() => { setRemoveError(null); setConfirmRemove(true); }}
                aria-label={`Remove ${file.title}`} className="rounded-lg px-2 py-1 text-red-300 neu-btn">Remove</button>
            )}
          </div>
        </div>
      </div>

      {confirmRemove && (
        <ConfirmDialog title="Remove this file?" confirmLabel="Remove file" danger busy={removing} error={removeError} onConfirm={remove} onClose={() => setConfirmRemove(false)}>
          <p>
            <span className="break-all font-medium text-ink">{file.path}</span> will be deleted from the notebook, with its index
            {file.replacement ? " and its pending replacement" : ""}. This cannot be undone.
          </p>
        </ConfirmDialog>
      )}
    </li>
  );
}

/** Set and unset tags on the ticked files at once. */
function BulkTags({ notebookId, ids, onClose, onChanged }: { notebookId: string; ids: string[]; onClose: () => void; onChanged: () => void }) {
  const [rows, setRows] = useState<TagRow[]>([{ key: "", value: "" }]);
  const [unset, setUnset] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const set = rowsToTags(rows);
  const unsetKeys = unset.split(/[\s,]+/).filter(Boolean);
  const empty = Object.keys(set).length === 0 && unsetKeys.length === 0;

  async function apply() {
    setBusy(true);
    setError(null);
    try {
      await bulkFileTags(notebookId, { document_ids: ids, ...(Object.keys(set).length > 0 && { set }), ...(unsetKeys.length > 0 && { unset: unsetKeys }) });
      onChanged();
      onClose();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : errorMessage(e));
      setBusy(false);
    }
  }

  return (
    <Modal title={`Tag ${ids.length} file${ids.length === 1 ? "" : "s"}`} onClose={busy ? () => {} : onClose}>
      <div className="space-y-4 text-sm">
        <fieldset disabled={busy} className="space-y-2">
          <legend className="font-medium">Set these tags</legend>
          <TagRows rows={rows} onChange={setRows} label="Bulk" />
        </fieldset>
        <label className="block space-y-1">
          <span className="font-medium">Remove these tags <span className="font-normal text-ink-muted">(keys, separated by commas)</span></span>
          <input value={unset} onChange={(e) => setUnset(e.target.value)} disabled={busy} className="h-8 w-full rounded-lg px-2 text-sm neu-inset" />
        </label>
        {error && <p role="alert" className="rounded-lg bg-red-400/15 px-3 py-2 text-red-300">{error}</p>}
        <div className="flex justify-end gap-2">
          <button type="button" onClick={onClose} disabled={busy} className="h-9 rounded-xl px-4 font-medium neu-btn">Cancel</button>
          <button type="button" onClick={apply} disabled={busy || empty} className="h-9 rounded-xl px-4 font-medium neu-btn-primary">{busy ? "Applying…" : "Apply"}</button>
        </div>
      </div>
    </Modal>
  );
}
