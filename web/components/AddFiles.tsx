"use client";

import { useRef, useState } from "react";

import { ConfirmDialog, Modal } from "@/components/ConfirmDialog";
import { rowsToTags, TagRows } from "@/components/TagRows";
import { ApiError, bulkFileTags, deleteNotebookFile, syncPlan, uploadNotebookFile } from "@/lib/api";
import { ACCEPTED_TYPES, MAX_NOTEBOOK_FILES, type TagRow } from "@/lib/notebook";
import type { NotebookFile } from "@/lib/types";

type Status = "staged" | "checking" | "waiting" | "uploading" | "done" | "unchanged" | "failed";
/** `invalid`: the path breaks the server's rules, so the file is never sent. */
type Item = { id: string; file: File; path: string; status: Status; progress: number; error?: string; invalid?: boolean };
type Picked = { file: File; path: string };

const LABEL: Record<Status, string> = {
  staged: "Ready to upload",
  checking: "Checking",
  waiting: "Waiting to upload",
  uploading: "Uploading",
  done: "Uploaded",
  unchanged: "Unchanged",
  failed: "Not uploaded",
};
const CONCURRENT = 3;
const MAX_MANIFEST = 2000;

/** Why a path would be refused (the server's rules for `path`), or null. */
function pathProblem(path: string): string | null {
  if (path.length < 1 || path.length > 500) return "The path must be 1 to 500 characters.";
  if (path.includes("\\")) return "The path has a backslash.";
  if (/[\x00-\x1f\x7f]/.test(path)) return "The path has a control character.";
  if (path.startsWith("/")) return "The path must be relative: it starts with a slash.";
  if (path.split("/").some((part) => part === "" || part === "." || part === "..")) return "The path has an empty, `.` or `..` part.";
  return null;
}

const hasType = (name: string) => ACCEPTED_TYPES.some((ext) => name.toLowerCase().endsWith(ext));
const errorMessage = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** The SHA256 of a file's bytes as lowercase hex, or null where the browser has no Web Crypto (an insecure origin). */
async function sha256(file: File): Promise<string | null> {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) return null;
  const digest = await subtle.digest("SHA-256", await file.arrayBuffer());
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function walk(entry: FileSystemEntry, out: Picked[]): Promise<void> {
  if (entry.isFile) {
    const file = await new Promise<File>((resolve, reject) => (entry as FileSystemFileEntry).file(resolve, reject));
    out.push({ file, path: entry.fullPath.replace(/^\//, "") });
  } else if (entry.isDirectory) {
    const reader = (entry as FileSystemDirectoryEntry).createReader();
    for (;;) {
      // readEntries returns a part of the folder at a time, until an empty one.
      const batch = await new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject));
      if (!batch.length) return;
      for (const child of batch) await walk(child, out);
    }
  }
}

/**
 * Add files or a whole folder to a notebook, with optional tags for all of them. Each file's SHA256 is computed here
 * and sent to the sync plan; only the paths it lists are uploaded (three at a time). In `sync` mode (a folder again)
 * the notebook's files that the folder lacks are offered for removal, after a confirmation.
 */
export function AddFiles({ notebookId, files, mode, canDelete, onChanged, onClose }: {
  notebookId: string;
  files: NotebookFile[];
  mode: "add" | "sync";
  canDelete: boolean;
  onChanged: () => void;
  onClose: () => void;
}) {
  const fileInput = useRef<HTMLInputElement>(null);
  const folderInput = useRef<HTMLInputElement>(null);
  const [items, setItems] = useState<Item[]>([]);
  const [leftOut, setLeftOut] = useState(0);
  const [tagRows, setTagRows] = useState<TagRow[]>([]);
  const [dragging, setDragging] = useState(false);
  const [running, setRunning] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [full, setFull] = useState(false);
  const [missing, setMissing] = useState<string[]>([]);
  const hashes = useRef(new Map<string, string>()); // item id -> SHA256, computed once
  const [removing, setRemoving] = useState(false);
  const [removeError, setRemoveError] = useState<string | null>(null);
  const [confirmRemove, setConfirmRemove] = useState(false);

  const pending = items.filter((i) => !i.invalid && (i.status === "staged" || i.status === "failed"));
  const existing = new Set(files.map((f) => f.path));
  const count = (s: Status) => items.filter((i) => i.status === s).length;
  const finished = items.length > 0 && !running && pending.length < items.length;

  function stage(picked: Picked[]) {
    const accepted = picked.filter((p) => hasType(p.file.name));
    setLeftOut((n) => n + picked.length - accepted.length);
    setItems((old) => {
      const seen = new Set(old.map((i) => i.path));
      const fresh: Item[] = [];
      for (const p of accepted) {
        if (seen.has(p.path)) continue; // two files at one path: the first stays
        seen.add(p.path);
        const problem = pathProblem(p.path);
        fresh.push({
          id: `${p.path}#${old.length + fresh.length}`, file: p.file, path: p.path, progress: 0,
          ...(problem ? { status: "failed", error: problem, invalid: true } : { status: "staged" }),
        });
      }
      return [...old, ...fresh];
    });
    setProblem(null);
  }

  const fromInput = (list: FileList | null) =>
    list && stage(Array.from(list, (file) => ({ file, path: file.webkitRelativePath || file.name })));

  async function fromDrop(data: DataTransfer) {
    // The entries must be taken before anything is awaited: the list is emptied once the event ends.
    const entries = Array.from(data.items, (i) => i.webkitGetAsEntry()).filter((e): e is FileSystemEntry => e !== null);
    if (!entries.length) return fromInput(data.files);
    const picked: Picked[] = [];
    try {
      for (const entry of entries) await walk(entry, picked);
    } catch (e) {
      setProblem(`Could not read the dropped files: ${errorMessage(e)}`);
    }
    stage(picked);
  }

  const update = (id: string, patch: Partial<Item>) =>
    setItems((list) => list.map((i) => (i.id === id ? { ...i, ...patch } : i)));

  async function run() {
    if (running || !pending.length) return;
    const valid = items.filter((i) => !i.invalid);
    if (valid.length > MAX_MANIFEST) return setProblem(`Add at most ${MAX_MANIFEST.toLocaleString()} files at a time.`);
    const batch = pending;
    setRunning(true);
    setProblem(null);
    setNotice(null);
    setFull(false);
    setMissing([]);
    const tags = rowsToTags(tagRows);
    const withTags = Object.keys(tags).length ? tags : null;
    try {
      for (const i of batch) update(i.id, { status: "checking", progress: 0, error: undefined });
      // The manifest lists every file of the chosen folders, not only those still to send: a path left out would
      // read as missing from the folder.
      const manifest: { path: string; size: number; sha256: string }[] = [];
      let hashed = true;
      for (const i of valid) {
        let hash = hashes.current.get(i.id) ?? null;
        if (hash === null) {
          hash = await sha256(i.file);
          if (hash !== null) hashes.current.set(i.id, hash);
        }
        if (hash === null) hashed = false;
        else manifest.push({ path: i.path, size: i.file.size, sha256: hash });
      }
      // Without Web Crypto nothing can be compared here: send every file (the server skips what it already has).
      const plan = hashed ? await syncPlan(notebookId, manifest) : { upload: batch.map((i) => i.path), unchanged: [], missing: [] };
      if (!hashed) setNotice("This browser cannot compute file checksums here, so every file is sent; the server still skips files it has.");
      const send = new Set(plan.upload);
      const queue: Item[] = [];
      const same: Item[] = [];
      for (const i of batch) {
        if (send.has(i.path)) {
          update(i.id, { status: "waiting" });
          queue.push(i);
        } else {
          update(i.id, { status: "unchanged", progress: 100 });
          same.push(i);
        }
      }
      // A full notebook still takes a replacement of a path it has; the server stays the judge of the limit.
      let fullStop: string | null = null;
      let tagStop: string | null = null;
      const worker = async () => {
        for (let i = queue.shift(); i; i = queue.shift()) {
          const stop = tagStop ?? (existing.has(i.path) ? null : fullStop);
          if (stop) {
            update(i.id, { status: "failed", error: `Not uploaded: ${stop}` });
            continue;
          }
          update(i.id, { status: "uploading" });
          try {
            const out = await uploadNotebookFile(notebookId, i.file, i.path, withTags, (progress) => update(i.id, { progress }));
            update(i.id, { status: out.unchanged ? "unchanged" : "done", progress: 100 });
          } catch (e) {
            if (e instanceof ApiError && e.code === "notebook_full") {
              fullStop = "the notebook is full.";
              setFull(true);
            } else if (e instanceof ApiError && e.code === "invalid_tags") tagStop = "the tags were refused.";
            update(i.id, { status: "failed", error: errorMessage(e) });
          }
        }
      };
      await Promise.all(Array.from({ length: CONCURRENT }, worker));
      if (withTags && same.length) {
        // Files the plan skipped keep their bytes; the tags are set on them as a row update.
        const byPath = new Map(files.map((f) => [f.path, f.document_id]));
        const ids = same.flatMap((i) => (byPath.has(i.path) ? [byPath.get(i.path)!] : []));
        if (ids.length) {
          try {
            await bulkFileTags(notebookId, { document_ids: ids, set: withTags });
            setNotice(`The tags were also set on ${ids.length} unchanged file${ids.length === 1 ? "" : "s"}, which were not uploaded again.`);
          } catch (e) {
            setProblem(`The unchanged files could not be tagged: ${errorMessage(e)}`);
          }
        }
      }
      if (mode === "sync") {
        // Only what lies under a folder that was chosen again can be "missing" from it.
        const roots = new Set(valid.flatMap((i) => (i.path.includes("/") ? [i.path.split("/")[0]] : [])));
        setMissing(plan.missing.filter((p) => roots.has(p.split("/")[0])));
      }
    } catch (e) {
      for (const i of batch) setItems((list) => list.map((x) => (x.id === i.id && x.status === "checking" ? { ...x, status: "staged" } : x)));
      setProblem(errorMessage(e));
    } finally {
      setRunning(false);
      onChanged();
    }
  }

  async function removeMissing() {
    setRemoving(true);
    setRemoveError(null);
    const byPath = new Map(files.map((f) => [f.path, f.document_id]));
    const left: string[] = [];
    let failure: string | null = null;
    for (const path of missing) {
      const id = byPath.get(path);
      if (!id) continue;
      try {
        await deleteNotebookFile(notebookId, id);
      } catch (e) {
        left.push(path);
        failure ??= errorMessage(e);
      }
    }
    setMissing(left);
    setRemoving(false);
    onChanged();
    if (failure) setRemoveError(failure);
    else setConfirmRemove(false);
  }

  const title = mode === "sync" ? "Re-sync a folder" : "Add files";
  return (
    <>
    <Modal title={title} wide onClose={running || confirmRemove ? () => {} : onClose}>
      <div className="space-y-4 text-sm">
        <p className="text-ink-muted">
          {mode === "sync"
            ? "Choose the folder again. Only new and changed files are uploaded; files the notebook has that the folder lacks can then be removed."
            : "PDF, PNG, JPEG and TIFF files. A folder keeps each file's path inside it."}
        </p>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false);
          }}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            if (!running) void fromDrop(e.dataTransfer);
          }}
          className={`flex flex-col items-center gap-3 rounded-2xl border-2 border-dashed px-4 py-6 text-center ${dragging ? "border-accent bg-accent/15" : "border-edge neu-inset"}`}
        >
          <p className="font-medium">Drop files or a folder here</p>
          <div className="flex flex-wrap justify-center gap-2">
            <button type="button" disabled={running} onClick={() => fileInput.current?.click()} className="rounded-xl px-3 py-1.5 neu-btn">
              Choose files
            </button>
            <button type="button" disabled={running} onClick={() => folderInput.current?.click()} className="rounded-xl px-3 py-1.5 neu-btn">
              Choose a folder
            </button>
          </div>
          <input ref={fileInput} type="file" accept={ACCEPTED_TYPES.join(",")} multiple hidden aria-label="Choose files"
            onChange={(e) => {
              fromInput(e.target.files);
              e.target.value = "";
            }} />
          <input
            ref={(el) => {
              folderInput.current = el;
              el?.setAttribute("webkitdirectory", "");
            }}
            type="file" hidden aria-label="Choose a folder"
            onChange={(e) => {
              fromInput(e.target.files);
              e.target.value = "";
            }}
          />
        </div>

        {leftOut > 0 && <p className="text-xs text-ink-muted">{leftOut} file{leftOut === 1 ? "" : "s"} of other types left out.</p>}
        {files.length + pending.filter((i) => !existing.has(i.path)).length > MAX_NOTEBOOK_FILES && (
          <p className="text-xs text-amber-200">
            A notebook holds {MAX_NOTEBOOK_FILES} files by default and this one has {files.length}: new files past its limit are refused.
            Replacing a file it already has is still allowed.
          </p>
        )}

        <fieldset disabled={running} className="space-y-2">
          <legend className="font-medium">Tags for these files <span className="font-normal text-ink-muted">(optional)</span></legend>
          <p className="text-xs text-ink-muted">Tags replace the tags of each file uploaded at its path. Files that are unchanged are not uploaded; the tags are added to them.</p>
          <TagRows rows={tagRows} onChange={setTagRows} label="Upload" />
        </fieldset>

        {items.length > 0 && (
          <ol aria-label="Files" className="max-h-64 space-y-1.5 overflow-auto">
            {items.map((i) => (
              <li key={i.id} className="rounded-xl p-2 neu-raised-sm">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="min-w-0 break-all text-xs font-medium">{i.path}</span>
                  <span className={`text-xs ${i.status === "failed" ? "text-red-300" : "text-ink-muted"}`}>{LABEL[i.status]}</span>
                </div>
                {i.status === "uploading" && <progress max={100} value={i.progress} aria-label={`Uploading ${i.path}`} className="mt-1 w-full accent-accent" />}
                {i.error && <p role="alert" className="mt-1 text-xs text-red-300">{i.error}</p>}
                {!running && (i.status === "staged" || i.status === "failed") && (
                  <button type="button" onClick={() => setItems((list) => list.filter((x) => x.id !== i.id))}
                    aria-label={`Remove ${i.path} from this upload`} className="mt-1 text-xs text-ink-muted hover:underline">
                    Remove from upload
                  </button>
                )}
              </li>
            ))}
          </ol>
        )}

        {problem && <p role="alert" className="rounded-lg bg-red-400/15 px-3 py-2 text-red-300">{problem}</p>}
        {notice && <p className="text-xs text-ink-muted">{notice}</p>}
        {full && (
          <p role="alert" className="rounded-lg bg-amber-400/15 px-3 py-2 text-amber-200">
            The notebook has reached its file limit ({MAX_NOTEBOOK_FILES} by default). Remove some files, or put these in another notebook.
          </p>
        )}

        {finished && (
          <p aria-live="polite" className="text-ink-muted">
            {count("done")} uploaded · {count("unchanged")} unchanged (already in the notebook) · {count("failed")} not uploaded
          </p>
        )}

        {missing.length > 0 && (
          <div className="space-y-2 rounded-xl border border-amber-400/30 bg-amber-400/15 p-3 text-amber-200">
            <p className="font-medium">
              {missing.length} file{missing.length === 1 ? "" : "s"} in the notebook {missing.length === 1 ? "is" : "are"} not in this folder
            </p>
            <ul className="max-h-24 overflow-auto text-xs">
              {missing.map((p) => (
                <li key={p} className="break-all">{p}</li>
              ))}
            </ul>
            {canDelete ? (
              <button type="button" onClick={() => setConfirmRemove(true)} className="rounded-lg border border-amber-400/40 bg-well/50 px-2.5 py-1 text-xs font-medium hover:bg-amber-400/25">
                Remove these files…
              </button>
            ) : (
              <p className="text-xs">Removing files needs a key with the documents:delete permission.</p>
            )}
          </div>
        )}

        <div className="flex justify-end gap-2">
          <button type="button" onClick={onClose} disabled={running} className="h-9 rounded-xl px-4 font-medium neu-btn">
            {finished ? "Done" : "Cancel"}
          </button>
          <button type="button" onClick={run} disabled={running || pending.length === 0} className="h-9 rounded-xl px-4 font-medium neu-btn-primary">
            {running ? "Uploading…" : `Upload ${pending.length} file${pending.length === 1 ? "" : "s"}`}
          </button>
        </div>
      </div>
    </Modal>

      {confirmRemove && (
        <ConfirmDialog
          title="Remove files?"
          confirmLabel="Remove files"
          danger
          busy={removing}
          error={removeError}
          onConfirm={removeMissing}
          onClose={() => setConfirmRemove(false)}
        >
          <p>
            {missing.length} file{missing.length === 1 ? "" : "s"} will be deleted from the notebook, with {missing.length === 1 ? "its" : "their"} index.
            This cannot be undone.
          </p>
        </ConfirmDialog>
      )}
    </>
  );
}
