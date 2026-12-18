// Small helpers for the notebook pages: file status words, folders, and the filter chips.

import { stageLabel } from "@/lib/api";
import type { FileCounts, FileStatus, NotebookFile, NotebookFilter, TagCount, Tags, TagValue } from "@/lib/types";

export const ACCEPTED_TYPES = [".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"];
export const MAX_NOTEBOOK_FILES = 200;
export const TAG_KEY = /^[a-z0-9_]{1,40}$/;

export const STATUS_LABEL: Record<FileStatus, string> = {
  queued: "Queued",
  parsing: "Parsing",
  indexing: "Indexing",
  ready: "Ready",
  updating: "Updating",
  failed: "Failed",
};

export const STATUS_STYLE: Record<FileStatus, string> = {
  queued: "bg-shade text-ink-muted",
  parsing: "bg-sky-400/15 text-sky-300",
  indexing: "bg-sky-400/15 text-sky-300",
  ready: "bg-emerald-400/15 text-emerald-300",
  updating: "bg-sky-400/15 text-sky-300",
  failed: "bg-red-400/15 text-red-300",
};

/** Whether a file is still being worked on: polling goes on while any is. */
export const isBusy = (status: FileStatus) => status !== "ready" && status !== "failed";
export const processing = (counts: FileCounts) => counts.queued + counts.parsing + counts.indexing + counts.updating;
export const totalFiles = (counts: FileCounts) => processing(counts) + counts.ready + counts.failed;

/** "parsing" with its stage and time left; otherwise null. */
export const fileProgress = (f: NotebookFile) =>
  f.status === "updating"
    ? f.stage ? stageLabel(f.stage, f.eta_s) : null
    : f.status === "parsing" || f.status === "queued"
      ? stageLabel(f.stage ?? (f.status === "queued" ? "queued" : "preparing"), f.eta_s)
      : null;

export const dirOf = (path: string) => (path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "");
export const typeLabel = (contentType: string) => contentType.replace("application/", "").replace("image/", "");
export const tagText = (v: TagValue) => String(v);

/** Every folder that holds a file, with its ancestors, in path order. */
export function folders(files: NotebookFile[]): string[] {
  const out = new Set<string>();
  for (const f of files) {
    const parts = dirOf(f.path).split("/").filter(Boolean);
    for (let i = 1; i <= parts.length; i++) out.add(parts.slice(0, i).join("/"));
  }
  return [...out].sort();
}

/** The chips a filter bar can set: at most one per group (folder, type, each tag key), combined with AND. */
export type Chip =
  | { kind: "folder"; folder: string }
  | { kind: "type"; type: string }
  | { kind: "tag"; key: string; value: TagValue };

export const chipKey = (c: Chip) =>
  c.kind === "folder" ? "folder" : c.kind === "type" ? "type" : `tag:${c.key}`;

/** What tells two chips apart: a tag's value counts with its type, so `1` and `"1"` are two chips. */
export const chipId = (c: Chip) =>
  c.kind === "folder" ? `folder:${c.folder}` : c.kind === "type" ? `type:${c.type}` : `tag:${c.key}:${typeof c.value}:${c.value}`;

/** A filter as the chips read it: `kind = invoice`, `folder invoices/`, `type pdf`. */
export function filterText(f: NotebookFilter): string {
  const value = Array.isArray(f.value) ? f.value.map(tagText).join(", ") : tagText(f.value);
  if (f.field === "file.path" && f.op === "prefix") return `folder ${value}`;
  if (f.field === "file.type" && f.op === "eq") return `type ${typeLabel(value)}`;
  if (f.field.startsWith("tags.") && f.op === "eq") return `${f.field.slice(5)} = ${value}`;
  return `${f.field} ${f.op} ${value}`;
}

export const chipLabel = (c: Chip) =>
  c.kind === "folder" ? `${c.folder}/` : c.kind === "type" ? typeLabel(c.type) : `${c.key} = ${tagText(c.value)}`;

export const chipFilter = (c: Chip): NotebookFilter =>
  c.kind === "folder"
    ? { field: "file.path", op: "prefix", value: `${c.folder}/` }
    : c.kind === "type"
      ? { field: "file.type", op: "eq", value: c.type }
      : { field: `tags.${c.key}`, op: "eq", value: c.value };

const sameValue = (a: TagValue, b: TagValue) => typeof a === typeof b && a === b;

/** The same test the server applies to one file, for the count shown before a question. */
export const chipMatches = (c: Chip, f: NotebookFile) =>
  c.kind === "folder"
    ? f.path.startsWith(`${c.folder}/`)
    : c.kind === "type"
      ? f.file.type === c.type
      : c.key in f.tags && sameValue(f.tags[c.key], c.value);

/** Every chip a filter bar offers, with the number of files it matches (a tag's from the server's tag counts). */
export function chipOptions(files: NotebookFile[], tags: TagCount[]): { chip: Chip; files: number }[] {
  const types = [...new Set(files.map((f) => f.file.type))].sort();
  const counted = (chip: Chip) => ({ chip, files: files.filter((f) => chipMatches(chip, f)).length });
  return [
    ...folders(files).map((folder) => counted({ kind: "folder", folder })),
    ...types.map((type) => counted({ kind: "type", type })),
    ...tags.flatMap((t) => t.values.map((v) => ({ chip: { kind: "tag", key: t.key, value: v.value } as Chip, files: v.files }))),
  ];
}

/** Tags as rows being edited: the value kept as typed. */
export type TagRow = { key: string; value: string; orig?: TagValue };
export const toRows = (tags: Tags): TagRow[] => Object.entries(tags).map(([key, v]) => ({ key, value: tagText(v), orig: v }));
