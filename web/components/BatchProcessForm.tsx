"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";

import { Switch } from "@/components/ConfigPanel";
import { IssueList } from "@/components/ExtractRuns";
import { TemplatePicker } from "@/components/TemplatePicker";
import { ApiError, startBatch, uploadFile, validateSchema } from "@/lib/api";
import { MANUAL_SCHEMA_TEXT } from "@/lib/extractTemplates";
import type { BatchKind, EnhanceConfig, ParseMode, SchemaIssue } from "@/lib/types";

type StagedFile = {
  id: string;
  file: File;
  status: "queued" | "uploading" | "uploaded" | "failed";
  progress: number;
  documentId?: string;
  error?: string;
};

type SchemaCheck = { text: string; valid: true } | {
  text: string;
  valid: false;
  code: string;
  message: string;
  issues: SchemaIssue[];
};

const ACCEPTED_FILES = ".pdf,.png,.jpg,.jpeg,.tif,.tiff";
const UPLOAD_LABEL: Record<StagedFile["status"], string> = {
  queued: "Waiting to upload",
  uploading: "Uploading",
  uploaded: "Ready",
  failed: "Upload failed",
};

const PARSE_MODES: { mode: ParseMode; label: string; hint: string }[] = [
  { mode: "fast", label: "Fast", hint: "Fastest option. Best for simple, text-only documents." },
  { mode: "vision", label: "Vision", hint: "A vision model reads every page. Slower; best for scans and complex tables." },
];

const errorMessage = (error: unknown) => error instanceof Error ? error.message : String(error);

function newKey() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

export function BatchProcessForm({ kind }: { kind: BatchKind }) {
  const router = useRouter();
  const extract = kind === "extract";
  const input = useRef<HTMLInputElement>(null);
  const pendingUploads = useRef<StagedFile[]>([]);
  const uploading = useRef(false);
  const submitting = useRef(false);
  const submission = useRef<{ body: string; key: string } | null>(null);
  const [files, setFiles] = useState<StagedFile[]>([]);
  const [dragging, setDragging] = useState(false);
  const [enhance, setEnhance] = useState<EnhanceConfig>({ summarize_figures: true, correct: [] });
  const [mode, setMode] = useState<ParseMode>("fast");
  const [schema, setSchema] = useState<string | null>(null);
  const [instructions, setInstructions] = useState("");
  const [checkingAgain, setCheckingAgain] = useState(0);
  const [check, setCheck] = useState<SchemaCheck | null>(null);
  const [picking, setPicking] = useState(false);
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);

  const currentCheck = check?.text === schema ? check : null;
  const ready = files.length > 0 && files.every((file) => file.status === "uploaded");
  const canStart = ready && (!extract || currentCheck?.valid === true);

  useEffect(() => {
    if (!extract || !schema?.trim()) return;
    let live = true;
    const timer = setTimeout(async () => {
      try {
        // Keep JSON text intact so duplicate keys reach the schema validator.
        JSON.parse(schema);
        await validateSchema(schema);
        if (live) setCheck({ text: schema, valid: true });
      } catch (error) {
        if (live) setCheck({
          text: schema,
          valid: false,
          code: error instanceof ApiError ? error.code : error instanceof SyntaxError ? "invalid_json" : "validation_failed",
          message: errorMessage(error),
          issues: error instanceof ApiError ? error.issues ?? [] : [],
        });
      }
    }, 500);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [extract, schema, checkingAgain]);

  function updateFile(id: string, changes: Partial<StagedFile>) {
    setFiles((list) => list.map((entry) => entry.id === id ? { ...entry, ...changes } : entry));
  }

  async function uploadPending() {
    if (uploading.current) return;
    uploading.current = true;
    try {
      let entry = pendingUploads.current.shift();
      while (entry) {
        const { id, file } = entry;
        updateFile(id, { status: "uploading", progress: 0, error: undefined });
        try {
          const result = await uploadFile(file, (progress) => updateFile(id, { progress }), id);
          updateFile(id, { status: "uploaded", progress: 100, documentId: result.document.id });
        } catch (error) {
          updateFile(id, { status: "failed", error: errorMessage(error) });
        }
        entry = pendingUploads.current.shift();
      }
    } finally {
      uploading.current = false;
    }
  }

  function choose(selection: FileList) {
    if (submitting.current || !selection.length) return;
    const entries = Array.from(selection, (file): StagedFile => ({
      id: newKey(), file, progress: 0, status: "queued",
    }));
    setFiles((list) => [...list, ...entries]);
    setStartError(null);
    pendingUploads.current.push(...entries);
    void uploadPending();
  }

  function retryUpload(entry: StagedFile) {
    updateFile(entry.id, { status: "queued", progress: 0, error: undefined });
    pendingUploads.current.push(entry);
    void uploadPending();
  }

  async function start() {
    if (!canStart || submitting.current || (extract && schema === null)) return;
    submitting.current = true;
    setStarting(true);
    setStartError(null);
    const documentIds = files.map((file) => file.documentId);
    const settings = JSON.stringify({ kind, document_ids: documentIds, enhance, parsing: { mode }, ...(extract && { instructions }) });
    const body = extract ? settings.slice(0, -1) + ',"schema":' + schema + "}" : settings;
    if (submission.current?.body !== body) submission.current = { body, key: newKey() };
    try {
      const batch = await startBatch(body, submission.current.key);
      router.replace("/" + (extract ? "extract" : "process") + "?batch=" + encodeURIComponent(batch.id));
    } catch (error) {
      setStartError(errorMessage(error));
      setStarting(false);
      submitting.current = false;
    }
  }

  return (
    <div className="flex h-full flex-col">
      <header className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 border-b border-zinc-200 bg-white px-4 py-2.5">
        <Link href="/" className="text-sm text-zinc-500 hover:text-zinc-900">← Documents</Link>
        <h1 className="font-semibold">{extract ? "New extract" : "New parse"}</h1>
      </header>

      <div className="grid min-h-0 flex-1 grid-rows-[minmax(0,1fr)_minmax(0,1fr)] md:grid-cols-2 md:grid-rows-1">
        <section
          aria-label="Files"
          className="flex min-h-0 flex-col gap-4 overflow-auto bg-zinc-100 p-4 md:p-6"
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={(event) => {
            if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false);
          }}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            choose(event.dataTransfer.files);
          }}
        >
          <button
            type="button"
            disabled={starting}
            onClick={() => input.current?.click()}
            className={"flex min-h-32 shrink-0 flex-col items-center justify-center gap-1 rounded-xl border-2 border-dashed px-4 py-5 text-center transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-500 disabled:opacity-50 " +
              (dragging ? "border-indigo-500 bg-indigo-50" : "border-zinc-300 bg-white hover:border-indigo-400 hover:bg-indigo-50")}
          >
            <span className="text-sm font-medium">Drag files here to upload</span>
            <span className="text-xs text-zinc-600">or click to browse</span>
          </button>
          <input ref={input} type="file" accept={ACCEPTED_FILES} multiple hidden aria-label="Choose files"
            onChange={(event) => {
              if (event.target.files) choose(event.target.files);
              event.target.value = "";
            }} />
          <ol className="space-y-2" aria-label="Files in submission order">
            {files.map((entry) => (
              <li key={entry.id} className="rounded-lg border border-zinc-200 bg-white p-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="min-w-0 break-all text-sm font-medium">{entry.file.name}</span>
                  <span className={"text-xs " + (entry.status === "failed" ? "text-red-700" : "text-zinc-600")}>{UPLOAD_LABEL[entry.status]}</span>
                </div>
                {entry.status === "uploading" && (
                  <progress max={100} value={entry.progress} aria-label={"Uploading " + entry.file.name} className="mt-2 w-full accent-indigo-600" />
                )}
                {entry.error && <p role="alert" className="mt-1 text-xs text-red-700">{entry.error}</p>}
                {(entry.status === "failed" || entry.status === "uploaded") && (
                  <div className="mt-2 flex justify-end gap-3 text-xs">
                    {entry.status === "failed" && <button type="button" onClick={() => retryUpload(entry)} className="text-indigo-700 hover:underline">Retry upload</button>}
                    <button type="button" disabled={starting} onClick={() => setFiles((list) => list.filter((file) => file.id !== entry.id))}
                      aria-label={"Remove " + entry.file.name} className="text-zinc-600 hover:underline disabled:opacity-50">Remove</button>
                  </div>
                )}
              </li>
            ))}
          </ol>
        </section>

        <section aria-label="Configuration" className="flex min-h-0 flex-col border-t border-zinc-200 bg-white md:border-l md:border-t-0">
          <h2 className="border-b border-zinc-200 px-4 py-3 font-semibold">Configuration</h2>
          <fieldset disabled={starting} className="min-h-0 flex-1 space-y-4 overflow-auto p-4 text-sm">
            <div role="radiogroup" aria-labelledby="batch-mode" className="space-y-2">
              <p id="batch-mode" className="font-medium">Parsing</p>
              <div className="grid grid-cols-2 gap-2">
                {PARSE_MODES.map((option) => (
                  <label key={option.mode} className={"cursor-pointer rounded-md border p-2.5 has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-indigo-500 " +
                    (mode === option.mode ? "border-indigo-500 bg-indigo-50" : "border-zinc-300 hover:bg-zinc-50")}>
                    <input type="radio" name="parse-mode" value={option.mode} checked={mode === option.mode}
                      onChange={() => setMode(option.mode)} className="sr-only" />
                    <span className="block font-medium">{option.label}</span>
                    <span className="block text-xs text-zinc-600">{option.hint}</span>
                  </label>
                ))}
              </div>
            </div>
            {extract ? (
              <>
                <div className="flex flex-wrap gap-2">
                  {schema === null && <button type="button" onClick={() => setSchema(MANUAL_SCHEMA_TEXT)} className="rounded-md border border-zinc-300 px-3 py-1.5">Create manually</button>}
                  <button type="button" onClick={() => setPicking(true)} className="rounded-md border border-zinc-300 px-3 py-1.5">Browse templates</button>
                </div>
                {schema !== null && (
                  <div className="space-y-2">
                    <label htmlFor="batch-schema" className="block font-medium">JSON Schema</label>
                    <textarea id="batch-schema" rows={12} value={schema} spellCheck={false}
                      onChange={(event) => setSchema(event.target.value)}
                      className="block w-full resize-y rounded-md border border-zinc-300 p-2 font-mono text-xs" />
                    <div aria-live="polite" className="text-xs text-zinc-600">
                      {currentCheck?.valid ? "Valid schema" : currentCheck === null && schema.trim() ? "Checking schema…" : null}
                    </div>
                    {currentCheck?.valid === false && (currentCheck.issues.length > 0
                      ? <IssueList code={currentCheck.code} issues={currentCheck.issues} />
                      : <div className="space-y-1 text-xs text-red-700">
                          <p role="alert">{currentCheck.message}</p>
                          {currentCheck.code !== "invalid_json" && <button type="button" className="underline" onClick={() => {
                            setCheck(null);
                            setCheckingAgain((value) => value + 1);
                          }}>Retry validation</button>}
                        </div>)}
                  </div>
                )}
                <label className="block space-y-1">
                  <span className="font-medium">Instructions <span className="font-normal text-zinc-500">(optional)</span></span>
                  <textarea rows={3} value={instructions} onChange={(event) => setInstructions(event.target.value)}
                    className="block w-full resize-y rounded-md border border-zinc-300 p-2" />
                </label>
              </>
            ) : (
              <div className="flex items-start justify-between gap-4">
                <div>
                  <p id="batch-figures" className="font-medium">Figure summaries</p>
                  <p className="text-xs text-zinc-500">Describe figures when a vision model is available.</p>
                </div>
                <Switch on={enhance.summarize_figures} labelledBy="batch-figures"
                  onToggle={() => setEnhance((value) => ({ ...value, summarize_figures: !value.summarize_figures }))} />
              </div>
            )}
          </fieldset>
          <div className="border-t border-zinc-200 p-4">
            {startError && <p role="alert" className="mb-2 text-xs text-red-700">{startError}</p>}
            <button type="button" onClick={start} disabled={!canStart || starting}
              className="h-9 w-full rounded-md bg-indigo-600 text-sm font-medium text-white hover:bg-indigo-500 disabled:cursor-not-allowed disabled:bg-zinc-200 disabled:text-zinc-500">
              {starting ? "Starting…" : extract ? "Start extract" : "Start parse"}
            </button>
          </div>
        </section>
      </div>

      {picking && <TemplatePicker onClose={() => setPicking(false)} onPick={(template) => {
        setSchema(JSON.stringify(template.schema, null, 2));
        setPicking(false);
      }} />}
    </div>
  );
}
