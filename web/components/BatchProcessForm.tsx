"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";

import { ConfigPanel, retrievalValid, SpreadsheetSettings } from "@/components/ConfigPanel";
import { IssueList } from "@/components/ExtractRuns";
import { ParseModeField } from "@/components/ParseModeField";
import { TemplatePicker } from "@/components/TemplatePicker";
import { ApiError, DEFAULT_RETRIEVAL, startBatch, uploadFile, validateSchema, warmModelServer } from "@/lib/api";
import { MANUAL_SCHEMA_TEXT } from "@/lib/extractTemplates";
import { isSpreadsheetName, NO_SPREADSHEET_SWITCHES, SPREADSHEET_ENDINGS } from "@/lib/sheets";
import type { BatchKind, ParseMode, RetrievalConfig, SchemaIssue, SpreadsheetConfig } from "@/lib/types";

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

const ACCEPTED_FILES = [".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ...SPREADSHEET_ENDINGS].join(",");
const NOT_FAST = "Fast mode can't read spreadsheets. Choose Standard or Agentic.";
const UPLOAD_LABEL: Record<StagedFile["status"], string> = {
  queued: "Waiting to upload",
  uploading: "Uploading",
  uploaded: "Ready",
  failed: "Upload failed",
};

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
  const [chosenMode, setMode] = useState<ParseMode>("standard");
  const [switches, setSwitches] = useState<SpreadsheetConfig>(NO_SPREADSHEET_SWITCHES);
  const [retrieval, setRetrieval] = useState<RetrievalConfig>(DEFAULT_RETRIEVAL);
  const [schema, setSchema] = useState<string | null>(null);
  const [instructions, setInstructions] = useState("");
  const [checkingAgain, setCheckingAgain] = useState(0);
  const [check, setCheck] = useState<SchemaCheck | null>(null);
  const [picking, setPicking] = useState(false);
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);

  const spreadsheet = files.some((file) => isSpreadsheetName(file.file.name));
  const mode = spreadsheet && chosenMode === "fast" ? "standard" : chosenMode;
  const currentCheck = check?.text === schema ? check : null;
  const ready = files.length > 0 && files.every((file) => file.status === "uploaded");
  const canStart = ready && (extract ? currentCheck?.valid === true : retrievalValid(retrieval));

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

  function configureRetrieval(next: RetrievalConfig) {
    // Turning retrieval on starts the search server now, so it may be ready by the time the parse is.
    if (next.enabled && !retrieval.enabled) warmModelServer().catch(() => {});
    setRetrieval(next);
  }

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
    const settings = JSON.stringify({ kind, document_ids: documentIds, parsing: { mode, ...(spreadsheet && { spreadsheet: switches }) }, ...(extract ? { instructions } : { retrieval }) });
    const body = extract ? settings.slice(0, -1) + ',"schema":' + schema + "}" : settings;
    if (submission.current?.body !== body) submission.current = { body, key: newKey() };
    try {
      const batch = await startBatch(body, submission.current.key);
      router.replace("/" + kind + "?batch=" + encodeURIComponent(batch.id));
    } catch (error) {
      setStartError(errorMessage(error));
      setStarting(false);
      submitting.current = false;
    }
  }

  return (
    <div className="flex h-full flex-col">
      <header className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 border-b border-edge px-4 py-2.5">
        <h1 className="font-semibold">{extract ? "New extract" : "New parse"}</h1>
        <Link href={`/${kind}/history`} className="ml-auto rounded-xl px-3 py-1.5 text-sm font-medium btn">History</Link>
      </header>

      <div className="grid min-h-0 flex-1 grid-rows-[minmax(0,1fr)_minmax(0,1fr)] md:grid-cols-2 md:grid-rows-1">
        <section
          aria-label="Files"
          className="flex min-h-0 flex-col gap-4 overflow-auto p-4 md:p-6"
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
            className={"flex min-h-32 shrink-0 flex-col items-center justify-center gap-1 rounded-2xl border-2 border-dashed px-4 py-5 text-center transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:opacity-50 " +
              (dragging ? "border-accent bg-accent/15" : "border-edge-strong bg-well hover:border-accent")}
          >
            <span className="text-sm font-medium">Drag files here to upload</span>
            <span className="text-xs text-ink-muted">or click to browse: PDF, image, Excel or CSV</span>
          </button>
          <input ref={input} type="file" accept={ACCEPTED_FILES} multiple hidden aria-label="Choose files"
            onChange={(event) => {
              if (event.target.files) choose(event.target.files);
              event.target.value = "";
            }} />
          <ol className="space-y-2" aria-label="Files in submission order">
            {files.map((entry) => (
              <li key={entry.id} className="rounded-xl p-3 edged">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="min-w-0 break-all text-sm font-medium">{entry.file.name}</span>
                  <span className={"text-xs " + (entry.status === "failed" ? "text-red-300" : "text-ink-muted")}>{UPLOAD_LABEL[entry.status]}</span>
                </div>
                {entry.status === "uploading" && (
                  <progress max={100} value={entry.progress} aria-label={"Uploading " + entry.file.name} className="mt-2 w-full accent-accent" />
                )}
                {entry.error && <p role="alert" className="mt-1 text-xs text-red-300">{entry.error}</p>}
                {(entry.status === "failed" || entry.status === "uploaded") && (
                  <div className="mt-2 flex justify-end gap-3 text-xs">
                    {entry.status === "failed" && <button type="button" onClick={() => retryUpload(entry)} className="text-accent hover:underline">Retry upload</button>}
                    <button type="button" disabled={starting} onClick={() => setFiles((list) => list.filter((file) => file.id !== entry.id))}
                      aria-label={"Remove " + entry.file.name} className="text-ink-muted hover:underline disabled:opacity-50">Remove</button>
                  </div>
                )}
              </li>
            ))}
          </ol>
        </section>

        <section aria-label="Configuration" className="flex min-h-0 flex-col border-t border-edge bg-panel md:border-l md:border-t-0">
          <h2 className="border-b border-edge px-4 py-3 font-semibold">Configuration</h2>
          <fieldset disabled={starting} className="min-h-0 flex-1 space-y-4 overflow-auto p-4 text-sm">
            <ParseModeField id="batch-mode" name="parse-mode" mode={mode} onChange={setMode} unavailable={spreadsheet ? { fast: NOT_FAST } : {}} />
            {mode !== "fast" && (
              <SpreadsheetSettings value={spreadsheet ? switches : NO_SPREADSHEET_SWITCHES} loaded={spreadsheet} onChange={setSwitches} />
            )}
            {extract ? (
              <>
                <div className="flex flex-wrap gap-2">
                  {schema === null && <button type="button" onClick={() => setSchema(MANUAL_SCHEMA_TEXT)} className="rounded-xl px-3 py-1.5 btn">Create manually</button>}
                  <button type="button" onClick={() => setPicking(true)} className="rounded-xl px-3 py-1.5 btn">Browse templates</button>
                </div>
                {schema !== null && (
                  <div className="space-y-2">
                    <label htmlFor="batch-schema" className="block font-medium">JSON Schema</label>
                    <textarea id="batch-schema" rows={12} value={schema} spellCheck={false}
                      onChange={(event) => setSchema(event.target.value)}
                      className="block w-full resize-y rounded-xl p-3 font-mono text-xs field" />
                    <div aria-live="polite" className="text-xs text-ink-muted">
                      {currentCheck?.valid ? "Valid schema" : currentCheck === null && schema.trim() ? "Checking schema…" : null}
                    </div>
                    {currentCheck?.valid === false && (currentCheck.issues.length > 0
                      ? <IssueList code={currentCheck.code} issues={currentCheck.issues} />
                      : <div className="space-y-1 text-xs text-red-300">
                          <p role="alert">{currentCheck.message}</p>
                          {currentCheck.code !== "invalid_json" && <button type="button" className="underline" onClick={() => {
                            setCheck(null);
                            setCheckingAgain((value) => value + 1);
                          }}>Retry validation</button>}
                        </div>)}
                  </div>
                )}
                <label className="block space-y-1">
                  <span className="font-medium">Instructions <span className="font-normal text-ink-muted">(optional)</span></span>
                  <textarea rows={3} value={instructions} onChange={(event) => setInstructions(event.target.value)}
                    className="block w-full resize-y rounded-xl p-3 field" />
                </label>
              </>
            ) : (
              <div className="-mx-4 border-t border-edge">
                <ConfigPanel value={retrieval} onChange={configureRetrieval} />
              </div>
            )}
          </fieldset>
          <div className="border-t border-edge p-4">
            {startError && <p role="alert" className="mb-2 text-xs text-red-300">{startError}</p>}
            <button type="button" onClick={start} disabled={!canStart || starting}
              className="h-9 w-full rounded-xl text-sm font-medium btn-primary">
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
