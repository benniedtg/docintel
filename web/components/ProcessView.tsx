"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useRef, useState } from "react";

import { ConfigPanel, EnhancementPanel, retrievalValid } from "@/components/ConfigPanel";
import { ApiError, DEFAULT_ENHANCE, DEFAULT_RETRIEVAL, startParse, uploadFile, warmModelServer } from "@/lib/api";
import type { EnhanceConfig, RetrievalConfig } from "@/lib/types";

interface Upload {
  name: string;
  size: number;
  progress: number;
  status: "uploading" | "uploaded" | "error";
  docId?: string;
  error?: string;
}

const ACCEPT = ".pdf,.png,.jpg,.jpeg,.tif,.tiff";

function formatSize(bytes: number) {
  return bytes < 1024 * 1024 ? `${Math.round(bytes / 1024)} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

/** New parse: upload one file on the left, set its configuration on the right, then start. The page then shows
 *  the document's result (/process?document=…). */
export function ProcessView() {
  const router = useRouter();
  const [file, setFile] = useState<Upload | null>(null);
  const [retrieval, setRetrieval] = useState<RetrievalConfig>(DEFAULT_RETRIEVAL);
  const [enhance, setEnhance] = useState<EnhanceConfig>(DEFAULT_ENHANCE);
  const [dragging, setDragging] = useState(false);
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const uploading = file?.status === "uploading";

  function configure(next: RetrievalConfig) {
    // Turning retrieval on starts the search server now, so it may be ready by the time the parse is.
    if (next.enabled && !retrieval.enabled) warmModelServer().catch(() => {});
    setRetrieval(next);
  }

  function choose(files: FileList) {
    const f = files[0];
    if (!f || uploading) return; // one upload at a time: its progress events update `file`
    setFile({ name: f.name, size: f.size, progress: 0, status: "uploading" });
    setStartError(null);
    uploadFile(f, (progress) => setFile((cur) => cur && { ...cur, progress }))
      .then((res) => setFile((cur) => cur && { ...cur, status: "uploaded", progress: 100, docId: res.document.id }))
      .catch((e) => setFile((cur) => cur && { ...cur, status: "error", error: e instanceof ApiError ? e.message : String(e) }));
  }

  async function start() {
    setStarting(true);
    setStartError(null);
    try {
      await startParse(file!.docId!, retrieval, enhance);
      router.replace(`/process?document=${encodeURIComponent(file!.docId!)}`);
    } catch (e) {
      setStartError(e instanceof Error ? e.message : String(e));
      setStarting(false);
    }
  }

  return (
    <div className="flex h-full flex-col">
      <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 border-b border-zinc-200 bg-white px-4 py-2.5">
        <Link href="/" className="text-sm text-zinc-500 hover:text-zinc-900">
          ← Documents
        </Link>
        <h1 className="font-semibold">New parse</h1>
        <span className="text-xs text-zinc-500">1. Upload a file · 2. Configure · 3. Start</span>
      </div>

      <div className="grid min-h-0 flex-1 grid-rows-[minmax(0,1fr)_minmax(0,1fr)] md:grid-cols-2 md:grid-rows-1">
        <section
          aria-label="File"
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            choose(e.dataTransfer.files);
          }}
          className="flex min-h-0 flex-col bg-zinc-100 p-6"
        >
          <div
            className={`flex flex-1 flex-col items-center justify-center gap-4 rounded-xl border-2 border-dashed p-6 text-center transition ${
              dragging ? "border-indigo-500 bg-indigo-50" : "border-zinc-300 bg-white"
            }`}
          >
            {file && (
              <div className="w-full max-w-sm rounded-md border border-zinc-200 bg-white px-3 py-2 text-left text-sm shadow-sm">
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate font-medium">{file.name}</span>
                  <span className="shrink-0 text-xs text-zinc-500">
                    {file.status === "uploading" && `${file.progress}%`}
                    {file.status === "uploaded" && <span className="text-emerald-700">uploaded</span>}
                    {file.status === "error" && <span className="text-red-700">failed</span>}
                  </span>
                </div>
                <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-zinc-100">
                  <div
                    className={`h-full transition-all ${file.status === "error" ? "bg-red-500" : file.status === "uploaded" ? "bg-emerald-500" : "bg-indigo-500"}`}
                    style={{ width: `${file.status === "error" ? 100 : file.progress}%` }}
                  />
                </div>
                <div className="mt-1 text-xs text-zinc-500">
                  {file.error ? <span className="text-red-700">{file.error}</span> : formatSize(file.size)}
                </div>
              </div>
            )}
            {!uploading && (
              <div>
                <button
                  type="button"
                  onClick={() => input.current?.click()}
                  className="rounded-md border border-zinc-300 bg-white px-3 py-1.5 text-sm font-medium shadow-sm hover:bg-zinc-50"
                >
                  {file ? "Choose another file" : "Choose a file"}
                </button>
                <p className="mt-2 text-xs text-zinc-500">or drop it here · PDF, PNG, JPEG, TIFF up to 50 MB</p>
              </div>
            )}
          </div>
          <input
            ref={input}
            type="file"
            accept={ACCEPT}
            className="hidden"
            onChange={(e) => {
              if (e.target.files) choose(e.target.files);
              e.target.value = "";
            }}
          />
        </section>

        <section aria-label="Configuration" className="flex min-h-0 flex-col border-t border-zinc-200 bg-white md:border-l md:border-t-0">
          <div className="border-b border-zinc-200 px-4 py-3">
            <h2 className="font-semibold">Configuration</h2>
            <p className="text-xs text-zinc-500">Applied to the file when you start the parse</p>
          </div>
          <div className="min-h-0 flex-1 overflow-auto">
            <ConfigPanel value={retrieval} onChange={configure} />
            <EnhancementPanel value={enhance} onChange={setEnhance} />
          </div>
          <div className="border-t border-zinc-200 p-4">
            {startError && <p className="mb-2 text-xs text-red-700">{startError}</p>}
            <button
              type="button"
              onClick={start}
              disabled={file?.status !== "uploaded" || starting || !retrievalValid(retrieval)}
              className="h-9 w-full rounded-md bg-indigo-600 text-sm font-medium text-white shadow-sm hover:bg-indigo-500 disabled:cursor-not-allowed disabled:bg-zinc-200 disabled:text-zinc-500"
            >
              {starting ? "Starting…" : uploading ? "Waiting for the upload…" : "Start parse"}
            </button>
          </div>
        </section>
      </div>
    </div>
  );
}
