"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { DEFAULT_NOTEBOOK_CONFIG, NotebookConfigFields, sizeValid } from "@/components/NotebookConfigFields";
import { ApiError, createNotebook } from "@/lib/api";
import type { NotebookConfig } from "@/lib/types";

/** Name, then configuration (chosen once, before any file is parsed); the files are added on the notebook's page,
 *  which opens its upload dialog. */
export function NewNotebook() {
  const router = useRouter();
  const [name, setName] = useState("");
  const [config, setConfig] = useState<NotebookConfig>(DEFAULT_NOTEBOOK_CONFIG);
  const [visionUnavailable, setVisionUnavailable] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const valid = name.trim().length > 0 && sizeValid(config.retrieval.chunking.size);

  async function create() {
    if (!valid || creating) return;
    setCreating(true);
    setError(null);
    try {
      const notebook = await createNotebook(name.trim(), config);
      router.replace(`/notebooks/${encodeURIComponent(notebook.id)}?add=1`);
    } catch (e) {
      if (e instanceof ApiError && e.code === "vision_unavailable") {
        // The server cannot say this beforehand: Vision is switched off here, with its reason.
        setVisionUnavailable(e.message);
        setConfig((c) => ({ ...c, parsing: { ...c.parsing, mode: "fast" } }));
        setError("Vision is not available, so the notebook was not made. Fast parsing is selected: create it again, or ask the operator to configure a document VLM.");
      } else {
        setError(e instanceof Error ? e.message : String(e));
      }
      setCreating(false);
    }
  }

  return (
    <main className="h-full overflow-auto">
      <div className="mx-auto max-w-2xl px-6 py-8">
        <Link href="/notebooks" className="text-sm text-ink-muted hover:text-ink">← Notebooks</Link>
        <h1 className="mt-2 text-xl font-semibold tracking-tight">New notebook</h1>
        <p className="text-sm text-ink-muted">
          The configuration is set once, before any file is parsed. You can change it later; that re-processes every file.
        </p>

        <form
          className="mt-6 space-y-6"
          onSubmit={(e) => {
            e.preventDefault();
            void create();
          }}
        >
          <fieldset disabled={creating} className="space-y-6">
            <section aria-labelledby="nb-step-name" className="space-y-2 rounded-2xl bg-panel p-5 neu-raised">
              <h2 id="nb-step-name" className="font-semibold">1. Name</h2>
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                maxLength={200}
                aria-label="Notebook name"
                placeholder="Annual reports"
                className="h-9 w-full rounded-xl px-3 text-sm neu-inset"
              />
            </section>

            <section aria-labelledby="nb-step-config" className="space-y-3 rounded-2xl bg-panel p-5 neu-raised">
              <h2 id="nb-step-config" className="font-semibold">2. Configuration</h2>
              <NotebookConfigFields config={config} onChange={setConfig} visionUnavailable={visionUnavailable} idPrefix="new-nb" />
            </section>

            <section aria-labelledby="nb-step-files" className="rounded-2xl bg-panel p-5 neu-raised">
              <h2 id="nb-step-files" className="font-semibold">3. Files</h2>
              <p className="mt-1 text-sm text-ink-muted">
                Creating the notebook opens its page, where you add files or a whole folder, with optional tags, and
                watch the status of each.
              </p>
            </section>
          </fieldset>

          {error && <p role="alert" className="rounded-lg bg-red-400/15 px-3 py-2 text-sm text-red-300">{error}</p>}
          <button type="submit" disabled={!valid || creating} className="h-9 rounded-xl px-5 text-sm font-medium neu-btn-primary">
            {creating ? "Creating…" : "Create notebook"}
          </button>
        </form>
      </div>
    </main>
  );
}
