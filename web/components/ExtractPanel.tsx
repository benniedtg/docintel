"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { type EvidenceBox, JsonView, ResultsView } from "@/components/ExtractResults";
import { IssueList, isDone, ResultSummary, RunList, WaitNotice } from "@/components/ExtractRuns";
import { ApiError, getExtraction, getJob, listExtractions, startExtract, validateSchema } from "@/lib/api";
import { SpreadsheetSettings, Switch } from "@/components/ConfigPanel";
import { ParsedWith } from "@/components/ParseModeField";
import { type RunTab, RunTabs } from "@/components/RunTabs";
import { TemplatePicker } from "@/components/TemplatePicker";
import { type ExtractTemplate, MANUAL_SCHEMA_TEXT } from "@/lib/extractTemplates";
import { pydanticExample } from "@/lib/pydanticExample";
import { isSpreadsheet } from "@/lib/sheets";
import type {
  DocumentInfo,
  ExtractionOut,
  ExtractionSummary,
  Job,
  SchemaField,
  SchemaIssue,
  SchemaSize,
  ValidateSchemaOut,
} from "@/lib/types";
import { useModelServer } from "@/lib/useModelServer";

const DEBOUNCE_MS = 500;
const POLL_MS = 1500; // a waiting run's job
const CONFIDENCE_KEY = "lexer-studio.extract.confidence";
const NEAR = 0.8; // a count this far into its limit is flagged

// The compiler's limits (backend/lexer_studio/extract/schema.py); the server stays authoritative.
const LIMITS: { key: keyof SchemaSize; label: string; limit: number }[] = [
  { key: "leaf_fields", label: "Leaf fields", limit: 100 },
  { key: "properties", label: "Properties", limit: 300 },
  { key: "object_depth", label: "Object depth", limit: 3 },
  { key: "string_characters", label: "String characters", limit: 24_000 },
  { key: "raw_schema_bytes", label: "Raw bytes", limit: 32_768 },
];

type Json = Record<string, unknown>;

type Parsed = { ok: true; value: unknown } | { ok: false; message: string };

/** JSON.parse, with the error's place as "line 3, column 5" whichever way this browser words it. */
function parseJson(text: string): Parsed {
  try {
    return { ok: true, value: JSON.parse(text) };
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    const place = /line (\d+) column (\d+)/.exec(message);
    if (place) return { ok: false, message: `${message.replace(/\s*\(line.*\)/, "")} (line ${place[1]}, column ${place[2]})` };
    const at = /position (\d+)/.exec(message);
    const offset = at ? Number(at[1]) : /end of JSON input/i.test(message) ? text.length : null;
    if (offset === null) return { ok: false, message };
    const before = text.slice(0, offset).split("\n");
    return { ok: false, message: `${message} (line ${before.length}, column ${before[before.length - 1].length + 1})` };
  }
}

type Outcome =
  | { kind: "valid"; out: ValidateSchemaOut }
  | { kind: "invalid"; code: string; issues: SchemaIssue[] }
  | { kind: "failed"; message: string };

/** The body-relative pointers the server gives for duplicate keys start with /schema: drop that. */
const schemaPath = (path: string) => (path === "/schema" ? "" : path.startsWith("/schema/") ? path.slice(7) : path);

function outcomeOf(e: unknown): Outcome {
  if (e instanceof ApiError && e.issues?.length) {
    return {
      kind: "invalid",
      code: e.code,
      issues: e.issues.map((i) => ({ ...i, path: schemaPath(i.path) })),
    };
  }
  return { kind: "failed", message: e instanceof Error ? e.message : String(e) };
}

/**
 * Dotted paths of the objects whose `required` list is left out, so the compiler makes every property required.
 * Follows $ref and the object branch of a nullable anyOf, as the compiler does.
 */
function requiredByDefault(schema: unknown): Set<string> {
  const found = new Set<string>();
  const defs = (schema as Json | null)?.$defs;
  const walk = (node: unknown, segs: string[], depth: number) => {
    if (depth > 12 || node === null || typeof node !== "object" || Array.isArray(node)) return;
    const n = node as Json;
    const ref = typeof n.$ref === "string" && n.$ref.startsWith("#/$defs/") ? n.$ref.slice(8) : null;
    if (ref !== null && defs && typeof defs === "object") return walk((defs as Json)[ref], segs, depth + 1);
    if (Array.isArray(n.anyOf)) return n.anyOf.forEach((b) => walk(b, segs, depth + 1));
    if (n.type === "array" || (Array.isArray(n.type) && n.type.includes("array"))) {
      const last = segs.length - 1; // an item's properties are paths like `line_items[].amount`
      return walk(n.items, [...segs.slice(0, last), `${segs[last]}[]`], depth + 1);
    }
    const props = n.properties;
    if (props === null || typeof props !== "object" || Array.isArray(props)) return;
    if (!("required" in n)) found.add(segs.join("."));
    for (const [name, child] of Object.entries(props as Json)) walk(child, [...segs, name], depth + 1);
  };
  walk(schema, [], 0);
  return found;
}

const parentOf = (path: string) => path.slice(0, Math.max(0, path.lastIndexOf(".")));

const rawBytes = (value: unknown) => new TextEncoder().encode(JSON.stringify(value)).length;

/** Sets of a field's type for the list: "string · date", "integer", "string · one of a | b | c". */
function typeLabel(f: SchemaField) {
  const parts: string[] = [f.type];
  if (f.format) parts.push(f.format);
  if (f.enum) {
    const members = f.enum.filter((m) => m !== null).map(String);
    parts.push(`one of ${members.slice(0, 6).join(" | ")}${members.length > 6 ? ` | +${members.length - 6} more` : ""}`);
  }
  return parts.join(" · ");
}

type Watch = { id: string; jobId: string; parseResultId: string | null };
const watchOf = (e: ExtractionSummary): Watch => ({ id: e.extraction_id, jobId: e.job_id, parseResultId: e.parse_result_id });

type RunError =
  | { kind: "invalid"; code: string; issues: SchemaIssue[] }
  | { kind: "failed"; code: string; message: string };

/** Configuration: the shown run's schema and instructions, or new ones, and their checks. Results: the wait, the run and
 *  the document's earlier runs. */
export function ExtractPanel({
  doc,
  runId,
  parseResultId,
  onEvidence,
}: {
  doc: DocumentInfo;
  /** The run to open first; without it, the newest. */
  runId?: string;
  /** The parse result the viewer shows: evidence is drawn only when a run read this one. */
  parseResultId: string | null;
  /** Boxes to highlight on the page images for the selected field, or null for none. */
  onEvidence: (boxes: EvidenceBox[] | null) => void;
}) {
  const [tab, setTab] = useState<RunTab>("configuration");
  // Where the editor's text came from; null until the user picks, and the editor stays hidden until then.
  const [source, setSource] = useState<{ kind: "manual" | "run" } | { kind: "template"; name: string } | null>(null);
  const [picking, setPicking] = useState(false);
  const [text, setText] = useState("");
  const [baseline, setBaseline] = useState(text); // the text a source last put in the editor
  const [instructions, setInstructions] = useState("");
  const [givenInstructions, setGivenInstructions] = useState(""); // the ones last put there with a run's schema
  const [confidence, setConfidence] = useState(true); // display only: never sent to the API
  const [settled, setSettled] = useState<{ text: string; outcome: Outcome } | null>(null);
  const [attempt, setAttempt] = useState(0); // bumped to ask the server again

  const parsed = useMemo(() => parseJson(text), [text]);
  const parsedOk = parsed.ok;

  // Server validation, 500 ms after the last change. A request is dropped once the text changes again, so only the
  // latest request's answer is kept.
  useEffect(() => {
    if (!parsedOk) return;
    let latest = true;
    const timer = setTimeout(() => {
      validateSchema(text).then(
        (out) => latest && setSettled({ text, outcome: { kind: "valid", out } }),
        (e) => latest && setSettled({ text, outcome: outcomeOf(e) }),
      );
    }, DEBOUNCE_MS);
    return () => {
      latest = false;
      clearTimeout(timer);
    };
  }, [text, parsedOk, attempt]);

  const outcome = settled?.text === text ? settled.outcome : null;
  const pending = parsed.ok && outcome === null;
  const valid = outcome?.kind === "valid" ? outcome.out : null; // what Run will send, with the schema as typed
  const defaulted = useMemo(() => (parsed.ok ? requiredByDefault(parsed.value) : new Set<string>()), [parsed]);

  // The saved switch is read after mount: localStorage does not exist during server rendering.
  useEffect(() => {
    try {
      if (localStorage.getItem(CONFIDENCE_KEY) === "off") setTimeout(() => setConfidence(false), 0);
    } catch {
      // blocked storage: the default stays
    }
  }, []);
  const changeConfidence = () => {
    const next = !confidence;
    setConfidence(next);
    try {
      localStorage.setItem(CONFIDENCE_KEY, next ? "on" : "off");
    } catch {
      // private mode or blocked storage: the choice just isn't remembered
    }
  };

  const load = (t: string, from: NonNullable<typeof source>) => {
    setText(t);
    setBaseline(t);
    setSource(from);
  };
  const startManual = () => load(MANUAL_SCHEMA_TEXT, { kind: "manual" });
  const useTemplate = (t: ExtractTemplate) => {
    setPicking(false);
    load(JSON.stringify(t.schema, null, 2), { kind: "template", name: t.name });
  };
  const change = () => {
    if (text !== baseline && !window.confirm("Discard your edited schema?")) return;
    setSource(null);
  };

  // --- runs ---------------------------------------------------------------------------------------------------
  const docId = doc.id;
  const edited = text !== baseline || instructions !== givenInstructions;
  const editedRef = useRef(false); // for the answers below, which come later
  useEffect(() => {
    editedRef.current = edited;
  }, [edited]);
  const held = useRef<string | null>(null); // the run whose settings are under Configuration
  /** Put a run's settings under Configuration. */
  const hold = useCallback((out: ExtractionOut) => {
    if (!out.schema) return;
    held.current = out.extraction_id;
    const schema = JSON.stringify(out.schema, null, 2);
    setText(schema);
    setBaseline(schema);
    setInstructions(out.instructions ?? "");
    setGivenInstructions(out.instructions ?? "");
    setSource({ kind: "run" });
  }, []);
  /** The same for a run that is shown, unless it is there already or something was typed. */
  const follow = useCallback((out: ExtractionOut) => {
    if (!editedRef.current && held.current !== out.extraction_id) hold(out);
  }, [hold]);
  const [runs, setRuns] = useState<ExtractionSummary[]>([]);
  const [origin, setOrigin] = useState<Record<string, "new" | "reused">>({}); // how this panel's own requests ended
  const [sending, setSending] = useState(false);
  const [runError, setRunError] = useState<RunError | null>(null);
  const [runNote, setRunNote] = useState<{ reused: boolean; warnings: SchemaIssue[] } | null>(null);
  const [watched, setWatched] = useState<Watch | null>(null); // the run being waited for
  const [watchedJob, setWatchedJob] = useState<Job | null>(null);
  const [selected, setSelected] = useState<ExtractionOut | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [view, setView] = useState<"results" | "json">("results");
  const [loaded, setLoaded] = useState(false); // the first list of runs has arrived
  const opened = useRef(false); // the opening tab is chosen once
  const choice = useRef(0); // the latest selection; an older one's answer is dropped
  const server = useModelServer(watched !== null);
  const watchedId = watched?.id ?? null;
  const watchedJobId = watched?.jobId ?? null;

  const refreshRuns = useCallback(
    () =>
      listExtractions(docId).then(
        (l) => {
          setRuns(l.extractions);
          setLoaded(true);
        },
        () => {}, // the list is a convenience: a failed load keeps the last one
      ),
    [docId],
  );
  useEffect(() => {
    refreshRuns();
  }, [refreshRuns]);

  /** Fetch one run in full and show it. */
  const show = useCallback((id: string) => {
    const mine = ++choice.current;
    setSelectedId(id);
    setLoadError(null);
    return getExtraction(id, "context,schema").then(
      (out) => {
        if (mine !== choice.current) return;
        setSelected(out);
        setView("results");
        follow(out);
      },
      (e) => {
        if (mine === choice.current) setLoadError(e instanceof Error ? e.message : String(e));
      },
    );
  }, [follow]);

  // Wait for the watched run's job, then show the run. It stops when another run is picked or the panel closes.
  useEffect(() => {
    if (watchedId === null || watchedJobId === null) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const tick = async () => {
      try {
        const [job, summary] = await Promise.all([
          getJob(watchedJobId),
          getExtraction(watchedId, held.current === watchedId ? undefined : "schema"),
        ]);
        if (!live) return;
        follow(summary);
        setWatchedJob(job);
        setWatched((w) => (w && w.id === watchedId ? { ...w, parseResultId: summary.parse_result_id } : w));
        if (job.status !== "queued" && job.status !== "running") {
          setWatched(null);
          await show(watchedId);
          refreshRuns();
          return;
        }
      } catch (e) {
        if (!live) return;
        if (e instanceof ApiError && e.status === 404) {
          setWatched(null);
          setLoadError(e.message);
          return;
        }
      }
      timer = setTimeout(tick, POLL_MS);
    };
    tick();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [watchedId, watchedJobId, show, follow, refreshRuns]);

  // On open: a document with runs shows the one asked for, or its newest, under Results; one without starts at
  // Configuration.
  useEffect(() => {
    if (!loaded || opened.current) return;
    opened.current = true;
    const first = runs.find((r) => r.extraction_id === runId) ?? runs[0];
    if (!first) return;
    setTimeout(() => {
      setTab("results");
      if (isDone(first.status)) show(first.extraction_id);
      else {
        setSelectedId(first.extraction_id);
        setWatched(watchOf(first));
      }
    }, 0);
  }, [loaded, runs, runId, show]);

  const select = (id: string) => {
    const summary = runs.find((r) => r.extraction_id === id);
    setWatched(null);
    setWatchedJob(null);
    setRunError(null);
    setRunNote(null);
    if (summary && !isDone(summary.status)) {
      choice.current++;
      setSelected(null);
      setSelectedId(id);
      setWatched(watchOf(summary));
    } else {
      show(id);
    }
  };

  /** POST the request, then wait for its job. Re-run sends the stale run's own schema text and instructions. */
  const send = async (schemaText: string, instructions?: string | null) => {
    setSending(true);
    setRunError(null);
    setRunNote(null);
    setLoadError(null);
    try {
      const out = await startExtract(docId, schemaText, instructions);
      opened.current = true;
      if (schemaText === text) {
        // What was typed is now this run's.
        held.current = out.extraction.extraction_id;
        setBaseline(text);
        setGivenInstructions(instructions ?? "");
      }
      // The address still names the run it opened: a reload should now show this one, the newest.
      if (runId) window.history.replaceState(null, "", `/extract?document=${encodeURIComponent(docId)}`);
      setTab("results");
      setRunNote({ reused: out.reused, warnings: out.warnings });
      setOrigin((o) => ({ ...o, [out.extraction.extraction_id]: out.reused ? "reused" : "new" }));
      choice.current++;
      setSelected(null);
      setSelectedId(out.extraction.extraction_id);
      setWatchedJob(out.job);
      setWatched(watchOf(out.extraction));
      refreshRuns();
    } catch (e) {
      setRunError(
        e instanceof ApiError && e.issues?.length
          ? { kind: "invalid", code: e.code, issues: e.issues.map((i) => ({ ...i, path: schemaPath(i.path) })) }
          : e instanceof ApiError
            ? { kind: "failed", code: e.code, message: e.message }
            : { kind: "failed", code: "error", message: String(e) },
      );
    } finally {
      setSending(false);
    }
  };
  const run = () => send(text, instructions);
  const rerun = () => selected?.schema && send(JSON.stringify(selected.schema), selected.instructions);

  const useSchema = () => {
    if (!selected?.schema) return;
    if (edited && !window.confirm("Replace your edited configuration with this run's?")) return;
    hold(selected);
    setTab("configuration");
  };

  const busy = sending || watched !== null;
  const why = busy
    ? sending
      ? "Sending…"
      : "A run is in progress"
    : source === null
    ? "Choose a schema first"
    : !parsed.ok
    ? "Fix the JSON first"
    : pending
      ? "Checking the schema…"
      : outcome?.kind === "invalid"
        ? `The schema has ${outcome.issues.length} error${outcome.issues.length === 1 ? "" : "s"}`
        : outcome?.kind === "failed"
          ? "The schema could not be checked"
          : null;

  const resultsEnabled = runs.length > 0 || busy || selectedId !== null;

  return (
    <>
    <RunTabs
      tab={tab}
      onTab={setTab}
      noResults={!resultsEnabled}
      configuration={
        <>
          <div className="relative min-h-0 flex-1 space-y-5 overflow-auto p-3 text-sm">
            {doc.job && <ParsedWith mode={doc.parsing.mode} />}
            {doc.parsing.spreadsheet && isSpreadsheet(doc.content_type) && <SpreadsheetSettings value={doc.parsing.spreadsheet} />}
            <section className="flex items-start gap-3">
              <div className="min-w-0 flex-1">
                <p id="confidence-label" className="text-sm font-medium text-ink">
                  Confidence scores
                </p>
                <p className="text-xs text-ink-muted">Show each field&apos;s confidence and a review threshold in the results</p>
              </div>
              <Switch on={confidence} labelledBy="confidence-label" onToggle={changeConfidence} />
            </section>

            <section className="space-y-2">
              <h3 className="text-xs font-medium text-ink-muted">Schema</h3>
              {source === null ? (
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={startManual}
                    className="rounded-xl p-3 text-left btn"
                  >
                    <span className="block text-sm font-medium text-ink">Create manually</span>
                    <span className="mt-0.5 block text-xs text-ink-muted">Start from one empty field and write the JSON Schema</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setPicking(true)}
                    className="rounded-xl p-3 text-left btn"
                  >
                    <span className="block text-sm font-medium text-ink">Browse templates</span>
                    <span className="mt-0.5 block text-xs text-ink-muted">Start from a ready-made schema, then edit it</span>
                  </button>
                </div>
              ) : (
                <div className="flex items-center gap-2 text-xs text-ink-muted">
                  <span className="font-medium text-ink">
                    {source.kind === "manual"
                      ? "Manual schema"
                      : source.kind === "template"
                        ? `Template: ${source.name}`
                        : "Schema from run"}
                  </span>
                  {text !== baseline && <span className="text-ink-muted">edited</span>}
                  <button
                    type="button"
                    onClick={change}
                    className="ml-auto rounded-lg px-2.5 py-1 text-xs font-medium text-ink btn"
                  >
                    Change
                  </button>
                </div>
              )}
            </section>

            {source !== null && (
              <div className="space-y-4">
                <section className="space-y-1.5">
                  <label htmlFor="extract-schema" className="text-xs font-medium text-ink-muted">
                    Data schema (JSON Schema of single values)
                  </label>
                  <textarea
                    id="extract-schema"
                    value={text}
                    onChange={(e) => setText(e.target.value)}
                    spellCheck={false}
                    autoCapitalize="off"
                    autoCorrect="off"
                    rows={16}
                    className={`block w-full resize-y rounded-xl p-3 font-mono text-xs leading-relaxed field ${
                      parsed.ok ? "" : "ring-2 ring-red-400"
                    }`}
                  />
                  <p className="text-xs text-ink-muted">
                    {!parsed.ok ? (
                      <span className="text-red-300">Invalid JSON</span>
                    ) : pending ? (
                      "Checking with the server…"
                    ) : outcome?.kind === "valid" ? (
                      <span className="text-ink">Valid schema</span>
                    ) : null}
                  </p>
                </section>

                {!parsed.ok && (
                  <div className="rounded-lg border border-red-400/30 bg-red-400/15 p-3 text-red-300">
                    <p className="font-medium">This is not valid JSON</p>
                    <p className="mt-0.5 font-mono text-xs">{parsed.message}</p>
                    <p className="mt-1 text-xs text-red-300">The server is not asked until the syntax is fixed.</p>
                  </div>
                )}

                {outcome?.kind === "invalid" && <IssueList code={outcome.code} issues={outcome.issues} />}
                {outcome?.kind === "invalid" && parsed.ok && <RawBytesOnly value={parsed.value} />}

                {outcome?.kind === "failed" && (
                  <div className="rounded-lg border border-warn/30 bg-warn/15 p-3 text-warn">
                    <p className="font-medium">The schema could not be checked</p>
                    <p className="mt-0.5">{outcome.message}</p>
                    <button
                      type="button"
                      onClick={() => {
                        setSettled(null);
                        setAttempt((n) => n + 1);
                      }}
                      className="mt-2 rounded-md border border-warn/40 bg-well/50 px-2.5 py-1 text-xs font-medium hover:bg-warn/25"
                    >
                      Retry
                    </button>
                  </div>
                )}

                <label className="block space-y-1.5">
                  <span className="text-xs font-medium text-ink-muted">Instructions (optional)</span>
                  <textarea rows={3} value={instructions} onChange={(e) => setInstructions(e.target.value)}
                    className="block w-full resize-y rounded-xl p-3 field" />
                </label>

                {valid && (
                  <>
                    <Notes warnings={valid.warnings} defaulted={defaulted} />
                    <Sizes size={valid.size} />
                    <Fields fields={valid.fields} defaulted={defaulted} />
                    <PydanticBlock schema={valid.normalized_schema} />
                  </>
                )}
              </div>
            )}
          </div>

          {runError && <div className="shrink-0 space-y-2 px-3 pb-2 text-sm">
          {runError?.kind === "invalid" && <IssueList code={runError.code} issues={runError.issues} />}
          {runError?.kind === "failed" && (
            <div className="rounded-lg border border-warn/30 bg-warn/15 p-3 text-warn">
              <p className="font-medium">The run could not start</p>
              <p className="mt-0.5">{runError.message}</p>
              <p className="mt-0.5 font-mono text-xs text-warn">{runError.code}</p>
            </div>
          )}
          </div>}
          <div className="flex shrink-0 items-center justify-end gap-2 border-t border-edge p-3">
            {why && <span className="text-xs text-ink-muted">{why}</span>}
            <button
              type="button"
              disabled={why !== null}
              onClick={run}
              className="h-8 rounded-xl px-4 text-sm font-medium btn-primary"
            >
              Run extraction
            </button>
          </div>
        </>
      }
      results={
        <div className="relative min-h-0 flex-1 space-y-4 overflow-auto p-3 text-sm">
          {/* The run: its answer, its wait, earlier runs and the selected one. */}
          {runNote?.reused && (
            <p className="rounded-xl px-2.5 py-1.5 text-xs text-ink well">
              Same request as an earlier run: showing it.
            </p>
          )}
          {runNote && runNote.warnings.length > 0 && <Notes warnings={runNote.warnings} defaulted={new Set()} />}
          {watched && <WaitNotice job={watchedJob} parseResultId={watched.parseResultId} server={server} />}
          {loadError && (
            <div className="rounded-lg border border-warn/30 bg-warn/15 p-3 text-warn">
              <p className="font-medium">The run could not be loaded</p>
              <p className="mt-0.5">{loadError}</p>
            </div>
          )}

          <RunList runs={runs} selectedId={selectedId} origin={origin} onSelect={select} />

          {selected && selected.extraction_id === selectedId && (
            <div className="space-y-3">
              {selected.stale && (
                <div className="flex flex-wrap items-center gap-2 rounded-lg border border-warn/30 bg-warn/15 p-3 text-warn">
                  <p className="min-w-0 flex-1">
                    <span className="font-medium">Out of date.</span> The document was parsed again since this run, so its
                    evidence points at the older parse.
                  </p>
                  <button
                    type="button"
                    disabled={busy || !selected.schema}
                    onClick={rerun}
                    className="rounded-md border border-warn/40 bg-well/50 px-2.5 py-1 text-xs font-medium hover:bg-warn/25 disabled:opacity-50"
                  >
                    Re-run
                  </button>
                </div>
              )}
              {(edited || source === null) && selected.schema && (
                <button type="button" onClick={useSchema} className="rounded-lg px-2.5 py-1 text-xs font-medium text-ink btn">
                  Use this configuration
                </button>
              )}
              {selected.instructions && (
                <div className="rounded-xl p-2.5 well">
                  <p className="text-xs font-medium text-ink-muted">Instructions of this run</p>
                  <p className="mt-0.5 whitespace-pre-wrap text-xs text-ink">{selected.instructions}</p>
                </div>
              )}
              <ResultSummary
                out={selected}
                view={view}
                onView={setView}
                json={<JsonView out={selected} showConfidence={confidence} />}
                results={<ResultsView key={selected.extraction_id} out={selected} showConfidence={confidence} viewerParseId={parseResultId} onEvidence={onEvidence} />}
              />
            </div>
          )}
        </div>
      }
    />
    {picking && <TemplatePicker onPick={useTemplate} onClose={() => setPicking(false)} />}
    </>
  );
}

/** The compiler returns no counts for an invalid schema; its size in bytes is still known here. */
function RawBytesOnly({ value }: { value: unknown }) {
  const { limit } = LIMITS[4];
  const bytes = rawBytes(value);
  if (bytes <= limit * NEAR) return null;
  return (
    <p className={`text-xs ${bytes > limit ? "font-medium text-red-300" : "text-warn"}`}>
      About {bytes.toLocaleString()} of {limit.toLocaleString()} raw bytes as compact JSON.
    </p>
  );
}

/** Warnings from the compiler and the convenience rule it applied to objects without a `required` list. */
function Notes({ warnings, defaulted }: { warnings: SchemaIssue[]; defaulted: Set<string> }) {
  if (warnings.length === 0 && defaulted.size === 0) return null;
  return (
    <div className="rounded-lg border border-warn/30 bg-warn/15 p-3 text-warn">
      <p className="font-medium">Notes</p>
      <ul className="mt-1.5 space-y-1.5">
        {defaulted.size > 0 && (
          <li className="leading-snug">
            <span className="rounded bg-well/60 px-1.5 py-0.5 text-xs font-medium ring-1 ring-warn/30">
              required omitted
            </span>{" "}
            {[...defaulted].map((p, n) => (
              <span key={p}>
                {n > 0 && ", "}
                <code className="rounded bg-well/60 px-1 py-0.5 font-mono text-xs">{p || "(root)"}</code>
              </span>
            ))}{" "}
            {defaulted.size === 1 ? "has" : "have"} no <code className="font-mono text-xs">required</code> list, so every
            property in {defaulted.size === 1 ? "it is" : "them is"} required. Standard JSON Schema would make them all
            optional; this is a Lexer Studio convenience. Write <code className="font-mono text-xs">&quot;required&quot;: []</code>{" "}
            to make them optional, and prefer an explicit list.
          </li>
        )}
        {warnings.map((w, n) => (
          <li key={n} className="leading-snug">
            <span className="rounded bg-well/60 px-1.5 py-0.5 text-xs font-medium ring-1 ring-warn/30">{w.code}</span>{" "}
            <code className="rounded bg-well/60 px-1 py-0.5 font-mono text-xs">{w.path || "(root)"}</code> {w.message}
          </li>
        ))}
      </ul>
    </div>
  );
}

function Sizes({ size }: { size: SchemaSize }) {
  return (
    <section className="space-y-1.5">
      <h3 className="text-xs font-medium text-ink-muted">Size, after expanding references</h3>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        {LIMITS.map(({ key, label, limit }) => {
          const value = size[key];
          const ratio = value / limit;
          const tone =
            ratio > 1
              ? "border-red-400/40 bg-red-400/15 text-red-300"
              : ratio >= NEAR
                ? "border-warn/40 bg-warn/15 text-warn"
                : "border-transparent text-ink well";
          return (
            <div key={key} className={`rounded-xl border px-2.5 py-1.5 ${tone}`}>
              <p className="text-xs opacity-80">{label}</p>
              <p className="tabular-nums">
                <span className="font-medium">{value.toLocaleString()}</span>
                <span className="text-xs opacity-70"> / {limit.toLocaleString()}</span>
                {ratio > 1 ? (
                  <span className="ml-1.5 text-xs font-medium">over the limit</span>
                ) : ratio >= NEAR ? (
                  <span className="ml-1.5 text-xs font-medium">{ratio === 1 ? "at the limit" : "near the limit"}</span>
                ) : null}
              </p>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function Fields({ fields, defaulted }: { fields: SchemaField[]; defaulted: Set<string> }) {
  return (
    <section className="space-y-1.5">
      <h3 className="text-xs font-medium text-ink-muted">Fields ({fields.length})</h3>
      <ul className="divide-y divide-edge rounded-xl well">
        {fields.map((f) => (
          <li key={f.path} className="flex flex-wrap items-center gap-x-2 gap-y-1 px-2.5 py-1.5">
            <code className="font-mono text-xs text-ink">{f.path}</code>
            <span className="text-xs text-ink-muted">{typeLabel(f)}</span>
            <span className="ml-auto flex gap-1">
              {f.path.endsWith("[]") ? null : f.required ? (
                <span
                  className="rounded bg-shade px-1.5 py-0.5 text-xs font-medium text-ink ring-1 ring-edge-strong"
                  title={
                    defaulted.has(parentOf(f.path))
                      ? "Required because its object has no required list: every property is required"
                      : "Listed in required: the key is always present"
                  }
                >
                  {defaulted.has(parentOf(f.path)) ? "Required (default)" : "Required"}
                </span>
              ) : (
                <span
                  className="rounded bg-shade px-1.5 py-0.5 text-xs text-ink-muted"
                  title="Not in required: the key may be left out of the result"
                >
                  Optional
                </span>
              )}
              {f.nullable && (
                <span
                  className="rounded bg-shade px-1.5 py-0.5 text-xs text-ink-muted"
                  title="The value may be null"
                >
                  Nullable
                </span>
              )}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function PydanticBlock({ schema }: { schema: Json }) {
  const code = useMemo(() => pydanticExample(schema), [schema]);
  const [copied, setCopied] = useState<"yes" | "failed" | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(timer.current), []);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied("yes");
    } catch {
      setCopied("failed");
    }
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setCopied(null), 1500);
  };
  return (
    <section className="space-y-1.5">
      <div className="flex items-center gap-2">
        <h3 className="text-xs font-medium text-ink-muted">Pydantic example</h3>
        <button
          type="button"
          onClick={copy}
          className="ml-auto rounded-lg px-2.5 py-1 text-xs font-medium text-ink btn"
        >
          {copied === "yes" ? "Copied" : copied === "failed" ? "Copy failed" : "Copy"}
        </button>
      </div>
      <pre className="overflow-auto rounded-xl p-3 font-mono text-xs leading-relaxed well">
        {code}
      </pre>
      <p className="text-xs text-ink-muted">
        For reading and copying only; the editor takes JSON. An optional field that is not nullable may be left out
        but never null, which Pydantic cannot say, so it is shown as Optional.
      </p>
    </section>
  );
}
