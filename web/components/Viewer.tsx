"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import { AnalysisPanel } from "@/components/AnalysisPanel";
import { BatchExtractionResult } from "@/components/BatchExtractionResult";
import { ConfigSummary } from "@/components/ConfigPanel";
import { DeleteDialog } from "@/components/DeleteDialog";
import { DocumentActions } from "@/components/DocumentActions";
import { ExtractPanel } from "@/components/ExtractPanel";
import type { EvidenceBox } from "@/components/ExtractResults";
import { Formula, formulaLatex, MathText } from "@/components/Formula";
import { JobJson } from "@/components/JobJson";
import { type Box, PageView, sourceLabel } from "@/components/PageView";
import { SearchPanel } from "@/components/SearchPanel";
import { SplitPane, type SplitPaneHandle } from "@/components/SplitPane";
import { StatusBadge } from "@/components/StatusBadge";
import { TableGrid } from "@/components/TableGrid";
import { ApiError, api, etaLabel, getJobResult, isActive, jobProgress, startParse } from "@/lib/api";
import { badgeStyle } from "@/lib/blockStyles";
import { pageRanges } from "@/lib/passes";
import { saveFile } from "@/lib/saveFile";
import type { Block, BlockType, Cite, DocumentInfo, ParseResponse, SearchHit } from "@/lib/types";
import { restoreAll } from "@/lib/scrollAnchor";
import { useCanDelete } from "@/lib/useCanDelete";
import { useModelServer } from "@/lib/useModelServer";

// Explicit zoom levels, percent of actual size; "fit" fits pages to the source pane's width.
const ZOOMS = [50, 75, 100, 125, 150, 200];

type Tab = "blocks" | "search" | "markdown" | "json";
const TABS: Tab[] = ["blocks", "search", "markdown", "json"];
const FURNITURE = new Set<BlockType>(["Header", "Footer"]);

/** The smallest box around all of them, or null if there are none. */
function union(boxes: Box[]): Box | null {
  if (!boxes.length) return null;
  const left = Math.min(...boxes.map((b) => b.left));
  const top = Math.min(...boxes.map((b) => b.top));
  const right = Math.max(...boxes.map((b) => b.left + b.width));
  const bottom = Math.max(...boxes.map((b) => b.top + b.height));
  return { left, top, width: right - left, height: bottom - top };
}

// Frames after a jump during which the target is kept in place, and what the reader does to take over sooner.
const SETTLE_FRAMES = 10;
const USER_SCROLL = ["wheel", "touchstart", "pointerdown", "keydown"] as const;

/**
 * Scrolls `el` to the middle of its scroller (its nearest [data-scroll-anchor] ancestor), or its top to the top if
 * it is taller than the view. Off-screen block cards are laid out at an estimated height until drawn, so a long
 * smooth scroll, whose end is fixed when it starts, stops short or overshoots as the cards it passes get their real
 * height. A target more than a view away is jumped to instead, and kept in place while the cards around it are
 * drawn over the next frames. Returns a cleanup.
 */
function scrollToBlock(el: Element): (() => void) | undefined {
  const scroller = el.closest<HTMLElement>("[data-scroll-anchor]");
  if (!scroller) return;
  const offset = () => {
    const r = el.getBoundingClientRect();
    const s = scroller.getBoundingClientRect();
    return r.height > s.height ? r.top - s.top : r.top + r.height / 2 - (s.top + s.height / 2);
  };
  const distance = offset();
  if (Math.abs(distance) < scroller.clientHeight) {
    scroller.scrollBy({ top: distance, behavior: "smooth" });
    return;
  }
  scroller.scrollTop += distance;
  let frame = 0;
  let left = SETTLE_FRAMES;
  const stop = () => {
    cancelAnimationFrame(frame);
    for (const type of USER_SCROLL) scroller.removeEventListener(type, stop);
  };
  const settle = () => {
    scroller.scrollTop += offset();
    if (--left > 0) frame = requestAnimationFrame(settle);
    else stop();
  };
  for (const type of USER_SCROLL) scroller.addEventListener(type, stop, { passive: true });
  frame = requestAnimationFrame(settle);
  return stop;
}

/**
 * A document's source pages beside its parse result. `process`: the /process layout, two panels from the start of
 * the parse, with the document's configuration above the result, and the Explore tab only when retrieval is on. A
 * `pinned` result has both while it is the document's latest parse, the one search reads.
 * `extract`: the /extract layout, the pages beside the Extract panel only; the parse runs behind it and its blocks
 * are neither listed nor drawn.
 */
export function Viewer({ id, process = false, extract = false, pinned, highlight = null }: {
  id: string;
  process?: boolean;
  extract?: boolean;
  pinned?: { parseResultId: string; extractionId: string | null };
  /** Blocks (and table cells) to highlight, chosen outside the viewer (a notebook's citation); the first is scrolled to. */
  highlight?: { blocks: Cite[] } | null;
}) {
  const [doc, setDoc] = useState<DocumentInfo | null>(null);
  const [parse, setParse] = useState<ParseResponse | null>(null);
  const parseRef = useRef<ParseResponse | null>(null); // what is shown, for the fetch below
  useEffect(() => {
    parseRef.current = parse;
  }, [parse]);
  // Page images come from the first result of the current job: a preliminary result and the final one that
  // replaces it share the same images, so switching to the final one reloads none.
  const [imageResultId, setImageResultId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [hiddenTypes, setHiddenTypes] = useState<Set<BlockType>>(new Set());
  const [lowOnly, setLowOnly] = useState(false);
  const [tab, setTab] = useState<Tab>("blocks");
  const [chosenHit, setHit] = useState<SearchHit | null>(null);
  const hit = highlight ?? chosenHit;
  const [evidence, setEvidence] = useState<EvidenceBox[] | null>(null); // the Extract panel's selected field
  const [deleting, setDeleting] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [downloadError, setDownloadError] = useState<string | null>(null);
  const router = useRouter();
  const canDelete = useCanDelete();
  const [zoom, setZoom] = useState<number | null>(null); // null: fit to width
  const split = useRef<SplitPaneHandle>(null);

  const [version, setVersion] = useState(0); // bump to refetch
  const pinnedParseId = pinned?.parseResultId;

  useEffect(() => {
    let ignore = false;
    api<DocumentInfo>(`/documents/${id}`)
      .then(async (d) => {
        const done = d.job?.status === "succeeded" || d.job?.status === "partial";
        const current = parseRef.current;
        const active = isActive(d.job?.status);
        const preview = active ? d.job?.preliminary_parse_result_id : null;
        let path: string | null = null;
        if (pinnedParseId) {
          path = `/parse_results/${pinnedParseId}`;
        } else if (preview && current?.parse_result_id !== preview) {
          path = `/parse_results/${preview}`;
        } else if (done && (current?.phase !== "final" || current.job_id !== d.job?.id)) {
          path = `/documents/${id}/parse`;
        } else if ((!current && active) || (d.job?.status === "failed" && current?.phase !== "final")) {
          path = `/documents/${id}/parse`;
        }
        const p = path
          ? await api<ParseResponse>(path).catch((e) => {
              if (e instanceof ApiError && e.status === 409 && !done) return null;
              throw e;
            })
          : null;
        if (ignore) return;
        setDoc(d);
        if (p) {
          setParse(p);
          const same = current?.job_id === p.job_id && pageFrames(current) === pageFrames(p);
          setImageResultId((prev) => (same && prev ? prev : p.parse_result_id));
        }
      })
      .catch((e) => !ignore && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      ignore = true;
    };
  }, [id, pinnedParseId, version]);

  const status = pinnedParseId ? parse?.status : doc?.job?.status;
  const current = !pinnedParseId || (process && !!parse && parse.job_id === doc?.job?.id);
  const server = useModelServer(current && !!doc?.retrieval.enabled);
  const start = () =>
    startParse(id)
      .then(() => setVersion((v) => v + 1))
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  useEffect(() => {
    if (!isActive(status)) return;
    const timer = setTimeout(() => setVersion((v) => v + 1), 1500);
    return () => clearTimeout(timer);
  }, [status, doc]);

  const blocks = useMemo(() => parse?.result.chunks.flatMap((c) => c.blocks) ?? [], [parse]);
  // None in extract mode: no outlines, selection or block keys on the pages.
  const visible = useMemo(
    () => (extract ? [] : blocks.filter((b) => !hiddenTypes.has(b.type) && (!lowOnly || b.confidence === "low"))),
    [blocks, hiddenTypes, lowOnly, extract],
  );
  const typeCounts = useMemo(() => {
    const counts = new Map<BlockType, number>();
    for (const b of blocks) counts.set(b.type, (counts.get(b.type) ?? 0) + 1);
    return [...counts.entries()];
  }, [blocks]);
  const lowCount = blocks.filter((b) => b.confidence === "low").length;

  // Per page, so that a page re-renders only when its own blocks, selection or hover change.
  const visibleByPage = useMemo(() => {
    const byPage = new Map<number, Block[]>();
    for (const b of visible) byPage.set(b.bbox.page, [...(byPage.get(b.bbox.page) ?? []), b]);
    return byPage;
  }, [visible]);
  const pageOf = useMemo(() => new Map(blocks.map((b) => [b.id, b.bbox.page])), [blocks]);

  // Boxes to highlight for the selected search hit, per page: a table row's cells, a table part's rows, or the
  // cited blocks. Page headers and footers are cited too, but are not what the hit is about.
  const highlightsByPage = useMemo(() => {
    const byPage = new Map<number, Box[]>();
    if (extract) {
      for (const e of evidence ?? []) byPage.set(e.page, [...(byPage.get(e.page) ?? []), e.bbox]);
      return byPage;
    }
    if (!hit) return byPage;
    const byId = new Map(blocks.map((b) => [b.id, b]));
    for (const cite of hit.blocks) {
      if (FURNITURE.has(cite.type)) continue;
      let box: Box | null = null;
      if (cite.cells) box = union(cite.cells.flatMap((c) => (c.bbox ? [c.bbox] : [])));
      else if (cite.rows) {
        const [first, last] = cite.rows;
        const cells = byId.get(cite.id)?.cells ?? [];
        box = union(cells.flatMap((c) => (c.bbox && c.row >= first && c.row <= last ? [c.bbox] : [])));
      }
      byPage.set(cite.page, [...(byPage.get(cite.page) ?? []), box ?? cite.bbox]);
    }
    return byPage;
  }, [hit, blocks, extract, evidence]);

  // Bring the hit's first highlight into view once it is drawn.
  const loaded = parse !== null;
  useEffect(() => {
    if (!hit || !loaded) return;
    const frame = requestAnimationFrame(() =>
      document.querySelector("[data-highlight]")?.scrollIntoView({ block: "center", behavior: "smooth" }),
    );
    return () => cancelAnimationFrame(frame);
  }, [hit, loaded]);
  // Likewise for the first box of the Extract panel's selected field.
  useEffect(() => {
    if (!evidence) return;
    const frame = requestAnimationFrame(() =>
      document.querySelector("[data-highlight]")?.scrollIntoView({ block: "center", behavior: "smooth" }),
    );
    return () => cancelAnimationFrame(frame);
  }, [evidence]);
  const selectedPage = selectedId ? pageOf.get(selectedId) : undefined;
  const hoveredPage = hoveredId ? pageOf.get(hoveredId) : undefined;

  // A click on one side brings the block into view on the other, once React has drawn the selection: the selected
  // card shows its full text, and the Blocks tab may only just have opened.
  const [scrollTarget, setScrollTarget] = useState<{ id: string; side: "page" | "list" } | null>(null);
  const select = useCallback((blockId: string, from: "page" | "list") => {
    setSelectedId(blockId);
    setTab("blocks");
    setScrollTarget({ id: blockId, side: from === "page" ? "list" : "page" });
  }, []);
  useLayoutEffect(() => {
    if (!scrollTarget) return;
    const { id: blockId, side } = scrollTarget;
    const el =
      side === "list" ? document.getElementById(`card-${blockId}`) : document.querySelector(`[data-block="${blockId}"]`);
    return el ? scrollToBlock(el) : undefined;
  }, [scrollTarget]);
  const selectFromPage = useCallback((blockId: string) => select(blockId, "page"), [select]);
  const selectFromList = useCallback((blockId: string) => select(blockId, "list"), [select]);


  // A zoom change resizes every page: stay on the same place in the document.
  useLayoutEffect(() => restoreAll(), [zoom]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement || e.target instanceof HTMLTextAreaElement || !visible.length) return;
      if (e.key === "Escape") setSelectedId(null);
      if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      e.preventDefault();
      const i = visible.findIndex((b) => b.id === selectedId);
      const next = e.key === "ArrowDown" ? Math.min(i + 1, visible.length - 1) : Math.max(i - 1, 0);
      const blockId = visible[i === -1 ? 0 : next].id;
      setSelectedId(blockId);
      document.querySelector(`[data-block="${blockId}"]`)?.scrollIntoView({ block: "center", behavior: "smooth" });
      document.getElementById(`card-${blockId}`)?.scrollIntoView({ block: "nearest" });
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [visible, selectedId]);

  if (error) return <p className="p-6 text-sm text-red-300">{error}</p>;
  if (!doc) return <p className="p-6 text-sm text-ink-muted">Loading…</p>;

  const stats = pinned ? null : doc.job?.stats;
  const searchEnabled = current && (!process || doc.retrieval.enabled);
  const tabs = searchEnabled ? TABS : TABS.filter((t) => t !== "search");
  const markdown = parse?.result.chunks.map((c) => c.content).join("\n\n") ?? "";
  // The open tab decides the format: Markdown as Markdown, anything else as JSON.
  const download = async (parsed: ParseResponse) => {
    const name = doc.filename.replace(/\.[^.]+$/, "");
    setDownloadError(null);
    try {
      if (tab === "markdown") saveFile(`${name}.md`, markdown, "text/markdown");
      else saveFile(`${name}.json`, JSON.stringify(await getJobResult(parsed.job_id), null, 2), "application/json");
    } catch (e) {
      setDownloadError(e instanceof Error ? e.message : String(e));
    }
  };
  const jobId = pinned ? parse?.job_id : doc.job?.id;
  const actions = extract
    ? pinned ? [] : [{ label: "View parse", onSelect: () => router.push(`/documents/${doc.id}`) }]
    : [
        ...(parse ? [{ label: "Download", onSelect: () => void download(parse) }] : []),
        // Extract reads the document's latest result, so an older one has no such action.
        ...(current ? [{ label: "Run extract", onSelect: () => router.push(`/extract?document=${encodeURIComponent(doc.id)}`) }] : []),
        ...(jobId ? [{ label: "Analysis", onSelect: () => setAnalyzing(true) }] : []),
      ];
  const onDelete = canDelete && (!pinned || process) ? () => setDeleting(true) : undefined;
  // Job status: above both panels in the document viewer, in the right panel in the process layout.
  const notice = (
    <>
      {isActive(status) && parse?.phase === "preliminary" ? (
        <div className="flex shrink-0 items-center gap-2 border-b border-sky-400/30 bg-sky-400/15 px-4 py-2 text-sm text-sky-300">
          <span className="size-1.5 animate-pulse rounded-full bg-sky-500" />
          {doc.job?.preliminary_parse_result_id
            ? "The base parse is ready. VLM enhancement is in progress."
            : "Text is ready. Table structure is still processing."}
          {doc.job?.eta_s != null && ` Final result in ${etaLabel(doc.job.eta_s)}.`}
        </div>
      ) : (
        isActive(status) && (
          <div className="m-6 rounded-2xl bg-panel p-6 text-sm text-ink-muted neu-raised">
            {jobProgress(doc.job)}
            {status === "running" && (doc.job?.attempts ?? 1) > 1 ? ` (attempt ${doc.job?.attempts})` : ""}. This page
            updates automatically.
          </div>
        )
      )}
      {server?.state === "starting" && (
        <div className="flex shrink-0 items-center gap-2 border-b border-sky-400/30 bg-sky-400/15 px-4 py-2 text-sm text-sky-300">
          <span className="size-1.5 animate-pulse rounded-full bg-sky-500" />
          Starting the search server ({etaLabel(server.eta_s)}). Indexing and search begin once it is ready.
        </div>
      )}
      {server?.state === "failed" && (
        <div className="shrink-0 border-b border-amber-400/30 bg-amber-400/15 px-4 py-2 text-sm text-amber-200">
          The search server could not start: {server.error} It is tried again while indexing or search needs it.
        </div>
      )}
      {!doc.job && (
        <div className="m-6 flex items-center justify-between gap-4 rounded-2xl bg-panel p-6 text-sm text-ink-muted neu-raised">
          <span>Uploaded, not processed yet.</span>
          <button type="button" onClick={start} className="rounded-xl px-3 py-1.5 font-medium neu-btn-primary">
            Start parse
          </button>
        </div>
      )}
      {status === "failed" && doc.job?.error && (
        <div className="m-6 flex items-start justify-between gap-4 rounded-2xl border border-red-400/30 bg-red-400/15 p-6 text-sm text-red-300">
          <div>
            <p className="font-medium">Parsing failed</p>
            <p className="mt-1">
              <span className="font-mono">{doc.job.error.code}</span>: {doc.job.error.message}
            </p>
          </div>
          <button type="button" onClick={start} className="shrink-0 rounded-xl border border-red-400/40 bg-well/50 px-3 py-1.5 font-medium hover:bg-red-400/25">
            Retry
          </button>
        </div>
      )}
    </>
  );
  return (
    <div className="flex h-full flex-col">
      <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 border-b border-edge px-4 py-2.5">
        {!pinned && <Link href="/" className="text-sm text-ink-muted hover:text-ink">
          ← Documents
        </Link>}
        <h1 className="font-semibold">{doc.filename}</h1>
        {!extract && <StatusBadge status={status ?? "uploaded"} />}
        {parse && !extract && (
          <span className="text-xs text-ink-muted">{parse.processing?.mode === "vision" ? "Vision" : "Fast"} parse</span>
        )}
        {stats && !extract && (
          <span className="text-xs text-ink-muted">
            {stats.pages} pages · {stats.reused_from ? "same file as an earlier upload, result reused" : `${stats.duration_s.toFixed(1)} s`} · {stats.blocks} blocks
            {stats.low_confidence_blocks > 0 && ` · ${stats.low_confidence_blocks} low confidence`}
          </span>
        )}
        {(actions.length > 0 || onDelete) && (
          <span className="ml-auto">
            <DocumentActions label={doc.filename} actions={actions} onDelete={onDelete} />
          </span>
        )}
      </div>
      {deleting && <DeleteDialog doc={doc} onClose={() => setDeleting(false)} />}
      <div className="relative flex min-h-0 flex-1">
      <div className="flex min-w-0 flex-1 flex-col">
      {downloadError && (
        <p role="alert" className="shrink-0 border-b border-red-400/30 bg-red-400/15 px-4 py-2 text-sm text-red-300">
          The download failed: {downloadError}
        </p>
      )}

      {!process && !extract && notice}
      {parse?.status === "partial" && <PartialNotice parse={parse} />}

      {(parse || process || extract) && (
        <SplitPane
          ref={split}
          source={
            !parse ? (
              <div className="grid min-h-0 flex-1 place-items-center bg-well p-6 text-center text-sm text-ink-muted">
                <div>
                  <p className="font-medium text-ink">{doc.filename}</p>
                  <p className="mt-1">Its pages appear here once parsed.</p>
                </div>
              </div>
            ) : (
            <>
              <div className="flex shrink-0 items-center gap-3 border-b border-edge px-3 py-1.5 text-xs text-ink-muted">
                <label className="flex items-center gap-1.5">
                  Zoom
                  <select
                    value={zoom ?? "fit"}
                    onChange={(e) => setZoom(e.target.value === "fit" ? null : Number(e.target.value))}
                    className="rounded-lg px-1.5 py-0.5 text-xs neu-inset"
                  >
                    <option value="fit">Fit width</option>
                    {ZOOMS.map((z) => (
                      <option key={z} value={z}>
                        {z}%
                      </option>
                    ))}
                  </select>
                </label>
                <button
                  type="button"
                  onClick={() => split.current?.reset()}
                  className="ml-auto rounded-lg px-2 py-0.5 text-ink-muted neu-btn"
                >
                  Reset split
                </button>
              </div>
              <div data-scroll-anchor className="relative [overflow-anchor:none] min-h-0 flex-1 overflow-auto bg-well px-6 pt-6">
                {parse.pages.map((p, i, all) => (
                  <PageView
                    key={p.page}
                    resultId={imageResultId ?? parse.parse_result_id}
                    page={p}
                    source={sourceLabel(p, all[i - 1], all[i + 1])}
                    blocks={visibleByPage.get(p.page) ?? NO_BLOCKS}
                    zoom={zoom}
                    selectedId={selectedPage === p.page ? selectedId : null}
                    hoveredId={hoveredPage === p.page ? hoveredId : null}
                    highlights={highlightsByPage.get(p.page) ?? NO_BOXES}
                    onHover={setHoveredId}
                    onSelect={selectFromPage}
                    details={!extract}
                  />
                ))}
              </div>
            </>
            )
          }
          output={
            <div className="relative flex min-h-0 flex-1 flex-col">
            {process && current && <ConfigSummary value={doc.retrieval} />}
            {process && current && notice}
            {extract && !pinned && <ParseStatus doc={doc} onStart={start} />}
            {extract && pinned?.extractionId ? (
              <BatchExtractionResult id={pinned.extractionId} parseResultId={pinned.parseResultId} onEvidence={setEvidence} />
            ) : extract ? (
              <ExtractPanel key={doc.id} doc={doc} parseResultId={parse?.parse_result_id ?? null} onEvidence={setEvidence} />
            ) : (
              parse && (
            <>
            <div className="flex shrink-0 gap-1 border-b border-edge p-2">
              {tabs.map((t) => (
                <button
                  key={t}
                  onClick={() => setTab(t)}
                  title={t === "json" ? "JSON" : undefined}
                  aria-label={t === "json" ? "JSON" : undefined}
                  className={`rounded-xl px-3 py-1.5 text-sm capitalize ${
                    tab === t ? "font-medium text-accent neu-pressed" : "text-ink-muted hover:text-ink"
                  }`}
                >
                  {t === "blocks" ? `Blocks (${visible.length})` : t === "search" ? "Explore" : t === "json" ? "{ }" : t}
                </button>
              ))}
            </div>

            {tab === "blocks" && (
              <>
                <div className="flex shrink-0 flex-wrap gap-1.5 border-b border-edge p-3">
                  {typeCounts.map(([type, count]) => (
                    <button
                      key={type}
                      onClick={() =>
                        setHiddenTypes((h) => {
                          const next = new Set(h);
                          if (next.has(type)) next.delete(type);
                          else next.add(type);
                          return next;
                        })
                      }
                      className={`rounded-full px-2 py-0.5 text-xs ${
                        hiddenTypes.has(type) ? "bg-shade text-ink-muted line-through" : ""
                      }`}
                      style={hiddenTypes.has(type) ? undefined : badgeStyle(type)}
                    >
                      {type} {count}
                    </button>
                  ))}
                  <button
                    onClick={() => setLowOnly((v) => !v)}
                    disabled={lowCount === 0}
                    className={`rounded-full px-2 py-0.5 text-xs ring-1 disabled:opacity-40 ${
                      lowOnly ? "bg-red-600 text-white ring-red-400" : "text-red-300 ring-red-400/30"
                    }`}
                  >
                    Low confidence only ({lowCount})
                  </button>
                </div>
                {/* The browser's own scroll anchoring stays on here: off-screen cards are skipped with an estimated
                    height (below), and it keeps the view still when their real height comes in. */}
                <ol data-scroll-anchor className="relative min-h-0 flex-1 space-y-2.5 overflow-auto p-3">
                  {visible.map((b) => (
                    <BlockCard
                      key={`${parse?.parse_result_id}-${b.id}`}
                      block={b}
                      selected={b.id === selectedId}
                      hovered={b.id === hoveredId}
                      onHover={setHoveredId}
                      onSelect={selectFromList}
                    />
                  ))}
                  {visible.length === 0 && <li className="text-sm text-ink-muted">No blocks match the filters.</li>}
                </ol>
              </>
            )}
            {/* Kept mounted while hidden, so the query and its hits survive a look at the other tabs. */}
            {tabs.includes("search") && (
              <div className={tab === "search" ? "flex min-h-0 flex-1 flex-col" : "hidden"}>
                <SearchPanel doc={doc} selected={chosenHit} onSelect={setHit} />
              </div>
            )}
            {tab === "markdown" && (
              <pre data-scroll-anchor className="relative [overflow-anchor:none] min-h-0 flex-1 overflow-auto whitespace-pre-wrap p-4 font-mono text-xs leading-relaxed wrap-anywhere">
                {markdown}
              </pre>
            )}
            {tab === "json" && <JobJson jobId={parse.job_id} parseResultId={parse.parse_result_id} />}
            </>
              )
            )}
            </div>
          }
        />
      )}
      </div>
      {analyzing && jobId && <AnalysisPanel doc={doc} jobId={jobId} parse={parse} onClose={() => setAnalyzing(false)} />}
      </div>
    </div>
  );
}

/** Extract mode's one line about the parse running behind the panel. */
function ParseStatus({ doc, onStart }: { doc: DocumentInfo; onStart: () => void }) {
  const status = doc.job?.status;
  const failed = status === "failed";
  if (!doc.job || failed) {
    return (
      <div
        className={`flex shrink-0 items-center justify-between gap-3 border-b px-4 py-2 text-sm ${
          failed ? "border-red-400/30 bg-red-400/15 text-red-300" : "border-edge text-ink"
        }`}
      >
        <span>
          {failed
            ? `Reading the document failed${doc.job?.error ? `: ${doc.job.error.message}` : "."}`
            : "The document has not been read yet."}
        </span>
        <button type="button" onClick={onStart} className={`shrink-0 rounded-xl px-2.5 py-1 font-medium ${
            failed ? "border border-red-400/40 bg-well/50 hover:bg-red-400/25" : "neu-btn"
          }`}
        >
          {failed ? "Retry" : "Start"}
        </button>
      </div>
    );
  }
  if (!isActive(status)) return null;
  return (
    <div className="flex shrink-0 items-center gap-2 border-b border-sky-400/30 bg-sky-400/15 px-4 py-2 text-sm text-sky-300">
      <span className="size-1.5 animate-pulse rounded-full bg-sky-500" />
      Reading the document…
    </div>
  );
}

const NO_BLOCKS: Block[] = [];
const NO_BOXES: Box[] = [];

/** The frames a result's page images are drawn in: equal frames within a job mean the same images. */
const pageFrames = (p: ParseResponse) =>
  JSON.stringify(p.pages.map(({ page, width, height, rotation }) => [page, width, height, rotation]));

const BlockCard = memo(function BlockCard({
  block,
  selected,
  hovered,
  onHover,
  onSelect,
}: {
  block: Block;
  selected: boolean;
  hovered: boolean;
  onHover: (id: string | null) => void;
  onSelect: (id: string) => void;
}) {
  const score = block.granular_confidence.parse_confidence;
  const heading = block.type === "Title" || block.type === "Section Header";
  const furniture = block.type === "Header" || block.type === "Footer";
  const latex = formulaLatex(block.content);
  const reread = block.vlm && block.vlm.scope !== "figure" ? block.vlm : null;
  return (
    <li
      id={`card-${block.id}`}
      onMouseEnter={() => onHover(block.id)}
      onMouseLeave={() => onHover(null)}
      onClick={() => onSelect(block.id)}
      // Off-screen cards skip layout (a long document has thousands): resizing the pane stays cheap.
      className={`cursor-pointer rounded-xl p-2.5 text-sm transition [contain-intrinsic-size:auto_120px] [content-visibility:auto] ${
        selected ? "ring-2 ring-accent neu-pressed" : hovered ? "neu-raised" : "neu-raised-sm"
      }`}
    >
      <div className="mb-1.5 flex items-center gap-2 text-xs">
        <span className="rounded px-1.5 py-0.5 font-medium" style={badgeStyle(block.type)}>
          {block.type}
          {block.level ? ` · H${block.level}` : ""}
        </span>
        <span className="font-mono text-ink-muted">{block.id}</span>
        {block.table_format && (
          <span
            className="rounded bg-shade px-1.5 py-0.5 text-ink-muted"
            title={
              block.table_format === "markdown"
                ? "Content is a Markdown table: 30 cells or fewer and 4 merged cells or fewer"
                : "Content is an HTML table: more than 30 cells or more than 4 merged cells (spans kept)"
            }
          >
            {block.table_format === "markdown" ? "Markdown" : "HTML"}
          </span>
        )}
        {latex && (
          <span
            className="rounded bg-shade px-1.5 py-0.5 text-ink-muted"
            title="A display formula, read into LaTeX by the formula model; content is $$LaTeX$$"
          >
            LaTeX
          </span>
        )}
        {reread && <span className="rounded bg-accent/15 px-1.5 py-0.5 text-accent">Read by VLM</span>}
        <span
          className={`ml-auto rounded px-1.5 py-0.5 tabular-nums ${
            block.confidence === "low" ? "bg-red-400/15 text-red-300" : "bg-emerald-400/15 text-emerald-300"
          }`}
          title="parse_confidence"
        >
          {block.confidence} {score !== null ? score.toFixed(2) : ""}
        </span>
      </div>
      {block.type === "Table" && !block.cells && (
        <p className="mb-1 text-xs text-sky-300">Table structure still processing; its text so far:</p>
      )}
      {block.cells ? (
        <TableGrid cells={block.cells} />
      ) : latex ? (
        <Formula latex={latex} />
      ) : (
        <p
          className={`leading-snug ${heading ? "text-ink" : furniture ? "text-ink-muted" : "text-ink"} ${selected ? "" : "line-clamp-4"}`}
          title={block.font_size ? `~${block.font_size} pt in the source` : undefined}
        >
          {block.content ? <MathText text={block.content} /> : <span className="text-ink-muted">(no text)</span>}
        </p>
      )}
      {reread && (
        <details className="mt-2 text-ink-muted">
          <summary className="cursor-pointer text-xs">Original reading</summary>
          <div className="mt-1 whitespace-pre-wrap break-words"><MathText text={reread.before} /></div>
        </details>
      )}
    </li>
  );
});

/** A conversion pass (errors[].stage), as the partial-result notice names it. */
const PASS_NAMES: Record<ParseResponse["errors"][number]["stage"], string> = {
  primary: "primary",
  tables: "tables",
  ocr_fallback: "OCR fallback",
  vlm: "VLM enhancement",
};

function PartialNotice({ parse }: { parse: ParseResponse }) {
  const unfinished = parse.pages.filter((p) => p.error).map((p) => p.page);
  return (
    <div className="mx-6 mt-4 max-h-1/3 shrink-0 overflow-y-auto rounded-xl border border-amber-400/30 bg-amber-400/15 px-4 py-3 text-sm text-amber-200">
      <p className="font-medium">
        {unfinished.length} of {parse.pages.length} pages did not finish: {pageRanges(unfinished)}. Content from the
        other pages is shown.
      </p>
      {parse.errors.map((e, i) => (
        <p key={i} className="mt-1">
          <span className="font-mono">{e.code}</span> in the {PASS_NAMES[e.stage]} pass
          over pages {e.pages[0]}–{e.pages[1]}: {e.message}
        </p>
      ))}
    </div>
  );
}
