"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import { AlignedRows, isAligned } from "@/components/AlignedRows";
import { AnalysisPanel } from "@/components/AnalysisPanel";
import { BatchExtractionResult } from "@/components/BatchExtractionResult";
import { ParseSettings } from "@/components/ConfigPanel";
import { DeleteDialog } from "@/components/DeleteDialog";
import { DocumentActions } from "@/components/DocumentActions";
import { DocumentPages } from "@/components/DocumentPages";
import { ExtractPanel } from "@/components/ExtractPanel";
import type { EvidenceBox } from "@/components/ExtractResults";
import { FEATURES } from "@/components/features";
import { Formula, formulaLatex, MathText } from "@/components/Formula";
import { JobJson } from "@/components/JobJson";
import { MarkdownPreview } from "@/components/MarkdownPreview";
import { type Box, PageView, sourceLabel } from "@/components/PageView";
import { MODE_LABELS } from "@/components/ParseModeField";
import { type RunTab, RunTabs } from "@/components/RunTabs";
import { SearchPanel } from "@/components/SearchPanel";
import { SplitPane } from "@/components/SplitPane";
import { SplitRun } from "@/components/SplitRun";
import { type Spot, SheetPages } from "@/components/SheetPages";
import { isSheetTable, type SheetRow, SpreadsheetView } from "@/components/SpreadsheetView";
import { StatusBadge } from "@/components/StatusBadge";
import { TableGrid } from "@/components/TableGrid";
import { ApiError, api, etaLabel, getJobResult, isActive, jobProgress, parseWithMode, saveExcel, startParse } from "@/lib/api";
import { badgeStyle } from "@/lib/blockStyles";
import { pageRanges } from "@/lib/passes";
import { saveFile } from "@/lib/saveFile";
import type { Block, BlockType, Cite, DocumentInfo, ParseResponse, SearchHit, TableCell } from "@/lib/types";
import { useCanDelete } from "@/lib/useCanDelete";
import { useCanSplit } from "@/lib/useCanSplit";
import { useModelServer } from "@/lib/useModelServer";

/** The views of a parse result. */
type Tab = "blocks" | "markdown" | "spreadsheet" | "json";
const TABS: Tab[] = ["blocks", "markdown", "spreadsheet", "json"];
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
 * it is taller than the view or `toTop`. Off-screen block cards are laid out at an estimated height until drawn, so a long
 * smooth scroll, whose end is fixed when it starts, stops short or overshoots as the cards it passes get their real
 * height. A target more than a view away is jumped to instead, and kept in place while the cards around it are
 * drawn over the next frames. Returns a cleanup.
 */
function scrollToBlock(el: Element, toTop = false): (() => void) | undefined {
  const scroller = el.closest<HTMLElement>("[data-scroll-anchor]");
  if (!scroller) return;
  const offset = () => {
    const r = el.getBoundingClientRect();
    const s = scroller.getBoundingClientRect();
    return toTop || r.height > s.height ? r.top - s.top : r.top + r.height / 2 - (s.top + s.height / 2);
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
 * A document's source pages beside its parse, in tabs: the configuration it ran with, the result, and Explore when
 * retrieval is on. Only the result where it is part of another page (a notebook's citation). `process`: the /parse
 * layout, two panels from the start of the parse. A `pinned` result has its retrieval settings and Explore while it is
 * the document's latest parse, the one search reads.
 * `extract`: the /extract layout, the pages beside the Extract panel only; the parse runs behind it and its blocks
 * are neither listed nor drawn.
 * `split`: the /split layout, the same with the document's split in place of the Extract panel.
 */
export function Viewer({ id, process = false, extract = false, split: splitting = false, run, pinned, standalone = !pinned, highlight = null }: {
  id: string;
  process?: boolean;
  extract?: boolean;
  split?: boolean;
  /** The extraction or split to open; without it, the document's newest. */
  run?: string;
  pinned?: { parseResultId: string; extractionId: string | null };
  /** A page of its own, with a way back and Delete. A pinned result is otherwise part of another page. */
  standalone?: boolean;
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
  const [pane, setPane] = useState<RunTab>("results");
  const [chosenTab, setTab] = useState<Tab>("blocks");
  const [chosenSpot, setSpot] = useState<Spot | null>(null); // cells chosen in the spreadsheet
  const [chosenHit, setHit] = useState<SearchHit | null>(null);
  const hit = highlight ?? chosenHit;
  const [evidence, setEvidence] = useState<EvidenceBox[] | null>(null); // the Extract panel's selected field
  const [deleting, setDeleting] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [downloadError, setDownloadError] = useState<string | null>(null);
  const router = useRouter();
  const canDelete = useCanDelete();
  const canSplit = useCanSplit();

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
  const scan = doc?.job?.error?.code === "no_text"; // fast mode cannot read it, however often it tries
  const start = () =>
    (scan ? parseWithMode(id, "standard") : startParse(id))
      .then(() => setVersion((v) => v + 1))
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  useEffect(() => {
    if (!isActive(status)) return;
    const timer = setTimeout(() => setVersion((v) => v + 1), 1500);
    return () => clearTimeout(timer);
  }, [status, doc]);

  const blocks = useMemo(() => parse?.result.chunks.flatMap((c) => c.blocks) ?? [], [parse]);
  // None in extract and split mode: no outlines, selection or block keys on the pages.
  const plain = extract || splitting;
  const feature = extract ? "extract" : splitting ? "split" : "parse";
  const visible = useMemo(
    () => (plain ? [] : blocks.filter((b) => !hiddenTypes.has(b.type) && (!lowOnly || b.confidence === "low"))),
    [blocks, hiddenTypes, lowOnly, plain],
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
  // A result without a table has no Spreadsheet tab, which may be open when a new parse replaces the one that had.
  const sheetTables = useMemo(() => new Set(blocks.filter(isSheetTable).map((b) => b.id)), [blocks]);
  const tab = chosenTab === "spreadsheet" && !sheetTables.size ? "blocks" : chosenTab;
  const isSheets = !!parse?.pages.some((p) => p.sheet); // a spreadsheet: the left side shows its cells, not pictures
  const spot = isSheets || tab === "spreadsheet" ? chosenSpot : null;
  const pageOf = useMemo(() => new Map(blocks.map((b) => [b.id, b.bbox.page])), [blocks]);

  // Boxes to highlight for the selected search hit, per page: a table row's cells, a table part's rows, or the
  // cited blocks. Page headers and footers are cited too, but are not what the hit is about.
  const highlightsByPage = useMemo(() => {
    const byPage = new Map<number, Box[]>();
    if (extract) {
      for (const e of evidence ?? []) byPage.set(e.page, [...(byPage.get(e.page) ?? []), e.bbox]);
      return byPage;
    }
    if (spot) return spot.box ? byPage.set(spot.page, [spot.box]) : byPage;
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
  }, [hit, blocks, extract, evidence, spot]);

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
  const selectRow = useCallback((row: SheetRow) => {
    setSelectedId(row.blockId);
    setSpot({ blockId: row.blockId, page: row.page, box: union(row.cells.flatMap((c) => (c.bbox ? [c.bbox] : []))) });
  }, []);
  const selectCell = useCallback((block: Block, cell: TableCell) => {
    setSelectedId(block.id);
    setSpot({ blockId: block.id, page: block.bbox.page, box: cell.bbox });
  }, []);
  useEffect(() => {
    if (!spot) return;
    const frame = requestAnimationFrame(() =>
      (document.querySelector("[data-highlight]") ?? document.querySelector(`[data-block="${spot.blockId}"]`))
        ?.scrollIntoView({ block: "center", behavior: "smooth" }),
    );
    return () => cancelAnimationFrame(frame);
  }, [spot]);
  const chooseHit = useCallback((next: SearchHit | null) => {
    setHit(next);
    setSpot(null);
  }, []);
  const selectedPage = selectedId ? pageOf.get(selectedId) : undefined;
  const hoveredPage = hoveredId ? pageOf.get(hoveredId) : undefined;

  // A click on one side brings the block into view on the other, once React has drawn the selection: the selected
  // card shows its full text, and the Blocks tab may only just have opened. The Markdown tab has the same ids.
  const [scrollTarget, setScrollTarget] = useState<{ id: string; side: "page" | "list"; cell: boolean } | null>(null);
  const select = useCallback((blockId: string, from: "page" | "list", cell = false) => {
    setSelectedId(blockId);
    setPane("results");
    setSpot(null);
    setTab((open) => (open === "json" || (open === "spreadsheet" && !sheetTables.has(blockId)) ? "blocks" : open));
    setScrollTarget({ id: blockId, side: from === "page" ? "list" : "page", cell });
  }, [sheetTables]);
  useLayoutEffect(() => {
    if (!scrollTarget) return;
    const { id: blockId, side, cell } = scrollTarget;
    const el =
      side === "list" ? (cell && document.querySelector(`#card-${blockId} [data-mark], tr[data-mark]`)) || document.getElementById(`card-${blockId}`) : document.querySelector(`[data-block="${blockId}"]`);
    return el ? scrollToBlock(el) : undefined;
  }, [scrollTarget]);
  /** A cell on the left: its block opens on the right, at the cell. */
  const selectSpot = useCallback((chosen: Spot) => {
    if (chosen.blockId) select(chosen.blockId, "page", true);
    else setSelectedId(null);
    setSpot(chosen);
  }, [select]);
  const selectFromPage = useCallback((blockId: string) => select(blockId, "page"), [select]);
  const selectFromList = useCallback((blockId: string) => select(blockId, "list"), [select]);
  const showPage = useCallback((page: number) => {
    const el = document.getElementById(`page-${page}`);
    if (el) scrollToBlock(el);
  }, []);
  /** A page was chosen in the page list or the toolbar: the results go to its first block. */
  const showResultsOf = useCallback((page: number) => {
    for (const b of blocks) {
      const el = b.bbox.page === page && document.getElementById(`card-${b.id}`);
      if (el) return void scrollToBlock(el, true);
    }
  }, [blocks]);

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
  const markdown = parse?.result.chunks.map((c) => c.content).join("\n\n") ?? "";
  // The open tab decides the format: Markdown as Markdown, the spreadsheet as an Excel file, anything else as JSON.
  const download = async (parsed: ParseResponse) => {
    const name = doc.filename.replace(/\.[^.]+$/, "");
    setDownloadError(null);
    try {
      if (tab === "markdown") saveFile(`${name}.md`, markdown, "text/markdown");
      else if (tab === "spreadsheet") await saveExcel("parse_results", parsed.parse_result_id);
      else saveFile(`${name}.json`, JSON.stringify(await getJobResult(parsed.job_id), null, 2), "application/json");
    } catch (e) {
      setDownloadError(e instanceof Error ? e.message : String(e));
    }
  };
  const jobId = pinned ? parse?.job_id : doc.job?.id;
  const actions = plain
    ? pinned ? [] : [{ label: "View parse", onSelect: () => router.push(`/documents/${doc.id}`) }]
    : [
        ...(parse ? [{ label: "Download", onSelect: () => void download(parse) }] : []),
        // Extract and Split read the document's latest result, so an older one has no such actions.
        ...(current ? [{ label: "Run extract", onSelect: () => router.push(`/extract?document=${encodeURIComponent(doc.id)}`) }] : []),
        ...(current && canSplit && !isSheets ? [{ label: "Run split", onSelect: () => router.push(`/split?document=${encodeURIComponent(doc.id)}`) }] : []),
        ...(jobId ? [{ label: "Analysis", onSelect: () => setAnalyzing(true) }] : []),
      ];
  const onDelete = canDelete && (standalone || process) ? () => setDeleting(true) : undefined;
  // Job status: above both panels in the document viewer, in the right panel in the process layout.
  const notice = (
    <>
      {isActive(status) && parse?.phase === "preliminary" ? (
        <div className="flex shrink-0 items-center gap-2 border-b border-edge bg-shade px-4 py-2 text-sm text-ink">
          <span className="size-1.5 animate-pulse rounded-full bg-ink" />
          {doc.job?.preliminary_parse_result_id
            ? "The base parse is ready. VLM enhancement is in progress."
            : "Text is ready. Table structure is still processing."}
          {doc.job?.eta_s != null && ` Final result in ${etaLabel(doc.job.eta_s)}.`}
        </div>
      ) : (
        isActive(status) && (
          <div className="m-6 rounded-2xl bg-panel p-6 text-sm text-ink-muted edged">
            {jobProgress(doc.job)}
            {status === "running" && (doc.job?.attempts ?? 1) > 1 ? ` (attempt ${doc.job?.attempts})` : ""}. This page
            updates automatically.
          </div>
        )
      )}
      {server?.state === "starting" && (
        <div className="flex shrink-0 items-center gap-2 border-b border-edge bg-shade px-4 py-2 text-sm text-ink">
          <span className="size-1.5 animate-pulse rounded-full bg-ink" />
          Starting the search server ({etaLabel(server.eta_s)}). Indexing and search begin once it is ready.
        </div>
      )}
      {server?.state === "failed" && (
        <div className="shrink-0 border-b border-warn/30 bg-warn/15 px-4 py-2 text-sm text-warn">
          The search server could not start: {server.error} It is tried again while indexing or search needs it.
        </div>
      )}
      {!doc.job && (
        <div className="m-6 flex items-center justify-between gap-4 rounded-2xl bg-panel p-6 text-sm text-ink-muted edged">
          <span>Uploaded, not processed yet.</span>
          <button type="button" onClick={start} className="rounded-xl px-3 py-1.5 font-medium btn-primary">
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
            {scan ? "Parse in Standard mode" : "Retry"}
          </button>
        </div>
      )}
    </>
  );
  const mode = parse ? (parse.processing?.mode ?? "standard") : doc.parsing.mode;
  const latest = !pinnedParseId || parse?.job_id === doc.job?.id; // the parse that the document's settings are of
  const result = parse && (
    <>
    <div className="flex shrink-0 gap-1 border-b border-edge px-2 pt-1">
      {TABS.filter((t) => t !== "spreadsheet" || sheetTables.size > 0).map((t) => (
        <button
          key={t}
          onClick={() => setTab(t)}
          title={t === "json" ? "JSON" : undefined}
          aria-label={t === "json" ? "JSON" : undefined}
          className={`border-b-2 px-3 py-1.5 text-sm capitalize ${
            tab === t ? "border-accent font-medium text-accent" : "border-transparent text-ink-muted hover:text-ink"
          }`}
        >
          {t === "blocks" ? `Blocks (${visible.length})` : t === "json" ? "{ }" : t}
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
              lowOnly ? "bg-accent/15 text-accent ring-accent" : "text-warn ring-warn/30"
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
              marks={highlightsByPage.get(b.bbox.page) ?? NO_BOXES}
              selected={b.id === selectedId}
              hovered={b.id === hoveredId}
              onHover={setHoveredId}
              onSelect={selectFromList}
              onCell={isSheets ? selectCell : undefined}
            />
          ))}
          {visible.length === 0 && <li className="text-sm text-ink-muted">No blocks match the filters.</li>}
        </ol>
      </>
    )}
    {tab === "markdown" && (
      <MarkdownPreview key={parse.parse_result_id} blocks={blocks} marks={highlightsByPage} selectedId={selectedId} hoveredId={hoveredId}
        onHover={setHoveredId} onSelect={selectFromList} onCell={isSheets ? selectCell : undefined} />
    )}
    {tab === "spreadsheet" && (
      <SpreadsheetView key={parse.parse_result_id} resultId={parse.parse_result_id} marks={highlightsByPage} selectedId={selectedId} onRow={selectRow} />
    )}
    {tab === "json" && <JobJson jobId={parse.job_id} parseResultId={parse.parse_result_id} />}
    </>
  );
  return (
    <div className="flex h-full flex-col">
      <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 border-b border-edge px-4 py-2.5">
        {standalone && <Link href={`/${feature}`} className="text-sm text-ink-muted hover:text-ink">
          ← {FEATURES[feature].label}
        </Link>}
        <h1 className="font-semibold">{doc.filename}</h1>
        {!plain && <StatusBadge status={status ?? "uploaded"} />}
        {parse && !plain && (
          <span className="text-xs text-ink-muted">{MODE_LABELS[mode]} parse</span>
        )}
        {stats && !plain && (
          <span className="text-xs text-ink-muted">
            {isSheets ? `${stats.pages} sheet${stats.pages === 1 ? "" : "s"}` : `${stats.pages} pages`} · {stats.reused_from ? "same file as an earlier upload, result reused" : `${stats.duration_s.toFixed(1)} s`} · {stats.blocks} blocks
            {stats.low_confidence_blocks > 0 && ` · ${stats.low_confidence_blocks} low confidence`}
          </span>
        )}
        {(actions.length > 0 || onDelete) && (
          <span className="ml-auto">
            <DocumentActions label={doc.filename} actions={actions} onDelete={onDelete} />
          </span>
        )}
      </div>
      {deleting && <DeleteDialog doc={doc} returnTo={`/${feature}/history`} onClose={() => setDeleting(false)} />}
      <div className="relative flex min-h-0 flex-1">
      <div className="flex min-w-0 flex-1 flex-col">
      {downloadError && (
        <p role="alert" className="shrink-0 border-b border-red-400/30 bg-red-400/15 px-4 py-2 text-sm text-red-300">
          The download failed: {downloadError}
        </p>
      )}

      {!process && !plain && notice}
      {parse?.status === "partial" && <PartialNotice parse={parse} />}

      {(parse || process || plain) && (
        <SplitPane
          source={
            !parse ? (
              <div className="grid min-h-0 flex-1 place-items-center bg-well p-6 text-center text-sm text-ink-muted">
                <div>
                  <p className="font-medium text-ink">{doc.filename}</p>
                  <p className="mt-1">Its pages appear here once parsed.</p>
                </div>
              </div>
            ) : isSheets ? (
              <SheetPages
                key={parse.parse_result_id}
                pages={parse.pages}
                blocks={blocks}
                selected={blocks.find((b) => b.id === selectedId) ?? null}
                hiddenSheets={parse.processing?.hidden_sheets ?? 0}
                highlights={highlightsByPage}
                onOpen={showResultsOf}
                onPick={plain ? undefined : selectSpot}
              />
            ) : (
            <DocumentPages
              resultId={imageResultId ?? parse.parse_result_id}
              pages={parse.pages}
              onOpen={showResultsOf}
              onDownload={plain ? undefined : () => void download(parse)}
            >
              {(p, i) => (
                <PageView
                  resultId={imageResultId ?? parse.parse_result_id}
                  page={p}
                  source={sourceLabel(p, parse.pages[i - 1], parse.pages[i + 1])}
                  blocks={visibleByPage.get(p.page) ?? NO_BLOCKS}
                  selectedId={selectedPage === p.page ? selectedId : null}
                  hoveredId={hoveredPage === p.page ? hoveredId : null}
                  highlights={highlightsByPage.get(p.page) ?? NO_BOXES}
                  onHover={setHoveredId}
                  onSelect={selectFromPage}
                  details={!plain}
                />
              )}
            </DocumentPages>
            )
          }
          output={
            <div className="relative flex min-h-0 flex-1 flex-col">
            {extract && !pinned && <ParseStatus doc={doc} onStart={start} />}
            {/* A parse that is running is part of the split's own wait. */}
            {splitting && !isActive(status) && <ParseStatus doc={doc} onStart={start} />}
            {extract && pinned?.extractionId ? (
              <BatchExtractionResult id={pinned.extractionId} parseResultId={pinned.parseResultId} mode={mode} spreadsheet={parse?.processing?.spreadsheet} onEvidence={setEvidence} />
            ) : extract ? (
              <ExtractPanel key={doc.id} doc={doc} runId={run} parseResultId={parse?.parse_result_id ?? null} onEvidence={setEvidence} />
            ) : splitting ? (
              <SplitRun key={doc.id} doc={doc} runId={run} onPage={showPage} />
            ) : !process && !standalone ? (
              result
            ) : (
              <RunTabs
                tab={pane}
                onTab={setPane}
                configuration={<ParseSettings mode={mode} spreadsheet={parse?.processing?.spreadsheet} retrieval={latest ? doc.retrieval : null} />}
                results={<>{process && current && notice}{result}</>}
                explore={parse && current && doc.retrieval.enabled && <SearchPanel doc={doc} selected={chosenHit} onSelect={chooseHit} />}
              />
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
            failed ? "border border-red-400/40 bg-well/50 hover:bg-red-400/25" : "btn"
          }`}
        >
          {doc.job?.error?.code === "no_text" ? "Parse in Standard mode" : failed ? "Retry" : "Start"}
        </button>
      </div>
    );
  }
  if (!isActive(status)) return null;
  return (
    <div className="flex shrink-0 items-center gap-2 border-b border-edge bg-shade px-4 py-2 text-sm text-ink">
      <span className="size-1.5 animate-pulse rounded-full bg-ink" />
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
  marks,
  selected,
  hovered,
  onHover,
  onSelect,
  onCell,
}: {
  block: Block;
  /** Boxes on its page whose cells are marked. */
  marks: Box[];
  selected: boolean;
  hovered: boolean;
  onHover: (id: string | null) => void;
  onSelect: (id: string) => void;
  /** For a spreadsheet: its cells can be chosen. */
  onCell?: (block: Block, cell: TableCell) => void;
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
        selected ? "selected" : hovered ? "edged-strong" : "edged"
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
                ? onCell ? "Content is a Markdown table: 4 merged cells or fewer" : "Content is a Markdown table: 30 cells or fewer and 4 merged cells or fewer"
                : onCell ? "Content is an HTML table: more than 4 merged cells (spans kept)" : "Content is an HTML table: more than 30 cells or more than 4 merged cells (spans kept)"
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
            block.confidence === "low" ? "bg-warn/15 text-warn" : "bg-shade text-ink-muted"
          }`}
          title="parse_confidence"
        >
          {block.confidence} {score !== null ? score.toFixed(2) : ""}
        </span>
      </div>
      {block.type === "Table" && !block.cells && (
        <p className="mb-1 text-xs text-ink-muted">Table structure still processing; its text so far:</p>
      )}
      {block.cells ? (
        <TableGrid cells={block.cells} marks={marks} onCell={onCell && ((cell) => onCell(block, cell))} />
      ) : latex ? (
        <Formula latex={latex} />
      ) : isAligned(block.content) ? (
        <AlignedRows text={block.content} cut={!selected} />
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
  const failed = parse.pages.filter((p) => p.error);
  const unfinished = failed.map((p) => p.page);
  return (
    <div className="mx-6 mt-4 max-h-1/3 shrink-0 overflow-y-auto rounded-xl border border-warn/30 bg-warn/15 px-4 py-3 text-sm text-warn">
      <p className="font-medium">
        {unfinished.length} of {parse.pages.length} pages{" "}
        {failed.every((p) => p.error?.code === "no_text") ? "have no text to read" : "did not finish"}: {pageRanges(unfinished)}.
        Content from the other pages is shown.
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
