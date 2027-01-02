"use client";

import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import type { Box } from "@/components/PageView";
import { SheetTabs } from "@/components/SheetTabs";
import { NUMBER } from "@/components/TableGrid";
import { BLOCK_COLORS, CITED_COLOR } from "@/lib/blockStyles";
import { type Area, areaOf, boxOf, findInSheets, type Found, letters, SheetGrid } from "@/lib/sheets";
import type { Block, PageInfo } from "@/lib/types";

const ROW = 24; // pixels: every row is as high, so the rows in view follow from the scroll position alone
const HEAD = 22; // the row of column letters
const SPARE = 6; // rows and columns drawn beyond the view, so that a slow scroll shows no gaps
const WIDTH = { min: 64, max: 280, sampled: 300 }; // a column's pixels, by its longest text in the first rows

/** A place chosen on the sheet: the block it belongs to, if any, and its box on the page. */
export type Spot = { blockId: string | null; page: number; box: Box | null };

/**
 * A spreadsheet's sheets as grids, in place of a document's page pictures: a search bar over them and their tabs below.
 * `highlights`: boxes to mark, by page; a change of them opens the first one's sheet and brings it into view. So does a
 * newly `selected` block, which is outlined.
 */
export function SheetPages({ pages, blocks, selected, hiddenSheets, highlights, onOpen, onPick }: {
  pages: PageInfo[];
  blocks: Block[];
  selected: Block | null;
  hiddenSheets: number;
  highlights: Map<number, Box[]>;
  /** A sheet was chosen by its tab. */
  onOpen?: (page: number) => void;
  onPick?: (spot: Spot) => void;
}) {
  const grids = useMemo(() => {
    const byPage = new Map<number, Block[]>(pages.map((p) => [p.page, []]));
    for (const b of blocks) byPage.get(b.bbox.page)?.push(b);
    return pages.map((p) => new SheetGrid(p, byPage.get(p.page)!));
  }, [pages, blocks]);
  const [open, setOpen] = useState(0);
  const [own, setOwn] = useState<Found | null>(null); // marked here last, by a click or a search
  const [followed, setFollowed] = useState(highlights);
  const [chosen, setChosen] = useState(selected);
  if (highlights !== followed || selected !== chosen) {
    const at = pages.findIndex((p) => highlights.get(p.page)?.length);
    if (highlights !== followed) setOwn(null);
    if (at !== -1) setOpen(at);
    else if (selected && selected !== chosen) setOpen(pages.findIndex((p) => p.page === selected.bbox.page));
    setFollowed(highlights);
    setChosen(selected);
  }
  const grid = grids[open];
  const marks = useMemo(
    () => (own ? (own.sheet === open ? [own.area] : []) : (highlights.get(grid.page.page) ?? []).map((box) => areaOf(box, grid.page))),
    [own, open, highlights, grid],
  );

  const mark = (found: Found) => {
    const { page } = grids[found.sheet];
    setOpen(found.sheet);
    setOwn(found);
    onPick?.({ blockId: grids[found.sheet].blockAt(found.area), page: page.page, box: boxOf(found.area, page) });
  };
  const { hidden_rows, hidden_columns, unsaved_formulas } = grid.page.sheet!;
  const count = (ranges: [number, number][]) => ranges.reduce((n, [first, last]) => n + last - first + 1, 0);
  const leftOut = [
    counted(hiddenSheets, "hidden sheet", "left out"),
    counted(count(hidden_rows), "hidden row", "left out"),
    counted(count(hidden_columns), "hidden column", "left out"),
    counted(unsaved_formulas, "formula", "without a saved result, shown empty"),
  ].filter(Boolean);
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <SearchBar key={grids.length} grids={grids} open={open} onFound={mark} />
      <Grid key={open} grid={grid} marks={marks} selected={selected?.bbox.page === grid.page.page ? selected : null} onCell={(area) => mark({ sheet: open, area })} />
      {(grids.length > 1 || grid.name !== null) && (
        <SheetTabs names={grids.map((g, i) => g.name ?? `Sheet ${i + 1}`)} open={open} onOpen={(i) => {
          setOpen(i);
          onOpen?.(grids[i].page.page);
        }} />
      )}
      {leftOut.length > 0 && <p className="shrink-0 border-t border-edge px-3 py-1.5 text-xs text-ink-muted">{leftOut.join(" · ")}</p>}
    </div>
  );
}

const counted = (n: number, thing: string, state: string) => (n ? `${n.toLocaleString()} ${thing}${n === 1 ? "" : "s"} ${state}` : "");

/** Finds a column or a position. Enter goes to the first place found, then on to the next. */
function SearchBar({ grids, open, onFound }: { grids: SheetGrid[]; open: number; onFound: (found: Found) => void }) {
  const [query, setQuery] = useState("");
  const [result, setResult] = useState<{ found: Found[]; at: number } | null>(null);
  const go = (step: 1 | -1) => {
    if (!query.trim()) return;
    const next = result
      ? { found: result.found, at: (result.at + step + result.found.length) % result.found.length }
      : { found: findInSheets(query, grids, open), at: 0 };
    setResult(next);
    if (next.found.length) onFound(next.found[next.at]);
  };
  const where = result?.found.length ? result.found[result.at] : null;
  return (
    <div role="search" className="flex shrink-0 items-center gap-2 border-b border-edge px-3 py-1.5">
      <input
        type="search"
        value={query}
        placeholder="Find a column or E:19"
        aria-label="Find a column or a position such as E:19"
        onChange={(e) => {
          setQuery(e.target.value);
          setResult(null);
        }}
        onKeyDown={(e) => {
          if (e.key !== "Enter") return;
          e.preventDefault();
          go(e.shiftKey ? -1 : 1);
        }}
        className="h-8 min-w-0 max-w-72 flex-1 rounded-lg px-2.5 text-sm field"
      />
      <span aria-live="polite" className="whitespace-nowrap text-xs tabular-nums text-ink-muted">
        {result && (where ? `${result.at + 1}/${result.found.length} · ${grids[where.sheet].nameOf(where.area)}` : "Nothing found")}
      </span>
    </div>
  );
}

/** One sheet, of which only the rows and columns in view are drawn. */
const Grid = memo(function Grid({ grid, marks, selected, onCell }: {
  grid: SheetGrid;
  marks: Area[];
  selected: Block | null;
  onCell: (area: Area) => void;
}) {
  const scroller = useRef<HTMLDivElement>(null);
  const [view, setView] = useState({ top: 0, left: 0, height: 0, width: 0 });
  const { rows, columns } = grid;
  /** Where each shown column begins, and where the last one ends. */
  const starts = useMemo(() => columnStarts(grid), [grid]);
  const gutter = 16 + 8 * String(grid.page.height).length;

  useLayoutEffect(() => {
    const el = scroller.current!;
    const measure = () => setView({ top: el.scrollTop, left: el.scrollLeft, height: el.clientHeight, width: el.clientWidth });
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const outlined = useMemo(() => (selected && grid.isBlock(selected.id) ? areaOf(selected.bbox, grid.page) : null), [selected, grid]);
  // Bring the first mark, else the selected block's beginning, into view, unless it is there already.
  const first = marks[0] ?? outlined;
  useEffect(() => {
    const el = scroller.current;
    if (!el || !first) return;
    const top = indexOf(rows, first.top) * ROW;
    const left = starts[indexOf(columns, first.left)];
    const right = starts[Math.min(indexOf(columns, first.left) + 1, columns.length)];
    const body = { height: el.clientHeight - HEAD, width: el.clientWidth - gutter };
    const column = first.top === 0 && first.bottom === grid.page.height - 1; // only to be scrolled to sideways
    if (!column && (top < el.scrollTop || top + ROW > el.scrollTop + body.height)) el.scrollTop = top - body.height / 2;
    if (left < el.scrollLeft || right > el.scrollLeft + body.width) el.scrollLeft = left - (body.width - (right - left)) / 2;
  }, [first, rows, columns, starts, gutter, grid]);

  const fromRow = Math.max(0, Math.floor(view.top / ROW) - SPARE);
  const toRow = Math.min(rows.length, Math.ceil((view.top + view.height) / ROW) + SPARE);
  const fromColumn = Math.max(0, after(starts, view.left) - SPARE);
  const toColumn = Math.min(columns.length, after(starts, view.left + view.width) + SPARE);
  const inView = { rows: rows.slice(fromRow, toRow), columns: columns.slice(fromColumn, toColumn) };
  const markedRow = (row: number) => marks.some((m) => m.top <= row && row <= m.bottom);
  const markedColumn = (column: number) => marks.some((m) => m.left <= column && column <= m.right);

  const drawn = new Set<Area>(); // a merged cell covers several places and is drawn once
  const cell = (row: number, column: number, at: { row: number; column: number }) => {
    const here = grid.cellAt(row, column);
    if (here && drawn.has(here.area)) return null;
    if (here) drawn.add(here.area);
    const area = here?.area ?? { top: row, left: column, bottom: row, right: column };
    // From the first to the last shown row and column of it: one that begins above the view reaches up out of it.
    const top = indexOf(rows, area.top), bottom = indexOf(rows, area.bottom + 1);
    const left = indexOf(columns, area.left), right = indexOf(columns, area.right + 1);
    const marked = marks.some((m) => m.top <= area.bottom && area.top <= m.bottom && m.left <= area.right && area.left <= m.right);
    return (
      <div
        key={at.column}
        role="gridcell"
        aria-colindex={area.left + 1}
        aria-selected={marked}
        title={here?.text}
        onClick={() => onCell(area)}
        className={`absolute cursor-pointer overflow-hidden border-b border-r border-edge px-1.5 leading-[23px] ${
          bottom - top > 1 ? "whitespace-pre-line break-words" : "truncate"
        } ${here?.header ? "bg-shade font-medium" : "bg-panel"} ${here && NUMBER.test(here.text.trim()) ? "text-right tabular-nums" : ""}`}
        style={{
          top: (top - at.row) * ROW,
          left: gutter + starts[left],
          width: starts[right] - starts[left],
          height: (bottom - top) * ROW,
          ...(marked && { boxShadow: `inset 0 0 0 999px ${CITED_COLOR}40` }),
        }}
      >
        {here?.text}
      </div>
    );
  };

  const margin = "bg-shade text-center text-[11px] border-b border-r border-edge";
  const label = (marked: boolean) => (marked ? "font-medium text-accent" : "text-ink-muted");
  return (
    <div
      ref={scroller}
      role="grid"
      aria-label={grid.name ?? "Sheet"}
      aria-rowcount={grid.page.height}
      aria-colcount={grid.page.width}
      tabIndex={0}
      onKeyDown={(e) => e.key.startsWith("Arrow") && e.stopPropagation()} // they scroll here, and choose no other block
      onScroll={(e) => {
        const { scrollTop, scrollLeft, clientHeight, clientWidth } = e.currentTarget;
        setView({ top: scrollTop, left: scrollLeft, height: clientHeight, width: clientWidth });
      }}
      className="relative min-h-0 flex-1 overflow-auto bg-well text-xs text-ink"
    >
      <div className="relative" style={{ width: gutter + starts[columns.length], height: HEAD + rows.length * ROW }}>
        <div role="row" className="sticky top-0 z-20" style={{ height: HEAD }}>
          <div className={`sticky left-0 z-10 ${margin}`} style={{ width: gutter, height: HEAD }} />
          {inView.columns.map((column, i) => (
            <button
              key={column}
              type="button"
              role="columnheader"
              tabIndex={-1}
              onClick={() => onCell(grid.column(column))}
              className={`absolute top-0 ${margin} ${label(markedColumn(column))}`}
              style={{ left: gutter + starts[fromColumn + i], width: starts[fromColumn + i + 1] - starts[fromColumn + i], height: HEAD }}
            >
              {letters(column)}
            </button>
          ))}
        </div>
        {outlined && selected && (
          <div
            className="pointer-events-none absolute z-[5] border-2"
            style={{
              borderColor: BLOCK_COLORS[selected.type],
              top: HEAD + indexOf(rows, outlined.top) * ROW,
              left: gutter + starts[indexOf(columns, outlined.left)],
              height: (indexOf(rows, outlined.bottom + 1) - indexOf(rows, outlined.top)) * ROW,
              width: starts[indexOf(columns, outlined.right + 1)] - starts[indexOf(columns, outlined.left)],
            }}
          />
        )}
        {inView.rows.map((row, i) => (
          <div key={row} role="row" aria-rowindex={row + 1} className="absolute left-0 w-full" style={{ top: HEAD + (fromRow + i) * ROW, height: ROW }}>
            <div role="rowheader" className={`sticky left-0 z-10 leading-[23px] ${margin} ${label(markedRow(row))}`} style={{ width: gutter, height: ROW }}>
              {row + 1}
            </div>
            {inView.columns.map((column) => cell(row, column, { row: fromRow + i, column }))}
          </div>
        ))}
      </div>
    </div>
  );
});

/** Where a row or column is among the shown ones; for a hidden one, the next that is shown. */
function indexOf(shown: number[], wanted: number): number {
  let from = 0;
  let to = shown.length;
  while (from < to) {
    const middle = (from + to) >> 1;
    if (shown[middle] < wanted) from = middle + 1;
    else to = middle;
  }
  return from;
}

/** The column that `x` pixels lie in. */
const after = (starts: number[], x: number) => Math.max(0, indexOf(starts, x + 1) - 1);

function columnStarts(grid: SheetGrid): number[] {
  const longest = new Map<number, number>();
  for (const { area, text } of grid.cells) {
    if (area.left !== area.right || area.top > WIDTH.sampled) continue;
    const line = Math.max(...text.split("\n").map((t) => t.length));
    longest.set(area.left, Math.max(longest.get(area.left) ?? 0, line));
  }
  const starts = [0];
  for (const column of grid.columns) {
    const wanted = 18 + 7 * (longest.get(column) ?? 0);
    starts.push(starts[starts.length - 1] + Math.min(WIDTH.max, Math.max(WIDTH.min, wanted)));
  }
  return starts;
}
