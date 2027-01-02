"use client";

import { type ReactNode, useMemo, useState } from "react";

import type { Box } from "@/components/PageView";
import type { TableCell } from "@/lib/types";

const ROWS = 100;

const middle = (box: Box) => ({ x: box.left + box.width / 2, y: box.top + box.height / 2 });
const inside = (box: Box, { x, y }: { x: number; y: number }) =>
  box.left <= x && x <= box.left + box.width && box.top <= y && y <= box.top + box.height;

/** Whether a cell lies in one of the marked boxes of its page. */
export const isMarked = (cell: TableCell, marks: Box[]) => !!cell.bbox && marks.some((m) => inside(m, middle(cell.bbox!)));

/** The table's rows that the first mark reaches: those with a cell level with it, when it lies in the table's width. */
export function markedRows(cells: TableCell[], marks: Box[]): number[] {
  const mark = marks[0];
  if (!mark) return [];
  const rows = new Set<number>();
  const placed = cells.filter((c) => c.bbox);
  const { x } = middle(mark);
  const across = placed.some(({ bbox }) => bbox!.left <= x && x <= bbox!.left + bbox!.width);
  if (across) for (const c of placed) if (inside(mark, { x, y: middle(c.bbox!).y })) rows.add(c.row);
  return [...rows];
}

/** The part of a cell in the rows from `from` to `to`, moved so that `from` becomes row `at`. */
function cut<T extends TableCell>(cell: T, from: number, to: number, at: number): T[] {
  const first = Math.max(cell.row, from);
  const last = Math.min(cell.row + cell.row_span, to);
  return first < last ? [{ ...cell, row: first - from + at, row_span: last - first }] : [];
}

/**
 * A long table 100 rows at a time, its header rows on top of each part. `shown`: the cells to draw, with their rows
 * counted from 0; `rowOf`: such a row's number in the whole table; `pager`: the bar that turns them, for a long table only.
 * `wanted`: rows of the whole table to show: a change of them turns to the first, unless one is in view.
 */
export function useRowPages<T extends TableCell>(cells: T[], wanted: number[]): { shown: T[]; rowOf: (row: number) => number; pager: ReactNode } {
  const { rows, headers } = useMemo(() => {
    const rows = cells.reduce((n, c) => Math.max(n, c.row + c.row_span), 0);
    const named = new Set(cells.filter((c) => c.is_column_header).map((c) => c.row));
    let headers = 0;
    while (named.has(headers)) headers++;
    return { rows, headers: headers < rows ? headers : 0 };
  }, [cells]);
  const pages = Math.max(1, Math.ceil((rows - headers) / ROWS));
  const [chosen, setPage] = useState(0);
  const [followed, setFollowed] = useState<number[] | null>(null);
  const page = Math.min(chosen, pages - 1);
  if (wanted !== followed) {
    setFollowed(wanted);
    const on = wanted.filter((r) => r >= headers).map((r) => Math.floor((r - headers) / ROWS));
    if (on.length && !on.includes(page)) setPage(on.reduce((a, b) => Math.min(a, b)));
  }
  const from = headers + page * ROWS;
  const to = Math.min(rows, from + ROWS);
  const shown = useMemo(
    () => (pages === 1 ? cells : cells.flatMap((c) => [...cut(c, 0, headers, 0), ...cut(c, from, to, headers)])),
    [cells, pages, headers, from, to],
  );
  const turn = (label: string, to: number, path: string) => (
    <button type="button" aria-label={label} title={label} disabled={to < 0 || to >= pages}
      onClick={(e) => {
        e.stopPropagation(); // not a choice of the block around the table
        setPage(to);
      }}
      className="grid size-7 place-items-center rounded-lg hover:bg-shade disabled:opacity-40 disabled:hover:bg-transparent">
      <svg viewBox="0 0 16 16" className="size-4" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden><path d={path} /></svg>
    </button>
  );
  return {
    shown,
    rowOf: (row) => (row < headers ? row : row - headers + from),
    pager: pages > 1 && (
      <div role="group" aria-label="Rows" className="flex items-center justify-between gap-2 py-1 text-xs text-ink-muted">
        <span aria-live="polite" className="tabular-nums">
          Rows {(from - headers + 1).toLocaleString()}-{(to - headers).toLocaleString()} of {(rows - headers).toLocaleString()}
        </span>
        <span className="flex gap-1">
          {turn("First rows", page ? 0 : -1, "M4 4v8M12 4 8 8l4 4")}
          {turn("Previous rows", page - 1, "M10 4 6 8l4 4")}
          {turn("Next rows", page + 1, "m6 4 4 4-4 4")}
          {turn("Last rows", page < pages - 1 ? pages - 1 : pages, "M12 4v8M4 4l4 4-4 4")}
        </span>
      </div>
    ),
  };
}
