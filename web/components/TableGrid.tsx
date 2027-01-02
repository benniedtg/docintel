"use client";

import { useLayoutEffect, useMemo, useRef, useState } from "react";

import { MathText } from "@/components/Formula";
import type { Box } from "@/components/PageView";
import { isMarked, markedRows, useRowPages } from "@/components/useRowPages";
import { CITED_COLOR } from "@/lib/blockStyles";
import type { TableCell } from "@/lib/types";

// A value as financial tables print them: 1,234  (5.6)  -12%  $40  –
export const NUMBER = /^[(\-–−]?[$€£¥]?\s?\d[\d,.\s]*%?\)?$|^[-–—]$/;

/**
 * Each column's share of the table's width as laid out in the source, from the cells' boxes: from where its text
 * starts to where the next column's starts (the last one: its text plus the table's usual gap between columns).
 * Equal shares when the boxes don't say (OCR without boxes, a column no cell starts in alone).
 */
function columnShares(cells: TableCell[], cols: number): number[] {
  const left: number[] = Array(cols).fill(Infinity);
  const right: number[] = Array(cols).fill(-Infinity);
  for (const c of cells) {
    if (!c.bbox || c.col_span !== 1) continue;
    left[c.col] = Math.min(left[c.col], c.bbox.left);
    right[c.col] = Math.max(right[c.col], c.bbox.left + c.bbox.width);
  }
  const gaps = left
    .slice(1)
    .map((l, i) => l - right[i])
    .filter((g) => g > 0)
    .sort((a, b) => a - b);
  const gap = gaps.length ? gaps[gaps.length >> 1] : 0;
  const widths = left.map((l, i) => (i + 1 < cols ? left[i + 1] : right[i] + gap) - l);
  if (!widths.every((w) => Number.isFinite(w) && w > 0)) return Array(cols).fill(1 / cols);
  const total = widths.reduce((a, b) => a + b, 0);
  return widths.map((w) => w / total);
}

/** Grid positions no cell covers, so they render as blank cells, not as the grid's background. */
function blanks(cells: TableCell[], rows: number, cols: number): { row: number; col: number }[] {
  const covered = new Set<number>();
  for (const c of cells)
    for (let r = c.row; r < c.row + c.row_span; r++)
      for (let k = c.col; k < c.col + c.col_span; k++) covered.add(r * cols + k);
  const out = [];
  for (let r = 0; r < rows; r++) for (let k = 0; k < cols; k++) if (!covered.has(r * cols + k)) out.push({ row: r, col: k });
  return out;
}

/**
 * Renders table cells with their row/column spans; text is escaped by React (no HTML injection), its inline math
 * typeset by KaTeX (MathText).
 *
 * The table keeps the source's layout and never scrolls sideways. Columns share the width in the source's
 * proportions, long text wraps inside its cell, and numbers are right-aligned on one line: a number column is
 * never narrower than its widest number, the others give way. Only when even that cannot fit (a narrow pane, many
 * columns) does the table go compact, letting numbers wrap too, until there is room again. A sheet has no page's
 * width to keep to, so a wide one scrolls sideways instead (`onCell`: its cells can be chosen).
 *
 * `marks`: boxes of the page whose cells are marked; a long table turns to their rows.
 */
export function TableGrid({ cells, marks, onCell }: { cells: TableCell[]; marks: Box[]; onCell?: (cell: TableCell) => void }) {
  const grid = useRef<HTMLDivElement>(null);
  // The width the table needs to keep numbers on one line, once it turned out wider than its container.
  const [compactBelow, setCompactBelow] = useState<number | null>(null);
  const compact = compactBelow !== null;
  const sheet = onCell !== undefined;
  const { shown, pager } = useRowPages(cells, useMemo(() => markedRows(cells, marks), [cells, marks]));

  useLayoutEffect(() => {
    if (sheet) return;
    const el = grid.current!;
    const fit = () => {
      if (compactBelow === null && el.scrollWidth > el.clientWidth + 1) setCompactBelow(el.scrollWidth);
      else if (compactBelow !== null && el.clientWidth >= compactBelow) setCompactBelow(null);
    };
    fit();
    const observer = new ResizeObserver(fit);
    observer.observe(el);
    return () => observer.disconnect();
  }, [compactBelow, sheet]);

  const cols = cells.reduce((n, c) => Math.max(n, c.col + c.col_span), 0);
  const rows = Math.max(...shown.map((c) => c.row + c.row_span));
  const columns = sheet
    ? `repeat(${cols}, fit-content(18rem))`
    : columnShares(cells, cols).map((share) => `minmax(${compact ? "0" : "min-content"}, ${share.toFixed(4)}fr)`).join(" ");
  return (
    <>
    <div className={sheet ? "overflow-x-auto p-px" : "contents"}>
    <div
      ref={grid}
      className={`grid ${sheet ? "w-max" : "w-full"} gap-px bg-edge ring-1 ring-edge`}
      style={{ gridTemplateColumns: columns }}
    >
      {shown.map((c, i) => {
        const number = NUMBER.test(c.text.trim());
        return (
          <div
            key={i}
            data-mark={isMarked(c, marks) || undefined}
            onClick={onCell && ((e) => {
              e.stopPropagation(); // the cell is chosen, not the whole block
              onCell(c);
            })}
            className={`break-words py-1 ${compact ? "px-1" : "px-1.5"} ${c.is_column_header || c.is_row_header ? "bg-shade" : "bg-panel"} ${
              number ? `text-right tabular-nums ${compact ? "" : "whitespace-nowrap"}` : ""
            }`}
            style={{
              gridColumn: `${c.col + 1} / span ${c.col_span}`,
              gridRow: `${c.row + 1} / span ${c.row_span}`,
              ...(isMarked(c, marks) && { boxShadow: `inset 0 0 0 999px ${CITED_COLOR}40` }),
            }}
          >
            <MathText text={c.text} />
          </div>
        );
      })}
      {blanks(shown, rows, cols).map(({ row, col }) => (
        <div key={`blank-${row}-${col}`} className="bg-panel" style={{ gridColumn: col + 1, gridRow: row + 1 }} />
      ))}
    </div>
    </div>
    {pager}
    </>
  );
}
