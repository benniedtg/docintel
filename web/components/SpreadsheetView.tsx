"use client";

import { useEffect, useMemo, useState } from "react";

import type { Box } from "@/components/PageView";
import { SheetTabs } from "@/components/SheetTabs";
import { markedRows, useRowPages } from "@/components/useRowPages";
import { getSheets } from "@/lib/api";
import { letters } from "@/lib/sheets";
import type { Block, Sheet, SheetCell } from "@/lib/types";

/** A table that has a place in the spreadsheet: as the API decides (sheets/book.py), for the tab to show without asking it. */
export const isSheetTable = (b: Block) => b.type === "Table" && !!b.cells && b.cells.some((c) => c.col + c.col_span > 1);

/** A row of a sheet: the table block it is from, and its cells. */
export type SheetRow = { blockId: string; page: number; cells: SheetCell[] };

/** A result's tables as a spreadsheet: one sheet at a time, all of them in the strip under it. */
export function SpreadsheetView({ resultId, marks, selectedId, onRow }: {
  resultId: string;
  /** Boxes on the pages: a change of them opens the rows of the first. */
  marks: Map<number, Box[]>;
  /** The selected block: when it is a table, its sheet opens. */
  selectedId: string | null;
  onRow: (row: SheetRow) => void;
}) {
  const [sheets, setSheets] = useState<Sheet[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState(0);
  const [row, setRow] = useState<number | null>(null);
  const [rows, setRows] = useState<number[]>(NO_ROWS); // the ones to turn to
  const [followedMarks, setFollowedMarks] = useState<Map<number, Box[]> | null>(null);
  const [followed, setFollowed] = useState<string | null>(null); // the selected block that `open` was last set for

  useEffect(() => {
    let live = true;
    getSheets(resultId).then(
      (found) => { if (live) setSheets(found); },
      (e: unknown) => { if (live) setError(e instanceof Error ? e.message : String(e)); },
    );
    return () => { live = false; };
  }, [resultId]);

  if (sheets && selectedId !== followed) {
    setFollowed(selectedId);
    const at = sheets.findIndex((s) => s.parts.some((p) => p.block_id === selectedId));
    if (at !== -1 && at !== open) {
      setOpen(at);
      setRow(null);
    }
  }
  if (sheets && marks !== followedMarks) {
    setFollowedMarks(marks);
    for (const [page, boxes] of marks) {
      const found = sheets.map((s) => markedRows(s.cells.filter((c) => c.bbox?.page === page), boxes));
      const at = found[open]?.length ? open : found.findIndex((rows) => rows.length);
      if (at === -1) continue;
      setOpen(at);
      setRows(found[at]);
      if (at !== open || row === null || !found[at].includes(row)) setRow(found[at].length === 1 ? found[at][0] : null);
      break;
    }
  }
  const sheet = sheets?.[open];

  if (error) return <p role="alert" className="p-4 text-sm text-red-300">The spreadsheet could not be loaded: {error}</p>;
  if (!sheets || !sheet) return <p className="p-4 text-sm text-ink-muted">{sheets ? "No tables found." : "Loading…"}</p>;

  const choose = (at: number) => {
    const part = sheet.parts.findLast((p) => p.row <= at)!;
    setRow(at);
    setRows([at]);
    setFollowed(part.block_id);
    onRow({ blockId: part.block_id, page: part.page, cells: sheet.cells.filter((c) => c.row <= at && at < c.row + c.row_span) });
  };
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <SheetGrid key={open} sheet={sheet} row={row} wanted={rows} onRow={choose} />
      <SheetTabs
        names={sheets.map((s) => s.name)}
        titles={sheets.map((s) => (s.parts.length > 1 ? `${s.name}: pages ${s.parts[0].page}–${s.parts.at(-1)!.page}` : s.name))}
        open={open}
        onOpen={(i) => {
          setOpen(i);
          setRow(null);
          setRows(NO_ROWS);
        }}
      />
    </div>
  );
}

const NO_ROWS: number[] = [];
const ALIGN = { left: "", right: "text-right tabular-nums", center: "text-center" };

function SheetGrid({ sheet, row, wanted, onRow }: { sheet: Sheet; row: number | null; wanted: number[]; onRow: (row: number) => void }) {
  const { shown, rowOf, pager } = useRowPages(sheet.cells, wanted);
  const { rows, cols } = useMemo(() => layout(shown), [shown]);
  const partAt = new Map(sheet.parts.map((p) => [p.row, p.block_id]));
  const margin = "sticky bg-shade px-2 py-1 text-center text-[11px]";
  const plain = "font-normal text-ink-muted";
  return (
    <>
    <div data-scroll-anchor className="relative min-h-0 flex-1 overflow-auto bg-well">
    {/* Separate borders: the sticky cells would leave collapsed ones behind. */}
    <table className="w-max border-separate border-spacing-0 text-xs [&_td]:border-b [&_td]:border-r [&_td]:border-edge [&_th]:border-b [&_th]:border-r [&_th]:border-edge">
      <thead>
        <tr>
          <th className={`${margin} left-0 top-0 z-20`} />
          {Array.from({ length: cols }, (_, k) => (
            <th key={k} scope="col" className={`${margin} top-0 z-10 ${plain}`}>{letters(k)}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((cells, at) => {
          const r = rowOf(at);
          return (
          <tr key={r} data-mark={r === row || undefined} id={partAt.has(r) ? `card-${partAt.get(r)}` : undefined} onClick={() => onRow(r)} className="group cursor-pointer">
            <th scope="row" className={`${margin} left-0 z-10 ${r === row ? "font-medium text-accent" : plain}`}>
              <button type="button" aria-label={`Row ${r + 1}: show it on the page`}>{r + 1}</button>
            </th>
            {cells.map((cell, k) =>
              cell === "covered" ? null : (
                <td
                  key={k}
                  rowSpan={cell?.row_span}
                  colSpan={cell?.col_span}
                  style={cell?.indent ? { paddingLeft: `${0.5 + cell.indent}rem` } : undefined}
                  className={`min-w-16 px-2 py-1 align-top whitespace-pre-line break-words ${cols > 4 ? "max-w-48" : "max-w-80"} ${
                    r === row ? "bg-accent/15" : cell?.is_column_header ? "bg-shade font-medium" : "bg-panel group-hover:bg-shade/50"
                  } ${cell ? ALIGN[cell.align] : ""}`}
                >
                  {cell?.text}
                </td>
              ),
            )}
          </tr>
          );
        })}
      </tbody>
    </table>
    </div>
    {pager && <div className="shrink-0 border-t border-edge px-3">{pager}</div>}
    </>
  );
}

/** The grid row by row: the cell that begins at each place, null where none is, or "covered" by a merged one. */
function layout(cells: SheetCell[]): { rows: (SheetCell | "covered" | null)[][]; cols: number } {
  const cols = Math.max(...cells.map((c) => c.col + c.col_span));
  const rows = Array.from({ length: Math.max(...cells.map((c) => c.row + c.row_span)) }, () => Array<SheetCell | "covered" | null>(cols).fill(null));
  for (const c of cells) {
    for (let r = c.row; r < c.row + c.row_span; r++) for (let k = c.col; k < c.col + c.col_span; k++) rows[r][k] ??= "covered";
    rows[c.row][c.col] = c;
  }
  return { rows, cols };
}
