import type { BBox, Block, PageInfo, SpreadsheetConfig } from "@/lib/types";

/** The content types of backend/lexer_studio/sheets/source.py. */
const SPREADSHEET_TYPES = new Set([
  "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
  "application/vnd.ms-excel.sheet.macroEnabled.12",
  "text/csv",
]);
export const SPREADSHEET_ENDINGS = [".xlsx", ".xlsm", ".csv"];
export const NO_SPREADSHEET_SWITCHES: SpreadsheetConfig = { detect_subtables: false, include_hidden: false };

export const isSpreadsheet = (contentType: string) => SPREADSHEET_TYPES.has(contentType);
/** By its name, for a file that is not uploaded yet. */
export const isSpreadsheetName = (name: string) => SPREADSHEET_ENDINGS.some((ending) => name.toLowerCase().endsWith(ending));

/** A column's name in a spreadsheet, counted from 0: A to Z, then AA. */
export const letters = (col: number): string => (col < 26 ? "" : letters(Math.floor(col / 26) - 1)) + String.fromCharCode(65 + (col % 26));
const columnOf = (name: string) => [...name.toUpperCase()].reduce((n, c) => n * 26 + c.charCodeAt(0) - 64, 0) - 1;

type Box = Pick<BBox, "left" | "top" | "width" | "height">;

/** Cells of a sheet, its rows and columns counted from 0, the last ones included. */
export type Area = { top: number; left: number; bottom: number; right: number };

/** The cells a box on a sheet's page covers: the page is as wide and high as the sheet has columns and rows. */
export const areaOf = (box: Box, page: PageInfo): Area => ({
  top: Math.round(box.top * page.height),
  left: Math.round(box.left * page.width),
  bottom: Math.round((box.top + box.height) * page.height) - 1,
  right: Math.round((box.left + box.width) * page.width) - 1,
});
export const boxOf = (area: Area, page: PageInfo): Box => ({
  left: area.left / page.width,
  top: area.top / page.height,
  width: (area.right - area.left + 1) / page.width,
  height: (area.bottom - area.top + 1) / page.height,
});

/** An area as Excel writes it: C5, or B2:D9. */
export function addressOf({ top, left, bottom, right }: Area): string {
  const first = letters(left) + (top + 1);
  return top === bottom && left === right ? first : `${first}:${letters(right)}${bottom + 1}`;
}

export type GridCell = { area: Area; text: string; header: boolean; blockId: string };

/** A sheet as the left side draws it: the file's own rows and columns, built from the parse's blocks. */
export class SheetGrid {
  readonly page: PageInfo;
  readonly name: string | null;
  /** The rows and columns that are shown, without the hidden ones, and where each of them is among these. */
  readonly rows: number[];
  readonly columns: number[];
  readonly cells: GridCell[] = [];
  /** The blocks' own areas: a place without a value still belongs to the table around it. */
  private readonly blocks: { id: string; area: Area }[] = [];
  private readonly at = new Map<number, GridCell>();
  private readonly merged: GridCell[] = [];

  constructor(page: PageInfo, blocks: Block[]) {
    this.page = page;
    this.name = page.sheet!.name;
    this.rows = SheetGrid.shown(page.height, page.sheet!.hidden_rows);
    this.columns = SheetGrid.shown(page.width, page.sheet!.hidden_columns);
    // The first block of a named sheet is its name, which is in no cell.
    for (const block of this.name ? blocks.slice(1) : blocks) {
      this.blocks.push({ id: block.id, area: areaOf(block.bbox, page) });
      if (block.cells) for (const c of block.cells) this.add(c.bbox!, c.text, c.is_column_header, block.id);
      else this.add(block.bbox, block.content, false, block.id);
    }
  }

  private static shown(count: number, hidden: [number, number][]): number[] {
    const out: number[] = [];
    let next = 0;
    for (const [first, last] of [...hidden, [count + 1, count + 1]]) {
      for (; next < Math.min(first - 1, count); next++) out.push(next);
      next = last;
    }
    return out;
  }

  private add(box: Box, text: string, header: boolean, blockId: string) {
    const cell = { area: areaOf(box, this.page), text, header, blockId };
    this.cells.push(cell);
    this.at.set(cell.area.top * this.page.width + cell.area.left, cell);
    if (cell.area.bottom > cell.area.top || cell.area.right > cell.area.left) this.merged.push(cell);
  }

  /** The cell at a place: the one that begins there, or the merged one over it. */
  cellAt(row: number, column: number): GridCell | undefined {
    return this.at.get(row * this.page.width + column) ?? this.merged.find(({ area }) => holds(area, row, column));
  }

  /** The block an area belongs to: its first cell's, else the one around that place. */
  blockAt({ top, left, bottom }: Area): string | null {
    return (this.cellAt(top, left) ?? this.cells.find(({ area }) => area.left === left && area.top >= top && area.top <= bottom))?.blockId
      ?? this.blocks.find(({ area }) => holds(area, top, left))?.id ?? null;
  }

  /** Whether a block is in the cells: a sheet's name is not. */
  isBlock = (id: string) => this.blocks.some((b) => b.id === id);

  /** An area as the search bar names it. */
  nameOf(area: Area): string {
    const whole = area.top === 0 && area.bottom > 0 && area.bottom === this.page.height - 1 && area.left === area.right;
    return whole ? `column ${letters(area.left)}` : addressOf(area);
  }

  has = (row: number, column: number) => row >= 0 && row < this.page.height && column >= 0 && column < this.page.width;

  /** A whole column. */
  column = (column: number): Area => ({ top: 0, left: column, bottom: this.page.height - 1, right: column });
}

const holds = (area: Area, row: number, column: number) =>
  area.top <= row && row <= area.bottom && area.left <= column && column <= area.right;

/** What a search found: `sheet` counts the grids from 0. */
export type Found = { sheet: number; area: Area };

const plain = (text: string) => text.trim().toLowerCase();
const noCommas = (text: string) => text.toLowerCase().replaceAll(",", ""); // 1200.50 finds $1,200.50

/**
 * Where a search leads (docs/spreadsheet-plan.md, phase 6), best first: a position such as E:19, E19 or Costs!E19, a
 * column by its letter or its name, else the cells that hold the text. The open sheet comes first, then the others.
 */
export function findInSheets(query: string, grids: SheetGrid[], open: number): Found[] {
  let text = query.trim();
  let order = [open, ...grids.map((_, i) => i).filter((i) => i !== open)];
  const named = /^'?(.+?)'?!(.+)$/.exec(text);
  const only = named ? grids.findIndex((g) => g.name !== null && plain(g.name) === plain(named[1])) : -1;
  if (named && only !== -1) {
    text = named[2].trim();
    order = [only];
  }
  if (!text) return [];
  const cells = (matches: (cell: GridCell) => boolean) =>
    order.flatMap((sheet) => grids[sheet].cells.filter(matches).map(({ area }): Found => ({ sheet, area })));

  const position = /^([a-z]{1,3})(:?)(\d*)$/i.exec(text);
  if (position && !(position[2] && !position[3])) {
    const [, name, colon, number] = position;
    const grid = grids[order[0]];
    const row = Number(number) - 1;
    const column = columnOf(name);
    const there: Found[] = !grid.has(number ? row : 0, column) ? []
      : [{ sheet: order[0], area: number ? { top: row, left: column, bottom: row, right: column } : grid.column(column) }];
    if (colon) return there;
    const called = cells((c) => c.header && plain(c.text) === plain(text));
    const here = called.filter((f) => f.sheet === order[0]);
    const found = here.length ? called : [...there, ...called];
    if (found.length) return found;
  }
  const columns = cells((c) => c.header && plain(c.text).includes(plain(text)));
  if (columns.length) return columns;
  const values = cells((c) => plain(c.text).includes(plain(text)));
  return values.length ? values : cells((c) => noCommas(c.text).includes(noCommas(text)));
}
