import type { BlockType } from "./types";

// Parsed regions on a page: three soft colours by what a block holds, used nowhere else in Studio. Each is at least
// 3:1 on a white page and on a panel, so an outline shows on both.
const TEXT = "#5B7DB1"; // slate blue: titles and text
const STRUCTURE = "#5A8A6A"; // sage: tables and figures
const VALUE = "#A87B3C"; // muted amber: keys, values, checkboxes, and what a search hit or a field cites
const FURNITURE = "#71717A"; // gray: page headers and footers

export const BLOCK_COLORS: Record<BlockType, string> = {
  Title: TEXT,
  "Section Header": TEXT,
  Text: TEXT,
  "List Item": TEXT,
  Table: STRUCTURE,
  Figure: STRUCTURE,
  "Key Value": VALUE,
  Checkbox: VALUE,
  Header: FURNITURE,
  Footer: FURNITURE,
};

export const CITED_COLOR = VALUE;

/** Badge style: a faint tint of the type color with the theme's light text, readable on all of them. */
export function badgeStyle(type: BlockType) {
  const color = BLOCK_COLORS[type];
  return { backgroundColor: `${color}26`, boxShadow: `inset 0 0 0 1px ${color}`, color: "var(--color-ink)" };
}
