import type { BlockType } from "./types";

// One color per block type, used for page overlays and inspector badges.
export const BLOCK_COLORS: Record<BlockType, string> = {
  Title: "#E90000",
  "Section Header": "#E90000",
  Text: "#FFCC33",
  "List Item": "#FFCC33",
  Table: "#0BDA51",
  Figure: "#FF1DCE",
  "Key Value": "#4F46E5",
  Checkbox: "#65A30D",
  Header: "#71717A",
  Footer: "#71717A",
};

/** Badge style: a faint tint of the type color with the theme's light text, readable even for yellow. */
export function badgeStyle(type: BlockType) {
  const color = BLOCK_COLORS[type];
  return { backgroundColor: `${color}26`, boxShadow: `inset 0 0 0 1px ${color}`, color: "var(--neu-ink)" };
}
