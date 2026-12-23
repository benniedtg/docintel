import Image from "next/image";
import { memo } from "react";

import { resultPageImageUrl } from "@/lib/api";
import { BLOCK_COLORS, CITED_COLOR } from "@/lib/blockStyles";
import type { BBox, Block, PageInfo } from "@/lib/types";

export type Box = Pick<BBox, "left" | "top" | "width" | "height">;

const pct = (b: Box) => ({
  left: `${b.left * 100}%`,
  top: `${b.top * 100}%`,
  width: `${b.width * 100}%`,
  height: `${b.height * 100}%`,
});

const fmt = (v: number | null) => (v === null ? "–" : v.toFixed(2));

/** "source page 12, left" for a page cut from a two-page spread, or any page numbered differently from its source. */
export function sourceLabel(page: PageInfo, prev?: PageInfo, next?: PageInfo): string | null {
  const source = page.original_page;
  if (source === null || source === undefined) return null;
  const half = next?.original_page === source ? "left" : prev?.original_page === source ? "right" : null;
  if (half === null && source === page.page) return null;
  return `source page ${source}${half ? `, ${half}` : ""}`;
}

// CSS pixels per PDF point at 100% (96 dpi screen, 72 points per inch).
const PX_PER_PT = 96 / 72;

interface Props {
  resultId: string;
  page: PageInfo;
  /** sourceLabel(page, …), when the page is not its source page as it is. */
  source: string | null;
  blocks: Block[];
  /** Explicit zoom in percent of actual size; null fits the page to the pane's width. */
  zoom: number | null;
  /** The selected and hovered block, if on this page (null otherwise, so other pages need not re-render). */
  selectedId: string | null;
  hoveredId: string | null;
  /** What the selected search hit cites on this page: blocks, or a table's rows or cells. */
  highlights: Box[];
  onHover: (id: string | null) => void;
  onSelect: (id: string) => void;
  /** The page's parse details (text source, scores, source page) beside its label; off in the Extract workspace. */
  details?: boolean;
}

/**
 * One page image with its blocks drawn over it. Boxes are positioned in percent of the page box, so they stay
 * aligned at any width: fitting to a resized pane, or an explicit zoom.
 */
export const PageView = memo(function PageView({
  resultId,
  page,
  source,
  blocks,
  zoom,
  selectedId,
  hoveredId,
  highlights,
  onHover,
  onSelect,
  details = true,
}: Props) {
  const selected = blocks.find((b) => b.id === selectedId);
  return (
    <section
      id={`page-${page.page}`}
      className={`mx-auto pb-8 ${zoom === null ? "w-full" : ""}`}
      style={zoom === null ? undefined : { width: page.width * PX_PER_PT * (zoom / 100) }}
    >
      <div className="mb-1.5 flex items-center justify-between text-xs text-ink-muted">
        <span>
          <span className="font-medium text-ink">Page {page.page}</span>
          {details && source && <span className="ml-2">{source}</span>}
        </span>
        {details && (
        <span className="flex gap-3">
          <span>text: {page.text_source}</span>
          {page.rotation !== 0 && <span>rotated {page.rotation}°</span>}
          <span title="native text · layout · OCR">
            scores {fmt(page.scores.native_text)} · {fmt(page.scores.layout)} · {fmt(page.scores.ocr)}
          </span>
        </span>
        )}
      </div>
      {page.error && (
        <div className="mb-2 rounded-lg bg-red-400/15 px-3 py-2 text-sm text-red-300">
          This page did not finish (<span className="font-mono">{page.error.code}</span>): {page.error.message}
        </div>
      )}
      {/* Off-screen pages skip laying out their boxes (a long document has thousands): resizing stays cheap.
          The box keeps its exact size meanwhile, from its width and aspect ratio. */}
      <div
        className="relative bg-white ring-1 ring-edge [content-visibility:auto]"
        style={{ aspectRatio: `${page.width} / ${page.height}` }}
        onMouseLeave={() => onHover(null)}
      >
        <Image src={resultPageImageUrl(resultId, page.page)} alt={`Page ${page.page}`} fill unoptimized sizes="860px" />
        {blocks.map((b) => {
          const active = b.id === selectedId || b.id === hoveredId;
          const color = BLOCK_COLORS[b.type];
          return (
            <button
              key={b.id}
              type="button"
              data-block={b.id}
              aria-label={`${b.type} ${b.id}${b.confidence === "low" ? " (low confidence)" : ""}`}
              title={b.confidence === "low" ? "Low confidence" : undefined}
              onMouseEnter={() => onHover(b.id)}
              onClick={() => onSelect(b.id)}
              className={`absolute cursor-pointer rounded-[2px] transition-colors ${b.confidence === "low" ? "border-dashed" : "border-solid"} ${
                b.id === selectedId ? "border-[3px]" : "border-2"
              }`}
              style={{
                ...pct(b.bbox),
                borderColor: color,
                backgroundColor: active ? `${color}33` : `${color}0d`,
              }}
            />
          );
        })}
        {highlights.map((box, i) => (
          <div
            key={`hl-${i}`}
            data-highlight
            className="pointer-events-none absolute rounded-[2px] outline-[3px] outline-offset-2"
            style={{ ...pct(box), backgroundColor: `${CITED_COLOR}40`, outlineColor: CITED_COLOR }}
          />
        ))}
        {selected?.cells?.map(
          (c, i) =>
            c.bbox && (
              <div
                key={i}
                className="pointer-events-none absolute border"
                style={{ ...pct(c.bbox), borderColor: `${BLOCK_COLORS.Table}b3` }}
              />
            ),
        )}
      </div>
    </section>
  );
});
