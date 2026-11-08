"use client";

import {
  type KeyboardEvent,
  type PointerEvent,
  type ReactNode,
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useRef,
  useState,
} from "react";

import { captureFromEvent, restoreAll } from "@/lib/scrollAnchor";

const DIVIDER_PX = 12;
const MIN_PANE_PX = 320;
const DEFAULT_RATIO = 50;
const KEY_STEP = 2;
// The preferred split (percent of pane space for the source), for every document: a layout preference only.
const STORAGE_KEY = "docintel:viewer:source-ratio";

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

function storedRatio(): number {
  try {
    const value = Number(localStorage.getItem(STORAGE_KEY));
    return value > 0 && value < 100 ? value : DEFAULT_RATIO;
  } catch {
    return DEFAULT_RATIO; // storage unavailable (private mode, blocked): the default, every time
  }
}

function storeRatio(ratio: number) {
  try {
    localStorage.setItem(STORAGE_KEY, String(Math.round(ratio * 10) / 10));
  } catch {}
}

/** Bounds of the source pane's share (percent) at a container width, or null when both panes can't fit. */
function bounds(width: number): { min: number; max: number } | null {
  const available = width - DIVIDER_PX;
  if (available < 2 * MIN_PANE_PX) return null;
  const min = (MIN_PANE_PX / available) * 100;
  return { min, max: 100 - min };
}

export interface SplitPaneHandle {
  reset: () => void;
}

/**
 * Source and parsed output side by side, split by a draggable divider (source on the left). Too narrow for
 * both at their minimum width, it shows one at a time with tabs instead.
 *
 * Resizing never re-renders the panes: the split is a CSS variable set directly, React state only changes when
 * a drag ends or a key is pressed, and `source` and `output` are passed through unchanged. Scrollers marked
 * data-scroll-anchor keep their place as their width changes.
 */
export const SplitPane = forwardRef<SplitPaneHandle, { source: ReactNode; output: ReactNode }>(function SplitPane(
  { source, output },
  ref,
) {
  const container = useRef<HTMLDivElement>(null);
  const separator = useRef<HTMLDivElement>(null);
  const [preferred, setPreferred] = useState(storedRatio);
  const [width, setWidth] = useState<number | null>(null);
  const [tab, setTab] = useState<"source" | "output">("source");
  const range = width === null ? null : bounds(width);
  const ratio = range ? clamp(preferred, range.min, range.max) : preferred;

  const drag = useRef<{ pointer: number; x: number; ratio: number; available: number; next: number } | null>(null);
  const frame = useRef(0);

  /** Lay out at `r` without React: the CSS variable, the separator's value, the scrollers' positions. */
  const apply = useCallback((r: number) => {
    container.current?.style.setProperty("--source-ratio", String(r));
    separator.current?.setAttribute("aria-valuenow", String(Math.round(r)));
    separator.current?.setAttribute("aria-valuetext", `Source ${Math.round(r)}%, parsed output ${100 - Math.round(r)}%`);
    if (container.current) restoreAll(container.current);
  }, []);

  const commit = useCallback((r: number) => {
    setPreferred(r);
    storeRatio(r);
  }, []);

  useImperativeHandle(ref, () => ({ reset: () => commit(DEFAULT_RATIO) }), [commit]);

  useLayoutEffect(() => {
    const el = container.current!;
    setWidth(el.clientWidth);
    const observer = new ResizeObserver(([entry]) => {
      setWidth(entry.contentRect.width);
      restoreAll(el);
    });
    observer.observe(el);
    el.addEventListener("scroll", captureFromEvent, true); // scroll does not bubble; capture sees every scroller
    return () => {
      observer.disconnect();
      el.removeEventListener("scroll", captureFromEvent, true);
    };
  }, []);

  // A committed change (drag end, key, reset, container resize). Never mid-drag: the parent re-renders while a
  // parse runs (it polls the job), and that must not pull the divider back.
  const split = range !== null;
  useLayoutEffect(() => {
    if (drag.current) return;
    if (split) apply(ratio);
    else if (container.current) restoreAll(container.current); // switched to tabs: panes are full width now
  }, [apply, ratio, split]);

  useEffect(() => () => cancelAnimationFrame(frame.current), []);

  function onPointerDown(e: PointerEvent<HTMLDivElement>) {
    if (!range || (e.pointerType === "mouse" && e.button !== 0)) return;
    e.preventDefault(); // no text selection, no focus jump
    e.currentTarget.setPointerCapture(e.pointerId); // moves and the release reach us wherever the pointer goes
    drag.current = { pointer: e.pointerId, x: e.clientX, ratio, available: width! - DIVIDER_PX, next: ratio };
    container.current!.dataset.dragging = "true";
  }

  function onPointerMove(e: PointerEvent<HTMLDivElement>) {
    const d = drag.current;
    if (!d || e.pointerId !== d.pointer || !range) return;
    d.next = clamp(d.ratio + ((e.clientX - d.x) / d.available) * 100, range.min, range.max);
    if (!frame.current) {
      frame.current = requestAnimationFrame(() => {
        frame.current = 0;
        if (drag.current) apply(drag.current.next);
      });
    }
  }

  /** Release, cancellation (touch taken over by the browser) or capture lost: end the drag where it is. */
  function endDrag(e: PointerEvent<HTMLDivElement>) {
    const d = drag.current;
    if (!d || e.pointerId !== d.pointer) return;
    drag.current = null;
    cancelAnimationFrame(frame.current);
    frame.current = 0;
    delete container.current!.dataset.dragging;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    apply(d.next);
    if (d.next !== d.ratio) commit(d.next);
  }

  function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    if (!range) return;
    const next =
      e.key === "ArrowLeft" ? ratio - KEY_STEP
      : e.key === "ArrowRight" ? ratio + KEY_STEP
      : e.key === "Home" ? range.min
      : e.key === "End" ? range.max
      : null;
    if (next === null) return;
    e.preventDefault();
    commit(clamp(next, range.min, range.max));
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {!split && width !== null && (
        <div role="tablist" aria-label="Viewer panes" className="flex shrink-0 gap-1 border-b border-zinc-200 bg-white px-3 pt-2">
          {(["source", "output"] as const).map((t) => (
            <button
              key={t}
              type="button"
              role="tab"
              id={`tab-${t}`}
              aria-selected={tab === t}
              aria-controls={`pane-${t}`}
              onClick={() => setTab(t)}
              className={`-mb-px border-b-2 px-3 py-1.5 text-sm ${
                tab === t ? "border-indigo-600 font-medium text-zinc-900" : "border-transparent text-zinc-500"
              }`}
            >
              {t === "source" ? "Source" : "Parsed output"}
            </button>
          ))}
        </div>
      )}
      <div
        ref={container}
        className="group/split grid min-h-0 flex-1 data-[dragging=true]:cursor-col-resize data-[dragging=true]:select-none"
        style={{
          gridTemplateColumns: split
            ? `calc((100% - ${DIVIDER_PX}px) * var(--source-ratio) / 100) ${DIVIDER_PX}px minmax(0, 1fr)`
            : "minmax(0, 1fr)",
        }}
      >
        <div
          id="pane-source"
          role={split ? "region" : "tabpanel"}
          aria-label={split ? "Source document" : undefined}
          aria-labelledby={split ? undefined : "tab-source"}
          inert={!split && tab !== "source"}
          className={`flex min-h-0 min-w-0 flex-col ${split ? "" : "col-start-1 row-start-1"} ${
            !split && tab !== "source" ? "invisible" : ""
          }`}
        >
          {source}
        </div>
        {split && (
          <div
            ref={separator}
            role="separator"
            tabIndex={0}
            aria-orientation="vertical"
            aria-label="Resize source and parsed output"
            aria-controls="pane-source pane-output"
            aria-valuenow={Math.round(ratio)}
            aria-valuemin={Math.round(range.min)}
            aria-valuemax={Math.round(range.max)}
            aria-valuetext={`Source ${Math.round(ratio)}%, parsed output ${100 - Math.round(ratio)}%`}
            title="Drag to resize. Double-click to reset to 50/50."
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={endDrag}
            onPointerCancel={endDrag}
            onLostPointerCapture={endDrag}
            onDoubleClick={() => commit(DEFAULT_RATIO)}
            onKeyDown={onKeyDown}
            className="group/handle relative flex cursor-col-resize touch-none items-center justify-center border-x border-zinc-200 bg-zinc-50 outline-none before:absolute before:inset-y-0 before:-inset-x-1.5 hover:bg-indigo-50 focus-visible:bg-indigo-50 focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-indigo-500 group-data-[dragging=true]/split:bg-indigo-100"
          >
            <span className="h-10 w-1 rounded-full bg-zinc-300 group-hover/handle:bg-indigo-500 group-focus-visible/handle:bg-indigo-600 group-data-[dragging=true]/split:bg-indigo-600" />
          </div>
        )}
        <div
          id="pane-output"
          role={split ? "region" : "tabpanel"}
          aria-label={split ? "Parsed output" : undefined}
          aria-labelledby={split ? undefined : "tab-output"}
          inert={!split && tab !== "output"}
          className={`flex min-h-0 min-w-0 flex-col bg-white ${split ? "" : "col-start-1 row-start-1"} ${
            !split && tab !== "output" ? "invisible" : ""
          }`}
        >
          {output}
        </div>
      </div>
    </div>
  );
});
