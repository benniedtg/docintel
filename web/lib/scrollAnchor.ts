// Keeps a scroll container on the same content while its width changes (pane resizing, zoom, window
// resizing): page heights follow the width, so a plain scrollTop would drift to another page.
//
// A scroller opts in with the data-scroll-anchor attribute and `position: relative` (its children's offsetTop is
// then measured from it). Its anchor is the first child still visible at the top, and how far into it the view
// starts; it is taken whenever the scroller scrolls, and restored after a layout change. Scroll events at a
// changed width are not the reader's: the browser clamping or anchoring the old position fires them before
// restoreAll() runs.

type Anchor = ({ el: Element; frac: number } | { frac: number }) & { width: number };

const anchors = new WeakMap<HTMLElement, Anchor>();

function capture(scroller: HTMLElement): void {
  const top = scroller.scrollTop;
  const width = scroller.clientWidth;
  if (top <= 0) {
    anchors.set(scroller, { frac: 0, width }); // at the start: stay there
    return;
  }
  for (const child of scroller.children) {
    const el = child as HTMLElement;
    if (el.offsetHeight > 0 && el.offsetTop + el.offsetHeight > top) {
      anchors.set(scroller, { el, frac: (top - el.offsetTop) / el.offsetHeight, width });
      return;
    }
  }
  const range = scroller.scrollHeight - scroller.clientHeight; // no children (plain text): keep the proportion
  anchors.set(scroller, { frac: range > 0 ? top / range : 0, width });
}

function restore(scroller: HTMLElement): void {
  const anchor = anchors.get(scroller);
  if (!anchor) return;
  if ("el" in anchor) {
    const el = anchor.el as HTMLElement;
    if (el.isConnected && el.parentElement === scroller) scroller.scrollTop = el.offsetTop + anchor.frac * el.offsetHeight;
  } else {
    scroller.scrollTop = anchor.frac * (scroller.scrollHeight - scroller.clientHeight);
  }
  capture(scroller); // the same place, measured at the new width
}

/** Call on scroll events (capturing, so it sees every scroller inside `root`). */
export function captureFromEvent(event: Event): void {
  const target = event.target;
  if (!(target instanceof HTMLElement) || !target.hasAttribute("data-scroll-anchor")) return;
  // A scroll at a new width is the browser clamping the old position after a resize, before restoreAll() runs:
  // keep the anchor for it. Scrolls at the same width (the reader, or content growing) move the anchor.
  const anchor = anchors.get(target);
  if (anchor && anchor.width !== target.clientWidth) return;
  capture(target);
}

/** Put every anchored scroller inside `root` back on its anchor, after a layout change. */
export function restoreAll(root: ParentNode = document): void {
  root.querySelectorAll<HTMLElement>("[data-scroll-anchor]").forEach(restore);
}
