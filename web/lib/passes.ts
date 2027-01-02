/** What each pass of a parse does, as Studio names it. */
export const STEP_NAMES: Record<string, string> = {
  primary: "Reading pages",
  vlm_parse: "Reading pages",
  text: "Reading pages",
  sheet: "Reading sheets",
  tables: "Reading tables",
  ocr_fallback: "Reading scanned pages again (OCR)",
  vlm: "Reading figures",
};

/** [1, 2, 3, 7] as "1–3, 7". */
export function pageRanges(pages: number[]) {
  const out: [number, number][] = [];
  for (const p of pages) {
    const last = out[out.length - 1];
    if (last && p === last[1] + 1) last[1] = p;
    else out.push([p, p]);
  }
  return out.map(([a, b]) => (a === b ? `${a}` : `${a}–${b}`)).join(", ");
}
