"use client";

import { Fragment, useEffect, useMemo, useRef, useState } from "react";

import { api } from "@/lib/api";
import type { Block, ExtractEvidence, ExtractField, ExtractionOut, ListCheck, ListRecord, ParseResponse } from "@/lib/types";

type Json = Record<string, unknown>;
export type EvidenceBox = { page: number; bbox: { left: number; top: number; width: number; height: number } };

const WEAKEST = { parse: "source reading", extract: "extraction" } as const;
const pct = (x: number) => `${Math.round(x * 100)}%`;

function humanize(key: string) {
  const text = key.replace(/([a-z0-9])([A-Z])/g, "$1 $2").replace(/[_-]+/g, " ").trim();
  return text ? text[0].toUpperCase() + text.slice(1) : key;
}

/** Titles by dotted path from the submitted schema, following $ref, array items (`line_items.amount`) and the object branch of a nullable anyOf. */
function titlesOf(schema: unknown): Map<string, string> {
  const titles = new Map<string, string>();
  const defs = (schema as Json | null)?.$defs as Json | undefined;
  const walk = (node: unknown, segs: string[], depth: number, item = false) => {
    if (depth > 12 || node === null || typeof node !== "object" || Array.isArray(node)) return;
    const n = node as Json;
    if (typeof n.title === "string" && segs.length && !item) titles.set(segs.join("."), n.title); // an item's title is not its list's
    if (n.type === "array") return walk(n.items, segs, depth + 1, true);
    if (typeof n.$ref === "string" && n.$ref.startsWith("#/$defs/")) return walk(defs?.[n.$ref.slice(8)], segs, depth + 1, item);
    if (Array.isArray(n.anyOf)) return n.anyOf.forEach((b) => walk(b, segs, depth + 1, item));
    const props = n.properties;
    if (props && typeof props === "object") for (const [k, c] of Object.entries(props)) walk(c, [...segs, k], depth + 1);
  };
  walk(schema, [], 0);
  return titles;
}

interface Cell {
  path: string;
  field: ExtractField;
}

/**
 * One list's cells by item index and item key (`amount`, `unit.code`, or `value` for a list of single values).
 * An outer list also holds its inner lists: `inners` by path relative to its item (`results`), and `children` per
 * outer item index, then per inner path, the cells of that item's own inner list.
 */
interface ListData {
  record: ListRecord | undefined;
  columns: string[];
  rows: Map<number, Map<string, Cell>>;
  inners: { rel: string; record: ListRecord }[];
  children: Map<number, Map<string, ListData>>;
}

interface Node {
  key: string;
  path: string;
  children: Node[];
  field?: ExtractField;
  list?: ListData;
}

const CELL = /^(.*?)\[(\d+)\](?:\.(.*))?$/; // line_items[3].amount, tags[3], paper.authors[0]
const newList = (record: ListRecord | undefined, inners: ListData["inners"] = []): ListData => ({
  record,
  columns: [],
  rows: new Map(),
  inners,
  children: new Map(),
});
const addCell = (list: ListData, index: number, key: string, cell: Cell) => {
  if (!list.columns.includes(key)) list.columns.push(key);
  if (!list.rows.has(index)) list.rows.set(index, new Map());
  list.rows.get(index)!.set(key, cell);
};

/** Every cell of a list, its inner lists' too. */
function allCells(list: ListData): Cell[] {
  const own = [...list.rows.values()].flatMap((r) => [...r.values()]);
  return own.concat([...list.children.values()].flatMap((m) => [...m.values()].flatMap(allCells)));
}
/** The cells of one item: its own and those of its inner lists. */
function rowCells(list: ListData, index: number): Cell[] {
  const own = [...(list.rows.get(index)?.values() ?? [])];
  return own.concat([...(list.children.get(index)?.values() ?? [])].flatMap(allCells));
}

/** The fields, which arrive in schema order, as a tree of their parent objects; each list's cells gather in one node. */
function treeOf(fields: Record<string, ExtractField>, lists: ExtractionOut["lists"], result: ExtractionOut["result"]): Node {
  const root: Node = { key: "", path: "", children: [] };
  const nodeAt = (segs: string[]) => {
    let at = root;
    segs.forEach((key, i) => {
      const here = segs.slice(0, i + 1).join(".");
      let next = at.children.find((c) => c.path === here);
      if (!next) {
        next = { key, path: here, children: [] };
        at.children.push(next);
      }
      at = next;
    });
    return at;
  };
  const listAt = (path: string) => {
    const at = nodeAt(path.split("."));
    const inners = Object.keys(lists ?? {})
      .filter((k) => k.startsWith(`${path}[].`))
      .map((k) => ({ rel: k.slice(path.length + 3), record: lists![k] }));
    return (at.list ??= newList(lists?.[path], inners));
  };
  for (const [path, field] of Object.entries(fields)) {
    const m = CELL.exec(path);
    if (!m || !lists || !(m[1] in lists)) {
      nodeAt(path.split(".")).field = field;
      continue;
    }
    const list = listAt(m[1]);
    const index = Number(m[2]);
    const inner = m[3] === undefined ? null : CELL.exec(m[3]); // panels[1].results[3].value: a cell of an inner list
    if (inner && `${m[1]}[].${inner[1]}` in lists) {
      if (!list.rows.has(index)) list.rows.set(index, new Map()); // an item with only inner cells is still a row
      const byPath = list.children.get(index) ?? new Map<string, ListData>();
      list.children.set(index, byPath);
      const record = lists[`${m[1]}[].${inner[1]}`];
      const here = byPath.get(inner[1]) ?? newList(record);
      byPath.set(inner[1], here);
      addCell(here, Number(inner[2]), inner[3] ?? "value", { path, field });
      continue;
    }
    addCell(list, index, m[3] ?? "value", { path, field });
  }
  // A list with no items has no fields: it takes its place among its siblings by the order of the result's keys.
  for (const path of Object.keys(lists ?? {})) {
    if (path.includes("[]")) continue; // an inner list lives in its outer list
    if (nodeAt(path.split(".")).list) continue;
    listAt(path);
    const segs = path.split(".").slice(0, -1);
    const order = Object.keys(segs.reduce<Json>((o, k) => (o?.[k] as Json) ?? {}, (result ?? {}) as Json));
    const rank = (n: Node) => (order.includes(n.key) ? order.indexOf(n.key) : Infinity);
    nodeAt(segs).children.sort((a, b) => rank(a) - rank(b));
  }
  return root;
}

function valueText(v: ExtractField["value"]) {
  if (v === null) return "—";
  if (typeof v === "boolean") return v ? "Yes" : "No";
  return String(v);
}

const STATUS = {
  verified: ["Verified", "bg-emerald-50 text-emerald-800 ring-emerald-200"],
  unverified: ["Unverified", "bg-amber-50 text-amber-900 ring-amber-200"],
  not_found: ["Not found", "bg-zinc-100 text-zinc-700 ring-zinc-200"],
  error: ["Error", "bg-red-50 text-red-800 ring-red-200"],
} as const;

function Badge({ children, tone, title }: { children: React.ReactNode; tone: string; title?: string }) {
  return (
    <span title={title} className={`rounded px-1.5 py-0.5 text-xs font-medium ring-1 ${tone}`}>
      {children}
    </span>
  );
}

/** The fields' blocks of a parse result, fetched when first wanted and kept per id. */
function useBlocks(parseResultId: string | null, wanted: boolean) {
  const [cache, setCache] = useState<Record<string, Block[] | "error">>({});
  const have = parseResultId !== null && parseResultId in cache;
  useEffect(() => {
    if (!wanted || parseResultId === null || have) return;
    let live = true;
    api<ParseResponse>(`/parse_results/${parseResultId}`).then(
      (p) => live && setCache((c) => ({ ...c, [parseResultId]: p.result.chunks.flatMap((ch) => ch.blocks) })),
      () => live && setCache((c) => ({ ...c, [parseResultId]: "error" })),
    );
    return () => {
      live = false;
    };
  }, [wanted, parseResultId, have]);
  return parseResultId === null ? undefined : cache[parseResultId];
}

/** The model's context as text: a block's content, or for a table row id (`p3-b2.r4`) that row's cells. */
function contextText(id: string, byId: Map<string, Block>) {
  const row = /^(.*)\.r(\d+)$/.exec(id);
  const block = byId.get(row ? row[1] : id);
  if (!block) return null;
  if (row) {
    const r = Number(row[2]);
    return (block.cells ?? [])
      .filter((c) => c.row <= r && r < c.row + c.row_span)
      .sort((a, b) => a.col - b.col)
      .map((c) => c.text)
      .join(" | ");
  }
  return block.content || block.description || block.figure_text || "";
}

function boxesOf(evidence: ExtractEvidence[]): EvidenceBox[] {
  return evidence.flatMap((e) => {
    const bbox = e.cell?.bbox ?? e.bbox;
    return bbox ? [{ page: bbox.page, bbox }] : [];
  });
}

/**
 * The extraction's fields in schema order, grouped by parent object. Selecting a field opens its details and sends
 * its evidence boxes up for the page images, when the viewer shows the parse the run read.
 */
type Filter = "all" | "below" | "review";
const DEFAULT_THRESHOLD = 80; // percent

/** Extraction confidence in whole percent (as displayed), or null when the field is not scored. */
const scoreOf = (f: ExtractField) => {
  const x = f.granular_confidence.extract_confidence;
  return typeof x === "number" ? Math.round(x * 100) : null;
};
const isBelow = (f: ExtractField, threshold: number) => {
  const score = scoreOf(f);
  return score !== null && score < threshold;
};
const needsReview = (f: ExtractField) => f.status !== "verified" || f.confidence === "low";

function passes(f: ExtractField, filter: Filter, threshold: number) {
  if (filter === "below") return isBelow(f, threshold);
  return filter === "review" ? needsReview(f) : true;
}
const rowShown = (list: ListData, index: number, filter: Filter, threshold: number) =>
  rowCells(list, index).some((c) => passes(c.field, filter, threshold));

export function ResultsView({
  out,
  showConfidence,
  viewerParseId,
  onEvidence,
}: {
  out: ExtractionOut;
  showConfidence: boolean;
  viewerParseId: string | null;
  onEvidence: (boxes: EvidenceBox[] | null) => void;
}) {
  const [open, setOpen] = useState<string | null>(null);
  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD);
  const [chosen, setFilter] = useState<Filter>("all");
  const filter: Filter = !showConfidence && chosen === "below" ? "all" : chosen; // no threshold without scores shown
  const titles = useMemo(() => titlesOf(out.schema), [out.schema]);
  const tree = useMemo(() => treeOf(out.fields ?? {}, out.lists, out.result), [out.fields, out.lists, out.result]);
  const sameParse = out.parse_result_id !== null && out.parse_result_id === viewerParseId;
  const wantBlocks = open !== null && out.fields?.[open]?.status === "not_found";
  const blocks = useBlocks(out.parse_result_id, wantBlocks);

  useEffect(() => () => onEvidence(null), [onEvidence]); // another run, or none: nothing is highlighted

  const toggle = (path: string, field: ExtractField) => {
    const next = open === path ? null : path;
    setOpen(next);
    const boxes = next && sameParse ? boxesOf(field.evidence) : [];
    onEvidence(boxes.length ? boxes : null);
  };

  const all = Object.values(out.fields ?? {});
  const counts = {
    total: all.length,
    below: all.filter((f) => passes(f, "below", threshold)).length,
    unscored: all.filter((f) => scoreOf(f) === null).length,
    review: all.filter(needsReview).length,
  };

  /** A filter or threshold change hides rows; a selected field that goes with them is deselected, highlights too. */
  const refilter = (nextFilter: Filter, nextThreshold: number) => {
    setFilter(nextFilter);
    setThreshold(nextThreshold);
    const f = open ? out.fields?.[open] : undefined;
    if (open && (!f || !passes(f, nextFilter, nextThreshold))) {
      setOpen(null);
      onEvidence(null);
    }
  };
  const listShown = (l: ListData) =>
    filter === "all" || (filter === "review" && (!!l.record?.error || l.inners.some((i) => !!i.record.error))) ||
    [...l.rows.keys()].some((i) => rowShown(l, i, filter, threshold));
  const shown = (n: Node): boolean => (n.list ? listShown(n.list) : n.field ? passes(n.field, filter, threshold) : n.children.some(shown));

  const label = (n: Node) => titles.get(n.path) ?? humanize(n.key);
  const render = (n: Node, depth: number) => {
    if (!shown(n)) return null;
    if (n.list) {
      return (
        <li key={n.path} className="list-none">
          <ListBlock
            list={n.list}
            label={label(n)}
            columnLabel={(key, inner = "") => {
              if (key === "value") return "Value";
              const dotted = [n.path, inner, key].filter(Boolean).join(".");
              return titles.get(dotted) ?? humanize(key.replace(/\./g, " "));
            }}
            innerLabel={(rel) => titles.get(`${n.path}.${rel}`) ?? humanize(rel.split(".").pop()!)}
            showConfidence={showConfidence}
            threshold={threshold}
            filter={filter}
            open={open}
            onToggle={toggle}
            sameParse={sameParse}
            blocks={blocks}
          />
        </li>
      );
    }
    if (n.field) {
      return (
        <FieldRow
          key={n.path}
          node={n}
          label={label(n)}
          field={n.field}
          showConfidence={showConfidence}
          dim={showConfidence && isBelow(n.field, threshold)}
          open={open === n.path}
          onToggle={() => toggle(n.path, n.field!)}
          sameParse={sameParse}
          blocks={blocks}
        />
      );
    }
    return (
      <li key={n.path} className="list-none">
        <p className="bg-zinc-50 px-2.5 py-1 text-xs font-medium text-zinc-600" style={{ paddingLeft: 10 + depth * 14 }}>
          {label(n)}
        </p>
        <ul className="ml-3.5 border-l border-zinc-100">{n.children.map((c) => render(c, depth + 1))}</ul>
      </li>
    );
  };

  if (!out.fields) return <p className="text-xs text-zinc-500">This run has no fields yet.</p>;
  const filters: [Filter, string, number][] = [
    ["all", "All fields", counts.total],
    ...(showConfidence ? [["below", "Below threshold", counts.below] as [Filter, string, number]] : []),
    ["review", "Needs review", counts.review],
  ];
  const segmented = (
    <div role="radiogroup" aria-label="Show fields" className="inline-flex flex-wrap rounded-md bg-zinc-100 p-0.5 text-xs">
      {filters.map(([f, name, n]) => (
        <button
          key={f}
          type="button"
          role="radio"
          aria-checked={filter === f}
          onClick={() => refilter(f, threshold)}
          className={`rounded px-2.5 py-1 font-medium ${
            filter === f ? "bg-white text-zinc-900 shadow-sm" : "text-zinc-500 hover:text-zinc-800"
          }`}
        >
          {name} ({n})
        </button>
      ))}
    </div>
  );
  return (
    <div className="space-y-2">
      {showConfidence ? (
        <div className="space-y-2 rounded-md border border-zinc-200 p-2.5">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <label htmlFor="extract-threshold" className="text-xs font-medium text-zinc-700">
              Confidence ≥ {threshold}%
            </label>
            <input
              id="extract-threshold"
              type="range"
              min={0}
              max={100}
              step={1}
              value={threshold}
              onChange={(e) => refilter(filter, Number(e.target.value))}
              className="w-40"
            />
            <span className="text-xs text-zinc-500">{counts.total} fields</span>
            <span className="rounded bg-amber-50 px-1.5 py-0.5 text-xs font-medium text-amber-900 ring-1 ring-amber-200">
              {counts.below} below {threshold}%
            </span>
            {counts.unscored > 0 && <span className="text-xs text-zinc-400">{counts.unscored} not scored</span>}
          </div>
          {segmented}
        </div>
      ) : (
        segmented
      )}
      {tree.children.some(shown) ? (
        <ul className="divide-y divide-zinc-100 rounded-md border border-zinc-200">
          {tree.children.map((c) => render(c, 0))}
        </ul>
      ) : (
        <p className="text-xs text-zinc-500">No fields match this filter.</p>
      )}
    </div>
  );
}

const ROWS_PER_PAGE = 50;
const number = (x: number | null) => (x === null ? "—" : x.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 4 }));

function CheckLine({ check }: { check: ListCheck }) {
  const leaf = check.sum_of.split("[]").pop()?.replace(/^\./, "") || check.sum_of;
  const sums = `Sum of ${leaf} ${number(check.sum)} ${check.status === "failed" ? "≠" : "="} ${check.field} ${number(check.value)}`;
  if (check.status === "passed") return <p className="text-xs text-emerald-800">{sums} ✓</p>;
  if (check.status === "failed") return <p className="text-xs font-medium text-red-700">{sums} ✗</p>;
  return <p className="text-xs text-amber-800">{sums}: incomplete (a value is missing or unverified)</p>;
}

/** The list's source, as the header names it: "table p1-b7", "tables p1-b7, p2-b1" or "text". */
function sourceOf(record: ListRecord) {
  if (record.route === "text") return "text";
  return `${record.tables.length === 1 ? "table" : "tables"} ${record.tables.join(", ")}`;
}

/** A list's notes: its error and its checks. */
function ListNotes({ record }: { record: ListRecord | undefined }) {
  return (
    <>
      {record?.error && <p className="text-xs text-red-700">{record.error.message}</p>}
      {record?.checks.map((c) => <CheckLine key={`${c.field}|${c.sum_of}`} check={c} />)}
    </>
  );
}

/** A list as a table: item fields are the columns, one row per item, 50 rows to a page. A cell selects like a field row. */
function ListBlock({
  list,
  label,
  columnLabel,
  innerLabel,
  showConfidence,
  threshold,
  filter,
  open,
  onToggle,
  sameParse,
  blocks,
}: {
  list: ListData;
  label: string;
  columnLabel: (key: string, inner?: string) => string;
  innerLabel: (rel: string) => string;
  showConfidence: boolean;
  threshold: number;
  filter: Filter;
  open: string | null;
  onToggle: (path: string, field: ExtractField) => void;
  sameParse: boolean;
  blocks: Block[] | "error" | undefined;
}) {
  const [page, setPage] = useState(0);
  const [expanded, setExpanded] = useState<ReadonlySet<number>>(new Set()); // outer rows whose inner lists are shown
  const { record } = list;
  const rows = [...list.rows.keys()].sort((a, b) => a - b).filter((i) => rowShown(list, i, filter, threshold));
  const last = Math.max(0, Math.ceil(rows.length / ROWS_PER_PAGE) - 1);
  const at = Math.min(page, last);
  const visible = rows.slice(at * ROWS_PER_PAGE, (at + 1) * ROWS_PER_PAGE);
  const count = record?.items ?? list.rows.size;
  const selected = allCells(list).find((c) => c.path === open);
  const expandable = list.children.size > 0;
  const button = "rounded border border-zinc-300 bg-white px-2 py-0.5 text-xs font-medium text-zinc-700 enabled:hover:bg-zinc-50 disabled:opacity-40";
  const flip = (i: number) =>
    setExpanded((s) => {
      const next = new Set(s);
      if (!next.delete(i)) next.add(i);
      return next;
    });
  return (
    <div>
      <div className="space-y-0.5 bg-zinc-50 px-2.5 py-1.5">
        <p className="flex flex-wrap items-baseline gap-x-2 text-xs">
          <span className="font-medium text-zinc-700">{label}</span>
          <span className="text-zinc-500">
            {count} {count === 1 ? "item" : "items"}
          </span>
          {record && <span className="text-zinc-500">· {sourceOf(record)}</span>}
          {record?.truncated && <span className="font-medium text-amber-800">· cut at {count} items</span>}
        </p>
        <ListNotes record={record} />
        {list.inners.map(({ rel, record: inner }) => {
          const withItems = [...list.children.values()].filter((m) => (m.get(rel)?.rows.size ?? 0) > 0).length;
          return (
            <div key={rel} className="space-y-0.5 border-l-2 border-zinc-200 pl-2">
              <p className="flex flex-wrap items-baseline gap-x-2 text-xs">
                <span className="font-medium text-zinc-700">{innerLabel(rel)}</span>
                <span className="text-zinc-500">
                  {inner.items} {inner.items === 1 ? "item" : "items"} in {withItems} of {count} {count === 1 ? "parent" : "parents"}
                </span>
                <span className="text-zinc-500">· {sourceOf(inner)}</span>
                {inner.truncated && <span className="font-medium text-amber-800">· cut at {inner.items} items</span>}
              </p>
              <ListNotes record={inner} />
            </div>
          );
        })}
      </div>
      {list.rows.size === 0 ? (
        <p className="px-2.5 py-1.5 text-xs text-zinc-500">No items</p>
      ) : (
        <>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-y border-zinc-100 text-zinc-500">
                  {expandable && <th className="w-6 px-1 py-1" />}
                  <th className="px-2.5 py-1 text-right font-normal tabular-nums">#</th>
                  {list.columns.map((key) => (
                    <th key={key} className="px-2.5 py-1 font-medium">
                      {columnLabel(key)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {visible.map((i) => {
                  const inside = list.inners.flatMap(({ rel }) => {
                    const inner = list.children.get(i)?.get(rel);
                    return inner && inner.rows.size > 0 ? [{ rel, inner }] : [];
                  });
                  const total = inside.reduce((n, x) => n + x.inner.rows.size, 0);
                  const shown = expanded.has(i);
                  return (
                    <Fragment key={i}>
                      <tr className="border-b border-zinc-100 last:border-0">
                        {expandable && (
                          <td className="px-1 py-1 align-top">
                            {total > 0 && (
                              <button
                                type="button"
                                aria-expanded={shown}
                                aria-label={`${shown ? "Hide" : "Show"} ${total} inner ${total === 1 ? "item" : "items"} of row ${i + 1}`}
                                onClick={() => flip(i)}
                                className="rounded px-1 text-zinc-500 hover:bg-zinc-100 hover:text-zinc-800"
                              >
                                {shown ? "▾" : "▸"} <span className="tabular-nums">{total}</span>
                              </button>
                            )}
                          </td>
                        )}
                        <td className="px-2.5 py-1 text-right align-top tabular-nums text-zinc-400">{i + 1}</td>
                        {list.columns.map((key) => {
                          const cell = list.rows.get(i)!.get(key);
                          return cell ? (
                            <ListCell
                              key={key}
                              cell={cell}
                              showConfidence={showConfidence}
                              dim={showConfidence && isBelow(cell.field, threshold)}
                              open={open === cell.path}
                              onToggle={() => onToggle(cell.path, cell.field)}
                            />
                          ) : (
                            <td key={key} />
                          );
                        })}
                      </tr>
                      {shown && total > 0 && (
                        <tr className="border-b border-zinc-100 bg-zinc-50/50 last:border-0">
                          <td colSpan={list.columns.length + 2} className="space-y-2 py-1.5 pl-8 pr-2.5">
                            {inside.map(({ rel, inner }) => (
                              <div key={rel} className="space-y-0.5">
                                <p className="text-xs font-medium text-zinc-600">{innerLabel(rel)}</p>
                                <InnerList
                                  list={inner}
                                  columnLabel={(key) => columnLabel(key, rel)}
                                  showConfidence={showConfidence}
                                  threshold={threshold}
                                  filter={filter}
                                  open={open}
                                  onToggle={onToggle}
                                />
                              </div>
                            ))}
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
          {rows.length > ROWS_PER_PAGE && (
            <div className="flex items-center gap-2 px-2.5 py-1.5 text-xs text-zinc-600">
              <button type="button" disabled={at === 0} onClick={() => setPage(at - 1)} className={button}>
                Previous
              </button>
              <span className="tabular-nums">
                Rows {at * ROWS_PER_PAGE + 1}–{at * ROWS_PER_PAGE + visible.length} of {rows.length}
              </span>
              <button type="button" disabled={at === last} onClick={() => setPage(at + 1)} className={button}>
                Next
              </button>
            </div>
          )}
        </>
      )}
      {selected && (
        <FieldDetails path={selected.path} field={selected.field} showConfidence={showConfidence} sameParse={sameParse} blocks={blocks} />
      )}
    </div>
  );
}

/** One parent's inner list: a table of its items, or for a list of single values a comma-joined line of selectable values. */
function InnerList({
  list,
  columnLabel,
  showConfidence,
  threshold,
  filter,
  open,
  onToggle,
}: {
  list: ListData;
  columnLabel: (key: string) => string;
  showConfidence: boolean;
  threshold: number;
  filter: Filter;
  open: string | null;
  onToggle: (path: string, field: ExtractField) => void;
}) {
  const rows = [...list.rows.keys()].sort((a, b) => a - b).filter((i) => rowShown(list, i, filter, threshold));
  if (rows.length === 0) return <p className="text-xs text-zinc-500">No items match this filter.</p>;
  if (list.columns.length === 1 && list.columns[0] === "value") {
    return (
      <p className="flex flex-wrap items-baseline text-sm">
        {rows.map((i, n) => {
          const cell = list.rows.get(i)!.get("value")!;
          const { field } = cell;
          const dim = showConfidence && isBelow(field, threshold);
          const pick = () => onToggle(cell.path, field);
          return (
            <span key={i}>
              <span
                role="button"
                tabIndex={0}
                aria-expanded={open === cell.path}
                title={`${cell.path}: ${STATUS[field.status][0]}`}
                onClick={pick}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    pick();
                  }
                }}
                className={`cursor-pointer rounded px-1 hover:bg-zinc-100 ${dim ? "bg-amber-50/60 shadow-[inset_2px_0_0_var(--color-amber-400)]" : ""} ${
                  open === cell.path ? "bg-amber-50" : ""
                } ${field.status === "unverified" ? "text-amber-900" : field.value === null ? "text-zinc-400" : "text-zinc-900"}`}
              >
                {field.status === "error" ? "Error" : valueText(field.value)}
                {field.status === "unverified" && <span className="ml-1 text-xs">(unverified)</span>}
              </span>
              {n < rows.length - 1 && <span className="text-zinc-400">,</span>}{" "}
            </span>
          );
        })}
      </p>
    );
  }
  return (
    <table className="w-full border-collapse text-left text-xs">
      <thead>
        <tr className="border-y border-zinc-100 text-zinc-500">
          <th className="px-2.5 py-1 text-right font-normal tabular-nums">#</th>
          {list.columns.map((key) => (
            <th key={key} className="px-2.5 py-1 font-medium">
              {columnLabel(key)}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((i) => (
          <tr key={i} className="border-b border-zinc-100 last:border-0">
            <td className="px-2.5 py-1 text-right align-top tabular-nums text-zinc-400">{i + 1}</td>
            {list.columns.map((key) => {
              const cell = list.rows.get(i)!.get(key);
              return cell ? (
                <ListCell
                  key={key}
                  cell={cell}
                  showConfidence={showConfidence}
                  dim={showConfidence && isBelow(cell.field, threshold)}
                  open={open === cell.path}
                  onToggle={() => onToggle(cell.path, cell.field)}
                />
              ) : (
                <td key={key} />
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function ListCell({
  cell,
  showConfidence,
  dim,
  open,
  onToggle,
}: {
  cell: Cell;
  showConfidence: boolean;
  dim: boolean; // scored below the threshold
  open: boolean;
  onToggle: () => void;
}) {
  const { field } = cell;
  const [statusLabel] = STATUS[field.status];
  const extract = field.granular_confidence.extract_confidence;
  const scored = field.status === "verified" || field.status === "unverified";
  const tone =
    field.status === "unverified"
      ? "text-amber-900"
      : field.status === "error"
        ? "text-red-700"
        : field.value === null
          ? "text-zinc-400"
          : "text-zinc-900";
  return (
    <td
      role="button"
      tabIndex={0}
      aria-expanded={open}
      title={`${cell.path}: ${statusLabel}${field.status === "unverified" ? ", not in result" : ""}`}
      onClick={onToggle}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onToggle();
        }
      }}
      className={`cursor-pointer px-2.5 py-1 align-top hover:bg-zinc-50 ${dim ? "bg-amber-50/60 shadow-[inset_2px_0_0_var(--color-amber-400)]" : ""} ${
        open ? "bg-amber-50" : ""
      }`}
    >
      <span className={`break-words text-sm ${tone}`}>
        {field.status === "error" ? "Error" : valueText(field.value)}
        {field.status === "unverified" && <span className="ml-1 text-xs">(unverified)</span>}
      </span>
      {showConfidence && scored && (
        <span className="ml-1.5 inline-flex items-center gap-1">
          <Badge tone={field.confidence === "high" ? "bg-emerald-50 text-emerald-800 ring-emerald-200" : "bg-red-50 text-red-700 ring-red-200"}>
            {extract !== null ? pct(extract) : "n/a"}
          </Badge>
        </span>
      )}
    </td>
  );
}

function FieldRow({
  node,
  label,
  field,
  showConfidence,
  dim,
  open,
  onToggle,
  sameParse,
  blocks,
}: {
  node: Node;
  label: string;
  field: ExtractField;
  showConfidence: boolean;
  dim: boolean; // scored below the threshold
  open: boolean;
  onToggle: () => void;
  sameParse: boolean;
  blocks: Block[] | "error" | undefined;
}) {
  const [statusLabel, tone] = STATUS[field.status];
  const scored = field.status === "verified" || field.status === "unverified";
  const extract = field.granular_confidence.extract_confidence;
  const weakest = field.granular_confidence.weakest;
  return (
    <li className="list-none">
      <div
        role="button"
        tabIndex={0}
        aria-expanded={open}
        title={node.path}
        onClick={onToggle}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onToggle();
          }
        }}
        className={`cursor-pointer space-y-1 px-2.5 py-1.5 hover:bg-zinc-50 ${
          dim ? "border-l-2 border-amber-400 bg-amber-50/60" : ""
        } ${open ? "bg-amber-50" : ""}`}
      >
        <div className="flex flex-wrap items-baseline gap-x-2">
          <span className="text-xs text-zinc-500">{label}</span>
          <span className={`min-w-0 break-words text-sm ${field.value === null ? "text-zinc-400" : "text-zinc-900"}`}>
            {valueText(field.value)}
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <Badge tone={tone}>{statusLabel}</Badge>
          {field.status === "unverified" && <span className="text-xs text-amber-800">not in result</span>}
          {field.repaired && <span className="rounded bg-zinc-100 px-1.5 py-0.5 text-xs text-zinc-600">repaired</span>}
          {showConfidence && scored && (
            <>
              <Badge
                tone={field.confidence === "high" ? "bg-emerald-50 text-emerald-800 ring-emerald-200" : "bg-red-50 text-red-700 ring-red-200"}
              >
                {field.confidence === "high" ? "High" : "Low"}
              </Badge>
              <span className="text-xs text-zinc-500">
                {extract !== null ? `Extraction confidence ${pct(extract)}` : "Not scored"}
              </span>
              {weakest && <span className="text-xs text-zinc-500">· weakest: {WEAKEST[weakest]}</span>}
            </>
          )}
          {field.status === "error" && field.error && (
            <span className="text-xs text-red-700">
              {field.error.code}: {field.error.message}
            </span>
          )}
        </div>
      </div>
      {open && <FieldDetails path={node.path} field={field} showConfidence={showConfidence} sameParse={sameParse} blocks={blocks} />}
    </li>
  );
}

function FieldDetails({
  path,
  field,
  showConfidence,
  sameParse,
  blocks,
}: {
  path: string;
  field: ExtractField;
  showConfidence: boolean;
  sameParse: boolean;
  blocks: Block[] | "error" | undefined;
}) {
  const parse = field.granular_confidence.parse_confidence;
  const byId = useMemo(() => new Map(Array.isArray(blocks) ? blocks.map((b) => [b.id, b]) : []), [blocks]);
  return (
    <div className="space-y-2 border-t border-amber-100 bg-amber-50/50 px-2.5 py-2 text-xs text-zinc-700">
      <p>
        <code className="font-mono text-zinc-900">{path}</code>
        {showConfidence && (
          <span className="ml-2">Source reading: {parse !== null ? pct(parse) : "Not scored"}</span>
        )}
      </p>
      {field.evidence.length > 0 && !sameParse && (
        <p className="rounded border border-amber-200 bg-amber-50 px-2 py-1 text-amber-900">
          The evidence is on an earlier parse of this document: Re-run to see it on this one.
        </p>
      )}
      {field.evidence.map((e, i) => (
        <div key={i} className="rounded border border-zinc-200 bg-white p-2">
          <p className="whitespace-pre-wrap text-zinc-800">“{e.quote}”</p>
          <p className="mt-1 flex flex-wrap gap-x-2 text-zinc-500">
            <span>{e.match === "exact" ? "Exact quote" : e.match === "fuzzy" ? "Close match" : "Quote not found"}</span>
            <span>
              Value check:{" "}
              {e.value_check === "match" ? "matches" : e.value_check === "mismatch" ? "does not match" : "not checkable"}
            </span>
            <span>
              Block {e.block_id}
              {e.bbox ? `, p. ${e.bbox.page}` : ""}
            </span>
            {e.cell && (
              <span>
                Table cell: row {e.cell.row + 1}, column {e.cell.col + 1}
              </span>
            )}
          </p>
        </div>
      ))}
      {field.status === "not_found" && (
        <div>
          <p className="font-medium text-zinc-800">What the model saw</p>
          {field.context_blocks.length === 0 ? (
            <p className="text-zinc-500">No context was recorded.</p>
          ) : blocks === undefined ? (
            <p className="text-zinc-500">Loading the document text…</p>
          ) : blocks === "error" ? (
            <p className="text-amber-800">The document text could not be loaded.</p>
          ) : (
            <ol className="mt-1 max-h-60 space-y-1 overflow-auto rounded border border-zinc-200 bg-white p-2">
              {field.context_blocks.map((id) => (
                <li key={id} className="whitespace-pre-wrap">
                  <span className="mr-1.5 font-mono text-zinc-400">{id}</span>
                  {contextText(id, byId) ?? <span className="text-zinc-400">(not in this parse)</span>}
                </li>
              ))}
            </ol>
          )}
        </div>
      )}
    </div>
  );
}

/** Citations worth showing: the quote holds the value (or can't be checked) and was matched; one per block, quote and cell. */
function citationsOf(evidence: ExtractEvidence[]) {
  const seen = new Set<string>();
  const out: { page: number; matching_text: string; bounding_boxes: { x: number; y: number; w: number; h: number }[] }[] = [];
  for (const e of evidence) {
    if (e.value_check === "mismatch" || e.match === null || !e.bbox) continue;
    const key = JSON.stringify([e.block_id, e.quote, e.cell]);
    if (seen.has(key)) continue;
    seen.add(key);
    const { left, top, width, height, page } = e.bbox;
    out.push({ page, matching_text: e.quote, bounding_boxes: [{ x: left, y: top, w: width, h: height }] });
  }
  return out;
}

/** Sets `value` at a path like `paper.authors[0].name` in nested objects and arrays, creating what is missing. */
function nest(root: Record<string, unknown>, path: string, value: unknown) {
  const keys = [...path.matchAll(/\[(\d+)\]|([^.[\]]+)/g)].map((m) => (m[1] !== undefined ? Number(m[1]) : m[2]));
  let at = root as Record<string | number, unknown>;
  keys.forEach((key, i) => {
    if (i === keys.length - 1) {
      at[key] = value;
      return;
    }
    at[key] ??= typeof keys[i + 1] === "number" ? [] : {};
    at = at[key] as Record<string | number, unknown>;
  });
}

/** The tidy export: values nested like the schema under `data`, per-field metadata nested the same way. */
export function tidyResponse(out: ExtractionOut) {
  const field_metadata: Record<string, unknown> = {};
  for (const [path, f] of Object.entries(out.fields ?? {})) {
    const citation = citationsOf(f.evidence);
    const extract = f.granular_confidence?.extract_confidence ?? null;
    nest(field_metadata, path, {
      status: f.status,
      citation: citation.length ? citation : undefined,
      confidence: extract,
      extraction_confidence: extract,
      parse_confidence: f.granular_confidence?.parse_confidence ?? null,
      review: f.confidence,
      candidate: f.status === "unverified" ? f.value : undefined, // not in `data`, which holds verified values only
      error: f.status === "error" ? f.error : undefined,
    });
  }
  return {
    data: out.result,
    extraction_metadata: {
      extraction_id: out.extraction_id,
      document_id: out.document_id,
      parse_result_id: out.parse_result_id,
      status: out.status,
      schema_valid: out.schema_valid,
      schema_issues: out.schema_issues,
      lists: out.lists,
      model: out.model,
      bounding_box_units: "fraction of the page",
      field_metadata,
    },
  };
}

/** With confidence shown, the tidy response (values plus per-field metadata); otherwise only `data`. Copy and download use the text shown. */
export function JsonView({ out, showConfidence }: { out: ExtractionOut; showConfidence: boolean }) {
  const [copied, setCopied] = useState<"yes" | "failed" | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(timer.current), []);

  const text = useMemo(() => JSON.stringify(showConfidence ? tidyResponse(out) : { data: out.result }, null, 2), [showConfidence, out]);
  const unverified = Object.values(out.fields ?? {}).filter((f) => f.status === "unverified").length;

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied("yes");
    } catch {
      setCopied("failed");
    }
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setCopied(null), 1500);
  };
  const download = () => {
    const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `${out.extraction_id}${showConfidence ? "" : "-values"}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };
  const button = "rounded-md border border-zinc-300 bg-white px-2.5 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-50";
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        <span className="ml-auto flex gap-1.5">
          <button type="button" onClick={copy} className={button}>
            {copied === "yes" ? "Copied" : copied === "failed" ? "Copy failed" : "Copy"}
          </button>
          <button type="button" onClick={download} className={button}>
            Download
          </button>
        </span>
      </div>
      {!showConfidence && (
        <p className="text-xs text-zinc-500">
          Only verified values
          {unverified > 0 ? `; ${unverified} unverified candidate${unverified === 1 ? " is" : "s are"} in Extract Result` : ""}.
          {out.schema_valid === false && " Required fields that were not found are null here."}
        </p>
      )}
      {showConfidence && out.schema_valid === false && (
        <p className="text-xs text-zinc-500">Required fields that were not found are null in the result.</p>
      )}
      <pre className="max-h-[32rem] overflow-auto rounded-md border border-zinc-200 bg-zinc-50 p-2.5 font-mono text-[11px] leading-relaxed">
        {text}
      </pre>
    </div>
  );
}
