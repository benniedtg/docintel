"use client";

import { Fragment, useEffect, useMemo, useRef, useState } from "react";

import { saveExcel } from "@/lib/api";
import type { ExtractEvidence, ExtractField, ExtractionOut, ListRecord } from "@/lib/types";

type Json = Record<string, unknown>;
export type EvidenceBox = { page: number; bbox: { left: number; top: number; width: number; height: number } };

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

function valueText(v: NonNullable<ExtractField["value"]>) {
  return typeof v === "boolean" ? (v ? "Yes" : "No") : String(v);
}

function boxesOf(evidence: ExtractEvidence[]): EvidenceBox[] {
  return evidence.flatMap((e) => {
    const bbox = e.cell?.bbox ?? e.bbox;
    return bbox ? [{ page: bbox.page, bbox }] : [];
  });
}

/** Extraction confidence in whole percent (as displayed), or null when the field is not scored (shown empty, or an error). */
const scoreOf = (f: ExtractField) => {
  const x = f.status === "unverified" ? null : f.granular_confidence.extract_confidence;
  return typeof x === "number" ? Math.round(x * 100) : null;
};

/**
 * A field to look at: scored below the threshold (null: scores are hidden), a value whose quote is not in the
 * document as written, a value inferred rather than printed, or an error.
 */
const isFlagged = (f: ExtractField, threshold: number | null) => {
  if (f.status === "unverified" || f.status === "error" || f.inferred) return true;
  const score = scoreOf(f);
  return threshold !== null && score !== null && score < threshold;
};

/** 90% when the scored fields average 90% or more, else 80%: a weaker extraction flags its weakest fields, not all of them. */
function defaultThreshold(fields: ExtractField[]) {
  const scores = fields.map(scoreOf).filter((s): s is number => s !== null);
  const mean = scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : 100;
  return mean >= 90 ? 90 : 80;
}

/** Every field under a node: its own, its children's, or a list's cells. */
function fieldsOf(n: Node): ExtractField[] {
  if (n.list) return allCells(n.list).map((c) => c.field);
  return n.field ? [n.field] : n.children.flatMap(fieldsOf);
}

/** The paths of the nodes that collapse: groups of fields and lists. */
function groupPaths(n: Node): string[] {
  const own = n.path && !n.field ? [n.path] : [];
  return own.concat(n.list ? [] : n.children.flatMap(groupPaths));
}

/** `path` is the node at `group` or lies under it (a child field, or a cell of a list there). */
const under = (path: string, group: string) => path === group || path.startsWith(`${group}.`) || path.startsWith(`${group}[`);

const GRID = "grid grid-cols-[minmax(0,2fr)_minmax(0,3fr)_3rem] items-baseline gap-x-3 px-3 py-2";

function WarningIcon() {
  return (
    <svg viewBox="0 0 16 16" className="size-3.5" fill="none" stroke="currentColor" strokeWidth="1.5" aria-label="Flagged">
      <path d="M8 2.5 14 13H2L8 2.5Z" strokeLinejoin="round" />
      <path d="M8 6.5v3M8 11.2v.1" strokeLinecap="round" />
    </svg>
  );
}

function Chevron({ open }: { open: boolean }) {
  return (
    <svg viewBox="0 0 16 16" className={`size-3.5 transition ${open ? "" : "-rotate-90"}`} fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden>
      <path d="m4 6 4 4 4-4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

/** Keyboard selection for a row that acts as a button. */
const onEnter = (act: () => void) => (e: React.KeyboardEvent) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    act();
  }
};

/**
 * The extraction's fields in schema order, grouped by parent object: a label, its value, and for a flagged field its
 * confidence. Selecting a field shows its citation and sends its evidence boxes up for the page images, when the
 * viewer shows the parse the run read.
 */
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
  const [chosen, setChosen] = useState(() => defaultThreshold(Object.values(out.fields ?? {})));
  const threshold = showConfidence ? chosen : null;
  const [barOpen, setBarOpen] = useState(true); // the confidence slider and its summary
  const [excelError, setExcelError] = useState<string | null>(null);
  /** Fields scored below the slider's threshold, and fields flagged whatever it is: not verified, failed or inferred. */
  const counts = useMemo(() => {
    const all = Object.values(out.fields ?? {});
    const below = all.filter((f) => {
      const score = scoreOf(f);
      return score !== null && score < chosen;
    }).length;
    const unverified = all.filter((f) => f.status === "unverified" || f.status === "error").length;
    const inferred = all.filter((f) => f.inferred).length;
    return { total: all.length, below, unverified, inferred };
  }, [out.fields, chosen]);
  const [collapsed, setCollapsed] = useState<ReadonlySet<string>>(new Set());
  const titles = useMemo(() => titlesOf(out.schema), [out.schema]);
  const tree = useMemo(() => treeOf(out.fields ?? {}, out.lists, out.result), [out.fields, out.lists, out.result]);
  const groups = useMemo(() => groupPaths(tree), [tree]);
  const sameParse = out.parse_result_id !== null && out.parse_result_id === viewerParseId;

  useEffect(() => () => onEvidence(null), [onEvidence]); // another run, or none: nothing is highlighted

  const toggle = (path: string, field: ExtractField) => {
    const next = open === path ? null : path;
    setOpen(next);
    const boxes = next && sameParse ? boxesOf(field.evidence) : [];
    onEvidence(boxes.length ? boxes : null);
  };
  /** Collapsing the groups in `paths` deselects a field inside them, and its highlights. */
  const collapse = (paths: string[]) => {
    setCollapsed((s) => new Set([...s, ...paths]));
    if (open && paths.some((p) => under(open, p))) {
      setOpen(null);
      onEvidence(null);
    }
  };
  const flip = (path: string) => {
    if (!collapsed.has(path)) return collapse([path]);
    setCollapsed((s) => new Set([...s].filter((p) => p !== path)));
  };
  const allShut = groups.length > 0 && groups.every((p) => collapsed.has(p));

  const label = (n: Node) => titles.get(n.path) ?? humanize(n.key);
  const render = (n: Node, depth: number): React.ReactNode => {
    if (n.field) {
      return (
        <FieldRow
          key={n.path}
          label={label(n)}
          field={n.field}
          depth={depth}
          threshold={threshold}
          open={open === n.path}
          onToggle={() => toggle(n.path, n.field!)}
          sameParse={sameParse}
        />
      );
    }
    const fields = fieldsOf(n);
    const flagged = fields.filter((f) => isFlagged(f, threshold)).length;
    const items = n.list ? (n.list.record?.items ?? n.list.rows.size) : 0;
    const shut = collapsed.has(n.path);
    return (
      <li key={n.path} className="list-none">
        <div
          role="button"
          tabIndex={0}
          aria-expanded={!shut}
          onClick={() => flip(n.path)}
          onKeyDown={onEnter(() => flip(n.path))}
          className={`${GRID} cursor-pointer hover:bg-shade/50`}
        >
          <span className="flex min-w-0 items-center gap-2 text-ink" style={{ paddingLeft: depth * 20 }}>
            <span className="flex w-4 shrink-0 justify-center text-ink-muted">
              <Chevron open={!shut} />
            </span>
            <span className="break-words">{label(n)}</span>
          </span>
          <span className="text-ink-muted">
            {n.list ? `${items} ${items === 1 ? "item" : "items"}` : `${fields.length} ${fields.length === 1 ? "field" : "fields"}`}
            {flagged > 0 && <span className="text-warn">, {flagged} flagged</span>}
          </span>
          <span />
        </div>
        {!shut &&
          (n.list ? (
            <div style={{ paddingLeft: depth * 20 + 24 }}>
              <ListBlock
                list={n.list}
                columnLabel={(key, inner = "") => {
                  if (key === "value") return "Value";
                  const dotted = [n.path, inner, key].filter(Boolean).join(".");
                  return titles.get(dotted) ?? humanize(key.replace(/\./g, " "));
                }}
                innerLabel={(rel) => titles.get(`${n.path}.${rel}`) ?? humanize(rel.split(".").pop()!)}
                threshold={threshold}
                open={open}
                onToggle={toggle}
                sameParse={sameParse}
              />
            </div>
          ) : (
            <ul>{n.children.map((c) => render(c, depth + 1))}</ul>
          ))}
      </li>
    );
  };

  if (!out.fields) return <p className="text-xs text-ink-muted">This run has no fields yet.</p>;
  return (
    <div className="rounded-2xl edged">
      <div className="flex items-center justify-between gap-2 border-b border-edge px-3 py-1.5 text-xs text-ink-muted">
        {showConfidence ? (
          <button
            type="button"
            aria-expanded={barOpen}
            aria-controls="extract-confidence"
            onClick={() => setBarOpen((o) => !o)}
            title={barOpen ? "Hide the confidence slider" : "Show the confidence slider"}
            className="inline-flex items-center gap-1.5 rounded-md px-1 py-0.5 font-medium text-ink hover:bg-shade"
          >
            Confidence ≥ {chosen}%
            {!barOpen && <span className="font-normal text-warn">· {counts.below} below</span>}
            <svg viewBox="0 0 16 16" className={`size-3.5 text-ink-muted transition ${barOpen ? "rotate-180" : ""}`} fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden>
              <path d="m4 6 4 4 4-4" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
        ) : (
          <span />
        )}
        <span className="flex gap-1">
          {groups.length > 0 && (
            <button
              type="button"
              onClick={() => (allShut ? setCollapsed(new Set()) : collapse(groups))}
              className="rounded-md px-1.5 py-0.5 font-medium hover:bg-shade hover:text-ink"
            >
              {allShut ? "Expand all" : "Collapse all"}
            </button>
          )}
          <button
            type="button"
            title="Download the verified values: a sheet of the fields, and one per list"
            onClick={() => {
              setExcelError(null);
              saveExcel("extractions", out.extraction_id).catch((e) => setExcelError(e instanceof Error ? e.message : String(e)));
            }}
            className="rounded-md px-1.5 py-0.5 font-medium hover:bg-shade hover:text-ink"
          >
            Excel
          </button>
        </span>
      </div>
      {excelError && <p role="alert" className="border-b border-edge px-3 py-1.5 text-xs text-red-300">The download failed: {excelError}</p>}
      {showConfidence && barOpen && (
        <div id="extract-confidence" className="space-y-1.5 border-b border-edge px-3 pb-2.5 pt-1 text-xs">
          <input
            type="range"
            min={0}
            max={100}
            step={1}
            value={chosen}
            onChange={(e) => setChosen(Number(e.target.value))}
            aria-label="Flag fields below this confidence"
            className="w-full cursor-pointer accent-accent"
          />
          <p className="text-ink-muted">
            <span className={counts.below > 0 ? "font-medium text-warn" : "text-ink"}>
              {counts.below} of {counts.total} {counts.total === 1 ? "field" : "fields"} below {chosen}%
            </span>
            {counts.unverified > 0 && <span> · {counts.unverified} not verified against the document</span>}
            {counts.inferred > 0 && <span> · {counts.inferred} inferred, not printed</span>}
          </p>
        </div>
      )}
      <ul className="divide-y divide-edge text-sm">{tree.children.map((c) => render(c, 0))}</ul>
    </div>
  );
}

const ROWS_PER_PAGE = 50;
const number = (x: number | null) => (x === null ? "—" : x.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 4 }));

/** What may be wrong with a list: its error, a total its items don't add up to, items cut off at the limit. */
function ListNotes({ record, label }: { record: ListRecord | undefined; label?: string }) {
  if (!record) return null;
  const failed = record.checks.filter((c) => c.status === "failed");
  const notes = [
    ...(record.error ? [record.error.message] : []),
    ...failed.map((c) => `${humanize(c.sum_of.split("[]").pop()?.replace(/^\./, "") || c.sum_of)} adds up to ${number(c.sum)}, not ${humanize(c.field.split(".").pop()!)} ${number(c.value)}`),
    ...(record.truncated ? [`Only the first ${record.items} items were read`] : []),
  ];
  const removed = (record.removed ?? []).map((r) => {
    const amount = Object.values(r.item).find((v) => typeof v === "number");
    const text = Object.values(r.item).find((v) => typeof v === "string");
    return `Left out ${text ? `“${text}”` : "an item"}${typeof amount === "number" ? ` (${number(amount)})` : ""}: it is the total of the other items`;
  });
  return (
    <>
      {notes.map((note) => (
        <p key={note} className="px-3 py-1 text-xs text-red-300">
          {label ? `${label}: ` : ""}
          {note}
        </p>
      ))}
      {removed.map((note) => (
        <p key={note} className="px-3 py-1 text-xs text-ink-muted">
          {label ? `${label}: ` : ""}
          {note}
        </p>
      ))}
    </>
  );
}

/** A list as a table: item fields are the columns, one row per item, 50 rows to a page. A cell selects like a field row. */
function ListBlock({
  list,
  columnLabel,
  innerLabel,
  threshold,
  open,
  onToggle,
  sameParse,
}: {
  list: ListData;
  columnLabel: (key: string, inner?: string) => string;
  innerLabel: (rel: string) => string;
  threshold: number | null;
  open: string | null;
  onToggle: (path: string, field: ExtractField) => void;
  sameParse: boolean;
}) {
  const [page, setPage] = useState(0);
  const [expanded, setExpanded] = useState<ReadonlySet<number>>(new Set()); // outer rows whose inner lists are shown
  const rows = [...list.rows.keys()].sort((a, b) => a - b);
  const last = Math.max(0, Math.ceil(rows.length / ROWS_PER_PAGE) - 1);
  const at = Math.min(page, last);
  const visible = rows.slice(at * ROWS_PER_PAGE, (at + 1) * ROWS_PER_PAGE);
  const selected = allCells(list).find((c) => c.path === open);
  const expandable = list.children.size > 0;
  const button = "rounded-md px-2 py-0.5 text-xs font-medium text-ink btn disabled:opacity-40";
  const flip = (i: number) =>
    setExpanded((s) => {
      const next = new Set(s);
      if (!next.delete(i)) next.add(i);
      return next;
    });
  return (
    <div className="pb-2">
      <ListNotes record={list.record} />
      {list.inners.map(({ rel, record }) => (
        <ListNotes key={rel} record={record} label={innerLabel(rel)} />
      ))}
      {list.rows.size === 0 ? (
        <p className="px-3 py-1.5 text-xs text-ink-muted">No items</p>
      ) : (
        <>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-edge text-ink-muted">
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
                      <tr className="border-b border-edge last:border-0">
                        {expandable && (
                          <td className="px-1 py-1 align-top">
                            {total > 0 && (
                              <button
                                type="button"
                                aria-expanded={shown}
                                aria-label={`${shown ? "Hide" : "Show"} ${total} inner ${total === 1 ? "item" : "items"} of row ${i + 1}`}
                                onClick={() => flip(i)}
                                className="rounded px-1 text-ink-muted hover:bg-shade hover:text-ink"
                              >
                                {shown ? "▾" : "▸"} <span className="tabular-nums">{total}</span>
                              </button>
                            )}
                          </td>
                        )}
                        <td className="px-2.5 py-1 text-right align-top tabular-nums text-ink-muted">{i + 1}</td>
                        {list.columns.map((key) => {
                          const cell = list.rows.get(i)!.get(key);
                          return cell ? (
                            <ListCell
                              key={key}
                              cell={cell}
                              threshold={threshold}
                              open={open === cell.path}
                              onToggle={() => onToggle(cell.path, cell.field)}
                            />
                          ) : (
                            <td key={key} />
                          );
                        })}
                      </tr>
                      {shown && total > 0 && (
                        <tr className="border-b border-edge bg-shade/40 last:border-0">
                          <td colSpan={list.columns.length + 2} className="space-y-2 py-1.5 pl-8 pr-2.5">
                            {inside.map(({ rel, inner }) => (
                              <div key={rel} className="space-y-0.5">
                                <p className="text-xs font-medium text-ink-muted">{innerLabel(rel)}</p>
                                <InnerList
                                  list={inner}
                                  columnLabel={(key) => columnLabel(key, rel)}
                                  threshold={threshold}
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
            <div className="flex items-center gap-2 px-2.5 py-1.5 text-xs text-ink-muted">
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
      {selected && <Citation field={selected.field} sameParse={sameParse} />}
    </div>
  );
}

/** One parent's inner list: a table of its items, or for a list of single values a comma-joined line of selectable values. */
function InnerList({
  list,
  columnLabel,
  threshold,
  open,
  onToggle,
}: {
  list: ListData;
  columnLabel: (key: string) => string;
  threshold: number | null;
  open: string | null;
  onToggle: (path: string, field: ExtractField) => void;
}) {
  const rows = [...list.rows.keys()].sort((a, b) => a - b);
  if (list.columns.length === 1 && list.columns[0] === "value") {
    return (
      <p className="flex flex-wrap items-baseline text-sm">
        {rows.map((i, n) => {
          const cell = list.rows.get(i)!.get("value")!;
          const { field } = cell;
          const flagged = isFlagged(field, threshold);
          const pick = () => onToggle(cell.path, field);
          return (
            <span key={i}>
              <span
                role="button"
                tabIndex={0}
                aria-expanded={open === cell.path}
                onClick={pick}
                onKeyDown={onEnter(pick)}
                className={`cursor-pointer rounded px-1 hover:bg-shade ${flagged ? "bg-warn/15 text-warn" : "text-ink"} ${
                  open === cell.path ? "ring-1 ring-accent" : ""
                }`}
              >
                <Value field={field} />
                {flagged && <Score field={field} threshold={threshold} />}
              </span>
              {n < rows.length - 1 && <span className="text-ink-muted">,</span>}{" "}
            </span>
          );
        })}
      </p>
    );
  }
  return (
    <table className="w-full border-collapse text-left text-xs">
      <thead>
        <tr className="border-b border-edge text-ink-muted">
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
          <tr key={i} className="border-b border-edge last:border-0">
            <td className="px-2.5 py-1 text-right align-top tabular-nums text-ink-muted">{i + 1}</td>
            {list.columns.map((key) => {
              const cell = list.rows.get(i)!.get(key);
              return cell ? (
                <ListCell
                  key={key}
                  cell={cell}
                  threshold={threshold}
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

/**
 * A value as shown: "Empty" for none, "Error" for a field the run could not extract. An unverified value is not in the
 * result either, so it is "Empty" here too; its citation says what the model gave.
 */
function Value({ field }: { field: ExtractField }) {
  if (field.status === "error") return <span className="text-red-300">Error</span>;
  if (field.value === null || field.status === "unverified") return <span className="italic text-ink-muted">Empty</span>;
  return <span className="break-words">{valueText(field.value)}</span>;
}

/** A flagged field's confidence, when scores are shown and the field has one. */
function Score({ field, threshold }: { field: ExtractField; threshold: number | null }) {
  const score = scoreOf(field);
  if (threshold === null || score === null) return null;
  return <span className="text-xs tabular-nums text-warn"> ({score}% sure)</span>;
}

function ListCell({
  cell,
  threshold,
  open,
  onToggle,
}: {
  cell: Cell;
  threshold: number | null;
  open: boolean;
  onToggle: () => void;
}) {
  const { field } = cell;
  const flagged = isFlagged(field, threshold);
  return (
    <td
      role="button"
      tabIndex={0}
      aria-expanded={open}
      onClick={onToggle}
      onKeyDown={onEnter(onToggle)}
      className={`cursor-pointer px-2.5 py-1 align-top text-sm hover:bg-shade/50 ${flagged ? "bg-warn/15 text-warn" : "text-ink"} ${
        open ? "ring-1 ring-inset ring-accent" : ""
      }`}
    >
      <Value field={field} />
      {flagged && <Score field={field} threshold={threshold} />}
    </td>
  );
}

function FieldRow({
  label,
  field,
  depth,
  threshold,
  open,
  onToggle,
  sameParse,
}: {
  label: string;
  field: ExtractField;
  depth: number;
  threshold: number | null;
  open: boolean;
  onToggle: () => void;
  sameParse: boolean;
}) {
  const flagged = isFlagged(field, threshold);
  const score = scoreOf(field);
  return (
    <li className="list-none">
      <div
        role="button"
        tabIndex={0}
        aria-expanded={open}
        onClick={onToggle}
        onKeyDown={onEnter(onToggle)}
        className={`${GRID} cursor-pointer hover:bg-shade/50 ${open ? "bg-accent/10 ring-1 ring-inset ring-accent" : ""}`}
      >
        <span className={`flex min-w-0 items-baseline gap-2 ${flagged ? "text-warn" : "text-ink"}`} style={{ paddingLeft: depth * 20 }}>
          <span className="flex w-4 shrink-0 justify-center self-center">{flagged && <WarningIcon />}</span>
          <span className="break-words">{label}</span>
        </span>
        <span className="min-w-0 text-ink-muted">
          <Value field={field} />
        </span>
        <span className="text-right tabular-nums text-warn">{flagged && threshold !== null && score !== null ? `${score}%` : ""}</span>
      </div>
      {open && (
        <div style={{ paddingLeft: depth * 20 + 24 }}>
          <Citation field={field} sameParse={sameParse} />
        </div>
      )}
    </li>
  );
}

/** What backs a value: each quote the model cited that was found in the document, with its page; or why there is none. */
function Citation({ field, sameParse }: { field: ExtractField; sameParse: boolean }) {
  const seen = new Set<string>();
  const quotes = field.evidence.filter((e) => {
    const key = `${e.quote}|${e.address ?? e.bbox?.page ?? ""}`;
    if (e.match === null || e.value_check === "mismatch" || seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  const none =
    field.status === "error"
      ? (field.error?.message ?? "The run could not extract this field.")
      : field.value === null
        ? "Not in the document."
        : field.status === "unverified"
          ? `Left out: the model gave “${valueText(field.value)}”, which is not in the document as written.`
          : "No citation.";
  return (
    <div className="space-y-1 px-3 pb-2 text-xs">
      {quotes.length === 0 ? (
        <p className={field.status === "error" ? "text-red-300" : "text-ink-muted"}>{none}</p>
      ) : (
        quotes.map((e, i) => (
          <p key={i} className="rounded-lg px-2 py-1 text-ink well">
            <span className="whitespace-pre-wrap">“{e.quote}”</span>
            {e.bbox && <span className="ml-2 text-ink-muted">{e.address ?? `p. ${e.bbox.page}`}</span>}
          </p>
        ))
      )}
      {field.refused && field.value !== null && (
        <p className="text-warn">
          Left out: “{valueText(field.value)}” only repeats {humanize(field.refused.same_as.replace(/\./g, " "))}, read from the same place.
        </p>
      )}
      {field.inferred && quotes.length > 0 && (
        <p className="text-warn">Not printed in the document: inferred from {quotes.length === 1 ? "this line" : "these lines"}.</p>
      )}
      {field.derived && quotes.length > 0 && (
        <p className="text-ink-muted">The sum of the {humanize(field.derived.sum_of.split("[]")[0]).toLowerCase()}, as printed here.</p>
      )}
      {quotes.length > 0 && !sameParse && (
        <p className="text-warn">This citation is on an earlier parse: re-run to highlight it on the page.</p>
      )}
    </div>
  );
}

/** Citations worth showing: the quote holds the value (or can't be checked) and was matched; one per block, quote and cell. */
function citationsOf(evidence: ExtractEvidence[]) {
  const seen = new Set<string>();
  const out: { page: number; cell?: string; matching_text: string; bounding_boxes: { x: number; y: number; w: number; h: number }[] }[] = [];
  for (const e of evidence) {
    if (e.value_check === "mismatch" || e.match === null || !e.bbox) continue;
    const key = JSON.stringify([e.block_id, e.quote, e.cell]);
    if (seen.has(key)) continue;
    seen.add(key);
    const { left, top, width, height, page } = e.bbox;
    out.push({ page, cell: e.address ?? undefined, matching_text: e.quote, bounding_boxes: [{ x: left, y: top, w: width, h: height }] });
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
      derived: f.derived, // filled by code from the list's printed sum
      inferred: f.inferred, // not printed: inferred from the cited lines (x-lexer-studio-infer)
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
  const button = "rounded-lg px-2.5 py-1 text-xs font-medium text-ink btn";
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
        <p className="text-xs text-ink-muted">
          Only verified values
          {unverified > 0 ? `; ${unverified} unverified candidate${unverified === 1 ? " is" : "s are"} in Extract Result` : ""}.
          {out.schema_valid === false && " Required values that were not found or not confirmed are null here."}
        </p>
      )}
      {showConfidence && out.schema_valid === false && (
        <p className="text-xs text-ink-muted">Required values that were not found or not confirmed are null in the result.</p>
      )}
      <pre className="max-h-[32rem] overflow-auto whitespace-pre-wrap rounded-xl p-3 font-mono text-[11px] leading-relaxed wrap-anywhere well">
        {text}
      </pre>
    </div>
  );
}
