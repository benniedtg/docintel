"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { AnswerText } from "@/components/AnswerText";
import { ConfirmDialog } from "@/components/ConfirmDialog";
import {
  ApiError,
  createConversation,
  deleteConversation,
  etaLabel,
  getConversation,
  listConversations,
  postMessage,
} from "@/lib/api";
import { filterText } from "@/lib/notebook";
import type {
  ChatCitation,
  ChatMessage,
  Conversation,
  ConversationDetail,
  NotebookFile,
  NotebookFilter,
  NotebookScope,
} from "@/lib/types";

const RETRY_MS = 15_000; // while the model server starts
const MAX_QUESTION = 1000;

type Failed = { code: string; message: string; etaS: number | null; content: string };

/** What the viewer is asked to show for a citation. */
export type OpenedCitation = { key: string; documentId: string; parseResultId: string; blocks: ChatCitation["blocks"] };

const STATUS = {
  verified: { label: "Verified", style: "border-emerald-400/30 bg-emerald-400/15 text-emerald-300" },
  unverified: { label: "Not verified: check the quotes", style: "border-amber-400/30 bg-amber-400/15 text-amber-200" },
  not_found: { label: "Not found in these files", style: "border-transparent text-ink neu-inset" },
} as const;

const MATCH = { exact: "Exact quote", fuzzy: "Close match" } as const;

const pagesLabel = (pages: number[]) => (pages.length === 1 ? `p. ${pages[0]}` : `pp. ${pages[0]}–${pages[pages.length - 1]}`);
const openable = (c: ChatCitation) => !c.removed && c.match !== null && c.blocks.length > 0 && !!c.document_id && !!c.parse_result_id;

function failure(e: unknown, content: string): Failed {
  return e instanceof ApiError
    ? { code: e.code, message: e.message, etaS: e.etaS, content }
    : { code: "error", message: String(e), etaS: null, content };
}

/** An error in words, with whether the question is asked again on its own. */
function describe(f: Failed): [title: string, detail: string] {
  switch (f.code) {
    case "model_server_starting":
      return [`Starting the model server (${etaLabel(f.etaS ?? 0)})…`, "This question is asked again on its own."];
    case "model_server_unavailable":
      return ["Answers unavailable", f.message];
    case "notebook_not_ready":
      return ["No file is ready yet", "Questions are answered once at least one file in scope has been parsed and indexed."];
    case "conversation_busy":
      return ["Still answering", "Another message in this conversation is being answered. Try again in a moment."];
    case "conversation_full":
      return ["This conversation is full", "A conversation holds at most 500 messages. Start a new conversation."];
    case "answer_failed":
      return ["No answer", f.message];
    case "invalid_filter":
      return ["A filter was refused", f.message];
    default:
      return ["The question failed", f.message];
  }
}

interface Props {
  notebookId: string;
  files: NotebookFile[];
  /** The scope a question is asked over: the ticked files and the chips' filters. */
  documentIds: string[];
  filters: NotebookFilter[];
  /** Changes whenever the scope does, so a count from an earlier question is not shown for another scope. */
  scopeKey: string;
  onScope: (scope: NotebookScope, scopeKey: string) => void;
  activeCitation: string | null;
  onOpen: (c: OpenedCitation) => void;
}

/** Conversations, the selected one's messages and the question box. Each answer says whether its quotes were checked,
 *  and numbers its citations; a citation opens in the viewer. */
export function NotebookChat({ notebookId, files, documentIds, filters, scopeKey, onScope, activeCitation, onOpen }: Props) {
  const [conversations, setConversations] = useState<Conversation[] | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<ConversationDetail | null>(null);
  const [version, setVersion] = useState(0); // bump to reload the list and the open conversation
  const [question, setQuestion] = useState("");
  const [sending, setSending] = useState<string | null>(null);
  const [failed, setFailed] = useState<Failed | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const picked = useRef(false); // the newest conversation is opened once; "New conversation" stays empty after
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let ignore = false;
    (async () => {
      const all: Conversation[] = [];
      let cursor: string | null = null;
      do {
        const page = await listConversations(notebookId, cursor);
        all.push(...page.conversations);
        cursor = page.next_cursor;
      } while (cursor && !ignore);
      return all;
    })()
      .then((all) => {
        if (ignore) return;
        setConversations(all);
        setLoadError(null);
        if (!picked.current) {
          picked.current = true;
          if (all.length) setSelected(all[0].id);
        }
      })
      .catch((e) => !ignore && setLoadError(e instanceof Error ? e.message : String(e)));
    return () => {
      ignore = true;
    };
  }, [notebookId, version]);

  useEffect(() => {
    if (!selected) return;
    let ignore = false;
    getConversation(notebookId, selected)
      .then((d) => {
        if (ignore) return;
        setDetail(d);
        setLoadError(null);
      })
      .catch((e) => !ignore && setLoadError(e instanceof Error ? e.message : String(e)));
    return () => {
      ignore = true;
    };
  }, [notebookId, selected, version]);

  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [detail, sending, failed]);

  const send = useCallback(
    async (content: string) => {
      setSending(content);
      setFailed(null);
      try {
        let id = selected;
        if (!id) {
          id = (await createConversation(notebookId)).id;
          setSelected(id);
          setVersion((v) => v + 1); // listed at once, even if this first question fails
        }
        const out = await postMessage(notebookId, id, {
          content,
          ...(documentIds.length > 0 && { document_ids: documentIds }),
          ...(filters.length > 0 && { filters }),
        });
        onScope(out.scope, scopeKey);
        setQuestion((q) => (q.trim() === content ? "" : q));
        setVersion((v) => v + 1);
      } catch (e) {
        setFailed(failure(e, content));
      } finally {
        setSending(null);
      }
    },
    [notebookId, selected, documentIds, filters, scopeKey, onScope],
  );

  // While the model server starts, the question is asked again every 15 s. `send` changes with every refresh of
  // the files, so the timer reads it from a ref and depends on `failed` alone.
  const sendRef = useRef(send);
  useEffect(() => {
    sendRef.current = send;
  });
  useEffect(() => {
    if (failed?.code !== "model_server_starting") return;
    const timer = setTimeout(() => void sendRef.current(failed.content), RETRY_MS);
    return () => clearTimeout(timer);
  }, [failed]);

  function choose(id: string) {
    setFailed(null);
    setDetail(null);
    setSelected(id || null);
  }

  async function remove() {
    if (!selected) return;
    setDeleteError(null);
    setDeleteBusy(true);
    try {
      await deleteConversation(notebookId, selected);
      setDeleting(false);
      setSelected(null);
      setDetail(null);
      setVersion((v) => v + 1);
    } catch (e) {
      setDeleteError(e instanceof Error ? e.message : String(e)); // 409 conversation_busy: a message is being answered
    } finally {
      setDeleteBusy(false);
    }
  }

  const titleOf = (id: string) => files.find((f) => f.document_id === id)?.title ?? "A file";
  const shown = selected ? detail?.messages ?? [] : [];
  const answerable = files.some((f) => f.status === "ready" || f.status === "updating");
  const content = question.trim();

  return (
    <section aria-label="Chat" className="flex min-h-0 min-w-0 flex-1 flex-col">
      <div className="flex shrink-0 items-center gap-2 border-b border-edge px-4 py-2">
        <label className="flex min-w-0 flex-1 items-center gap-2 text-xs text-ink-muted">
          <span className="shrink-0">Conversation</span>
          <select
            value={selected ?? ""}
            onChange={(e) => choose(e.target.value)}
            disabled={sending !== null}
            className="h-8 min-w-0 flex-1 rounded-lg px-2 text-sm text-ink neu-inset"
          >
            <option value="">New conversation</option>
            {conversations?.map((c) => (
              <option key={c.id} value={c.id}>
                {c.title ?? "Untitled"} · {c.message_count} message{c.message_count === 1 ? "" : "s"}
              </option>
            ))}
          </select>
        </label>
        <button type="button" onClick={() => choose("")} disabled={sending !== null || !selected} aria-label="New conversation" className="h-8 rounded-lg px-3 text-xs font-medium neu-btn">
          New
        </button>
        <button type="button" onClick={() => { setDeleteError(null); setDeleting(true); }} disabled={sending !== null || !selected}
          aria-label="Delete this conversation" className="h-8 rounded-lg px-3 text-xs font-medium text-red-300 neu-btn">
          Delete
        </button>
      </div>

      <div data-scroll-anchor className="relative min-h-0 flex-1 space-y-4 overflow-auto p-4">
        {loadError && <p role="alert" className="rounded-xl bg-red-400/15 px-3 py-2 text-sm text-red-300">{loadError}</p>}
        {!answerable && files.length > 0 && (
          <p className="rounded-xl p-3 text-sm text-ink-muted neu-inset">No file is ready yet. Questions are answered once at least one file has been parsed and indexed.</p>
        )}
        {shown.length === 0 && !sending && answerable && (
          <p className="text-sm text-ink-muted">Ask a question about {documentIds.length ? "the ticked files" : "the notebook's files"}. Each quote in an answer is checked against its page.</p>
        )}
        {shown.map((m) => (
          <Message key={m.id} message={m} titleOf={titleOf} activeCitation={activeCitation} onOpen={onOpen} />
        ))}
        {sending && (
          <>
            <div className="ml-auto max-w-[85%] rounded-xl p-3 text-sm neu-inset"><p className="whitespace-pre-line break-words">{sending}</p></div>
            <p className="text-sm text-ink-muted" role="status">Reading the files…</p>
          </>
        )}
        {failed && !sending && <FailedNotice failed={failed} onRetry={() => void send(failed.content)} />}
        <div ref={end} />
      </div>

      <form
        className="shrink-0 space-y-1.5 border-t border-edge p-3"
        onSubmit={(e) => {
          e.preventDefault();
          if (content && !sending) void send(content);
        }}
      >
        <div className="flex items-end gap-2">
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                e.currentTarget.form?.requestSubmit();
              }
            }}
            maxLength={MAX_QUESTION}
            rows={2}
            aria-label="Question"
            placeholder="Ask a question…"
            className="min-w-0 flex-1 resize-none rounded-xl px-3 py-2 text-sm neu-inset"
          />
          <button type="submit" disabled={!content || sending !== null} className="h-9 rounded-xl px-4 text-sm font-medium neu-btn-primary">
            {sending ? "Asking…" : "Ask"}
          </button>
        </div>
        <p className="text-right text-xs text-ink-muted">{question.length}/{MAX_QUESTION}</p>
      </form>

      {deleting && (
        <ConfirmDialog title="Delete this conversation?" confirmLabel="Delete conversation" danger busy={deleteBusy} error={deleteError} onConfirm={remove} onClose={() => setDeleting(false)}>
          <p>The conversation and its messages are deleted at once. This cannot be undone.</p>
        </ConfirmDialog>
      )}
    </section>
  );
}

function FailedNotice({ failed, onRetry }: { failed: Failed; onRetry: () => void }) {
  const [title, detail] = describe(failed);
  return (
    <div role="alert" className="rounded-xl border border-amber-400/30 bg-amber-400/15 p-3 text-sm text-amber-200">
      <p className="font-medium">{title}</p>
      <p className="mt-0.5">{detail}</p>
      <button type="button" onClick={onRetry} className="mt-2 rounded-md border border-amber-400/40 bg-well/50 px-2.5 py-1 text-xs font-medium hover:bg-amber-400/25">
        Retry
      </button>
    </div>
  );
}

const FOLD_QUOTES = 3; // with more, as a detailed answer has, the quotes are folded under it

function Message({ message, titleOf, activeCitation, onOpen }: {
  message: ChatMessage;
  titleOf: (documentId: string) => string;
  activeCitation: string | null;
  onOpen: (c: OpenedCitation) => void;
}) {
  if (message.role === "user") {
    return (
      <div className="ml-auto max-w-[85%] space-y-1">
        <div className="rounded-xl p-3 text-sm neu-inset">
          <p className="whitespace-pre-line break-words">{message.content}</p>
        </div>
        {(message.document_ids?.length || message.filters?.length) ? (
          <p className="text-right text-xs text-ink-muted">
            Asked over{" "}
            {[
              message.document_ids?.length ? `${message.document_ids.length} ticked file${message.document_ids.length === 1 ? "" : "s"}` : null,
              ...(message.filters ?? []).map(filterText),
            ].filter(Boolean).join(" · ")}
          </p>
        ) : null}
      </div>
    );
  }

  const status = message.status ? STATUS[message.status] : null;
  const citations = message.citations ?? [];
  const cite = (c: ChatCitation, i: number): OpenedCitation | null =>
    openable(c) ? { key: `${message.id}:${i}`, documentId: c.document_id!, parseResultId: c.parse_result_id!, blocks: c.blocks } : null;
  const quotes = (
    <ol className="space-y-2.5" aria-label="Citations">
      {citations.map((c, i) => {
        const opened = cite(c, i);
        const pages = [...new Set(c.blocks.map((b) => b.page))].sort((a, b) => a - b);
        const body = (
          <>
            <div className="mb-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-ink-muted">
              <span className="font-medium tabular-nums text-ink">[{i + 1}]</span>
              <span className="min-w-0 break-words font-medium text-ink">{c.document_id ? titleOf(c.document_id) : "Unknown source"}</span>
              {pages.length > 0 && <span>{pagesLabel(pages)}</span>}
              <span className={`ml-auto ${c.removed ? "text-amber-300" : c.match ? "text-emerald-300" : "text-amber-300"}`}>
                {c.removed ? "Source removed" : c.match ? MATCH[c.match] : "Not found in the passage"}
              </span>
            </div>
            <p className={`leading-snug text-ink ${opened && activeCitation === opened.key ? "" : "line-clamp-4"}`}>“{c.quote}”</p>
          </>
        );
        return (
          <li key={i}>
            {opened ? (
              <button type="button" onClick={() => onOpen(opened)} aria-label={`Open citation ${i + 1} in the document`}
                className={`w-full rounded-xl p-2.5 text-left transition ${activeCitation === opened.key ? "ring-2 ring-amber-500 neu-pressed" : "neu-raised-sm hover:neu-raised"}`}>
                {body}
              </button>
            ) : (
              <div className="rounded-xl border border-dashed border-edge p-2.5"
                title={c.removed ? "This file was replaced or removed" : "No highlight: the quote was not found in the file"}>
                {body}
              </div>
            )}
          </li>
        );
      })}
    </ol>
  );

  return (
    <div className="max-w-full space-y-3 text-sm">
      {status && (
        <div className={`flex items-center gap-2 rounded-xl border px-2.5 py-1.5 font-medium ${status.style}`}>
          {message.status === "unverified" && citations.length > FOLD_QUOTES
            ? `${citations.filter((c) => c.match).length} of ${citations.length} quotes found in the files`
            : status.label}
          {message.status !== "not_found" && message.confidence === "low" && (
            <span className="ml-auto rounded bg-well/60 px-1.5 py-0.5 text-xs font-medium text-red-300 ring-1 ring-red-400/30" title="Some quote is not verified, or a cited block has low parse confidence">
              Low confidence
            </span>
          )}
        </div>
      )}
      {message.content && <AnswerText content={message.content} count={citations.length} mark={(i) => {
        const opened = cite(citations[i], i);
        return opened ? (
          <sup className="ml-0.5">
            <button type="button" onClick={() => onOpen(opened)} aria-label={`Open citation ${i + 1}`}
              className={`rounded px-0.5 font-medium ${activeCitation === opened.key ? "bg-amber-400/30 text-amber-200" : "text-accent hover:bg-shade"}`}>
              [{i + 1}]
            </button>
          </sup>
        ) : (
          <sup className="ml-0.5 text-ink-muted">[{i + 1}]</sup>
        );
      }} />}
      {citations.length > FOLD_QUOTES ? (
        <details>
          <summary className="cursor-pointer text-xs font-medium text-ink-muted hover:text-ink">{citations.length} quotes from the files</summary>
          <div className="mt-2.5">{quotes}</div>
        </details>
      ) : citations.length > 0 && quotes}
    </div>
  );
}
