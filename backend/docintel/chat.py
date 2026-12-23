"""Chat over a notebook (SPEC.md §5 "Notebooks", Chat): conversations and their messages, the rewrite of a follow-up
into a standalone question, and the answer through the M2c pipeline over the notebook's search. The route in api.py
joins the steps (model-server demand, error mapping, one log line).

The messages are content: stored with their conversation, deleted with it, never logged. The rewritten question and
the passages read are not stored.
"""

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import httpx
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import func, select, tuple_
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from docintel import deletion, notebooks
from docintel.db import ChunkSet, Conversation, Document, Message, new_id
from docintel.gpu import models
from docintel.notebooks import NotebookError, Scope
from docintel.retrieval import answer, search
from docintel.schema import AskCitation, AskIn, ParseResponse, SearchHit

MAX_MESSAGES = 500  # per conversation
MAX_QUESTION = 1000  # characters, as ask's question
HISTORY = 6  # earlier messages (3 exchanges) the rewrite reads
TITLE_CHARS = 80
TURN_CHARS = 1000  # an earlier answer is cut to this many characters in the rewrite prompt
REWRITE_MAX_TOKENS = 1200  # the schema's maxLength bounds the text; other scripts need more tokens per character
NO_ANSWER = "(the files did not answer)"  # what the rewrite sees of a not_found message

REWRITE_INSTRUCTION = (
    "Rewrite the latest message as a standalone question. Use the conversation only to resolve what the message "
    'refers to (pronouns, "the other one", "that invoice"). If the message is already a standalone question, repeat '
    "it unchanged. Never answer it."
)
REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string", "maxLength": MAX_QUESTION}},
    "required": ["question"],
}


class _Rewrite(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION)


# --- validation ---------------------------------------------------------------------------------------------


@dataclass
class Posted:
    content: str
    document_ids: list[str] | None
    raw_filters: list | None  # as sent and validated: stored with the message
    filters: list[notebooks.Filter]


def valid_message(body: dict) -> Posted:
    """The body of a message: `content` as ask's question (1–1,000 characters), `document_ids` and `filters` as a
    notebook search takes them."""
    try:
        content = AskIn.model_validate({"question": body.get("content")}, strict=True).question
    except ValidationError as e:
        raise NotebookError(400, "invalid_request", f"content: {e.errors()[0]['msg']}") from None
    document_ids, filters = notebooks.valid_scope(body)
    return Posted(content, document_ids, body.get("filters"), filters)


# --- conversations ------------------------------------------------------------------------------------------


def create(session: Session, org_id: str, notebook_id: str) -> Conversation:
    notebooks.get_notebook(session, org_id, notebook_id)
    conversation = Conversation(id=new_id("conv"), org_id=org_id, notebook_id=notebook_id)
    session.add(conversation)
    session.commit()
    session.refresh(conversation)
    return conversation


def get_conversation(
    session: Session, org_id: str, notebook_id: str, conversation_id: str, *, lock: bool = False
) -> Conversation:
    """The conversation of an active notebook of the org. With `lock`, its row is locked at once or the message in
    progress makes it `409 conversation_busy`."""
    notebooks.get_notebook(session, org_id, notebook_id)
    query = select(Conversation).where(
        Conversation.id == conversation_id, Conversation.org_id == org_id, Conversation.notebook_id == notebook_id
    )
    if lock:
        query = query.with_for_update(nowait=True).execution_options(populate_existing=True)
    try:
        conversation = session.scalar(query)
    except OperationalError as e:
        session.rollback()
        if getattr(e.orig, "sqlstate", None) != "55P03":  # lock_not_available
            raise
        raise NotebookError(409, "conversation_busy", "Another message in this conversation is being answered.") from None
    if conversation is None:
        raise NotebookError(404, "not_found", f"Conversation {conversation_id} not found.")
    return conversation


def list_page(
    session: Session, org_id: str, notebook_id: str, limit: int, cursor: str | None
) -> tuple[list[dict], str | None]:
    """The notebook's conversations, the latest activity first, and the cursor of the next page."""
    notebooks.get_notebook(session, org_id, notebook_id)
    count = select(func.count()).where(Message.conversation_id == Conversation.id).scalar_subquery()
    query = (
        select(Conversation, count)
        .where(Conversation.org_id == org_id, Conversation.notebook_id == notebook_id)
    )
    if cursor:
        after = get_conversation(session, org_id, notebook_id, cursor)
        query = query.where(tuple_(Conversation.updated_at, Conversation.id) < tuple_(after.updated_at, after.id))
    rows = session.execute(query.order_by(Conversation.updated_at.desc(), Conversation.id.desc()).limit(limit + 1)).all()
    page = rows[:limit]
    return [conversation_out(c, n) for c, n in page], page[-1][0].id if len(rows) > limit else None


def conversation_out(conversation: Conversation, message_count: int) -> dict:
    return {
        "id": conversation.id, "notebook_id": conversation.notebook_id, "title": conversation.title,
        "message_count": message_count, "created_at": conversation.created_at, "updated_at": conversation.updated_at,
    }


def detail(session: Session, conversation: Conversation) -> dict:
    """The conversation with its messages in order."""
    messages = list(session.scalars(
        select(Message).where(Message.conversation_id == conversation.id).order_by(Message.position)
    ))
    current = current_ids(session, conversation)
    return {**conversation_out(conversation, len(messages)), "messages": [message_out(m, current) for m in messages]}


def current_ids(session: Session, conversation: Conversation) -> set[str]:
    """The ids of the notebook's current files: a citation of any other document is `removed`."""
    return set(session.scalars(select(Document.id).where(
        notebooks.current_files(conversation.org_id, conversation.notebook_id)
    )))


def message_out(message: Message, current: set[str]) -> dict:
    """A message as stored; each citation also says whether its document is gone (`removed`)."""
    citations = None if message.citations is None else [
        {**c, "removed": c["document_id"] is not None and c["document_id"] not in current} for c in message.citations
    ]
    return {
        "id": message.id, "position": message.position, "role": message.role, "content": message.content,
        "document_ids": message.document_ids, "filters": message.filters, "citations": citations,
        "status": message.status, "confidence": message.confidence, "created_at": message.created_at,
    }


def delete_conversation(session: Session, org_id: str, notebook_id: str, conversation_id: str) -> None:
    """Delete the rows now (the messages go with them) and write the ledger line, so a restore cannot bring the
    conversation back. The line is written before the commit: if it cannot be, nothing is deleted."""
    conversation = get_conversation(session, org_id, notebook_id, conversation_id, lock=True)
    session.delete(conversation)
    session.flush()
    deletion.ledger_item("conversation", org_id, conversation_id)
    session.commit()


# --- a message ----------------------------------------------------------------------------------------------


def begin(
    session: Session, org_id: str, notebook_id: str, conversation_id: str
) -> tuple[Conversation, list[Message]]:
    """Take the conversation's row (held until the commit) and its last HISTORY messages in order. 409
    conversation_busy, 409 conversation_full."""
    conversation = get_conversation(session, org_id, notebook_id, conversation_id, lock=True)
    count = session.scalar(select(func.count()).select_from(Message).where(Message.conversation_id == conversation.id))
    if count + 2 > MAX_MESSAGES:  # a message adds the question and its answer
        raise NotebookError(409, "conversation_full", f"A conversation holds at most {MAX_MESSAGES} messages.")
    recent = session.scalars(
        select(Message).where(Message.conversation_id == conversation.id).order_by(Message.position.desc()).limit(HISTORY)
    )
    return conversation, list(reversed(list(recent)))


def rewrite(history: Sequence[Message], content: str) -> tuple[str, models.Reply]:
    """The latest message as a standalone question, from the earlier turns. Raises answer.AnswerFailed when the
    reply is cut off or unusable, models.ModelServerUnavailable when the model server cannot answer."""
    turns = "\n".join(
        f"{'User' if m.role == 'user' else 'Assistant'}: {(m.content or NO_ANSWER)[:TURN_CHARS]}" for m in history
    )
    text = f"{REWRITE_INSTRUCTION}\n\nConversation:\n{turns}\n\nLatest message: {content}"
    try:
        reply = models.chat(None, text, json_schema=REWRITE_SCHEMA, max_tokens=REWRITE_MAX_TOKENS)
    except httpx.HTTPStatusError as e:
        raise answer.AnswerFailed(f"The model server refused the prompt (HTTP {e.response.status_code}).") from None
    if reply.finish_reason == "length":
        raise answer.AnswerFailed(f"The model's rewrite was cut off at {REWRITE_MAX_TOKENS} tokens.")
    try:
        question = _Rewrite.model_validate_json(reply.text).question.strip()
    except ValidationError:
        raise answer.AnswerFailed("The model's rewrite was not a valid question.") from None
    if not question:
        raise answer.AnswerFailed("The model's rewrite was not a valid question.")
    return question, reply


def ask(
    session: Session, in_scope: Scope, question: str, read: Callable[[ChunkSet], ParseResponse]
) -> tuple[answer.Answer, dict[str, tuple[Document, ChunkSet]]]:
    """Search the files in scope and answer from the hits as M2c does: the same budget, abstain threshold, quote check
    and block location; the prompt has a notebook's instruction and labels each passage with its file. A question that
    wants detail is searched for its topics too, the model picks the pages it needs from their summaries, and
    `answer.respond_detail` answers from more text. Also returns each file and its chunk set, by chunk set id. `read`
    gives a chunk set's parse result, once per set."""
    started = time.perf_counter()
    with ThreadPoolExecutor(1) as pool:  # beside the search, so a question for a fact waits no longer
        named = pool.submit(lambda: answer.topics(question) if in_scope.sets and answer.wants_detail(question) else [])
        pairs = notebooks.search_hits(session, in_scope, question, search.RERANK)
        topics = named.result()
    hits = [hit for hit, _ in pairs]
    by_set = {in_scope.sets[doc.id].id: (doc, in_scope.sets[doc.id]) for doc in in_scope.files if doc.id in in_scope.sets}
    labels = {set_id: notebooks.file_label(doc, chunk_set.guide) for set_id, (doc, chunk_set) in by_set.items()}
    detail = bool(topics and hits and hits[0].score >= answer.MIN_SCORE)
    if detail:
        summaries = search.pages(session, [chunk_set for _, chunk_set in by_set.values()], question)
        with ThreadPoolExecutor(1) as pool:  # beside the topics' searches
            picked = pool.submit(answer.pick_pages, question, summaries, {k: ": ".join(v) for k, v in labels.items()})
            more = [notebooks.search_hits(session, in_scope, topic, search.RERANK, "fused") for topic in topics]
            pages = picked.result()
        passages = answer.widen(session, [hits, *([hit for hit, _ in found] for found in more)], pages)
    else:
        passages = answer.budget(hits)

    def make_prompt(passages: list[SearchHit], instruction: str | None = None) -> str:
        return answer.prompt(passages, question, [labels[p.chunk_set_id] for p in passages], instruction)

    def read_hit(hit: SearchHit) -> ParseResponse:
        return read(by_set[hit.chunk_set_id][1])

    search_s = time.perf_counter() - started
    if detail:
        return answer.respond_detail(passages, question, make_prompt, read_hit, search_s), by_set
    return answer.respond(
        passages, lambda: make_prompt(passages), read_hit, "search", search_s, answer.NOTEBOOK_SCHEMA
    ), by_set


@dataclass
class Sent:
    message: Message  # the stored answer
    question: str  # what was searched: the message, or its rewrite
    out: answer.Answer
    by_set: dict[str, tuple[Document, ChunkSet]]
    rewrite: models.Reply | None  # None when the message was not rewritten


def post(
    session: Session, conversation: Conversation, history: Sequence[Message], in_scope: Scope, posted: Posted,
    read: Callable[[ChunkSet], ParseResponse],
) -> Sent:
    """Rewrite (a follow-up, when a file is ready), search, answer and store. With no file ready nothing is searched
    and no model is called: the answer is `not_found`. Raises as `rewrite` and `answer.respond` do; nothing is stored
    then."""
    question, reply = posted.content, None
    if in_scope.sets and history:
        question, reply = rewrite(history, posted.content)
    out, by_set = ask(session, in_scope, question, read)
    return Sent(store(session, conversation, posted, out, by_set), question, out, by_set, reply)


def store(
    session: Session, conversation: Conversation, posted: Posted, out: answer.Answer,
    by_set: dict[str, tuple[Document, ChunkSet]],
) -> Message:
    """The user's message and the answer, in one transaction with the conversation's title and activity. Returns the
    answer's row. The passages and the rewritten question are not stored."""
    position = session.scalar(
        select(func.count()).select_from(Message).where(Message.conversation_id == conversation.id)
    )
    base = {"org_id": conversation.org_id, "conversation_id": conversation.id}
    session.add(Message(
        id=new_id("msg"), position=position, role="user", content=posted.content, document_ids=posted.document_ids,
        filters=posted.raw_filters, created_at=func.clock_timestamp(), **base,
    ))
    assistant = Message(
        id=new_id("msg"), position=position + 1, role="assistant", content=out.answer, status=out.status,
        confidence=out.confidence, citations=[_citation(c, out.passages, by_set) for c in out.citations],
        created_at=func.clock_timestamp(), **base,
    )
    session.add(assistant)
    if conversation.title is None:
        conversation.title = " ".join(posted.content.split())[:TITLE_CHARS]
    conversation.updated_at = func.clock_timestamp()  # when it was stored, not when the transaction began
    session.commit()
    session.refresh(conversation)
    session.refresh(assistant)
    return assistant


def _citation(
    c: AskCitation, passages: list[SearchHit], by_set: dict[str, tuple[Document, ChunkSet]]
) -> dict:
    """A citation as stored: where it came from, and its blocks and cells (ids, pages and boxes, never text). A
    citation of a passage number the model made up has no document."""
    doc, chunk_set = by_set[passages[c.passage - 1].chunk_set_id] if 1 <= c.passage <= len(passages) else (None, None)
    return {
        "passage": c.passage, "quote": c.quote, "match": c.match, "document_id": doc and doc.id,
        "parse_result_id": chunk_set and chunk_set.parse_result_id, "chunk_set_id": chunk_set and chunk_set.id,
        "blocks": [b.model_dump(mode="json", exclude_none=True) for b in c.blocks],
    }
