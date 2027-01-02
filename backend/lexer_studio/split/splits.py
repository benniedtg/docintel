"""The stored splits of an organization's documents (M6 plan, §2)."""

from sqlalchemy import and_, delete, or_, select, tuple_
from sqlalchemy.orm import Session

from lexer_studio import jobs, processes
from lexer_studio.db import Document, Job, ParseResult, Split, new_id
from lexer_studio.sheets.source import SheetFile
from lexer_studio.split.errors import SplitError
from lexer_studio.split.move import Move
from lexer_studio.split.request import SplitRequest
from lexer_studio.split.result import UNCATEGORIZED


class Splits:
    REUSABLE = ("queued", "running", "succeeded")  # a partial or failed split is run again, not returned

    def __init__(self, session: Session, org_id: str):
        self.session, self.org_id = session, org_id

    def start(self, doc: Document, result: ParseResult | None, request: SplitRequest) -> tuple[Split, bool]:
        """The split that answers the request, and whether it existed already: an identical one, or a new one with its
        queued job. `doc` is locked, so that two identical requests don't both make one; `result` is its newest final
        parse result, None before the first, which the job then waits for. Commits."""
        if doc.content_type in SheetFile.TYPES:
            raise SplitError.invalid("Split reads PDFs only.")
        columns = request.columns()
        row = self._same(doc, result, columns)
        if row is not None:
            self.session.rollback()  # releases the document
            return row, True
        if processes.pending_documents(self.session, [doc.id]):
            raise SplitError(409, "already_running", "This document is already queued for processing.")
        job = jobs.enqueue(self.session, self.org_id, doc.id, kind="split")
        self.session.flush()
        result_id = result.id if result else None
        row = Split(
            id=new_id("spl"), org_id=self.org_id, document_id=doc.id, parse_result_id=result_id, job_id=job.id,
            status="queued", identity=request.identity(doc.id, result_id, columns), **columns,
        )
        self.session.add(row)
        self.session.commit()
        return row, False

    def _same(self, doc: Document, result: ParseResult | None, columns: dict) -> Split | None:
        waiting = and_(  # not started yet, so it will take the newest final result, whichever that is by then
            Split.identity == SplitRequest.identity(doc.id, None, columns), Split.parse_result_id.is_(None),
            Split.status == "queued",
        )
        read = and_(
            Split.identity == SplitRequest.identity(doc.id, result.id if result else None, columns),
            Split.status.in_(self.REUSABLE),
        )
        return self.session.scalar(
            select(Split).where(Split.org_id == self.org_id, Split.document_id == doc.id, or_(read, waiting))
            .order_by(Split.created_at.desc()).limit(1)
        )

    def get(self, split_id: str, lock: bool = False) -> Split:
        """The org's split, unless its document is being deleted."""
        query = select(Split).join(Document, Document.id == Split.document_id).where(
            Split.id == split_id, Split.org_id == self.org_id, Document.lifecycle == "active"
        )
        row = self.session.scalar(query.with_for_update(of=Split) if lock else query)
        if row is None:
            raise SplitError(404, "not_found", f"Split {split_id} not found.")
        return row

    def move(self, split_id: str, move: Move) -> Split:
        """Moves a page by hand. The model's own segments stay, for undo_moves. Commits."""
        row = self._done(split_id)
        categories = [c["name"] for c in row.categories] + [UNCATEGORIZED] * row.allow_uncategorized
        segments = move.apply(self.shown(row), categories)
        if segments != self.shown(row):
            row.moved_segments = segments
        self.session.commit()
        return row

    def undo_moves(self, split_id: str) -> Split:
        """Every page back where the model had it. Commits."""
        row = self._done(split_id)
        row.moved_segments = None
        self.session.commit()
        return row

    def _done(self, split_id: str) -> Split:
        row = self.get(split_id, lock=True)  # two moves at once would lose one
        if row.segments is None:
            raise SplitError(409, "not_finished", "This split has no pages to move yet.")
        return row

    @staticmethod
    def shown(row: Split) -> list[dict] | None:
        """The segments as they stand, moves included."""
        return row.moved_segments or row.segments

    def page(self, doc: Document, limit: int, cursor: str | None) -> tuple[list[Split], str | None]:
        """The document's splits, newest first, from the one after `cursor`, and the next cursor."""
        query = select(Split).where(Split.org_id == self.org_id, Split.document_id == doc.id)
        if cursor:
            after = self.session.scalar(query.where(Split.id == cursor))
            if after is None:
                raise SplitError(404, "not_found", f"Split {cursor} not found.")
            query = query.where(tuple_(Split.created_at, Split.id) < tuple_(after.created_at, after.id))
        rows = list(self.session.scalars(query.order_by(Split.created_at.desc(), Split.id.desc()).limit(limit + 1)))
        return rows[:limit], rows[limit - 1].id if len(rows) > limit else None

    def job(self, row: Split) -> Job:
        return self.session.get(Job, row.job_id)

    @staticmethod
    def purge(session: Session, org_id: str, document_id: str) -> int:
        """Deletion: the document's splits (deletion.PURGERS)."""
        return session.execute(delete(Split).where(Split.org_id == org_id, Split.document_id == document_id)).rowcount
