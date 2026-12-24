"""The managed model server's shared state (docs/model-server.md). The supervisor (model_supervisor.py) keeps the
server's container while it is wanted and writes the state; the API records demand; workers claim index and extract jobs
only while the server is ready. Without LEXER_STUDIO_MODELS_MANAGED the server is run by hand and none of this applies."""

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from lexer_studio.config import settings
from lexer_studio.db import Document, Job, ModelServer, ParseResult

ID = "default"
FIRST_START_S = 720.0  # ETA before any start was measured: a start that saves a snapshot (docs/model-server.md §4)


def managed() -> bool:
    return settings.models_managed


def get(session: Session) -> ModelServer:
    """The row, created if missing. Commit soon after: a first insert holds the row's lock until then."""
    session.execute(insert(ModelServer).values(id=ID, state="down").on_conflict_do_nothing())
    return session.get(ModelServer, ID, populate_existing=True)


def demand(session: Session) -> None:
    """Something wants the server now (it starts if down; the idle clock restarts). Commits."""
    get(session)
    session.execute(update(ModelServer).where(ModelServer.id == ID).values(demand_at=func.now()))
    session.commit()


def ready_clause():
    return select(ModelServer.id).where(ModelServer.id == ID, ModelServer.state == "ready").exists()


def busy(session: Session) -> bool:
    """Queued or running work that needs the server for indexing, retrieval, VLM enhancement or extraction.
    An extract job counts once its document has a final parse result: before that it waits for the parse."""
    pending = Job.status.in_(("queued", "running"))
    active = Document.lifecycle == "active"
    enhancement = and_(
        bool(settings.vlm_url), Job.kind == "parse",
        or_(Document.enhance["summarize_figures"].as_boolean().is_(True),
            func.jsonb_array_length(Document.enhance["correct"]) > 0),
    )
    extraction = and_(
        Job.kind == "extract",
        select(ParseResult.id).where(ParseResult.document_id == Job.document_id, ParseResult.phase == "final").exists(),
    )
    work = (
        select(Job.id)
        .join(Document, Document.id == Job.document_id)
        .where(pending, active, or_(Job.kind == "index", extraction,
                                   Document.retrieval["enabled"].as_boolean().is_(True), enhancement))
        .exists()
    )
    return bool(session.scalar(select(work)))


def wanted(session: Session) -> bool:
    """Whether the supervisor keeps the server, or starts it: work is pending, or it was asked for within pod_idle_s.
    That period runs from the last demand or from ready, whichever is later, so a start that outlasts it still
    leaves a whole period to use the server."""
    if busy(session):
        return True
    get(session)
    idle = session.scalar(
        select(func.extract("epoch", func.now() - func.greatest(ModelServer.demand_at, ModelServer.ready_at)))
        .where(ModelServer.id == ID)
    )
    session.commit()
    return idle is not None and float(idle) < settings.pod_idle_s


def status(session: Session) -> dict:
    """What Studio and API clients see: state, start phase, seconds until ready (an estimate), error."""
    if not managed():
        return {"state": "unmanaged", "phase": None, "eta_s": 0, "error": None}
    server = get(session)
    session.commit()
    expected = server.last_start_s or FIRST_START_S
    if server.state == "ready":
        eta = 0.0
    elif server.state == "starting" and server.started_at is not None:
        elapsed = session.scalar(select(func.extract("epoch", func.now() - server.started_at)))
        eta = max(30.0, expected - float(elapsed))  # never "any second now" while still starting
    else:
        eta = expected
    return {"state": server.state, "phase": server.phase, "eta_s": round(eta), "error": server.error}
