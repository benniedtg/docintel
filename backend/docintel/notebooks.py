"""Notebooks: a folder of files kept parsed and indexed as one (SPEC.md §5 "Notebooks"). The notebook holds one
configuration, copied into each file's document, so the parse and index jobs run unchanged. Routes stay thin in api.py.

Logs hold ids and counts only: never names, paths, titles or tags."""

import logging
import math
import operator
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

from pydantic import ValidationError
from sqlalchemy import Numeric, and_, case, delete, func, or_, select
from sqlalchemy.orm import Session

from docintel import deletion, jobs
from docintel.auth import Caller
from docintel.config import settings
from docintel.db import ChunkSet, Conversation, Deletion, Document, Job, Notebook, ParseResult, new_id
from docintel.retrieval import indexing, search
from docintel.schema import EnhanceConfig, ParseConfig, RetrievalConfig, SearchHit, SearchIn

log = logging.getLogger(__name__)

STATUSES = ("queued", "parsing", "indexing", "ready", "updating", "failed")
MAX_PATH = 500
LABEL_PATH, LABEL_TITLE = 120, 80  # characters of a file's path and title in the answer prompt
MAX_MANIFEST = 2000  # files in one sync plan
_SHA256 = re.compile(r"[0-9a-f]{64}")
MAX_TAGS = 20
MAX_TAG_VALUE = 200
_TAG_KEY = re.compile(r"[a-z0-9_]{1,40}")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")  # C0 controls: a NUL is refused by the database, a newline has no place in a name
BULK_ACTOR = "notebook"  # Deletion.actor_key_id of a file the janitor removes for a deleting notebook


class NotebookError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def _invalid(message: str, code: str = "invalid_request") -> NotebookError:
    return NotebookError(400, code, message)


# --- validation ---------------------------------------------------------------------------------------------


def valid_name(value) -> str:
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 200 or _CONTROL.search(value):
        raise _invalid("name must be 1 to 200 characters, with no control characters.")
    return value.strip()


def valid_config(raw) -> dict:
    """The stored config: {parsing, enhance, retrieval: {chunking, table_summaries}}, each part validated by the
    document's own model and defaulted when absent. A client's retrieval.enabled and file_context are ignored: a
    notebook's files are always indexed, with file context, and both are set true when the config is copied into a
    document (document_settings)."""
    raw = {} if raw is None else raw
    if not isinstance(raw, dict):
        raise _invalid("config must be an object.")
    unknown = sorted(set(raw) - {"parsing", "enhance", "retrieval"})
    if unknown:
        raise _invalid(f"Unknown config fields: {', '.join(unknown)}.")
    parts = {"parsing": ParseConfig, "enhance": EnhanceConfig, "retrieval": RetrievalConfig}
    out = {}
    for name, model in parts.items():
        try:
            out[name] = model.model_validate(raw.get(name, {})).model_dump()
        except ValidationError as e:
            raise _invalid(f"config.{name}: {e.errors()[0]['msg']}") from None
    for field in ("enabled", "file_context"):
        del out["retrieval"][field]
    out["enhance"]["correct"] = sorted(set(out["enhance"]["correct"]))  # the order of a set is no change
    return out


def document_settings(notebook: Notebook) -> tuple[RetrievalConfig, EnhanceConfig, ParseConfig]:
    """The notebook's config as a file's document settings, with retrieval and file context always on."""
    config = notebook.config
    retrieval = RetrievalConfig.model_validate({**config["retrieval"], "enabled": True, "file_context": True})
    return retrieval, EnhanceConfig.model_validate(config["enhance"]), ParseConfig.model_validate(config["parsing"])


def valid_path(value) -> str:
    """A relative, `/`-separated path of 1 to 500 characters: no leading or trailing `/`, no empty, `.` or `..`
    segment, no backslash. It is not rewritten: a path that isn't already normalized is refused."""
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_PATH:
        raise _invalid(f"path must be 1 to {MAX_PATH} characters.", "invalid_path")
    if (
        "\\" in value or value.startswith("/") or _CONTROL.search(value)
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise _invalid(
            "path must be relative and use `/` between names, with no empty, `.` or `..` part and no control "
            "characters.", "invalid_path",
        )
    return value


def valid_tags(value) -> dict:
    """At most 20 keys of [a-z0-9_]{1,40}; a value is a string of at most 200 characters, a finite number or a boolean."""
    if not isinstance(value, dict):
        raise _invalid("tags must be an object.", "invalid_tags")
    if len(value) > MAX_TAGS:
        raise _invalid(f"A file takes at most {MAX_TAGS} tags.", "invalid_tags")
    for key, item in value.items():
        if not _TAG_KEY.fullmatch(key):
            raise _invalid(f"Tag key {key!r} must match [a-z0-9_]{{1,40}}.", "invalid_tags")
        ok = (
            isinstance(item, bool)
            or (isinstance(item, str) and len(item) <= MAX_TAG_VALUE and not _CONTROL.search(item))
            or isinstance(item, int)
            or (isinstance(item, float) and math.isfinite(item))
        )
        if not ok:
            raise _invalid(
                f"Tag {key!r} must be a string of at most {MAX_TAG_VALUE} characters without control characters, a number or a boolean.",
                "invalid_tags",
            )
    return value


def valid_manifest(raw) -> list[dict]:
    """A sync plan's files: at most 2,000 {path, size, sha256}, with valid and distinct paths, a size of 0 or more and
    a lowercase hex SHA256."""
    if not isinstance(raw, list) or len(raw) > MAX_MANIFEST:
        raise _invalid(f"files must be a list of at most {MAX_MANIFEST} entries.")
    seen = set()
    for entry in raw:
        if not isinstance(entry, dict) or set(entry) != {"path", "size", "sha256"}:
            raise _invalid("Each file needs exactly path, size and sha256.")
        valid_path(entry["path"])
        size = entry["size"]
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise _invalid("size must be an integer of 0 or more.")
        if not isinstance(entry["sha256"], str) or not _SHA256.fullmatch(entry["sha256"]):
            raise _invalid("sha256 must be 64 lowercase hex characters.")
        if entry["path"] in seen:
            raise _invalid("A path appears twice in files.")
        seen.add(entry["path"])
    return raw


# --- notebooks ----------------------------------------------------------------------------------------------


def get_notebook(session: Session, org_id: str, notebook_id: str, *, lock: bool = False) -> Notebook:
    """The org's notebook, unless it is being deleted: from then on every route treats it as unknown."""
    query = select(Notebook).where(
        Notebook.id == notebook_id, Notebook.org_id == org_id, Notebook.lifecycle == "active"
    )
    # A locked read refreshes the row: the session may hold a copy from before the lock was won.
    notebook = session.scalar(query.with_for_update().execution_options(populate_existing=True) if lock else query)
    if notebook is None:
        raise NotebookError(404, "not_found", f"Notebook {notebook_id} not found.")
    return notebook


def create(session: Session, org_id: str, name: str, config: dict) -> Notebook:
    notebook = Notebook(id=new_id("nb"), org_id=org_id, name=name, config=config)
    session.add(notebook)
    session.commit()
    session.refresh(notebook)
    log.info("notebook %s created", notebook.id)
    return notebook


def rename(session: Session, org_id: str, notebook_id: str, name: str) -> Notebook:
    notebook = get_notebook(session, org_id, notebook_id, lock=True)
    notebook.name = name
    session.commit()
    session.refresh(notebook)
    return notebook


def current_files(org_id: str, *notebook_ids: str):
    """The current files of these notebooks: active documents that are not pending replacements."""
    return and_(
        Document.org_id == org_id, Document.notebook_id.in_(notebook_ids), Document.lifecycle == "active",
        Document.replaces_id.is_(None),
    )


def lock_for_add(
    session: Session, caller: Caller, notebook_id: str, path: str, sha256: str
) -> tuple[Notebook, Document | None, bool]:
    """Before a file is stored: lock the notebook, so concurrent adds keep the file limit, one file per path and one
    pending replacement per path. Returns (notebook, current file at the path, replace):
    - no file there: (notebook, None, False), a plain add; 409 notebook_full past the limit;
    - the same bytes as the file, or as its pending replacement that has not failed: (notebook, file, False), nothing
      to make. A pending replacement with other bytes goes: the upload is the folder's truth;
    - other bytes: (notebook, file, True), a replacement. A pending one with other bytes, or one that failed, is
      deleted first (the upload is newer).
    A pending replacement at the path that does not point at the current file (its file was removed by another route)
    is deleted before anything new is made. Deleting commits and so lets go of the lock: it is taken again."""
    org_id = caller.org_id
    while True:
        notebook = get_notebook(session, org_id, notebook_id, lock=True)
        existing = session.scalar(
            select(Document).where(current_files(org_id, notebook.id), Document.notebook_path == path)
            .execution_options(populate_existing=True)
        )
        pendings = list(session.scalars(
            select(Document).where(
                Document.org_id == org_id, Document.notebook_id == notebook.id, Document.notebook_path == path,
                Document.replaces_id.is_not(None), Document.lifecycle == "active",
            )
        ))
        stray = [p for p in pendings if existing is None or p.replaces_id != existing.id]
        pending = next((p for p in pendings if p not in stray), None)
        if existing is not None and pending is not None and not (
            existing.sha256 != sha256 and pending.sha256 == sha256 and pending.id not in _failed(session, [pending])
        ):
            stray.append(pending)
        if stray:
            for doc in stray:
                try:
                    deletion.request(session, caller, doc.id)
                except deletion.NotFound:
                    session.rollback()
            continue
        if existing is None:
            count = session.scalar(select(func.count()).select_from(Document).where(current_files(org_id, notebook.id)))
            if count >= settings.notebook_max_files:
                raise NotebookError(409, "notebook_full", f"A notebook holds at most {settings.notebook_max_files} files.")
            return notebook, None, False
        return notebook, existing, existing.sha256 != sha256 and pending is None


def pending_replacements(session: Session, docs: Sequence[Document]) -> dict[str, Document]:
    """Current file id -> its pending replacement (an active document with `replaces_id` set)."""
    query = select(Document).where(Document.replaces_id.in_([d.id for d in docs]), Document.lifecycle == "active")
    return {p.replaces_id: p for p in session.scalars(query)}


def _failed(session: Session, docs: Sequence[Document]) -> set[str]:
    """Ids of those documents that have nothing to serve and whose parse or index failed for good."""
    latest: dict[tuple[str, str], Job] = {}
    query = select(Job).where(Job.document_id.in_([d.id for d in docs]), Job.kind.in_(("parse", "index"))).order_by(Job.created_at)
    for job in session.scalars(query):
        latest[job.document_id, job.kind] = job
    sets = _chunk_sets(session, docs)
    return {
        d.id for d in docs
        if _state(d, latest.get((d.id, "parse")), latest.get((d.id, "index")), {}, sets).status == "failed"
    }


def files(session: Session, org_id: str, notebook_id: str, document_ids: Sequence[str] | None = None) -> list[Document]:
    """The notebook's current files in path order, or only those named."""
    query = select(Document).where(current_files(org_id, notebook_id))
    if document_ids is not None:
        query = query.where(Document.id.in_(document_ids))
    return list(session.scalars(query.order_by(Document.notebook_path.collate("C"))))


def get_file(
    session: Session, org_id: str, notebook_id: str, document_id: str, *, deleting_too: bool = False
) -> Document:
    """One current file of the notebook; with `deleting_too`, also one whose deletion is under way."""
    get_notebook(session, org_id, notebook_id)
    query = select(Document).where(
        Document.id == document_id, Document.org_id == org_id, Document.notebook_id == notebook_id,
        Document.replaces_id.is_(None),
    )
    doc = session.scalar(query if deleting_too else query.where(Document.lifecycle == "active"))
    if doc is None:
        raise NotebookError(404, "not_found", f"File {document_id} not found.")
    return doc


def set_tags(session: Session, org_id: str, notebook_id: str, document_id: str, tags: dict) -> Document:
    """Replace a file's tags. Tags are never embedded: no job, nothing re-indexed."""
    valid_tags(tags)
    get_notebook(session, org_id, notebook_id, lock=True)  # the notebook first, as every writer does
    docs = _lock_files(session, org_id, notebook_id, [document_id])
    docs[0].tags = tags
    _tag_pending(session, docs, [tags])
    session.commit()
    return docs[0]


def edit_tags(
    session: Session, org_id: str, notebook_id: str, document_ids: list[str], set_: dict, unset: list[str]
) -> list[Document]:
    """Merge `set_` into, and remove `unset` keys from, each named file's tags. Limits are checked on the result."""
    valid_tags(set_)
    get_notebook(session, org_id, notebook_id, lock=True)
    docs = _lock_files(session, org_id, notebook_id, document_ids)
    merged = [{**{k: v for k, v in d.tags.items() if k not in unset}, **set_} for d in docs]
    for tags in merged:
        valid_tags(tags)
    for doc, tags in zip(docs, merged, strict=True):
        doc.tags = tags
    _tag_pending(session, docs, merged)
    session.commit()
    return docs


def _tag_pending(session: Session, docs: list[Document], tags: list[dict]) -> None:
    """Tags belong to the path: a pending replacement takes its file's new tags, so the swap doesn't undo an edit."""
    ids = [d.id for d in docs]
    query = select(Document).where(Document.replaces_id.in_(ids), Document.lifecycle == "active").with_for_update()
    by_file = dict(zip(ids, tags, strict=True))
    for pending in session.scalars(query):
        pending.tags = by_file[pending.replaces_id]


def _lock_files(session: Session, org_id: str, notebook_id: str, document_ids: list[str]) -> list[Document]:
    """Every named document, locked, or 404 for the whole request when one is not a current file of the notebook."""
    ids = list(dict.fromkeys(document_ids))
    docs = list(session.scalars(
        select(Document).where(current_files(org_id, notebook_id), Document.id.in_(ids))
        .order_by(Document.notebook_path.collate("C")).with_for_update()
    ))
    if len(docs) != len(ids):
        raise NotebookError(404, "not_found", "A named file was not found in this notebook.")
    return docs


def tag_counts(session: Session, org_id: str, notebook_id: str) -> list[dict]:
    """Keys in use, each with its values and how many files hold them."""
    get_notebook(session, org_id, notebook_id)
    counts: dict[str, Counter] = {}
    for (tags,) in session.execute(select(Document.tags).where(current_files(org_id, notebook_id))):
        for key, value in tags.items():
            counts.setdefault(key, Counter())[(type(value), value)] += 1  # type: True and 1 are different values
    return [
        {"key": key, "values": [{"value": v, "files": n} for (_, v), n in sorted(counter.items(), key=_value_order)]}
        for key, counter in sorted(counts.items())
    ]


def _value_order(item) -> tuple:
    """Booleans, then numbers (in numeric order), then strings."""
    (kind, value), _ = item
    return (0 if kind is bool else 1 if kind in (int, float) else 2, value)


# --- status -------------------------------------------------------------------------------------------------


@dataclass
class FileState:
    status: str
    job_id: str | None = None
    error_code: str | None = None
    stage: str | None = None
    eta_s: int | None = None
    update_error: dict | None = None  # {document_id, job_id, error_code}: an update failed, the file still serves
    replacement: dict | None = None  # {document_id, status, job_id, error_code}: its pending replacement


def file_states(
    session: Session, docs: list[Document], pending: dict[str, Document], parse_jobs: dict[str, Job],
    index_jobs: dict[str, Job], estimates: dict[str, tuple[str, int | None]],
) -> dict[str, FileState]:
    """Each file's status from its jobs, in a fixed number of queries. The caller passes the files' pending
    replacements (pending_replacements), the latest parse and index job of every file and replacement
    (api._latest_jobs) and their estimates (eta.estimates)."""
    sets = _chunk_sets(session, [*docs, *pending.values()])
    out = {}
    for d in docs:
        replacement = None
        if (p := pending.get(d.id)) is not None:
            r = _state(p, parse_jobs.get(p.id), index_jobs.get(p.id), estimates, sets)
            replacement = {"document_id": p.id, "status": r.status, "job_id": r.job_id, "error_code": r.error_code}
        out[d.id] = _state(d, parse_jobs.get(d.id), index_jobs.get(d.id), estimates, sets, replacement)
        out[d.id].replacement = replacement
    return out


def _chunk_sets(session: Session, docs: Sequence[Document]) -> dict[str, set[tuple]]:
    """document id -> (parse result id, identity (indexing.set_identity)) of each chunk set on one of its final
    results, for many documents at once."""
    final = ParseResult.phase == "final"
    rows = session.execute(
        select(ChunkSet.document_id, ChunkSet.parse_result_id, *indexing.IDENTITY_COLUMNS)
        .join(ParseResult, ParseResult.id == ChunkSet.parse_result_id)
        # Only what search can serve (serving_sets): a set of another embedding model is not a ready file.
        .where(ChunkSet.document_id.in_([d.id for d in docs]), final, ChunkSet.embedding_model == indexing.embedding_model())
    )
    sets: dict[str, set[tuple]] = {}
    for doc_id, result_id, *identity in rows:
        sets.setdefault(doc_id, set()).add((result_id, tuple(identity)))
    return sets


def _state(
    doc: Document, parse: Job | None, index: Job | None, estimates: dict, sets: dict, replacement: dict | None = None
) -> FileState:
    """`sets` is _chunk_sets of the documents. A file with a set on a final result serves it, whatever came after."""
    if parse is None:  # not expected: a file is added with its parse job
        return FileState("queued")
    stage, eta_s = estimates.get(parse.id, (None, None))
    if sets.get(doc.id):
        return _serving_state(parse, index, stage, eta_s, replacement)
    if parse.status == "queued":
        return FileState("queued", parse.id, stage=stage, eta_s=eta_s)
    if parse.status == "running":
        return FileState("parsing", parse.id, stage=stage, eta_s=eta_s)
    if parse.status not in ("succeeded", "partial"):  # failed or canceled
        return FileState("failed", parse.id, parse.error_code)
    if index is not None and index.status == "failed":
        return FileState("failed", index.id, index.error_code)
    return FileState("indexing", index.id if index else None)


def _serving_state(parse: Job, index: Job | None, stage, eta_s, replacement: dict | None) -> FileState:
    """A file with a chunk set to serve is `updating` while newer work is in progress (a job queued or running, or
    a replacement that has not failed) and `ready` otherwise: also when that work failed, which `update_error`
    says. A file behind on notebook_config_version with no job under way is not in progress: it is `ready`."""
    active = next((j for j in (parse, index) if j is not None and j.status in ("queued", "running")), None)
    replacing = replacement is not None and replacement["status"] != "failed"
    if active is not None or replacing:
        job_id = active.id if active is not None else replacement["job_id"]
        parsing = active is parse
        return FileState("updating", job_id, stage=stage if parsing else None, eta_s=eta_s if parsing else None)
    last = index if index is not None and index.created_at >= parse.created_at else parse  # the newest of the two
    error = None
    if last.status in ("failed", "canceled"):
        error = {"document_id": last.document_id, "job_id": last.id, "error_code": last.error_code}
    elif replacement is not None:  # failed: the other case returned above
        error = {"document_id": replacement["document_id"], "job_id": replacement["job_id"], "error_code": replacement["error_code"]}
    return FileState("ready", (index or parse).id, update_error=error)


def counts(states: Sequence[FileState]) -> dict[str, int]:
    tally = Counter(s.status for s in states)
    return {status: tally[status] for status in STATUSES}


# --- keeping in step ----------------------------------------------------------------------------------------


def index_finished(session: Session, document_id: str) -> None:
    """Called by the index job once it ends with a chunk set for the document's current settings (also when the set
    already existed), and by the janitor for a swap that was missed. The notebook's file then serves the configuration
    it was built for, and a pending replacement takes over its path: one transaction, with the notebook locked,
    clears `replaces_id` and requests the old document's deletion (when it is already going, only the pointer is
    cleared; when another file has taken the path meanwhile, the replacement is deleted instead). Safe to repeat."""
    doc = session.get(Document, document_id)
    if doc is None or doc.notebook_id is None:
        return
    notebook = session.scalar(select(Notebook).where(Notebook.id == doc.notebook_id).with_for_update())
    doc = session.scalar(
        select(Document).where(Document.id == document_id).with_for_update().execution_options(populate_existing=True)
    )
    result, retrieval = indexing.target(session, doc)  # after the lock: the settings may have changed meanwhile
    if notebook is None or doc.lifecycle != "active" or result is None or indexing.find_set(session, result.id, retrieval) is None:
        session.rollback()
        return
    doc.notebook_config_version = notebook.config_version
    if doc.replaces_id is not None:
        caller = Caller(org_id=doc.org_id, key_id=BULK_ACTOR, scopes=frozenset())
        old = session.scalar(select(Document).where(Document.id == doc.replaces_id).with_for_update())
        if old is not None and old.lifecycle == "active":
            # The old file leaves `current` first, or the path would briefly hold two (unique index).
            deletion.request(session, caller, old.id, commit=False)
        elif _path_taken(session, doc):
            deletion.request(session, caller, doc.id, commit=False)  # another file holds the path: this one has no place
            session.commit()
            return
        doc.replaces_id = None
        log.info("notebook %s: file %s replaced %s", notebook.id, doc.id, old.id if old is not None else "a removed file")
    session.commit()


def _path_taken(session: Session, doc: Document) -> bool:
    """Another current file holds this document's path."""
    return session.scalar(
        select(Document.id).where(
            current_files(doc.org_id, doc.notebook_id), Document.notebook_path == doc.notebook_path, Document.id != doc.id
        )
    ) is not None


def finish_missed_swaps(session: Session) -> int:
    """Janitor: run index_finished again for each pending replacement with no parse or index job queued or running (a
    swap whose process stopped before it ran, or that failed). Returns how many were looked at."""
    busy = select(Job.id).where(
        Job.document_id == Document.id, Job.kind.in_(("parse", "index")), Job.status.in_(("queued", "running"))
    ).exists()
    ids = list(session.scalars(
        select(Document.id).where(Document.lifecycle == "active", Document.replaces_id.is_not(None), ~busy)
    ))
    for doc_id in ids:
        try:
            index_finished(session, doc_id)
        except Exception as e:  # noqa: BLE001 (the next sweep tries again)
            session.rollback()
            log.warning("document %s: swap not finished: %s", doc_id, type(e).__name__)
    return len(ids)


def remove_file(session: Session, caller: Caller, notebook_id: str, document_id: str) -> Deletion | None:
    """Request the deletion of a current file and of its pending replacement, in one transaction with the notebook
    locked (a swap cannot run between them). Returns the file's deletion record (deletion.request)."""
    get_notebook(session, caller.org_id, notebook_id, lock=True)
    doc = get_file(session, caller.org_id, notebook_id, document_id, deleting_too=True)
    try:
        for pending in pending_replacements(session, [doc]).values():
            deletion.request(session, caller, pending.id, commit=False)
        rec = deletion.request(session, caller, doc.id)
        session.commit()  # request returns without committing when the deletion was already under way
        return rec
    except deletion.NotFound:
        session.rollback()
        raise


def sync_plan(session: Session, org_id: str, notebook_id: str, manifest: list[dict]) -> dict:
    """What a folder's upload has to send, from its manifest (valid_manifest). `unchanged`: the file at that path, or
    its pending replacement that has not failed (when there is one, only that), has that SHA256; `upload`: the other paths of the manifest; `missing`:
    current paths absent from it. Read-only. Paths in manifest order, `missing` in path order."""
    get_notebook(session, org_id, notebook_id)
    docs = files(session, org_id, notebook_id)
    pending = pending_replacements(session, docs)
    failed = _failed(session, list(pending.values())) if pending else set()
    # What a path already has: its file's bytes, or its replacement's. With a replacement pending, the file's own bytes
    # are sent again (the upload deletes the replacement); one that failed is sent again too.
    have = {d.notebook_path: d.sha256 for d in docs}
    for d in docs:
        if (p := pending.get(d.id)) is not None:
            have[d.notebook_path] = None if p.id in failed else p.sha256
    plan = {"upload": [], "unchanged": [], "missing": sorted({d.notebook_path for d in docs} - {e["path"] for e in manifest})}
    for entry in manifest:
        plan["unchanged" if have.get(entry["path"]) == entry["sha256"] else "upload"].append(entry["path"])
    log.info(
        "notebook %s: sync plan of %d file(s): %d to upload, %d unchanged, %d missing", notebook_id, len(manifest),
        len(plan["upload"]), len(plan["unchanged"]), len(plan["missing"]),
    )
    return plan


def merged_config(current: dict, raw) -> dict:
    """A PATCH's config: a top-level section it leaves out keeps its stored value; one it gives is validated whole."""
    return valid_config({**current, **raw} if isinstance(raw, dict) else raw)


def change_config(session: Session, org_id: str, notebook_id: str, raw: dict, name: str | None = None) -> tuple[Notebook, bool]:
    """Store a new configuration (merged_config of `raw`) and re-process every current file and pending replacement, in
    one transaction with the notebook locked: a re-parse when `parsing` or `enhance` changed (or the file has no final
    result to index), otherwise an index job. Exactly one job per document. The same config is a no-op. Returns the notebook
    and whether jobs were queued.

    409 config_change_running while any of those documents has a parse or index job queued or running. That covers an
    earlier change not finished and the first ingestion alike: a job running now would build its set from the old
    settings, so nothing is changed under it."""
    notebook = get_notebook(session, org_id, notebook_id, lock=True)
    config = merged_config(notebook.config, raw)
    if name is not None:
        notebook.name = name
    if config == notebook.config:
        session.commit()
        return notebook, False
    docs = list(session.scalars(
        select(Document).where(Document.org_id == org_id, Document.notebook_id == notebook.id, Document.lifecycle == "active")
        .order_by(Document.id).with_for_update()
    ))
    busy = select(Job.id).where(
        Job.document_id.in_([d.id for d in docs]), Job.kind.in_(("parse", "index")), Job.status.in_(("queued", "running"))
    )
    if session.scalar(busy.limit(1)) is not None:
        session.rollback()
        raise NotebookError(409, "config_change_running", "Files are still being processed. Try again when they are done.")
    reparse = any(config[part] != notebook.config[part] for part in ("parsing", "enhance"))
    notebook.config, notebook.config_version = config, notebook.config_version + 1
    retrieval, enhance, parsing = document_settings(notebook)
    for doc in docs:
        doc.retrieval, doc.enhance, doc.parsing = retrieval.model_dump(), enhance.model_dump(), parsing.model_dump()
        if reparse or indexing.target(session, doc)[0] is None:
            jobs.enqueue_parse(session, doc)
        else:
            jobs.enqueue(session, org_id, doc.id, kind="index")
    session.commit()
    log.info("notebook %s: configuration changed to version %d; %d file(s) queued", notebook.id, notebook.config_version, len(docs))
    return notebook, True


def serving_sets(session: Session, org_id: str, document_ids: Sequence[str]) -> dict[str, ChunkSet]:
    """The chunk set each document answers from: the one for its current settings on its latest final result
    (indexing.find_set's rule), else its newest set, made with the current embedding model, on any final result, so a file keeps answering while its new
    index is built. Only active documents; those with no set are absent. Two queries, however many documents."""
    docs = {d.id: d for d in session.scalars(
        select(Document).where(Document.org_id == org_id, Document.lifecycle == "active", Document.id.in_(list(document_ids)))
    )}
    rows = session.scalars(
        select(ChunkSet).join(ParseResult, ParseResult.id == ChunkSet.parse_result_id)
        .where(
            ChunkSet.org_id == org_id, ChunkSet.document_id.in_(list(docs)), ParseResult.phase == "final",
            ChunkSet.embedding_model == indexing.embedding_model(),  # a set from another model can't serve our vectors
        )
        .order_by(ChunkSet.created_at, ChunkSet.id)
    )
    by_doc: dict[str, list[ChunkSet]] = {}
    for chunk_set in rows:
        by_doc.setdefault(chunk_set.document_id, []).append(chunk_set)
    out = {}
    for doc_id, sets in by_doc.items():
        doc = docs[doc_id]
        wanted = (doc.latest_parse_result_id, indexing.set_identity(RetrievalConfig.model_validate(doc.retrieval)))
        match = next((c for c in sets if (c.parse_result_id, indexing.identity_of(c)) == wanted), None)
        out[doc_id] = match or sets[-1]
    return out


# --- filters and search -------------------------------------------------------------------------------------

MAX_FILTERS = 10
MAX_FILTER_VALUES = 100  # in an `in` or `nin`
_OPS = ("eq", "ne", "gt", "gte", "lt", "lte", "in", "nin", "prefix")
_COMPARE = {"eq": operator.eq, "ne": operator.ne, "gt": operator.gt, "gte": operator.ge, "lt": operator.lt, "lte": operator.le}
# The value type each `file.*` field takes; a tag's type is its value's.
_FILE_FIELDS = {
    "file.path": "string", "file.type": "string", "file.pages": "number", "file.uploaded_at": "time",
    "file.mode": "string", "file.title": "string",
}


@dataclass(frozen=True)
class Filter:
    """A validated condition, its value ready for SQL: a number is a Decimal, a time a datetime, a boolean the text
    `true` or `false` (as a tag's JSON reads as text)."""

    field: str
    op: str
    kind: str  # string | number | boolean | time
    value: object  # a list for `in` and `nin`


def _value_kind(value) -> str | None:
    if isinstance(value, bool):  # before int: a bool is an int in Python
        return "boolean"
    if isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
        return "number"
    return "string" if isinstance(value, str) else None


def _sql_value(kind: str, value):
    """One filter value in SQL's form, or None when it does not fit `kind`."""
    if _value_kind(value) != ("string" if kind == "time" else kind):  # a time is written as a string
        return None
    if kind == "number":
        return Decimal(str(value)) if isinstance(value, float) else Decimal(value)
    if kind == "boolean":
        return "true" if value else "false"
    if kind == "time":
        try:
            at = datetime.fromisoformat(value)
        except ValueError:
            return None
        return at if at.tzinfo else at.replace(tzinfo=UTC)  # a date means its start, in UTC
    return value


def valid_filters(raw) -> list[Filter]:
    """`filters` of a search: at most 10 {field, op, value}, all of which must hold. A bad one is `invalid_filter`,
    naming its position."""
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > MAX_FILTERS:
        raise _invalid(f"filters must be a list of at most {MAX_FILTERS}.", "invalid_filter")
    return [_filter(i, item) for i, item in enumerate(raw)]


def _filter(i: int, raw) -> Filter:
    def bad(message: str) -> NotebookError:
        return _invalid(f"filters[{i}]: {message}", "invalid_filter")

    if not isinstance(raw, dict) or set(raw) != {"field", "op", "value"}:
        raise bad("needs exactly field, op and value.")
    field, op, value = raw["field"], raw["op"], raw["value"]
    if not isinstance(field, str):
        raise bad("field must be a string.")
    kind = _FILE_FIELDS.get(field)
    if kind is None and not (field.startswith("tags.") and _TAG_KEY.fullmatch(field[5:])):
        raise bad("field must be tags.<key> (a key of [a-z0-9_]{1,40}) or one of " + ", ".join(_FILE_FIELDS) + ".")
    if op not in _OPS:
        raise bad(f"op must be one of {', '.join(_OPS)}.")
    if op == "prefix" and field != "file.path":
        raise bad("prefix applies to file.path only.")
    many = op in ("in", "nin")
    values = value if many else [value]
    if many and not (isinstance(value, list) and 1 <= len(value) <= MAX_FILTER_VALUES):
        raise bad(f"value must be a list of 1 to {MAX_FILTER_VALUES} values for {op}.")
    if kind is None:  # a tag: the value's own type, the same in a list
        kind = _value_kind(values[0])
        if kind is None:
            raise bad("value must be a string, a number or a boolean.")
    if kind == "boolean" and op not in ("eq", "ne", "in", "nin"):
        raise bad("a boolean works with eq, ne, in and nin only.")
    typed = [_sql_value(kind, v) for v in values]
    if any(v is None for v in typed):
        names = {"string": "strings", "number": "numbers", "boolean": "booleans", "time": "ISO 8601 dates or datetimes"}
        raise bad(f"{field} takes {names[kind]}.")
    return Filter(field, op, kind, typed if many else typed[0])


def _column(f: Filter):
    """What a filter compares: the file's value, or NULL when the file has none (or a tag of another type), so no
    condition holds for it, `ne` and `nin` included."""
    if f.field.startswith("tags."):
        item = Document.tags[f.field[5:]]
        kind = func.jsonb_typeof(item)
        if f.kind == "number":  # the cast only runs for a number: CASE does not evaluate the other branches
            return case((kind == "number", item.astext.cast(Numeric)))
        return case((kind == f.kind, item.astext)).collate("C")
    column = {
        "file.path": Document.notebook_path, "file.type": Document.content_type, "file.pages": Document.page_count,
        "file.uploaded_at": Document.created_at, "file.mode": Document.parsing["mode"].astext,
        "file.title": Document.title,
    }[f.field]
    return column.collate("C") if f.kind == "string" else column  # C: the same order on every database


def _condition(f: Filter):
    column = _column(f)
    if f.op == "prefix":  # not LIKE: a `%` or `_` in a folder name is only itself
        return func.starts_with(column, f.value)
    if f.op == "in":
        return column.in_(f.value)
    if f.op == "nin":
        return column.not_in(f.value)
    return _COMPARE[f.op](column, f.value)


def valid_scope(body: dict) -> tuple[list[str] | None, list[Filter]]:
    """(document_ids, filters) of a notebook search or chat message body."""
    ids = body.get("document_ids")
    if ids is not None and not (isinstance(ids, list) and ids and all(isinstance(i, str) for i in ids)):
        raise _invalid("document_ids must be a nonempty list of IDs.")
    if ids is not None and len(ids) > settings.notebook_max_files:
        raise _invalid(f"document_ids takes at most {settings.notebook_max_files} IDs.")
    return ids, valid_filters(body.get("filters"))


def valid_search(body: dict) -> tuple[str, int, list[str] | None, list[Filter]]:
    """(query, limit, document_ids, filters) of a notebook search body. Query and limit follow the per-document search
    (schema.SearchIn), strictly, with this route's 400."""
    try:
        search_in = SearchIn.model_validate({k: body[k] for k in ("query", "limit") if k in body}, strict=True)
    except ValidationError as e:
        error = e.errors()[0]
        raise _invalid(f"{'.'.join(map(str, error['loc']))}: {error['msg']}") from None
    return search_in.query, search_in.limit, *valid_scope(body)


@dataclass
class Scope:
    """The files a search covers, in path order, and the chunk set each one that is ready serves from."""

    files: list[Document]
    sets: dict[str, ChunkSet]


def scope(
    session: Session, org_id: str, notebook_id: str, document_ids: Sequence[str] | None, filters: Sequence[Filter]
) -> Scope:
    """One query on `documents` picks the notebook's current files that are ticked and pass every filter, so search
    never drops a hit afterwards. A ticked id that is not a current file of the notebook is a 400."""
    current = current_files(org_id, notebook_id)
    if document_ids is not None:
        known = set(session.scalars(select(Document.id).where(current, Document.id.in_(document_ids))))
        if missing := [i for i in document_ids if i not in known]:
            raise _invalid(f"document_ids: {missing[0]} is not a file of this notebook.")
    query = select(Document).where(current, *(_condition(f) for f in filters))
    if document_ids is not None:
        query = query.where(Document.id.in_(document_ids))
    docs = list(session.scalars(query.order_by(Document.notebook_path.collate("C"))))
    return Scope(docs, serving_sets(session, org_id, [d.id for d in docs]))


def search_hits(
    session: Session, in_scope: Scope, query: str, limit: int, mode: search.Mode = "full"
) -> list[tuple[SearchHit, Document]]:
    """M2a search over the chunk sets of the files that are ready; each hit with its file. Raises
    models.ModelServerUnavailable."""
    ready = {in_scope.sets[d.id].id: d for d in in_scope.files if d.id in in_scope.sets}
    hits = search.run(session, [in_scope.sets[d.id] for d in ready.values()], query, mode, limit)
    return [(hit, ready[hit.chunk_set_id]) for hit in hits]


def file_title(doc: Document) -> str:
    return doc.title or indexing.filename_title(doc.filename)


def file_label(doc: Document, guide: str | None = None) -> tuple[str, str]:
    """How the answer prompt names a file: its path, which no other file of the notebook has, and what it is: its guide,
    else its title. Path and title are cut (the path from its start), as the guide is (indexing.GUIDE_CHARS), so those of
    search.RERANK passages fit the model's context with their text."""
    path = doc.notebook_path
    if len(path) > LABEL_PATH:
        path = "…" + path[-LABEL_PATH:]
    return path, guide or file_title(doc)[:LABEL_TITLE]


def hit_out(hit: SearchHit, doc: Document) -> dict:
    """A hit as the API returns it: with document_id, filename, path and title of its file."""
    return {
        **hit.model_dump(mode="json"), "document_id": doc.id, "filename": doc.filename, "path": doc.notebook_path,
        "title": file_title(doc),
    }


def run_search(session: Session, in_scope: Scope, query: str, limit: int) -> list[dict]:
    """search_hits as the API returns them."""
    return [hit_out(hit, doc) for hit, doc in search_hits(session, in_scope, query, limit)]


# --- deletion -----------------------------------------------------------------------------------------------


def delete_files(session: Session, caller: Caller, document_ids: Sequence[str]) -> int:
    """Request deletion of each document; returns how many were requested (one already gone is skipped)."""
    requested = 0
    for doc_id in document_ids:
        try:
            deletion.request(session, caller, doc_id)
            requested += 1
        except deletion.NotFound:
            session.rollback()
    return requested


def _pending_files(session: Session, notebook_id: str | None = None) -> list[tuple[str, str]]:
    """(document id, org id) of the files of deleting notebooks whose deletion still has to be requested: files still
    active, and files whose deletion failed (deletion.request queues those again)."""
    query = (
        select(Document.id, Document.org_id)
        .join(Notebook, Notebook.id == Document.notebook_id)
        .outerjoin(Deletion, Deletion.document_id == Document.id)
        .where(Notebook.lifecycle == "deleting", or_(Document.lifecycle == "active", Deletion.status == "failed"))
    )
    if notebook_id is not None:
        query = query.where(Notebook.id == notebook_id)
    return [tuple(row) for row in session.execute(query)]


def request_deletion(session: Session, caller: Caller, notebook_id: str) -> dict:
    """Delete a notebook: it is unknown to every other route at once, and each of its files is deleted as a document
    is. Repeating it asks again for what is left (a file whose deletion failed is queued again). Returns
    {id, status, files_remaining}: the files not yet purged."""
    notebook = session.scalar(
        select(Notebook).where(Notebook.id == notebook_id, Notebook.org_id == caller.org_id).with_for_update()
    )
    if notebook is None:
        raise NotebookError(404, "not_found", f"Notebook {notebook_id} not found.")
    if notebook.lifecycle == "active":
        notebook.lifecycle = "deleting"
        notebook.deletion_requested_at = func.now()
        deletion.ledger_item("notebook", caller.org_id, notebook.id)  # before the commit: a failed write changes nothing
    session.commit()
    requested = delete_files(session, caller, [doc_id for doc_id, _ in _pending_files(session, notebook_id)])
    remaining = session.scalar(select(func.count()).select_from(Document).where(Document.notebook_id == notebook_id))
    log.info("notebook %s deletion requested for %d file(s); %d remain", notebook_id, requested, remaining)
    return {"id": notebook_id, "status": "deleting", "files_remaining": remaining}


def remove_deleted(session: Session) -> int:
    """Janitor: remove the row of each deleting notebook once none of its documents remain. First ask again for a
    file whose deletion was never requested or failed, so a notebook cannot stay deleting for ever. Returns the
    notebooks removed."""
    for doc_id, org_id in _pending_files(session):
        delete_files(session, Caller(org_id=org_id, key_id=BULK_ACTOR, scopes=frozenset()), [doc_id])
    empty = ~select(Document.id).where(Document.notebook_id == Notebook.id).exists()
    gone = list(session.scalars(select(Notebook.id).where(Notebook.lifecycle == "deleting", empty)))
    # Conversations go first, in the same transaction (their messages go with them).
    session.execute(delete(Conversation).where(Conversation.notebook_id.in_(gone)))
    removed = session.execute(delete(Notebook).where(Notebook.id.in_(gone))).rowcount
    session.commit()
    if removed:
        log.info("removed %d deleted notebook(s)", removed)
    return removed
