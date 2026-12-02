"""The GPU parse service (parse_app.py), called from the converter process (conversion.py).

The document goes into an ephemeral Modal Volume and the archive comes back through it; both are deleted when the call
ends. The archive holds how to make normalized.pdf from the document rather than the file itself (for a scan, mostly the
document over again): unpack makes it here. The call itself carries ids and numbers only: Modal keeps a call's inputs
and outputs for days, with no early deletion (docs/parse-plan.md, D1). Progress comes through an ephemeral Queue. If
this process is stopped (SIGTERM: the job was canceled, or its document is being deleted), the call is canceled with its
container, both are deleted on the way out, and the process exits; if it is killed outright, Modal deletes them once
their heartbeat stops.

Anything that keeps a document from being parsed there (no GPU within settings.remote_wait_s, a failed call, a
crash in the parser) raises Unavailable, and the converter parses here instead. A document the parser rejects
(ProcessingError) is rejected here too, so that comes back as the reply.
"""

import io
import json
import logging
import signal
import tarfile
import threading
import time
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import modal

from docintel.config import settings
from docintel.errors import ErrorCode
from docintel.gpu.contract import ORIGINAL, PARSE_CLASS, RESULT
from docintel.gpu.contract import RESULT_JSON as _RESULT_JSON
from docintel.parse import ingest, version
from docintel.schema import ParseResponse

log = logging.getLogger(__name__)

RESULT_JSON = f"./{_RESULT_JSON}"  # the response, as a member of the archive
POLL_S = 1.0


class Unavailable(Exception):
    """The document can't be parsed on the service: parse it here. The message is a short reason, no content."""


class _Stopped(BaseException):
    """SIGTERM while waiting on the service."""


def _stop(*_) -> None:
    raise _Stopped


def call(
    data: bytes,
    content_type: str,
    *,
    document_id: str,
    job_id: str,
    budget_s: float | None,
    elapsed_s: float,
    on_progress: Callable[[dict], None] | None = None,
    chunk_pages: int | None = None,
    gpu: str | None = None,
    helpers: int | None = None,
    classify_figures: bool = False,
) -> tuple[dict, bytes]:
    """One document through the service: its reply ({"ok", "status", "pages", "summary", "container"} or {"ok":
    False, "code", "message"}) with the timings seen from here under "client", and the archive (empty unless ok).
    on_progress gets {"stage", "work"} as each stage starts there. chunk_pages, gpu (one GPU type instead of the
    service's list) and helpers (at most this many more containers, instead of the service's own) are for measuring
    only."""
    stop_here = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, _stop) if stop_here else None
    try:
        parser_cls = modal.Cls.from_name(settings.parse_service, PARSE_CLASS)
        parser = (parser_cls.with_options(gpu=gpu) if gpu else parser_cls)()
        started = time.monotonic()
        with modal.Volume.ephemeral(version=2) as volume, modal.Queue.ephemeral() as queue:
            with volume.batch_upload() as batch:
                batch.put_file(io.BytesIO(data), ORIGINAL)
            spawned_at, uploaded = time.time(), time.monotonic()
            fc = parser.parse.spawn(volume, queue, content_type, document_id, job_id, budget_s=budget_s,
                                    elapsed_s=elapsed_s, chunk_pages=chunk_pages, recipe=True,
                                    **({} if helpers is None else {"helpers": helpers}),
                                    **({"classify_figures": True} if classify_figures else {}))
            try:
                reply = _wait(fc, queue, on_progress, uploaded)
            except BaseException:
                # The container goes too: a canceled input stops wherever it was, which can be mid-message to its
                # parser (parse_app.py), and the next document must get a container in a known state.
                fc.cancel(terminate_containers=True)
                raise
            replied = time.monotonic()
            if classify_figures and reply["ok"] and reply["summary"].get("parse_version") != version.parse_version():
                raise Unavailable("figure classifier parse version differs")
            archive = b"".join(volume.read_file(RESULT)) if reply["ok"] else b""
        done = time.monotonic()
    except _Stopped:
        raise SystemExit(128 + signal.SIGTERM) from None  # canceled and deleted on the way out; exit quietly
    except Unavailable:
        raise
    except Exception as e:  # Modal's errors, the network's, the function's own failures: by type only
        raise Unavailable(f"call failed: {type(e).__name__}") from None
    finally:
        if stop_here:
            signal.signal(signal.SIGTERM, previous)
    c = reply.get("container", {})
    # The container started after this call: from nothing, or restored from a memory snapshot saved on an earlier
    # start (parse_app.py), its process and models from before the call.
    cold = c.get("restored", 0) > spawned_at
    restored = cold and c["ready"] < spawned_at
    reply["client"] = {
        "gpu": c.get("gpu"),
        "cold": cold,
        "restored": restored,
        "upload_s": round(uploaded - started, 2),
        # the queue, a GPU, the container starting (or being restored)
        "wait_s": round((c["restored"] if restored else c["boot"]) - spawned_at, 2) if cold else 0.0,
        "startup_s": round(c["ready"] - c["boot"], 2) if cold and not restored else 0.0,  # its processes and models
        "download_s": round(done - replied, 2),
        "total_s": round(done - started, 2),
    }
    if not reply["ok"] and reply["code"] == ErrorCode.INTERNAL:
        raise Unavailable("parser crashed")
    return reply, archive


def _wait(fc: modal.FunctionCall, queue: modal.Queue, on_progress, spawned: float) -> dict:
    reached = False
    while True:
        for message in queue.get_many(100, block=False):
            if "started" in message:
                reached = True
            elif on_progress:
                on_progress(message["progress"])
        try:
            return fc.get(timeout=POLL_S)
        except TimeoutError:  # Python's own: no result yet. (Modal's TimeoutErrors are failures of the call.)
            pass
        if not reached and time.monotonic() - spawned > settings.remote_wait_s:
            raise Unavailable("no GPU in time")


def unpack(archive: bytes, workdir: Path, data: bytes, content_type: str) -> ParseResponse:
    """Write the archive's page images into workdir, and normalized.pdf, made from the document (`data`) as its
    recipe says (ingest.rebuild); return the response it holds."""
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        response = ParseResponse.model_validate_json(tar.extractfile(RESULT_JSON).read())
        recipe = json.loads(tar.extractfile(f"./{ingest.RECIPE}").read())
        straightened = {int(PurePosixPath(m.name).stem): tar.extractfile(m).read() for m in tar.getmembers()
                        if m.isfile() and m.name.startswith(f"./{ingest.STRAIGHTENED}/")}
        tar.extractall(workdir, filter="data", members=[m for m in tar.getmembers() if m.name.startswith("./pages")])
    pdf = ingest.rebuild(data, content_type, recipe, straightened)
    try:
        pdf.save(workdir / "normalized.pdf")
    finally:
        pdf.close()
    return response
