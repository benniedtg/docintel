"""The GPU parse service's work (docs/parse-plan.md), apart from the platform it runs on (parse_app.py).

A container runs this module as its parse server, in the backend's own environment: it starts the converter processes
once, then parses one document per request and packs what an attempt writes (normalized.pdf, pages/, result.json) into
one archive; for a caller that asks, how to make normalized.pdf from the upload instead of it (ingest.RECIPE): for a
scan it is mostly the upload over again. Requests come over a local socket from the platform's function, as plain dicts,
the way the worker talks to its converter process (conversion.py): {"progress": ...} messages, then the reply. A large
document's chunks are shared with helper containers (fanout.py), whose servers take them as {"chunk"} requests.
Nothing stays behind after a request; logs carry ids only.

    python -m lexer_studio.gpu.parse_service SOCKET PROCESSES WARM_UP_PDF   (key in LEXER_STUDIO_SERVICE_KEY)
"""

import time

STARTED = time.time()  # this server process, before its imports

import io  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import queue  # noqa: E402
import sys  # noqa: E402
import tarfile  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
from collections.abc import Callable  # noqa: E402
from multiprocessing.connection import Listener  # noqa: E402
from pathlib import Path  # noqa: E402

from lexer_studio.config import settings  # noqa: E402
from lexer_studio.errors import ErrorCode, ProcessingError  # noqa: E402
from lexer_studio.gpu.contract import RESULT_JSON  # noqa: E402
from lexer_studio.parse import version  # noqa: E402
from lexer_studio.parse.budget import Deadline  # noqa: E402
from lexer_studio.parse.fanout import FanOut, helpers_for, serve_chunk  # noqa: E402
from lexer_studio.parse.pool import ChunkPool  # noqa: E402

# The parser (Docling, PyTorch) is imported in start(), while the converter processes load: importing it first held
# them back 10 s on every cold start (docs/parse-plan.md, Phase 3).

log = logging.getLogger(__name__)


def start(processes: int, warm_up: Path) -> tuple[ChunkPool, dict]:
    """The converter processes, models loaded and warmed up; fails unless layout, table structure and OCR run on a
    GPU. This process imports the parser while they load."""
    pool = ChunkPool(processes, warm_up)
    pool.spawn()
    import lexer_studio.parse.pipeline  # noqa: F401

    pool.imported = time.time()
    devices = pool.start()
    on_cpu = [(mode, stage) for mode, stages in devices.items() for stage in ("layout", "table_structure", "ocr")
              if not stages[stage].startswith("cuda")]
    if on_cpu:
        pool.close()
        raise RuntimeError(f"models not on a GPU: {on_cpu}")
    return pool, devices


def _archive(workdir: Path, recipe: bool) -> bytes:
    """workdir's files; with recipe, normalized.pdf left out (the caller makes it again from the upload)."""
    buf = io.BytesIO()
    left_out = {"./normalized.pdf"} if recipe else set()
    with tarfile.open(fileobj=buf, mode="w") as tar:  # page images and the PDF are compressed already
        tar.add(workdir, arcname=".", filter=lambda member: None if member.name in left_out else member)
    return buf.getvalue()


SAMPLE = 16  # pages read for native text, spread over a document, to decide on helpers


def _work(data: bytes, content_type: str) -> tuple[int, float]:
    """A PDF's pages, and the share of them without native text (from SAMPLE pages spread over it), to decide on
    helpers (fanout.helpers_for); (0, 0.0) for other types, and for a PDF that doesn't open (the parse says why)."""
    from lexer_studio.parse import ingest  # imported by start() already

    if content_type != ingest.PDF:
        return 0, 0.0
    try:
        pdf = ingest.open_pdf(data)
        try:
            n = len(pdf)
            sample = sorted({i * n // SAMPLE for i in range(min(SAMPLE, n))})
            return n, sum(not ingest.has_native_text(pdf[i]) for i in sample) / len(sample)
        finally:
            pdf.close()
    except Exception:  # as ingest.page_count: damaged or locked files raise many types, and the parse says why
        return 0, 0.0


def parse(
    pool: ChunkPool | FanOut,
    data: bytes,
    content_type: str,
    *,
    document_id: str,
    job_id: str,
    budget_s: float | None = None,
    elapsed_s: float = 0.0,
    on_progress: Callable[[str, list[tuple[str, int]]], None] | None = None,
    recipe: bool = False,
    classify_figures: bool = False,
) -> dict:
    """Parse one document. budget_s and elapsed_s: the job's cap and the time earlier attempts spent (budget.py);
    recipe: the archive holds how to make normalized.pdf from the upload instead of it (ingest.rebuild).
    Returns {"ok": True, "archive", "status", "pages", "summary"} or {"ok": False, "code", "message"}; the summary
    holds numbers only."""
    from lexer_studio.parse.pipeline import parse_document  # imported by start() already

    started = time.monotonic()
    stages: dict[str, float] = {}  # when each stage first started, seconds in

    def progress(stage: str, work: list[tuple[str, int]]) -> None:
        stages.setdefault(stage, round(time.monotonic() - started, 2))
        if on_progress:
            on_progress(stage, work)

    with tempfile.TemporaryDirectory(prefix="lexer-studio-parse-") as tmp:
        workdir = Path(tmp) / "attempt"
        try:
            result = parse_document(
                data, content_type, workdir, document_id=document_id, job_id=job_id,
                deadline_for=lambda pages: Deadline(pages, started=started - elapsed_s, budget_s=budget_s),
                on_progress=progress, pool=pool, recipe=recipe, classify_figures=classify_figures,
            )
        except ProcessingError as e:
            return {"ok": False, "code": e.code.value, "message": e.message}  # plain str: Modal's Python unpickles it
        parsed_s = time.monotonic() - started
        (workdir / RESULT_JSON).write_bytes(result.model_dump_json().encode())
        archive = _archive(workdir, recipe)
    blocks = result.result.chunks[0].blocks
    passes = result.processing.passes
    return {
        "ok": True,
        "archive": archive,
        "status": result.status,
        "pages": result.usage.num_pages,
        "summary": {
            "parse_s": round(parsed_s, 2),
            "stages_s": stages,
            "pack_s": round(time.monotonic() - started - parsed_s, 2),
            "archive_mb": round(len(archive) / 1e6, 1),
            "preparation_s": result.processing.preparation_s,
            "failed_pages": [p.page for p in result.pages if p.error],
            "blocks": len(blocks),
            "tables": sum(b.type == "Table" for b in blocks),
            "cells": sum(len(b.cells or []) for b in blocks),
            "headings": sorted(b.level or 0 for b in blocks if b.type == "Section Header"),
            "chunks": len(passes),
            "chunks_past_guard": sum(p.timed_out for p in passes),
            "parse_version": version.parse_version(),  # of this service's code (version.py)
        },
    }


def serve(address: str, processes: int, warm_up: Path) -> None:
    """Accept the platform function's connection, start the converter processes, say whether they are ready
    ({"ready": devices} or {"error"}), then take messages until the connection closes: documents, parsed one at a
    time, with up to the request's "helpers" sharing a large one's chunks (fanout.py), and the helpers' messages
    about them; and, on a helper, chunks of another container's document, converted side by side. Each message
    about a request carries its "id": a canceled call's messages still come after it, and its successor skips
    them."""
    authkey = os.environ["LEXER_STUDIO_SERVICE_KEY"].encode()
    with Listener(address, family="AF_UNIX", authkey=authkey) as listener, listener.accept() as conn:
        accepted = time.time()
        try:
            pool, devices = start(processes, warm_up)
        except Exception as e:
            conn.send({"error": f"{type(e).__name__}: {e}"[:500]})  # no document has been seen yet
            raise
        conn.send({"ready": devices, "timings": {"started": STARTED, "accepted": accepted, "imported": pool.imported,
                                                 "processes": pool.timings, "ready": time.time()}})
        lock = threading.Lock()

        def send(message: dict) -> None:
            with lock:
                conn.send(message)

        documents: queue.SimpleQueue = queue.SimpleQueue()
        sharing: dict[str, FanOut] = {}  # the document being parsed, by request id, while helpers share its chunks

        def read() -> None:
            while True:
                try:
                    message = conn.recv()
                except EOFError:
                    documents.put(None)
                    return
                rid = message.get("id")
                if "content_type" in message:  # a document (a helper's result has "data" too)
                    documents.put(message)
                elif "chunk" in message:
                    serve_chunk(pool, Path(message["path"]), message["chunk"], lambda m, rid=rid: send({**m, "id": rid}))
                elif rid in sharing:
                    sharing[rid].on_message(message)

        threading.Thread(target=read, daemon=True).start()
        while (req := documents.get()) is not None:
            chunk_pages = settings.chunk_pages
            if req.get("chunk_pages"):  # measuring only: chunked against unchunked
                settings.chunk_pages = req["chunk_pages"]
            rid = req.get("id")

            def to_caller(message: dict, rid=rid) -> None:
                send({**message, "id": rid})

            helpers = helpers_for(*_work(req["data"], req["content_type"]), pool.processes, req.get("helpers", 0))
            fan = FanOut(pool, to_caller, helpers) if helpers else None
            if fan is not None:
                sharing[rid] = fan
            try:
                reply = parse(
                    fan or pool, req["data"], req["content_type"], document_id=req["document_id"],
                    job_id=req["job_id"], budget_s=req.get("budget_s"), elapsed_s=req.get("elapsed_s", 0.0),
                    on_progress=lambda stage, work: to_caller({"progress": {"stage": stage, "work": work}}),
                    recipe=req.get("recipe", False),
                    classify_figures=req.get("classify_figures", False),
                )
            except Exception as e:
                # The type only: exception messages can quote document content, and logs must not.
                log.error("job %s crashed: %s", req["job_id"], type(e).__name__)
                reply = {"ok": False, "code": ErrorCode.INTERNAL.value,
                         "message": f"Unexpected error while parsing. Reference: {req['job_id']}"}
            finally:
                settings.chunk_pages = chunk_pages
                if fan is not None:
                    fan.close()
                    del sharing[rid]
            if fan is not None and reply["ok"]:
                trips = fan.trips
                reply["summary"].update(helpers=helpers, helped=fan.helped, helper_trips=[  # median, max: s, s, MB
                    [round(sorted(t[i] for t in trips)[len(trips) // 2], 2), round(max(t[i] for t in trips), 2)]
                    for i in range(3)] if trips else None)
            send({**reply, "id": rid})
        pool.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    serve(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
