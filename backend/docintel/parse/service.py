"""The GPU parse service's work (docs/parse-plan.md), apart from the platform it runs on (modal_app.py).

A container runs this module as its parse server, in the backend's own environment: it starts the converter
processes once, then parses one document per request and packs what an attempt writes (normalized.pdf, pages/,
result.json) into one archive. Requests come over a local socket from the platform's function, as plain dicts, the
way the worker talks to its converter process (conversion.py): {"progress": ...} messages, then the reply. Nothing
stays behind after a request; logs carry ids only.

    python -m docintel.parse.service SOCKET PROCESSES WARM_UP_PDF   (key in DOCINTEL_SERVICE_KEY)
"""

import time

STARTED = time.time()  # this server process, before its imports

import io  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import tarfile  # noqa: E402
import tempfile  # noqa: E402
from collections.abc import Callable  # noqa: E402
from multiprocessing.connection import Listener  # noqa: E402
from pathlib import Path  # noqa: E402

from docintel.config import settings  # noqa: E402
from docintel.errors import ErrorCode, ProcessingError  # noqa: E402
from docintel.parse.budget import Deadline  # noqa: E402
from docintel.parse.pool import ChunkPool  # noqa: E402

# The parser (Docling, PyTorch) is imported in start(), while the converter processes load: importing it first held
# them back 10 s on every cold start (docs/parse-plan.md, Phase 3).

log = logging.getLogger(__name__)
RESULT = "result.json"


def start(processes: int, warm_up: Path) -> tuple[ChunkPool, dict]:
    """The converter processes, models loaded and warmed up; fails unless layout, table structure and OCR run on a
    GPU. This process imports the parser while they load."""
    pool = ChunkPool(processes, warm_up)
    pool.spawn()
    import docintel.parse.pipeline  # noqa: F401

    pool.imported = time.time()
    devices = pool.start()
    on_cpu = [(mode, stage) for mode, stages in devices.items() for stage in ("layout", "table_structure", "ocr")
              if not stages[stage].startswith("cuda")]
    if on_cpu:
        pool.close()
        raise RuntimeError(f"models not on a GPU: {on_cpu}")
    return pool, devices


def _archive(workdir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:  # page images and the PDF are compressed already
        tar.add(workdir, arcname=".")
    return buf.getvalue()


def parse(
    pool: ChunkPool,
    data: bytes,
    content_type: str,
    *,
    document_id: str,
    job_id: str,
    budget_s: float | None = None,
    elapsed_s: float = 0.0,
    on_progress: Callable[[str, list[tuple[str, int]]], None] | None = None,
) -> dict:
    """Parse one document. budget_s and elapsed_s: the job's cap and the time earlier attempts spent (budget.py).
    Returns {"ok": True, "archive", "status", "pages", "summary"} or {"ok": False, "code", "message"}; the summary
    holds numbers only."""
    from docintel.parse.pipeline import parse_document  # imported by start() already

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="docintel-parse-") as tmp:
        workdir = Path(tmp) / "attempt"
        try:
            result = parse_document(
                data, content_type, workdir, document_id=document_id, job_id=job_id,
                deadline_for=lambda pages: Deadline(pages, started=started - elapsed_s, budget_s=budget_s),
                on_progress=on_progress, pool=pool,
            )
        except ProcessingError as e:
            return {"ok": False, "code": e.code.value, "message": e.message}  # plain str: Modal's Python unpickles it
        parsed_s = time.monotonic() - started
        (workdir / RESULT).write_bytes(result.model_dump_json().encode())
        archive = _archive(workdir)
    blocks = result.result.chunks[0].blocks
    passes = result.processing.passes
    return {
        "ok": True,
        "archive": archive,
        "status": result.status,
        "pages": result.usage.num_pages,
        "summary": {
            "parse_s": round(parsed_s, 2),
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
        },
    }


def serve(address: str, processes: int, warm_up: Path) -> None:
    """Accept the platform function's connection, start the converter processes, say whether they are ready
    ({"ready": devices} or {"error"}), then answer one request at a time until the connection closes. Each message
    about a request carries its "id": a canceled call's messages still come after it, and its successor skips
    them."""
    authkey = os.environ["DOCINTEL_SERVICE_KEY"].encode()
    with Listener(address, family="AF_UNIX", authkey=authkey) as listener, listener.accept() as conn:
        accepted = time.time()
        try:
            pool, devices = start(processes, warm_up)
        except Exception as e:
            conn.send({"error": f"{type(e).__name__}: {e}"[:500]})  # no document has been seen yet
            raise
        conn.send({"ready": devices, "timings": {"started": STARTED, "accepted": accepted, "imported": pool.imported,
                                                 "processes": pool.timings, "ready": time.time()}})
        while True:
            try:
                req = conn.recv()
            except EOFError:
                break
            chunk_pages = settings.chunk_pages
            if req.get("chunk_pages"):  # measuring only: chunked against unchunked
                settings.chunk_pages = req["chunk_pages"]
            rid = req.get("id")
            try:
                reply = parse(
                    pool, req["data"], req["content_type"], document_id=req["document_id"], job_id=req["job_id"],
                    budget_s=req.get("budget_s"), elapsed_s=req.get("elapsed_s", 0.0),
                    on_progress=lambda stage, work, rid=rid: conn.send(
                        {"id": rid, "progress": {"stage": stage, "work": work}}
                    ),
                )
            except Exception as e:
                # The type only: exception messages can quote document content, and logs must not.
                log.error("job %s crashed: %s", req["job_id"], type(e).__name__)
                reply = {"ok": False, "code": ErrorCode.INTERNAL.value,
                         "message": f"Unexpected error while parsing. Reference: {req['job_id']}"}
            finally:
                settings.chunk_pages = chunk_pages
            conn.send({**reply, "id": rid})
        pool.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    serve(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
