"""Times the deployed GPU parse service (lexer_studio/gpu/parse_app.py) on documents given by path, called as the worker calls it
(lexer_studio/gpu/remote.py): the call to its result, the wait for a container, start-up, parsing, packing and
transfer, and what came back. Prints and writes numbers only.

The first call after a deploy, or after 10 idle minutes, starts a container (cold); calls after it find it running
(warm). --compare LABEL parses that document once more as one chunk, to see what chunking changes. --gpu TYPE runs
on that GPU type only (A10, L40S, L4) instead of the service's list. --helpers N lets a large document's chunks go
to at most N more containers (0: none) instead of the service's own limit. --keep DIR writes each response there as
LABEL.json, to compare runs; it holds the documents' content, so only for documents that may be kept. From backend/:

  .venv/bin/python tools/modal_bench.py OUT.json LABEL=PATH [LABEL=PATH ...] [--compare LABEL] [--gpu TYPE]
      [--helpers N] [--keep DIR]
"""

import argparse
import io
import json
import mimetypes
import tarfile
import time
from collections import Counter
from pathlib import Path

from lexer_studio.config import settings
from lexer_studio.gpu import remote
from lexer_studio.gpu.contract import PARSE_APP

APP = PARSE_APP
ONE_CHUNK = 100_000


def call(
    label: str, path: Path, chunk_pages: int | None = None, gpu: str | None = None, keep: Path | None = None,
    helpers: int | None = None,
) -> dict:
    data = path.read_bytes()
    content_type = mimetypes.guess_type(path.name)[0] or "application/pdf"
    called = time.time()
    try:
        reply, archive = remote.call(data, content_type, document_id=f"doc_bench_{label}",
                                     job_id=f"job_bench_{label}_{int(called)}", budget_s=None, elapsed_s=0.0,
                                     chunk_pages=chunk_pages, gpu=gpu, helpers=helpers)
    except remote.Unavailable as e:  # keep the other documents' numbers
        row = {"label": label, "ok": False, "error": str(e), "total_s": round(time.time() - called, 1)}
        print(json.dumps(row), flush=True)
        return row
    c, t = reply.pop("container"), reply.pop("client")
    if keep and archive:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            name = f"{label}.one_chunk.json" if chunk_pages == ONE_CHUNK else f"{label}.json"
            (keep / name).write_bytes(tar.extractfile(remote.RESULT_JSON).read())
    summary = reply.pop("summary", {})
    row = {
        "label": label, "one_chunk": chunk_pages == ONE_CHUNK, "mb_in": round(len(data) / 1e6, 1),
        "ok": reply["ok"], "status": reply.get("status", reply.get("code")), "pages": reply.get("pages"),
        "gpu": t["gpu"],
        "cold": t["cold"],
        "restored": t["restored"],  # from a snapshot: start-up is in wait_s
        "total_s": t["total_s"],
        "wait_s": t["wait_s"],  # queue, GPU and container until its process starts
        "startup_s": t["startup_s"],  # server, processes, models, warm-up
        "in_container_s": round(c["replied"] - c["received"], 1),
        "upload_s": t["upload_s"],  # into the call's volume
        "read_s": round(c["read"] - c["received"], 1),  # the container reading it from there
        "write_s": round(c["replied"] - c["parsed"], 1),  # the container writing the archive there
        "download_s": t["download_s"],  # the archive read back
        "archive_mb": round(len(archive) / 1e6, 1),
        "helper_starts": (c.get("helpers") or {}).get("started"),  # seconds after the call reached the container
        **{k: v for k, v in summary.items() if k != "headings"},
        "heading_levels": dict(sorted(Counter(summary.get("headings", [])).items())),
    }
    print(json.dumps(row), flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("docs", nargs="+", help="LABEL=PATH, in the order they are sent")
    ap.add_argument("--compare", action="append", default=[], help="LABEL to parse again as one chunk")
    ap.add_argument("--gpu", help="one GPU type instead of the service's list")
    ap.add_argument("--keep", type=Path, help="directory for each response, LABEL.json")
    ap.add_argument("--helpers", type=int, help="at most this many more containers per document (0: none)")
    ap.add_argument("--wait", type=float, default=1800, help="seconds to wait for a GPU before giving up")
    args = ap.parse_args()
    docs = [(label, Path(path)) for label, path in (d.split("=", 1) for d in args.docs)]
    settings.parse_service, settings.remote_wait_s = APP, args.wait
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=True)
    rows = [call(label, path, gpu=args.gpu, keep=args.keep, helpers=args.helpers) for label, path in docs]
    rows += [call(label, path, ONE_CHUNK, args.gpu, args.keep, args.helpers) for label, path in docs
             if label in args.compare]
    Path(args.out).write_text(json.dumps(rows, indent=1))
    print("written", args.out)


if __name__ == "__main__":
    main()
