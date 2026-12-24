"""Peak memory and seconds per page of the parse pipeline, per fixture type.

usage (from backend/):
  uv run python tools/bench.py [FILE ...] [--device cpu|auto] [--threads N] [--index] [--json OUT]

Without FILEs it runs the generated fixture set (python -m tests.fixtures.make_fixtures builds it): digital,
scanned (PDF, PNG, JPEG, TIFF), mixed, rotated, table-heavy, broken text and long. Each file is parsed in its
own process, as a worker's converter would: models are loaded and warmed on digital.pdf first, so seconds per
page leave model loading out, while peak memory includes the models (what a worker holds).

--device and --threads set LEXER_STUDIO_DEVICE and LEXER_STUDIO_WORKER_THREADS for those processes. The SPEC's latency
targets are for CPU-only workers: measure them with --device cpu on the intended worker host.

--index also times what the index job does with each result: chunking at the default size, and embedding the
entries on the model server (set LEXER_STUDIO_EMBEDDING_URL, docs/model-server.md; the round trip is included).
"""

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "generated"
TYPES = {
    "digital": ["digital.pdf"],
    "scanned": ["scanned.pdf", "scanned.png", "scanned.jpg", "scanned.tiff"],
    "mixed": ["mixed.pdf"],
    "rotated": ["rotated.pdf", "sideways.pdf", "rotated_scans.pdf", "skewed.pdf", "rotated_tables.pdf"],
    "table-heavy": ["tables.pdf"],
    "broken text": ["broken_text.pdf"],
    "long": ["long.pdf"],
}


def _peak_rss_mb() -> float:
    """Peak resident memory of this process so far (ru_maxrss is bytes on macOS, KiB on Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1 << 20 if sys.platform == "darwin" else 1 << 10), 1)


def measure(path: Path, index: bool = False) -> dict:
    """Parse once to load the models, then time the parse of `path` (and with `index`, its chunking and
    embedding). Runs in its own process."""
    from lexer_studio.parse import engine, ingest
    from lexer_studio.parse.pipeline import parse_document

    def parse(p: Path):
        data = p.read_bytes()
        with tempfile.TemporaryDirectory() as work:
            return parse_document(data, ingest.sniff(data[:2048]), Path(work), document_id="bench", job_id="bench")

    parse(FIXTURES / "digital.pdf")
    start = time.perf_counter()
    response = parse(path)
    seconds = time.perf_counter() - start
    pages = response.usage.num_pages
    out = {
        "file": path.name,
        "pages": pages,
        "seconds": round(seconds, 2),
        "seconds_per_page": round(seconds / pages, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "status": response.status,
        "devices": engine.devices()["default"],
    }
    if index:
        from lexer_studio.gpu import models
        from lexer_studio.retrieval.chunking import entries

        start = time.perf_counter()
        chunked = entries(response)
        chunk_s = time.perf_counter() - start
        start = time.perf_counter()
        for i in range(0, len(chunked), models.BATCH):
            models.embed([e.embed for e in chunked[i : i + models.BATCH]])
        embed_s = time.perf_counter() - start
        out.update(entries=len(chunked), chunk_s_per_page=round(chunk_s / pages, 3),
                   embed_s_per_page=round(embed_s / pages, 3))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--device", choices=["cpu", "auto"])
    parser.add_argument("--threads", type=int)
    parser.add_argument("--index", action="store_true", help="also time chunking and embedding (model server)")
    parser.add_argument("--json", type=Path, help="also write the measurements here")
    parser.add_argument("--one", type=Path, help=argparse.SUPPRESS)  # internal: measure one file, print JSON
    args = parser.parse_args()

    if args.one:
        print(json.dumps(measure(args.one, args.index)))
        return
    if not (FIXTURES / "digital.pdf").exists():
        sys.exit("Fixtures missing: run `uv run python -m tests.fixtures.make_fixtures` from backend/ first.")

    env = dict(os.environ)
    if args.device:
        env["LEXER_STUDIO_DEVICE"] = args.device
    if args.threads:
        env["LEXER_STUDIO_WORKER_THREADS"] = str(args.threads)
    runs = [("file", p.resolve()) for p in args.files] or [(t, FIXTURES / f) for t, fs in TYPES.items() for f in fs]

    host = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
        "device": env.get("LEXER_STUDIO_DEVICE", "auto"),
        "threads": env.get("LEXER_STUDIO_WORKER_THREADS", "4"),
    }
    print(" ".join(f"{k}={v}" for k, v in host.items()))
    index_head = f" {'entries':>7} {'chunk s/p':>9} {'embed s/p':>9}" if args.index else ""
    print(f"{'type':<12} {'file':<22} {'pages':>5} {'s/page':>7} {'total s':>8} {'peak MB':>8}{index_head}  devices")
    results = []
    for kind, path in runs:
        out = subprocess.run(
            [sys.executable, __file__, "--one", str(path), *(["--index"] if args.index else [])],
            env=env, capture_output=True, text=True, check=False,
        )
        if out.returncode != 0:
            print(f"{kind:<12} {path.name:<22} failed: {out.stderr.strip().splitlines()[-1:]}")
            continue
        r = {"type": kind, **json.loads(out.stdout.strip().splitlines()[-1])}
        results.append(r)
        devices = f"layout {r['devices']['layout']}, tables {r['devices']['table_structure']}"
        index_cols = f" {r['entries']:>7} {r['chunk_s_per_page']:>9} {r['embed_s_per_page']:>9}" if args.index else ""
        print(f"{kind:<12} {r['file']:<22} {r['pages']:>5} {r['seconds_per_page']:>7} {r['seconds']:>8} "
              f"{r['peak_rss_mb']:>8}{index_cols}  {devices}")
    if args.json:
        args.json.write_text(json.dumps({"host": host, "results": results}, indent=2))


if __name__ == "__main__":
    main()
