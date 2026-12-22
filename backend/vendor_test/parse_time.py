# /// script
# requires-python = ">=3.11"
# dependencies = ["requests"]
# ///
"""Time one Reducto parse of a local file.

Usage: uv run parse_time.py <file.pdf> [--model r-1|r-1-mini|legacy]
Reads REDUCTO_API_KEY from the environment. Prints timings only, never document content.

Times two steps from this machine: the upload (POST /upload) and the parse (POST /parse, synchronous). It also
prints the parse duration the API reports, so wall time minus that is network and queueing.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import requests

API = "https://platform.reducto.ai"


def post(step: str, url: str, **kwargs) -> dict:
    response = requests.post(url, **kwargs)
    if not response.ok:
        sys.exit(f"{step} failed: HTTP {response.status_code}: {response.text[:500]}")
    return response.json()


def main() -> None:
    parser = argparse.ArgumentParser(description="Time one Reducto parse of a local file.")
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--model", choices=["r-1", "r-1-mini", "legacy"],
        help="settings.model; omitted, the API's default (legacy until 2026-12-07, then r-1)",
    )
    args = parser.parse_args()
    key = os.environ.get("REDUCTO_API_KEY")
    if not key:
        sys.exit("set REDUCTO_API_KEY first")
    if not args.file.is_file():
        sys.exit(f"no such file: {args.file}")
    headers = {"Authorization": f"Bearer {key}"}

    start = time.perf_counter()
    with args.file.open("rb") as f:
        upload = post("upload", f"{API}/upload", headers=headers, files={"file": (args.file.name, f)}, timeout=600)
    upload_s = time.perf_counter() - start

    body: dict = {"input": upload["file_id"]}
    if args.model:
        body["settings"] = {"model": args.model}
    start = time.perf_counter()
    result = post("parse", f"{API}/parse", headers=headers, json=body, timeout=3600)
    parse_s = time.perf_counter() - start

    pages = result.get("usage", {}).get("num_pages") or 0
    server_s = result.get("duration")
    per_page = lambda s: f"{s / pages:.2f} s/page" if pages else "pages unknown"
    print(f"file      {args.file.name} ({args.file.stat().st_size / 1e6:.1f} MB)")
    print(f"model     {args.model or 'API default'}")
    print(f"pages     {pages}")
    print(f"upload    {upload_s:.2f} s")
    print(f"parse     {parse_s:.2f} s wall ({per_page(parse_s)})")
    if server_s is not None:
        print(f"          {server_s:.2f} s reported by the API ({per_page(server_s)}); "
              f"network and queue {parse_s - server_s:.2f} s")
    print(f"total     {upload_s + parse_s:.2f} s")
    print(f"credits   {result.get('usage', {}).get('credits')}")
    print(f"job       {result.get('job_id')}")


if __name__ == "__main__":
    main()
