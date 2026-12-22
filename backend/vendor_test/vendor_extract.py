# /// script
# requires-python = ">=3.11"
# dependencies = ["requests"]
# ///
"""Run one JSON-Schema extraction on local files with Reducto Extract or LlamaExtract, one result file per input.

Usage:
  uv run vendor_extract.py --vendor reducto|llama --schema SCHEMA.json --out DIR FILE... [options]
  uv run vendor_extract.py --vendor reducto --schema SCHEMA.json --out DIR FILE... --dry-run

Keys come only from the environment: REDUCTO_API_KEY, LLAMA_CLOUD_API_KEY (optional LLAMA_CLOUD_PROJECT_ID). Nothing
is printed or stored about a key. --dry-run builds and prints the request bodies (file ids stubbed, no network, no key).

Writes DIR/<vendor>/<stem>.json: values as returned (leaf wrappers removed, same nesting as the schema), citations
(dotted path -> [{page, bbox, text, ...}]), job id, wall seconds, vendor-reported duration and credits, the exact
settings sent, the schema conversion applied, and on an HTTP error the status and a truncated error body. THOSE FILES
HOLD DOCUMENT VALUES: keep DIR outside the git repository. Finished files are skipped on a rerun; files that
recorded an error are retried. Printed per file: stem, seconds, credits, number of non-null fields; never values.

Reducto: POST /upload, then POST /extract (synchronous) with instructions.schema, settings.citations.enabled, and
parsing.settings.model (default r-1, the model the docs say Parse, Extract and Split should always set; --reducto-model
r-1-mini|legacy to change; --reducto-deep sets settings.deep_extract). The schema is sent unchanged: the docs list
type lists such as ["string","null"] as enforced and "format" as best-effort.
Llama: POST /api/v1/beta/files (purpose=extract), POST /api/v2/extract with configuration {data_schema, tier,
cite_sources}, poll GET /api/v2/extract/{id}?expand=extract_metadata&expand=usage until COMPLETED/FAILED/CANCELLED.
The docs say formatting keywords are not supported by Extract, so "format" is removed from the schema and its meaning
(a date as YYYY-MM-DD) is appended to the field description; nullable type lists are accepted as written.
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import requests

REDUCTO = "https://platform.reducto.ai"
LLAMA = "https://api.cloud.llamaindex.ai"
KEY_ENV = {"reducto": "REDUCTO_API_KEY", "llama": "LLAMA_CLOUD_API_KEY"}
ERROR_LIMIT = 800
TERMINAL = ("COMPLETED", "FAILED", "CANCELLED")


class VendorError(Exception):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}")
        self.status, self.body = status, str(body)[:ERROR_LIMIT]


def check(response: requests.Response) -> dict:
    if not response.ok:
        raise VendorError(response.status_code, response.text)
    return response.json()


# ---------------------------------------------------------------- schema

def convert_for_llama(schema: dict) -> tuple[dict, list[str]]:
    """Remove "format" (not supported by Extract), appending it to the description; returns (schema, changes)."""
    changes: list[str] = []

    def walk(node, path):
        if isinstance(node, dict):
            if "format" in node and isinstance(node["format"], str):
                fmt = node.pop("format")
                hint = "Format: YYYY-MM-DD." if fmt == "date" else f"Format: {fmt}."
                node["description"] = (node.get("description", "") + " " + hint).strip()
                changes.append(f"{path or '<root>'}: removed format={fmt}, description extended with '{hint}'")
            for key, child in node.items():
                if key == "properties" and isinstance(child, dict):
                    for name, sub in child.items():
                        walk(sub, f"{path}.{name}" if path else name)
                elif key in ("items", "anyOf", "oneOf", "allOf"):
                    walk(child, path)
        elif isinstance(node, list):
            for item in node:
                walk(item, path)

    out = copy.deepcopy(schema)
    walk(out, "")
    return out, changes


# ---------------------------------------------------------------- result handling

def count_non_null(node) -> int:
    if isinstance(node, dict):
        return sum(count_non_null(v) for v in node.values())
    if isinstance(node, list):
        return sum(count_non_null(v) for v in node)
    return 0 if node is None or node == "" else 1


def reducto_unwrap(node, path="", citations=None):
    """Result tree with {value, citations} leaf wrappers replaced by their value; citations collected by path."""
    citations = {} if citations is None else citations
    if isinstance(node, dict) and "value" in node and "citations" in node and set(node) <= {"value", "citations"}:
        cites = []
        for c in node.get("citations") or []:
            box = c.get("bbox") or {}
            cites.append({
                "page": box.get("page"), "original_page": box.get("original_page"),
                "bbox": {k: box.get(k) for k in ("left", "top", "width", "height") if k in box} or None,
                "text": c.get("content"), "type": c.get("type"), "confidence": c.get("confidence"),
                "granular_confidence": c.get("granular_confidence"),
            })
        if cites:
            citations[path] = cites
        return node["value"], citations
    if isinstance(node, dict):
        return {k: reducto_unwrap(v, f"{path}.{k}" if path else k, citations)[0] for k, v in node.items()}, citations
    if isinstance(node, list):
        return [reducto_unwrap(v, f"{path}[{i}]", citations)[0] for i, v in enumerate(node)], citations
    return node, citations


def llama_citations(meta) -> dict:
    """field_metadata.document_metadata mirrors the data; a leaf has citation and/or confidence."""
    out: dict = {}

    def walk(node, path):
        if isinstance(node, dict):
            if "citation" in node or "confidence" in node:
                cites = []
                for c in node.get("citation") or []:
                    cites.append({
                        "page": c.get("page"), "bbox": c.get("bounding_boxes") or None, "text": c.get("matching_text"),
                        "page_dimensions": c.get("page_dimensions"),
                    })
                out[path] = {"citations": cites, "confidence": node.get("confidence")}
            else:
                for k, v in node.items():
                    walk(v, f"{path}.{k}" if path else k)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")

    walk(((meta or {}).get("field_metadata") or {}).get("document_metadata"), "")
    return out


# ---------------------------------------------------------------- vendors

def reducto_body(file_id: str, schema: dict, args) -> dict:
    settings: dict = {"citations": {"enabled": True, "numerical_confidence": True}}
    if args.reducto_deep:
        settings["deep_extract"] = True
    return {
        "input": file_id,
        "instructions": {"schema": schema},
        "settings": settings,
        "parsing": {"settings": {"model": args.reducto_model}},
    }


def run_reducto(path: Path, schema: dict, args, key: str) -> dict:
    headers = {"Authorization": f"Bearer {key}"}
    start = time.perf_counter()
    with path.open("rb") as f:
        upload = check(requests.post(f"{REDUCTO}/upload", headers=headers, files={"file": (path.name, f)}, timeout=600))
    file_id = upload["file_id"]
    if "://" not in file_id:
        file_id = f"reducto://{file_id}"
    body = reducto_body(file_id, schema, args)
    extract_start = time.perf_counter()
    reply = check(requests.post(f"{REDUCTO}/extract", headers=headers, json=body, timeout=3600))
    end = time.perf_counter()
    result = reply.get("result")
    if isinstance(result, list):  # without citations the API documents an array of objects
        result = result[0] if result else {}
    values, citations = reducto_unwrap(result)
    usage = reply.get("usage") or {}
    return {
        "job_id": reply.get("job_id"), "upload_seconds": round(extract_start - start, 2),
        "extract_seconds": round(end - extract_start, 2), "wall_seconds": round(end - start, 2),
        "vendor_seconds": reply.get("duration"), "credits": usage.get("credits"), "usage": usage,
        "settings_sent": {k: v for k, v in body.items() if k != "instructions"} | {"instructions": "schema only"},
        "values": values, "citations": citations,
    }


def llama_config(schema: dict, args) -> dict:
    config = {"data_schema": schema, "tier": args.llama_tier, "cite_sources": True}
    if args.llama_version:
        config["version"] = args.llama_version
    return config


def run_llama(path: Path, schema: dict, args, key: str) -> dict:
    headers = {"Authorization": f"Bearer {key}"}
    params = {"project_id": os.environ["LLAMA_CLOUD_PROJECT_ID"]} if os.environ.get("LLAMA_CLOUD_PROJECT_ID") else {}
    start = time.perf_counter()
    with path.open("rb") as f:
        upload = check(requests.post(
            f"{LLAMA}/api/v1/beta/files", headers=headers, params=params, data={"purpose": "extract"},
            files={"file": (path.name, f)}, timeout=600))
    config = llama_config(schema, args)
    body = {"file_input": upload["id"], "configuration": config}
    extract_start = time.perf_counter()
    job = check(requests.post(f"{LLAMA}/api/v2/extract", headers=headers, params=params, json=body, timeout=600))
    job_id = job["id"]
    while job.get("status") not in TERMINAL:
        time.sleep(2)
        if time.perf_counter() - extract_start > args.timeout:
            raise VendorError("timeout", f"job {job_id} still {job.get('status')} after {args.timeout}s")
        job = check(requests.get(
            f"{LLAMA}/api/v2/extract/{job_id}", headers=headers, params=params | {"expand": ["extract_metadata", "usage"]},
            timeout=600))
    end = time.perf_counter()
    # Credits can stay null until billing records them: poll a few more times.
    for _ in range(5):
        if job.get("status") != "COMPLETED" or (job.get("usage") or {}).get("credits") is not None:
            break
        time.sleep(3)
        job = check(requests.get(
            f"{LLAMA}/api/v2/extract/{job_id}", headers=headers, params=params | {"expand": ["extract_metadata", "usage"]},
            timeout=600))
    if job.get("status") != "COMPLETED":
        raise VendorError(job.get("status"), job.get("error_message"))
    usage = job.get("usage") or {}
    vendor_seconds = None
    try:
        from datetime import datetime
        vendor_seconds = round((datetime.fromisoformat(job["updated_at"].replace("Z", "+00:00"))
                                - datetime.fromisoformat(job["created_at"].replace("Z", "+00:00"))).total_seconds(), 2)
    except (KeyError, ValueError, AttributeError):
        pass
    return {
        "job_id": job_id, "upload_seconds": round(extract_start - start, 2),
        "extract_seconds": round(end - extract_start, 2), "wall_seconds": round(end - start, 2),
        "vendor_seconds": vendor_seconds, "vendor_seconds_note": "updated_at - created_at of the job",
        "credits": usage.get("credits"), "usage": usage,
        "settings_sent": {"configuration": {k: v for k, v in config.items() if k != "data_schema"}
                          | {"data_schema": "schema only"}, "project_id_set": bool(params)},
        "values": job.get("extract_result"), "citations": llama_citations(job.get("extract_metadata")),
        "parse_tier": (job.get("extract_metadata") or {}).get("parse_tier"),
    }


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--vendor", choices=["reducto", "llama"], required=True)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="print the request bodies, no network, no key needed")
    parser.add_argument("--reducto-model", default="r-1", choices=["r-1", "r-1-mini", "legacy"])
    parser.add_argument("--reducto-deep", action="store_true", help="settings.deep_extract (agentic, costs more)")
    parser.add_argument("--llama-tier", default="agentic", choices=["cost_effective", "agentic", "agentic_plus"])
    parser.add_argument("--llama-version", default=None, help="configuration.version, e.g. 2.5 (default: latest)")
    parser.add_argument("--timeout", type=int, default=1800, help="Llama job timeout in seconds")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()

    schema = json.loads(args.schema.read_text())
    conversion: list[str] = []
    if args.vendor == "llama":
        schema, conversion = convert_for_llama(schema)

    if args.dry_run:
        for path in args.files:
            print(f"== {path.name} (stubbed upload, {'POST /upload' if args.vendor == 'reducto' else 'POST /api/v1/beta/files'})")
            if args.vendor == "reducto":
                print("POST", f"{REDUCTO}/extract")
                print(json.dumps(reducto_body("reducto://DRY-RUN-FILE-ID", schema, args), indent=2))
            else:
                print("POST", f"{LLAMA}/api/v2/extract  (+ ?project_id=... when LLAMA_CLOUD_PROJECT_ID is set)")
                print(json.dumps({"file_input": "dfl-DRY-RUN-FILE-ID", "configuration": llama_config(schema, args)}, indent=2))
                print("then GET", f"{LLAMA}/api/v2/extract/<job id>?expand=extract_metadata&expand=usage  until", TERMINAL)
        print("schema conversion:", conversion or "none")
        return

    key = os.environ.get(KEY_ENV[args.vendor])
    if not key:
        sys.exit(f"set {KEY_ENV[args.vendor]} in the environment first")
    out_dir = args.out / args.vendor
    out_dir.mkdir(parents=True, exist_ok=True)
    run = run_reducto if args.vendor == "reducto" else run_llama
    for path in args.files:
        target = out_dir / f"{path.stem}.json"
        if target.exists():
            try:
                if "error" not in json.loads(target.read_text()):
                    print(f"{path.stem}  skipped (done)")
                    continue
            except ValueError:
                pass
        if not path.is_file():
            print(f"{path.stem}  missing file")
            continue
        record = {"vendor": args.vendor, "stem": path.stem, "file": path.name, "schema_conversion": conversion}
        start = time.perf_counter()
        try:
            record |= run(path, schema, args, key)
            record["non_null_fields"] = count_non_null(record["values"])
            print(f"{path.stem}  {record['wall_seconds']} s  credits {record['credits']}  non-null {record['non_null_fields']}")
        except VendorError as e:
            record |= {"error": {"status": e.status, "body": e.body}, "wall_seconds": round(time.perf_counter() - start, 2)}
            print(f"{path.stem}  ERROR {e.status}")
        except requests.RequestException as e:
            record |= {"error": {"status": type(e).__name__, "body": str(e)[:ERROR_LIMIT]},
                       "wall_seconds": round(time.perf_counter() - start, 2)}
            print(f"{path.stem}  ERROR {type(e).__name__}")
        target.write_text(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
