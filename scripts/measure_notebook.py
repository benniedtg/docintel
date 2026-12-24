#!/usr/bin/env python3
"""Notebooks on the intended host (docs/notebook-plan.md N6): ingest time per page in each parse mode, chat p50 and
p95, and how long the model server was up, through the API as a user's notebook would run.

Run it on the host, from any folder, with the stack up:

  python3 measure_notebook.py --data DIR [--modes fast,vision] [--sets golden,check] [--json OUT] [--keep]

--data is a copy of backend/tests/fixtures with notebook_golden.json, notebook_chat_golden.json, notebook_check.json
and the PDFs they name under generated/. Synthetic files and questions only.

For each mode and set it makes one notebook, uploads the set's files three at a time (as Studio does), and times them
until every file is ready. The first notebook finds the GPU servers stopped, so its wall time holds their start; the
second finds them up. Then it asks every question, each in a conversation of its own, and plays the scripted
conversations, one message at a time. One question before the timed ones is not counted, and neither is waiting for
the model server to start. The model server's time is read from GET /v1/model-server every 5 s until it is down again.

Every notebook it made is deleted at the end, also after a failure or Ctrl+C; --keep leaves them. The key comes from
LEXER_STUDIO_API_KEY, else from the running web container (--compose DIR, default /root/docintel), and is never printed.
It needs the documents:delete scope unless --keep is given. Prints numbers only. Standard library only.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SETS = {"golden": ("notebook_golden.json", "notebook_chat_golden.json"), "check": ("notebook_check.json", "notebook_check.json")}
DASHES = str.maketrans({c: "-" for c in "‐‑‒–—―−"} | {c: "'" for c in "‘’"} | {c: '"' for c in "“”"})
STARTING = "model_server_starting"


class ApiError(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(f"HTTP {status} {code}")
        self.status, self.code = status, code


class Api:
    def __init__(self, base: str, key: str):
        self.base, self.key = base.rstrip("/") + "/v1", key

    def __call__(self, method: str, path: str, body=None, raw: bytes | None = None, ctype: str = "application/json"):
        data = raw if raw is not None else None if body is None else json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {self.key}", **({"Content-Type": ctype} if data is not None else {})}
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=300) as res:
                text = res.read()
        except urllib.error.HTTPError as e:
            try:
                code = json.loads(e.read())["error"]["code"]
            except (ValueError, KeyError, TypeError):
                code = "?"
            raise ApiError(e.code, code) from None
        return json.loads(text) if text else None

    def upload(self, notebook_id: str, file: dict, source: Path) -> dict:
        boundary, out = uuid.uuid4().hex, []
        for name, value in (("path", file["path"]), ("tags", json.dumps(file["tags"]))):
            out.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
        out.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{source.name}"\r\n'
                   f"Content-Type: application/pdf\r\n\r\n".encode() + source.read_bytes() + b"\r\n")
        out.append(f"--{boundary}--\r\n".encode())
        return self("POST", f"/notebooks/{notebook_id}/files", raw=b"".join(out), ctype=f"multipart/form-data; boundary={boundary}")


class ModelServer(threading.Thread):
    """Seconds the model server spent in each state, read every 5 s."""

    def __init__(self, api: Api):
        super().__init__(daemon=True)
        self.api, self.seconds, self.state, self.done = api, {}, None, threading.Event()

    def run(self) -> None:
        last = time.monotonic()
        while not self.done.wait(5):
            try:
                self.state = self.api("GET", "/model-server")["state"]
            except (ApiError, OSError):
                continue
            now = time.monotonic()
            self.seconds[self.state] = self.seconds.get(self.state, 0) + now - last
            last = now

    def wait_down(self, limit_s: float = 900) -> None:
        deadline = time.monotonic() + limit_s
        while self.state not in ("down", "unmanaged") and time.monotonic() < deadline:
            time.sleep(5)
        self.done.set()


def percentile(values: list[float], q: float) -> float:
    """Nearest rank, as tools/notebook_bench.py."""
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)]


def seconds(values: list[float]) -> dict:
    return {"n": len(values), **({"p50": round(percentile(values, 0.5), 2), "p95": round(percentile(values, 0.95), 2),
                                  "max": round(max(values), 2)} if values else {})}


def norm(text: str) -> str:
    return " ".join(text.translate(DASHES).casefold().split())


def right(q: dict, answer: str) -> bool:
    groups = q["answers"] if isinstance(q["answers"][0], list) else [q["answers"]]
    return all(any(norm(a) in norm(answer) for a in group) for group in groups)


def ingest(api: Api, notebook_id: str, files: list[dict], data: Path, limit_s: float) -> dict:
    """Upload the files and wait until each is ready or failed."""
    start, jobs = time.monotonic(), {}

    def send(f: dict) -> None:
        jobs[f["path"]] = api.upload(notebook_id, f, data / "generated" / f["fixture"])["job"]["id"]

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(send, files))
    uploaded, settled = time.monotonic() - start, {}
    while len(settled) < len(files):
        if time.monotonic() - start > limit_s:
            raise TimeoutError(f"{len(files) - len(settled)} file(s) not ready after {limit_s:.0f} s")
        for f in api("GET", f"/notebooks/{notebook_id}/files")["files"]:
            if f["status"] in ("ready", "failed") and f["path"] not in settled:
                settled[f["path"]] = (f, time.monotonic() - start)
        time.sleep(1)
    wall = max(s for _, s in settled.values())
    pages = sum(f["file"]["pages"] or 0 for f, _ in settled.values())
    parse = [api("GET", f"/jobs/{j}") for j in jobs.values()]
    return {
        "files": len(files), "pages": pages, "failed": sum(f["status"] == "failed" for f, _ in settled.values()),
        "upload_s": round(uploaded, 1), "wall_s": round(wall, 1), "wall_s_per_page": round(wall / max(pages, 1), 2),
        "first_ready_s": round(min(s for _, s in settled.values()), 1), "parse_jobs": parse,
        "ids": {p: f["document_id"] for p, (f, _) in settled.items()},
    }


def ask(api: Api, notebook_id: str, conversation_id: str, content: str, ids=None, filters=None) -> tuple[dict | None, float]:
    """The answer and its seconds; waiting for the model server to start is not counted. None: the reply was unusable."""
    body = {"content": content, **({"document_ids": ids} if ids else {}), **({"filters": filters} if filters else {})}
    for _ in range(80):  # 20 minutes of starting, as the supervisor allows
        start = time.monotonic()
        try:
            out = api("POST", f"/notebooks/{notebook_id}/conversations/{conversation_id}/messages", body)
        except ApiError as e:
            if e.code == STARTING:
                time.sleep(15)
                continue
            if e.code == "answer_failed":
                return None, time.monotonic() - start
            raise
        return out, time.monotonic() - start
    raise TimeoutError("the model server did not start")


def talk(api: Api, notebook_id: str, golden: dict, conversations: list[dict], ids: dict) -> dict:
    def new() -> str:
        return api("POST", f"/notebooks/{notebook_id}/conversations", {})["id"]

    ask(api, notebook_id, new(), golden["queries"][0]["query"])  # warm-up, not counted
    first, follow, rows = [], [], []
    for q in golden["queries"]:
        out, s = ask(api, notebook_id, new(), q["query"], [ids[p] for p in q.get("document_paths", [])], q.get("filters"))
        first.append(s)
        answerable = q.get("answerable", True)
        status = out["status"] if out else "failed"
        rows.append({"type": q["type"], "answerable": answerable, "status": status, "s": round(s, 2),
                     "right": (status not in ("not_found", "failed") and right(q, out["content"] or "")) if answerable
                     else status == "not_found"})
    played = []
    for c in conversations:
        conversation_id, out = new(), None
        for i, turn in enumerate(c["turns"]):
            out, s = ask(api, notebook_id, conversation_id, turn)
            (follow if i else first).append(s)
        played.append(bool(out and out["status"] not in ("not_found", "failed") and right(c, out["content"] or "")))
    ans, un = [r for r in rows if r["answerable"]], [r for r in rows if not r["answerable"]]
    return {
        "first_message_s": seconds(first), "follow_up_s": seconds(follow), "failed_replies": sum(r["status"] == "failed" for r in rows),
        "accuracy": round(sum(r["right"] for r in ans) / len(ans), 3), "abstains": round(sum(r["right"] for r in un) / len(un), 3),
        "conversations_right": f"{sum(played)} of {len(played)}", "questions": rows,
    }


def find_key(compose: str) -> str:
    key = os.environ.get("LEXER_STUDIO_API_KEY")
    if not key:
        out = subprocess.run(["docker", "compose", "exec", "-T", "web", "printenv", "LEXER_STUDIO_API_KEY"], cwd=compose,
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
        key = out.stdout.strip()
    if not key:
        sys.exit("No API key: set LEXER_STUDIO_API_KEY, or name the stack's folder with --compose.")
    return key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="a copy of backend/tests/fixtures")
    parser.add_argument("--modes", default="fast,vision", help="parse modes, comma-separated (default fast,vision)")
    parser.add_argument("--sets", default="golden,check", help="question sets, comma-separated (default golden,check)")
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="the API's address")
    parser.add_argument("--compose", default="/root/docintel", help="the stack's folder, to read the key from")
    parser.add_argument("--timeout", type=float, default=3600, help="seconds one notebook may take to be ready")
    parser.add_argument("--json", type=Path, help="also write every number here")
    parser.add_argument("--keep", action="store_true", help="leave the notebooks")
    args = parser.parse_args()
    modes, sets = args.modes.split(","), args.sets.split(",")
    if set(modes) - {"fast", "vision"} or set(sets) - set(SETS):
        sys.exit("--modes takes fast and vision; --sets takes golden and check.")
    loaded = {}
    for name in sets:
        golden, chat = (json.loads((args.data / f).read_text()) for f in SETS[name])
        if missing := [f["fixture"] for f in golden["files"] if not (args.data / "generated" / f["fixture"]).is_file()]:
            sys.exit(f"Missing under --data: {', '.join(missing)}")
        golden["queries"] = [q for q in golden["queries"]  # files uploaded now can't have the dates the set gives them
                             if all(f["field"] != "file.uploaded_at" for f in q.get("filters", []))]
        loaded[name] = (golden, chat["conversations"])

    api = Api(args.api, find_key(args.compose))
    if not args.keep and "documents:delete" not in api("GET", "/me").get("scopes", []):
        sys.exit("The key has no documents:delete scope, so the notebooks could not be removed. Use another key, or --keep.")
    server, made, report = ModelServer(api), [], {"runs": []}
    server.start()
    try:
        for mode in modes:
            for name in sets:
                golden, conversations = loaded[name]
                notebook = api("POST", "/notebooks", {"name": f"measure_notebook {mode} {name}", "config": {"parsing": {"mode": mode}}})
                made.append(notebook["id"])
                print(f"\n{mode}, {name}: {len(golden['files'])} files", flush=True)
                took = ingest(api, notebook["id"], golden["files"], args.data, args.timeout)
                print(f"  ready in {took['wall_s']} s, {took['pages']} pages, {took['wall_s_per_page']} s/page "
                      f"(first file {took['first_ready_s']} s, {took['failed']} failed)", flush=True)
                said = talk(api, notebook["id"], golden, conversations, took["ids"])
                print(f"  first messages {said['first_message_s']}\n  follow-ups     {said['follow_up_s']}\n  accuracy "
                      f"{said['accuracy']}, abstains {said['abstains']}, conversations {said['conversations_right']}, "
                      f"{said['failed_replies']} failed replies", flush=True)
                report["runs"].append({"mode": mode, "set": name, "ingest": took, "chat": said})
    finally:
        if not args.keep:
            for notebook_id in made:
                try:
                    api("DELETE", f"/notebooks/{notebook_id}")
                except (ApiError, OSError) as e:
                    print(f"NOT deleted: {notebook_id} ({e})", file=sys.stderr)
            print(f"\n{len(made)} notebook(s) deleted", flush=True)
        if args.json:
            args.json.write_text(json.dumps(report, indent=1))
    server.wait_down()
    report["model_server_s"] = {k: round(v) for k, v in server.seconds.items()}
    up = sum(v for k, v in server.seconds.items() if k not in ("down", "unmanaged"))
    print(f"model server: {report['model_server_s']} seconds by state, {up / 3600:.2f} h not down")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
