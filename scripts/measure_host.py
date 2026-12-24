#!/usr/bin/env python3
"""M1's "memory and speed measured on the intended worker" (SPEC §4), run on the worker host itself.

From the repo root, with the stack up (`docker compose up -d`) and LEXER_STUDIO_API_KEY in .env:

  python3 scripts/measure_host.py [--threads N]

Every container's memory is sampled with `docker stats` through four phases:
  idle   the stack at rest
  bench  tools/bench.py --device cpu in a one-off worker container: s/page and peak RSS per fixture
  e2e    the same fixtures uploaded through the API and parsed by the worker, as users' uploads are
  api    200 reads of one parse result: latency p50/p95 (SPEC §9: p95 < 200 ms)
CPU steal is read from /proc/stat per phase: the VPS's vCPUs are shared, so a run with high steal is not
representative. Writes reports/host-<UTC time>/: host.txt, stats.tsv, bench.json, jobs.json, summary.md.
Standard library only, so it runs with the host's python3.
"""

import argparse
import importlib.util
import json
import os
import platform
import re
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "backend" / "tests" / "fixtures" / "generated"
API = "http://127.0.0.1:8000/v1"
UNITS = {"B": 1, "kB": 1e3, "KiB": 2**10, "MB": 1e6, "MiB": 2**20, "GB": 1e9, "GiB": 2**30}
TARGETS = {"digital": 2.0, "scanned": 5.0}  # SPEC §9, median s/page on a CPU-only worker


def bench_types() -> dict[str, list[str]]:
    spec = importlib.util.spec_from_file_location("bench", ROOT / "backend" / "tools" / "bench.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)  # top-level imports are standard library only
    return bench.TYPES


def api_key() -> str:
    if key := os.environ.get("LEXER_STUDIO_API_KEY"):
        return key
    env = ROOT / ".env"
    for line in env.read_text().splitlines() if env.exists() else []:
        if line.startswith("LEXER_STUDIO_API_KEY=") and line.split("=", 1)[1].strip():
            return line.split("=", 1)[1].strip()
    raise SystemExit("LEXER_STUDIO_API_KEY is not set (environment or .env): see docs/deploy.md.")


def cpu_times() -> tuple[int, int]:
    """(total, steal) jiffies since boot; (0, 0) off Linux."""
    try:
        fields = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    except OSError:
        return 0, 0
    return sum(fields[:8]), fields[7]


def host_info() -> dict:
    info = {"platform": platform.platform(), "vcpus": os.cpu_count()}
    try:
        info["cpu"] = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text()).group(1)
        info["mem_total_mb"] = int(re.search(r"MemTotal:\s*(\d+)", Path("/proc/meminfo").read_text()).group(1)) // 1024
    except (OSError, AttributeError):
        info["cpu"] = platform.processor()
    return info


def to_mb(text: str) -> float:
    m = re.match(r"([\d.]+)\s*([A-Za-z]+)", text.strip())
    return round(float(m.group(1)) * UNITS[m.group(2)] / 2**20, 1)


def service(name: str) -> str:
    """docintel-worker-1 -> worker; the one-off bench container (docintel-worker-run-<id>) -> bench."""
    if re.search(r"-run-[0-9a-f]+$", name):
        return "bench"
    return re.sub(r"^docintel-|-\d+$", "", name)


class Sampler(threading.Thread):
    def __init__(self, path: Path):
        super().__init__(daemon=True)
        self.phase, self.rows, self.done, self.path = "idle", [], threading.Event(), path

    def run(self) -> None:
        with self.path.open("w") as f:
            f.write("t\tphase\tservice\tmem_mb\tcpu_pct\n")
            while not self.done.is_set():
                out = subprocess.run(
                    ["docker", "stats", "--no-stream", "--format", "{{.Name}}\t{{.MemUsage}}\t{{.CPUPerc}}"],
                    capture_output=True, text=True, check=False,
                ).stdout
                t = round(time.time(), 1)
                for line in out.splitlines():
                    name, mem, cpu = line.split("\t")
                    if not name.startswith("docintel-"):
                        continue
                    row = (t, self.phase, service(name), to_mb(mem.split("/")[0]), float(cpu.rstrip("%") or 0))
                    self.rows.append(row)
                    f.write("\t".join(map(str, row)) + "\n")
                f.flush()


def request(method: str, path: str, key: str, body: bytes | None = None, ctype: str | None = None) -> dict:
    headers = {"Authorization": f"Bearer {key}", **({"Content-Type": ctype} if ctype else {})}
    req = urllib.request.Request(f"{API}{path}", data=body, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as res:
        return json.loads(res.read())


def upload(path: Path, key: str) -> dict:
    boundary = uuid.uuid4().hex
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    return request("POST", "/documents", key, body, f"multipart/form-data; boundary={boundary}")


def phase(sampler: Sampler, name: str, steal: dict) -> None:
    """Close the current phase's steal reading and start `name`."""
    total, stolen = cpu_times()
    if sampler.phase in steal:
        t0, s0 = steal[sampler.phase]
        steal[sampler.phase] = round(100 * (stolen - s0) / max(total - t0, 1), 1)
    sampler.phase = name
    steal[name] = (total, stolen)


def run_bench(threads: int) -> dict:
    cmd = ["docker", "compose", "run", "--rm", "--no-deps", "worker", "sh", "-c",
           f"python tools/bench.py --device cpu --threads {threads} --json /tmp/bench.json >&2 && cat /tmp/bench.json"]
    out = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True)
    return json.loads(out.stdout)


def run_e2e(types: dict[str, list[str]], key: str, deadline_s: float = 3600) -> list[dict]:
    uploads = [(kind, f, upload(FIXTURES / f, key)) for kind, files in types.items() for f in files]
    pending = {u["job"]["id"]: (kind, f) for kind, f, u in uploads}
    jobs, start = [], time.time()
    while pending and time.time() - start < deadline_s:
        time.sleep(2)
        for job_id, (kind, f) in list(pending.items()):
            job = request("GET", f"/jobs/{job_id}", key)
            if job["status"] not in ("queued", "running"):
                jobs.append({"type": kind, "file": f, **job})
                del pending[job_id]
    jobs += [{"type": kind, "file": f, "id": job_id, "status": "unfinished"} for job_id, (kind, f) in pending.items()]
    return jobs


def run_api(doc_id: str, key: str, n: int = 200) -> dict:
    times = []
    for _ in range(n):
        start = time.perf_counter()
        request("GET", f"/documents/{doc_id}/parse", key)
        times.append((time.perf_counter() - start) * 1000)
    q = statistics.quantiles(times, n=20)
    return {"reads": n, "p50_ms": round(statistics.median(times), 1), "p95_ms": round(q[18], 1)}


def peaks(rows: list[tuple]) -> dict[str, dict]:
    """Per phase: each service's peak MB, and the peak of their sum at one sampling instant."""
    out: dict[str, dict] = {}
    for t, ph, svc, mb, _ in rows:
        p = out.setdefault(ph, {"services": {}, "totals": {}})
        p["services"][svc] = max(p["services"].get(svc, 0), mb)
        p["totals"][t] = p["totals"].get(t, 0) + mb
    return {ph: {"services": p["services"], "total_mb": round(max(p["totals"].values()), 1)} for ph, p in out.items()}


def summary(host: dict, mem: dict, steal: dict, bench: dict, jobs: list[dict], api: dict | None) -> str:
    lines = [f"# Worker host measurement, {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC", "",
             f"- Host: {host.get('cpu')}, {host['vcpus']} vCPU, {host.get('mem_total_mb', '?')} MB RAM ({host['platform']})",
             f"- CPU steal per phase (%): {', '.join(f'{k} {v}' for k, v in steal.items())}", "",
             "## Memory (peak MB per service; total = peak of the sum at one instant)", ""]
    services = sorted({s for p in mem.values() for s in p["services"]})
    lines += ["| Phase | " + " | ".join(services) + " | total |", "|---" * (len(services) + 2) + "|"]
    for ph, p in mem.items():
        lines.append(f"| {ph} | " + " | ".join(str(p["services"].get(s, "")) for s in services) + f" | {p['total_mb']} |")
    if "mem_total_mb" in host:
        worst = max(p["total_mb"] for p in mem.values())
        lines += ["", f"Headroom at the worst instant: {host['mem_total_mb'] - worst:.0f} MB of {host['mem_total_mb']} MB."]

    lines += ["", "## Speed: tools/bench.py --device cpu (models warm)", "",
              "| Type | File | Pages | s/page | Peak RSS MB |", "|---|---|---|---|---|"]
    by_type: dict[str, list[float]] = {}
    for r in bench["results"]:
        lines.append(f"| {r['type']} | {r['file']} | {r['pages']} | {r['seconds_per_page']} | {r['peak_rss_mb']} |")
        by_type.setdefault(r["type"], []).append(r["seconds_per_page"])
    lines += [""] + [f"- Median {t} s/page: {statistics.median(by_type[t]):.2f} (target ≤ {target})"
                     for t, target in TARGETS.items() if t in by_type]

    lines += ["", "## Speed: uploads parsed by the worker (end to end)", "",
              "| Type | File | Status | Pages | s/page | Converter peak MB |", "|---|---|---|---|---|---|"]
    for j in jobs:
        s = j.get("stats") or {}
        lines.append(f"| {j['type']} | {j['file']} | {j['status']} | {s.get('pages', '')} | "
                     f"{s.get('seconds_per_page', '')} | {s.get('converter_peak_rss_mb', '')} |")
    if api:
        lines += ["", f"## API reads: p50 {api['p50_ms']} ms, p95 {api['p95_ms']} ms over {api['reads']} (target p95 < 200 ms)"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=os.cpu_count(), help="converter threads (default: vCPUs)")
    parser.add_argument("--idle-s", type=float, default=30)
    args = parser.parse_args()

    key, types, host = api_key(), bench_types(), host_info()
    request("GET", "/me", key)  # fail early on a down API or a wrong key
    out = ROOT / "reports" / f"host-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True)
    (out / "host.txt").write_text(json.dumps(host, indent=2) + "\n")
    print(f"host: {host}\nwriting {out}")

    sampler, steal = Sampler(out / "stats.tsv"), {}
    phase(sampler, "idle", steal)
    sampler.start()
    time.sleep(args.idle_s)

    phase(sampler, "bench", steal)
    print("bench: tools/bench.py in a one-off worker container ...")
    bench = run_bench(args.threads)
    (out / "bench.json").write_text(json.dumps(bench, indent=2))

    phase(sampler, "e2e", steal)
    print("e2e: uploading the fixtures and waiting for the worker ...")
    jobs = run_e2e(types, key)
    (out / "jobs.json").write_text(json.dumps(jobs, indent=2, default=str))

    phase(sampler, "api", steal)
    done = next((j for j in jobs if j["status"] in ("succeeded", "partial")), None)
    api = run_api(done["document_id"], key) if done else None

    phase(sampler, "end", steal)
    steal.pop("end")
    sampler.done.set()
    sampler.join()
    report = summary(host, peaks([r for r in sampler.rows if r[1] != "end"]), steal, bench, jobs, api)
    (out / "summary.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
