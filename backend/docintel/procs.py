"""Identifying the processes that write a document's artifacts, so deletion can tell when they are gone."""

import os
import socket
import subprocess
import time

HOST = socket.gethostname()


def process_started_at(pid: int) -> float | None:
    """When process `pid` started (epoch seconds), or None if it does not exist. Pids are reused, so a
    writer is identified by pid and start time."""
    out = subprocess.run(
        ["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"}
    )
    text = out.stdout.strip()
    if out.returncode != 0 or not text:
        return None
    return time.mktime(time.strptime(text, "%a %b %d %H:%M:%S %Y"))


def writer_alive(host: str | None, pid: int, started: float | None) -> bool:
    """Whether a recorded writer may still be running. Only a process on this host can be checked; any other
    counts as alive until it confirms it stopped."""
    if host != HOST:
        return True
    now_started = process_started_at(pid)
    return now_started is not None and (started is None or abs(now_started - started) < 2)
