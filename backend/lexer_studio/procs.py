"""Identifying the processes that write a document's artifacts, so deletion can tell when they are gone."""

import fcntl
import os
import socket
import subprocess
import time
import uuid

from lexer_studio.config import settings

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


def hold_writer_lock() -> str:
    """Lock a new file under settings.writer_locks until this process exits, and return its token for the job
    to record. The kernel releases the lock only when the process has ended, however it ended (killed, out of
    memory, its container removed, a reboot), and never while it is merely stopped or paused. So a free lock
    proves the writer is gone even where its pid cannot be checked, such as from another container."""
    settings.writer_locks.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    fd = os.open(settings.writer_locks / f"{token}.lock", os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)  # the descriptor is never closed: the lock lasts as long as the process
    return token


def _lock_free(token: str) -> bool:
    """No process holds `token`'s writer lock. False if its file is not here (the writer ran on another host)."""
    try:
        fd = os.open(settings.writer_locks / f"{token}.lock", os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


def writer_alive(host: str | None, pid: int, started: float | None, lock: str | None) -> bool:
    """Whether a recorded writer may still be running. It is gone if its writer lock is free, or if it was on this
    host and no process has its pid and start time; otherwise it counts as alive until it confirms it stopped."""
    if lock is not None and _lock_free(lock):
        return False
    if host != HOST:
        return True
    now_started = process_started_at(pid)
    return now_started is not None and (started is None or abs(now_started - started) < 2)
