"""One document's chunks shared with helper containers (docs/parse-plan.md, Phase 4).

The GPU service's container that takes a large document asks for helper containers, each with converter processes
of its own, and deals the chunks out: to its own processes while one is free, and to a helper's process when that
helper asks for one. Nobody waits for a helper: a chunk goes to whoever is free first, so a helper that starts late,
or never, just takes fewer. Once no chunk is waiting, a free process here also converts a copy of the chunk a helper
has had longest, and the first result counts: the last chunks don't wait on a slow helper. A chunk a helper gives up
on, or that is not back within its guard and MARGIN_S, goes back to the front of the line, and that helper gets no
more.

This module only deals. The platform's function (lexer_studio/gpu/parse_app.py) starts the helpers and carries the messages, the PDF
and the results, so the parser's own processes never talk to the platform. Messages out, through `send`:

    {"helpers": n}                    start n helpers
    {"share": path}                   the document's PDF, for the helpers to fetch
    {"chunk": {...}, "to": h}         a chunk for helper h: k, first, last, full_page_ocr, timeout_s
    {"done": True}                    stop the helpers

and in, through on_message: {"want": h} (a process of helper h is free), {"result": k, "h": h, "data": pickle} (the
chunk converted: on_message also counts that process free again), {"failed": k, "h": h}, {"lost": h}.

On a helper's side, serve_chunk converts one chunk that came this way.
"""

import itertools
import pickle
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, replace
from pathlib import Path

from lexer_studio.config import settings
from lexer_studio.parse.pool import ChunkPool

MARGIN_S = 60.0  # beyond a chunk's guard: the transfers both ways, and a helper's queue
# This container alone, four processes on an A10: seconds per page to prepare and convert a page with native text,
# and one without (full-page OCR); from the 10-K and its image-only copy (docs/parse-plan.md, Phase 4).
S_PER_PAGE_TEXT, S_PER_PAGE_SCAN = 0.11, 0.42
WORTH_S = 45.0  # below this, helpers come too late to take a chunk: a new container starts in 15-35 s


def helpers_for(pages: int, scanned: float, processes: int, available: int) -> int:
    """Helpers worth asking for, for `pages` of which a share `scanned` have no native text: none if this container
    alone would be done within WORTH_S; else one per round of chunks beyond the first that its processes would take
    alone, up to `available`."""
    if pages * (scanned * S_PER_PAGE_SCAN + (1 - scanned) * S_PER_PAGE_TEXT) < WORTH_S:
        return 0
    rounds = -(-pages // (processes * settings.chunk_pages))
    return max(0, min(available, rounds - 1))


@dataclass
class _Chunk:
    k: int
    pdf_path: Path
    first: int | None
    last: int | None
    full_page_ocr: bool
    timeout_s: float
    remaining_s: float
    future: Future


class FanOut:
    """A ChunkPool's submit() for one document, dealing its chunks between `pool` and helpers. Every chunk is of the
    document's PDF, shared with the helpers when the first one comes."""

    def __init__(self, pool: ChunkPool, send: Callable[[dict], None], helpers: int):
        self._pool, self._send = pool, send
        self._lock = threading.RLock()  # a pool's callback may run in submit()
        self._free = pool.processes  # this container's processes not converting one of these chunks
        self._line: deque[_Chunk] = deque()
        self._wants: deque[int] = deque()  # one entry per free helper process
        self._out: dict[int, tuple[int, float, _Chunk, float]] = {}  # k -> helper, give up at, chunk, dealt at
        self._lost: set[int] = set()
        self._copied: set[int] = set()  # chunks out at a helper that a process here converts too
        self._copy_failed: set[int] = set()
        self._shared = False
        self._ks = itertools.count()
        self._closed = threading.Event()
        self.helped = 0  # chunks the helpers converted
        self.trips: list[tuple[float, float, float]] = []  # per chunk helped: dealt to back (s), converting (s), MB
        send({"helpers": helpers})
        threading.Thread(target=self._watch, daemon=True).start()

    def submit(
        self, pdf_path: Path, first: int | None, last: int | None, full_page_ocr: bool, timeout_s: float,
        remaining_s: float,
    ) -> Future:
        with self._lock:
            if not self._shared:
                self._shared = True
                self._send({"share": str(pdf_path)})
            chunk = _Chunk(next(self._ks), pdf_path, first, last, full_page_ocr, timeout_s, remaining_s, Future())
            self._line.append(chunk)
            self._deal()
        return chunk.future

    def prepare(self, pdf_path: Path, pages: list[int]) -> Future:
        """Pages are prepared here: helpers start only when the chunks are dealt."""
        return self._pool.prepare(pdf_path, pages)

    def on_message(self, message: dict) -> None:
        if "want" in message:
            with self._lock:
                if message["want"] not in self._lost:
                    self._wants.append(message["want"])
                    self._deal()
        elif "result" in message:
            with self._lock:
                out = self._out.pop(message["result"], None)  # None: given up on already
                if message["h"] not in self._lost:
                    self._wants.append(message["h"])
                    self._deal()
            if out is not None and not out[2].future.done():
                self.helped += 1
                result = pickle.loads(message["data"])
                self.trips.append((time.monotonic() - out[3], result[2], len(message["data"]) / 1e6))
                out[2].future.set_result(result)
        elif "failed" in message:
            self._give_up(message["h"])
        elif "lost" in message:
            self._give_up(message["lost"])

    def close(self) -> None:
        self._closed.set()
        self._send({"done": True})

    def _deal(self) -> None:
        """Waiting chunks to free processes, this container's first; then copies of chunks out at helpers to
        processes here still free. Under the lock."""
        while self._line and self._free:
            self._here(self._line.popleft())
        while self._line and self._wants:
            chunk, h = self._line.popleft(), self._wants.popleft()
            self._out[chunk.k] = (h, time.monotonic() + chunk.timeout_s + MARGIN_S, chunk, time.monotonic())
            self._send({"chunk": {"k": chunk.k, "first": chunk.first, "last": chunk.last,
                                  "full_page_ocr": chunk.full_page_ocr, "timeout_s": chunk.timeout_s,
                                  "remaining_s": chunk.remaining_s}, "to": h})
        while self._free and not self._line:
            k = next((k for k in self._out if k not in self._copied), None)  # dealt longest ago first
            if k is None:
                break
            self._copied.add(k)
            self._here(self._out[k][2])

    def _here(self, chunk: _Chunk) -> None:
        self._free -= 1
        here = self._pool.submit(chunk.pdf_path, chunk.first, chunk.last, chunk.full_page_ocr, chunk.timeout_s,
                                 chunk.remaining_s)
        here.add_done_callback(lambda f: self._done_here(chunk, f))

    def _done_here(self, chunk: _Chunk, here: Future) -> None:
        failed = here.exception()
        with self._lock:
            self._free += 1
            if failed is None:
                self._out.pop(chunk.k, None)  # a copy came first: the helper's result will be dropped
                if not chunk.future.done():
                    chunk.future.set_result(here.result())
            elif chunk.k in self._out:
                self._copy_failed.add(chunk.k)  # the chunk is still the helper's
            elif not chunk.future.done():
                chunk.future.set_exception(failed)
            self._deal()

    def _give_up(self, h: int) -> None:
        """Helper h gets no more chunks; the ones it has go back to the front of the line, under new numbers (a late
        result for an old one is dropped)."""
        with self._lock:
            self._lost.add(h)
            self._wants = deque(w for w in self._wants if w != h)
            for k, (helper, _, chunk, _) in sorted(self._out.items(), reverse=True):
                if helper == h:
                    del self._out[k]
                    if k not in self._copied or k in self._copy_failed:  # else a process here has it already
                        self._line.appendleft(replace(chunk, k=next(self._ks)))
            self._deal()

    def _watch(self) -> None:
        while not self._closed.wait(1.0):
            now = time.monotonic()
            with self._lock:
                late = {h for h, until, _, _ in self._out.values() if now > until}
            for h in late:
                self._give_up(h)


def serve_chunk(pool: ChunkPool, pdf_path: Path, chunk: dict, send: Callable[[dict], None]) -> None:
    """On a helper: convert a chunk dealt by FanOut, then send {"result": k, "data"} (the pickled conversion, as the
    pool gives it) or {"failed": k}. Returns at once."""

    def done(f: Future) -> None:
        if f.exception() is not None:
            send({"failed": chunk["k"]})
        else:
            send({"result": chunk["k"], "data": pickle.dumps(f.result())})

    pool.submit(pdf_path, chunk["first"], chunk["last"], chunk["full_page_ocr"], chunk["timeout_s"],
                chunk["remaining_s"]).add_done_callback(done)
