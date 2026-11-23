"""A document's chunks shared with helper containers (fanout.py): who gets which chunk, what happens when a helper is
slow or gone, and a parse whose chunks partly come back from a helper."""

import pickle
import time
from concurrent.futures import Future
from pathlib import Path

from docintel.config import settings
from docintel.parse import fanout
from docintel.parse.fanout import FanOut, helpers_for, serve_chunk
from docintel.parse.pipeline import parse_document
from docintel.parse.pool import ChunkPool
from tests.fixtures.make_fixtures import OUT
from tests.test_chunks import _read

PDF = Path("/work/normalized.pdf")


class _Pool:
    """ChunkPool.submit without processes: each chunk's future resolves when the test says."""

    def __init__(self, processes: int):
        self.processes = processes
        self.calls: list[tuple[str, int, int]] = []
        self.futures: list[Future] = []

    def submit(self, pdf_path, first, last, full_page_ocr, timeout_s) -> Future:
        self.calls.append((str(pdf_path), first, last))
        self.futures.append(Future())
        return self.futures[-1]


def _result(name: str) -> tuple:
    return (name, {}, 1.0)


def test_helpers_are_asked_for_only_when_this_container_alone_would_take_long(monkeypatch):
    monkeypatch.setattr(settings, "chunk_pages", 16)
    # pages with native text: a 245-page 10-K is done here before a helper could start
    assert [helpers_for(pages, 0.0, 4, 3) for pages in (64, 245, 409, 410, 1000)] == [0, 0, 0, 3, 3]
    # image-only pages: one helper per round of chunks beyond the first, up to those available
    assert [helpers_for(pages, 1.0, 4, 3) for pages in (64, 107, 108, 129, 245)] == [0, 0, 1, 2, 3]
    assert helpers_for(245, 1.0, 4, 0) == 0


def test_chunks_go_to_processes_here_first_then_to_a_helper_that_asks():
    pool, sent = _Pool(2), []
    fan = FanOut(pool, sent.append, 1)
    futures = [fan.submit(PDF, p, p, False, 10.0) for p in (1, 2, 3, 4)]

    assert sent == [{"helpers": 1}, {"share": str(PDF)}]
    assert [first for _, first, _ in pool.calls] == [1, 2]
    fan.on_message({"want": 0})
    dealt = sent[-1]
    assert (dealt["to"], dealt["chunk"]["first"], dealt["chunk"]["timeout_s"]) == (0, 3, 10.0)

    fan.on_message({"result": dealt["chunk"]["k"], "h": 0, "data": pickle.dumps(_result("page 3"))})
    assert futures[2].result(timeout=1) == _result("page 3")
    assert sent[-1]["chunk"]["first"] == 4  # the helper's process is free again
    pool.futures[0].set_result(_result("page 1"))
    assert futures[0].result(timeout=1) == _result("page 1")
    fan.close()
    assert (sent[-1], fan.helped) == ({"done": True}, 1)


def test_a_lost_helpers_chunks_go_back_to_the_front_of_the_line():
    pool, sent = _Pool(1), []
    fan = FanOut(pool, sent.append, 1)
    futures = [fan.submit(PDF, p, p, False, 10.0) for p in (1, 2, 3)]
    fan.on_message({"want": 0})
    old = sent[-1]["chunk"]["k"]  # page 2

    fan.on_message({"lost": 0})
    fan.on_message({"want": 0})  # no more for it
    pool.futures[0].set_result(_result("page 1"))

    assert [first for _, first, _ in pool.calls] == [1, 2]  # page 2 before page 3
    fan.on_message({"result": old, "h": 0, "data": pickle.dumps(_result("late"))})
    assert not futures[1].done()  # the late result is dropped
    pool.futures[1].set_result(_result("page 2"))
    assert futures[1].result(timeout=1) == _result("page 2")
    assert [m["to"] for m in sent if "chunk" in m] == [0]
    fan.close()


def test_a_chunk_not_back_within_its_guard_and_margin_goes_back(monkeypatch):
    monkeypatch.setattr(fanout, "MARGIN_S", 0.0)
    pool, sent = _Pool(1), []
    fan = FanOut(pool, sent.append, 1)
    [fan.submit(PDF, p, p, False, 0.5) for p in (1, 2, 3)]
    fan.on_message({"want": 0})  # page 2 to the helper, given up on after 0.5 s

    time.sleep(2.5)  # checked every second
    pool.futures[0].set_result(_result("page 1"))

    assert [first for _, first, _ in pool.calls] == [1, 2]
    fan.close()


def test_a_free_process_here_also_converts_a_helpers_chunk_and_the_first_result_counts():
    pool, sent = _Pool(1), []
    fan = FanOut(pool, sent.append, 1)
    futures = [fan.submit(PDF, p, p, False, 10.0) for p in (1, 2)]
    fan.on_message({"want": 0})
    k = sent[-1]["chunk"]["k"]  # page 2

    pool.futures[0].set_result(_result("page 1"))  # nothing waiting: a copy of page 2 here
    assert [first for _, first, _ in pool.calls] == [1, 2]
    pool.futures[1].set_result(_result("here"))
    fan.on_message({"result": k, "h": 0, "data": pickle.dumps(_result("there"))})

    assert futures[1].result(timeout=1) == _result("here")
    assert fan.helped == 0
    fan.close()


def test_a_failed_copy_leaves_the_chunk_to_its_helper():
    pool, sent = _Pool(1), []
    fan = FanOut(pool, sent.append, 1)
    futures = [fan.submit(PDF, p, p, False, 10.0) for p in (1, 2)]
    fan.on_message({"want": 0})
    k = sent[-1]["chunk"]["k"]
    pool.futures[0].set_result(_result("page 1"))
    pool.futures[1].set_exception(RuntimeError("copy failed"))

    fan.on_message({"result": k, "h": 0, "data": pickle.dumps(_result("there"))})
    assert futures[1].result(timeout=1) == _result("there")
    fan.close()


def test_chunks_of_other_pdfs_stay_here():
    pool, sent = _Pool(1), []
    fan = FanOut(pool, sent.append, 1)
    fan.submit(PDF, 1, 1, False, 10.0)
    fan.on_message({"want": 0})
    fan.submit(Path("/work/turned.pdf"), None, None, True, 10.0)  # sideways.py's, while this one's process is busy

    assert pool.calls[-1] == ("/work/turned.pdf", None, None)
    assert not [m for m in sent if "chunk" in m]
    fan.close()


def test_a_document_parsed_with_a_helper_gives_the_same_response(tmp_path, monkeypatch):
    """The helper converts in processes of its own and sends its chunks back pickled, as across containers."""
    monkeypatch.setattr(settings, "chunk_pages", 1)  # tables.pdf's 3 pages: 3 chunks
    data = (OUT / "tables.pdf").read_bytes()
    here = parse_document(data, "application/pdf", tmp_path / "here", document_id="d", job_id="j")
    pool, helper = ChunkPool(1, warm_up=OUT / "digital.pdf"), ChunkPool(1, warm_up=OUT / "digital.pdf")
    try:
        pool.start()
        helper.start()
        fan = None

        def send(message: dict) -> None:  # the platform's part: carry messages between the two
            if "share" in message:
                fan.on_message({"want": 0})
            elif "chunk" in message:  # the helper reads its own copy of the PDF; here, the same file
                serve_chunk(helper, tmp_path / "shared" / "normalized.pdf", message["chunk"],
                            lambda m: fan.on_message({**m, "h": 0}))

        fan = FanOut(pool, send, 1)
        there = parse_document(data, "application/pdf", tmp_path / "shared", document_id="d", job_id="j", pool=fan)
        fan.close()
    finally:
        pool.close()
        helper.close()

    assert _read(there) == _read(here)
    assert fan.helped >= 1
