"""Clients for the VLM parse pipeline's tests: one that answers from the recorded replies, and the base the failing
ones build on."""

import json
from pathlib import Path

import pytest

from tests.vlmparse_data import FIXTURES, RECORDED


class FakeClient:
    """What the pipeline needs of a client (vlmparse.client.VlmClient)."""

    waited_s = 0.0

    def read_page(self, png: bytes, size: tuple[int, int], *, page: int = 0, timeout_s: float | None = None) -> dict:
        raise NotImplementedError

    def close(self) -> None:
        pass


class RecordedClient(FakeClient):
    """Answers page n of the document `stem` with the reply recorded for it (tests/fixtures/vlm_recorded), and fails a
    page it has no record for, as a server that cannot read it would."""

    def __init__(self, model: str, stem: str):
        self.model, self.stem = model, stem
        self.asked: list[int] = []

    def read_page(self, png: bytes, size: tuple[int, int], *, page: int = 0, timeout_s: float | None = None) -> dict:
        self.asked.append(page)
        path = RECORDED / self.model / f"{self.stem}_p{page}.json"
        if not path.exists():
            raise FileNotFoundError(f"no recorded reply for {self.stem} page {page}")
        return json.loads(path.read_text())


def pdf_path(stem: str) -> Path:
    for folder in (FIXTURES / "generated" / "extract", FIXTURES / "generated"):
        if (folder / f"{stem}.pdf").exists():
            return folder / f"{stem}.pdf"
    raise FileNotFoundError(stem)


def parse_vlm(stem: str, workdir: Path, client, *, deadline_for=None, mode: str = "vision"):
    """parse_document on a generated PDF in parse `mode` and with `client` as the VLM client (a client, or the
    function that makes one)."""
    from lexer_studio.config import settings
    from lexer_studio.parse.ingest import sniff
    from lexer_studio.parse.pipeline import parse_document
    from lexer_studio.vlmparse import client as vlm_client

    data = pdf_path(stem).read_bytes()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(vlm_client, "from_settings", client if callable(client) else lambda: client)
        return parse_document(
            data, sniff(data), workdir, document_id="doc_test", job_id="job_test", deadline_for=deadline_for,
            mode=mode,
        )
