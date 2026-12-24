"""The document VLM client (vlmparse/client.py) against a stub server: the records it writes, the prompt fetched once,
and what it does while the server starts, is down, or refuses."""

import base64
import json

import httpx
import pytest

from lexer_studio.config import settings
from lexer_studio.gpu import vlmparse_app
from lexer_studio.gpu.models import ModelServerTimeout, ModelServerUnavailable
from lexer_studio.vlmparse import client as vlm_client
from lexer_studio.vlmparse import image
from lexer_studio.vlmparse.client import OVIS, PADDLE, ServerDown, VlmClient
from tests.vlmparse_data import record

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==")
SIZE = (1700, 2200)


class Server:
    """A stub of the dev app: prompts, chat completions and layout, answering from `chat` and `layout`."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.refuse = 0  # answer 503 this many times first
        self.status: int | None = None  # answer every request with this status
        self.chat = lambda body: "[]"
        self.layout = {"results": [{"res": {"boxes": [
            {"label": "text", "score": 0.9, "coordinate": [0, 0, 1, 1], "order": 1},
            {"label": "image", "score": 0.9, "coordinate": [0, 0, 1, 1], "order": 2},
            {"label": "table", "score": 0.9, "coordinate": [0, 0, 1, 1], "order": None},
        ]}}]}

    def count(self, path: str) -> int:
        return sum(r.url.path == path for r in self.requests)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.refuse > 0:
            self.refuse -= 1
            return httpx.Response(503)
        if self.status is not None:
            return httpx.Response(self.status)
        if request.url.path.startswith("/prompts/"):
            return httpx.Response(200, content="Read the page.".encode())
        if request.url.path == "/layout":
            return httpx.Response(200, json=self.layout)
        body = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": self.chat(body)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        })


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(vlm_client, "POLL_S", 0)
    monkeypatch.setattr(vlm_client, "_prompts", {})
    return Server()


def make(server: Server, model: str = OVIS, **kw) -> VlmClient:
    return VlmClient("http://vlm.test", model, transport=httpx.MockTransport(server.handler), **kw)


def test_the_revisions_are_the_ones_the_dev_app_runs():
    assert vlm_client.REVISIONS == {OVIS: vlmparse_app.OVIS[1], PADDLE: vlmparse_app.PADDLE_VL[1]}
    assert vlm_client.LAYOUT_MODEL["revision"] == vlmparse_app.PADDLE_LAYOUT[1]
    assert (vlmparse_app.OVIS_NAME, vlmparse_app.PADDLE_VL_NAME) == (OVIS, PADDLE)


def test_the_defaults_keep_todays_parser():
    assert (settings.vlm_parser_model, settings.vlm_parser_url) == ("ovisocr3", "")


def test_without_a_server_url_there_is_no_client(monkeypatch):
    monkeypatch.setattr(settings, "vlm_parser_url", "")
    with pytest.raises(ModelServerUnavailable):
        vlm_client.from_settings()


def test_the_client_comes_from_the_settings(monkeypatch):
    monkeypatch.setattr(settings, "vlm_parser_url", "http://vlm.test/")
    monkeypatch.setattr(settings, "vlm_parser_model", "paddleocr-vl")
    monkeypatch.setattr(settings, "vlm_parser_page_timeout_s", 7.0)
    made = vlm_client.from_settings()
    assert (made.url, made.model, made.timeout_s) == ("http://vlm.test", PADDLE, 7.0)


def test_ovis_reads_a_page_with_the_servers_prompt_and_writes_the_capture_record(server):
    server.chat = lambda body: "[reply]"
    made = make(server, timeout_s=5)
    first = made.read_page(PNG, SIZE)
    second = made.read_page(PNG, SIZE)

    assert server.count("/prompts/document_structured.txt") == 1  # once per process
    body = json.loads([r for r in server.requests if r.url.path == "/v1/chat/completions"][0].content)
    assert (body["model"], body["temperature"], body["max_tokens"]) == (OVIS, 0, vlm_client.OVIS_MAX_TOKENS)
    parts = body["messages"][0]["content"]
    assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,") and parts[1]["text"] == "Read the page."
    assert first["raw"] == second["raw"] == "[reply]" and first["finish_reason"] == "stop"
    assert first["tokens"] == {"prompt": 7, "completion": 3} and first["image"] == {"width": 1700, "height": 2200, "dpi": image.DPI}
    # the record has the keys of a recorded one
    assert set(first) == set(record(OVIS, "invoice_classic_s1", 1))


def test_ovis_can_ask_for_the_word_spotting_prompt(server):
    made = make(server)
    found = made.ovis_record(PNG, SIZE, "word_spotting")
    assert found["prompt_name"] == "word_spotting" and server.count("/prompts/word_spotting.txt") == 1


def test_paddle_reads_the_layout_then_each_crop_that_carries_text(server):
    seen: list[str] = []
    server.chat = lambda body: seen.append(body["messages"][0]["content"][1]["text"]) or "text"
    found = make(server, PADDLE).read_page(PNG, SIZE)

    assert sorted(seen) == ["OCR:", "Table Recognition:"]  # the image box has nothing to read
    assert [(c["box_index"], c["label"]) for c in found["crops"]] == [(0, "text"), (2, "table")]
    assert found["layout"] == server.layout and found["prompt_name"] == "layout+crops"
    assert found["layout_model"] == vlm_client.LAYOUT_MODEL
    assert set(found) == set(record(PADDLE, "invoice_classic_s1", 1))


def test_a_starting_server_is_waited_for(server):
    server.refuse = 3
    made = make(server)
    assert made.read_page(PNG, SIZE)["raw"] == "[]"
    assert server.count("/prompts/document_structured.txt") == 4 and made.waited_s > 0


def test_a_server_that_stays_down_is_given_up_on_for_every_page(server):
    server.refuse = 10**6
    made = make(server, wait_s=0)
    with pytest.raises(ServerDown):
        made.read_page(PNG, SIZE)
    asked = len(server.requests)
    with pytest.raises(ServerDown):
        made.read_page(PNG, SIZE)
    assert len(server.requests) == asked  # no more calls


@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_wrong_key_or_url_is_not_waited_for(server, status):
    server.status = status
    with pytest.raises(ServerDown):
        make(server, wait_s=3600).read_page(PNG, SIZE)
    assert len(server.requests) == 1


def test_a_server_error_or_a_refusal_fails_that_page_only(server):
    server.status = 500
    made = make(server)
    with pytest.raises(ModelServerUnavailable) as unavailable:
        made.read_page(PNG, SIZE)
    assert not isinstance(unavailable.value, ServerDown)
    server.status = 400
    server.requests.clear()
    with pytest.raises(httpx.HTTPStatusError):
        make(server).read_page(PNG, SIZE)
    server.status = None
    assert make(server).read_page(PNG, SIZE)["raw"] == "[]"


def test_no_answer_in_time_is_a_timeout(server):
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    made = VlmClient("http://vlm.test", OVIS, transport=httpx.MockTransport(slow), timeout_s=1)
    with pytest.raises(ModelServerTimeout):
        made.read_page(PNG, SIZE)


def test_a_page_with_no_time_left_is_not_sent(server):
    made = make(server)
    with pytest.raises(ModelServerTimeout):
        made.read_page(PNG, SIZE, timeout_s=0)
    assert server.requests == []


def test_a_connection_that_cannot_open_counts_as_a_server_that_is_starting(server):
    calls = []

    def refuse_then_answer(request):
        calls.append(request)
        if len(calls) < 3:
            raise httpx.ConnectError("refused", request=request)
        return server.handler(request)

    made = VlmClient("http://vlm.test", OVIS, transport=httpx.MockTransport(refuse_then_answer))
    assert made.read_page(PNG, SIZE)["raw"] == "[]"


def test_an_unknown_model_is_refused():
    with pytest.raises(ValueError):
        VlmClient("http://vlm.test", "other")
