import json

import httpx
import pytest

from lexer_studio.gpu import models
from lexer_studio.config import settings
from lexer_studio.gpu.models import ModelServerUnavailable
from tests.conftest import encode_vector


def test_embed_batches_keeps_order_and_counts_tokens(model_server):
    texts = [f"passage number {i}" for i in range(130)]
    out = models.embed(texts)

    assert len(model_server.requests) == 3  # batches of 64
    assert [len(json.loads(r.content)["input"]) for r in model_server.requests] == [64, 64, 2]
    first = model_server.requests[0]
    assert (first.url.host, first.url.path) == ("embedding.test", "/v1/embeddings")
    assert json.loads(first.content)["model"] == settings.embedding_model
    assert json.loads(first.content)["input"][0] == "passage number 0"  # passages go as they are
    assert len(out.vectors) == 130 and all(len(v) == 1024 for v in out.vectors)
    assert out.vectors[5] == models.embed(["passage number 5"]).vectors[0]  # server answered in reverse order
    assert out.tokens == 130 * 3


def test_queries_carry_the_instruction_and_the_api_key(model_server, monkeypatch):
    monkeypatch.setattr(settings, "model_api_key", "secret")
    models.embed(["where is the depot"], query=True)

    request = model_server.requests[0]
    assert json.loads(request.content)["input"] == [f"Instruct: {models.INSTRUCTION}\nQuery:where is the depot"]
    assert request.headers["authorization"] == "Bearer secret"


def test_no_api_key_sends_no_auth_header(model_server):
    models.embed(["x"])
    assert "authorization" not in model_server.requests[0].headers


def test_rerank_sends_the_instruction_and_returns_scores_in_input_order(model_server):
    docs = ["sorter layout", "perth depot manager Alice", "depot"]
    scores = models.rerank("perth depot manager", docs)

    request = model_server.requests[0]
    body = json.loads(request.content)
    assert (request.url.host, request.url.path) == ("reranker.test", "/v1/rerank")
    assert body == {
        "model": settings.reranker_model, "query": "perth depot manager", "documents": docs,
        "instruction": models.INSTRUCTION,
    }
    assert scores == [0.0, 1.0, pytest.approx(1 / 3)]
    assert models.rerank("q", []) == []


def _serve(monkeypatch, handler):
    monkeypatch.setattr(settings, "embedding_url", "http://embedding.test")
    monkeypatch.setattr(models, "transport", httpx.MockTransport(handler))


def _raise(exc):
    def handler(request):
        raise exc("boom", request=request)

    return handler


@pytest.mark.parametrize(
    "handler",
    [
        _raise(httpx.ConnectError),
        _raise(httpx.ReadTimeout),
        _raise(httpx.RemoteProtocolError),  # also on the retry
        lambda request: httpx.Response(500),
        lambda request: httpx.Response(503),
        lambda request: httpx.Response(401),
        lambda request: httpx.Response(200, json={"data": [{"index": 0, "embedding": encode_vector([0.1] * 768)}]}),
        lambda request: httpx.Response(200, json={"data": []}),
    ],
    ids=["connect", "timeout", "disconnected", "500", "503", "401", "dimensions", "missing"],
)
def test_server_failures_are_unavailable(monkeypatch, handler):
    _serve(monkeypatch, handler)
    with pytest.raises(ModelServerUnavailable):
        models.embed(["x"])


def test_a_connection_the_server_closed_as_it_was_reused_is_retried_once(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.", request=request)
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": encode_vector([0.0] * 1024)}]})

    _serve(monkeypatch, handler)
    assert len(models.embed(["x"], query=True).vectors) == 1
    assert len(calls) == 2 and calls[0].content == calls[1].content


def test_not_configured_is_unavailable(monkeypatch):
    monkeypatch.setattr(settings, "embedding_url", "")
    monkeypatch.setattr(settings, "reranker_url", "")
    with pytest.raises(ModelServerUnavailable):
        models.embed(["x"])
    with pytest.raises(ModelServerUnavailable):
        models.rerank("q", ["d"])


def test_a_bad_request_is_our_bug_not_an_outage(monkeypatch):
    _serve(monkeypatch, lambda request: httpx.Response(400, json={"error": "input too long"}))
    with pytest.raises(httpx.HTTPStatusError):
        models.embed(["x"])


def test_timeouts_differ_for_search_and_indexing(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": encode_vector([0.0] * 1024)}]})

    _serve(monkeypatch, handler)
    models.embed(["x"], query=True)
    models.embed(["x"])
    assert [t["read"] for t in seen] == [settings.search_timeout_s, settings.index_timeout_s]
    assert seen[0]["connect"] == 3.0


def test_models_check_passes_against_a_server_that_ranks_and_reads_sensibly(model_server):
    lines = models.check()
    assert len(lines) == 3 and "1024 dimensions" in lines[0] and models.CHECK_WORD in lines[2]
    image = json.loads(model_server.requests[-1].content)["messages"][0]["content"][0]["image_url"]["url"]
    assert image.startswith("data:image/png;base64,")


def test_models_check_without_a_vlm_checks_search_only(model_server, monkeypatch):
    monkeypatch.setattr(settings, "vlm_url", "")
    assert len(models.check()) == 2
    assert not any(r.url.path == "/v1/chat/completions" for r in model_server.requests)


def test_models_check_fails_when_the_vlm_misreads(model_server):
    model_server.reply = lambda body: "HARDWARE"
    with pytest.raises(AssertionError, match="VLM"):
        models.check()


def test_models_check_fails_when_the_reranker_ranks_backwards(model_server, monkeypatch):
    monkeypatch.setattr(models, "rerank", lambda query, docs: [0.1, 0.9])
    with pytest.raises(AssertionError, match="reranker"):
        models.check()


def _chat_body(model_server) -> dict:
    (request,) = [r for r in model_server.requests if r.url.path == "/v1/chat/completions"]
    assert request.url.host == "vlm.test"
    return json.loads(request.content)


def test_chat_sends_an_image_and_the_prompt_with_thinking_off(model_server):
    model_server.reply = lambda body: "Pallet stack"
    reply = models.chat(b"\x89PNG fake", "What is written here?", max_tokens=16)

    body = _chat_body(model_server)
    assert body["model"] == settings.vlm_model
    (message,) = body["messages"]
    image, text = message["content"]
    assert image == {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORyBmYWtl"}}
    assert text == {"type": "text", "text": "What is written here?"}
    assert (body["temperature"], body["logprobs"], body["max_tokens"]) == (0, True, 16)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "structured_outputs" not in body and not any(k.startswith("guided") for k in body)
    assert (reply.text, reply.mean_logprob, reply.finish_reason) == ("Pallet stack", -0.5, "stop")
    assert reply.completion_tokens == 2 and reply.prompt_tokens > 0


def test_chat_without_an_image_sends_the_prompt_as_plain_text(model_server):
    models.chat(None, "Answer from the passages.")
    assert _chat_body(model_server)["messages"] == [{"role": "user", "content": "Answer from the passages."}]


@pytest.mark.parametrize(("kwargs", "expected"), [
    ({"choice": ["yes", "no"]}, {"choice": ["yes", "no"]}),
    ({"regex": r"\d{4}-\d{2}-\d{2}"}, {"regex": r"\d{4}-\d{2}-\d{2}"}),
    ({"json_schema": {"type": "object", "properties": {"found": {"type": "boolean"}}}},
     {"json": {"type": "object", "properties": {"found": {"type": "boolean"}}}}),
])
def test_chat_constrains_the_reply_with_structured_outputs_only(model_server, kwargs, expected):
    models.chat(None, "q", **kwargs)
    body = _chat_body(model_server)
    assert body["structured_outputs"] == expected and not any(k.startswith("guided") for k in body)


def test_chat_reports_a_reply_cut_short(model_server):
    model_server.reply = lambda body: "one two three four"
    reply = models.chat(None, "q", max_tokens=2)
    assert reply.finish_reason == "length"


def test_chat_uses_the_vlm_timeout(model_server, monkeypatch):
    seen = []
    handler = models.transport.handler

    def timed(request):
        seen.append(request.extensions["timeout"]["read"])
        return handler(request)

    monkeypatch.setattr(models, "transport", httpx.MockTransport(timed))
    models.chat(None, "q")
    assert seen == [settings.vlm_timeout_s]


@pytest.mark.parametrize("handler", [
    _raise(httpx.ConnectError), _raise(httpx.ReadTimeout), lambda request: httpx.Response(503),
], ids=["connect", "timeout", "503"])
def test_chat_outages_are_unavailable(monkeypatch, handler):
    monkeypatch.setattr(settings, "vlm_url", "http://vlm.test")
    monkeypatch.setattr(models, "transport", httpx.MockTransport(handler))
    with pytest.raises(ModelServerUnavailable):
        models.chat(None, "q")


def test_chat_without_a_vlm_is_unavailable(monkeypatch):
    monkeypatch.setattr(settings, "vlm_url", "")
    with pytest.raises(ModelServerUnavailable):
        models.chat(None, "q")


def test_a_prompt_over_the_context_limit_is_a_bad_request(monkeypatch):
    monkeypatch.setattr(settings, "vlm_url", "http://vlm.test")
    monkeypatch.setattr(models, "transport", httpx.MockTransport(lambda request: httpx.Response(400, json={})))
    with pytest.raises(httpx.HTTPStatusError):
        models.chat(None, "q " * 9000)


def test_chat_returns_the_tokens_and_their_logprobs(model_server):
    model_server.reply = lambda body: "Pallet stack"
    reply = models.chat(None, "q")
    assert reply.tokens == ["Pallet", "stack"] and reply.token_logprobs == [-0.5, -0.5]
    assert reply.mean_logprob == -0.5 and reply.text == "Pallet stack"


def test_a_reply_built_without_tokens_has_empty_lists():
    reply = models.Reply("x", None, "stop", 1, 1)
    assert reply.tokens == [] and reply.token_logprobs == []


def test_token_counts_gives_each_text_its_own_lines_tokens(model_server):
    # three characters a token; a line break is a token, counted with the line it ends
    assert models.token_counts(["abcdef", "a", "", "two\n\nlines", "end"]) == [3, 2, 1, 6, 1]
    assert models.token_counts(["one"]) == [1] and models.token_counts([]) == []
    assert len(model_server.requests) == 2  # one request for all the texts, none for no text
    sent = json.loads(model_server.requests[0].content)
    assert sent["prompt"] == "abcdef\na\n\ntwo\n\nlines\nend" and sent["add_special_tokens"] is False


def test_token_counts_reads_a_token_that_ends_two_lines(monkeypatch, model_server):
    # a tokenizer may join a line's last mark and the break after it, or several breaks
    monkeypatch.setattr(model_server, "tokens", lambda text: ["one", ".Ċ", "two", "ĊĊ", "end"])
    assert models.token_counts(["one.", "two", "", "end"]) == [2, 2, 0, 1]


def test_token_counts_refuses_tokens_whose_breaks_do_not_match(monkeypatch, model_server):
    for tokens in (["one", "two"], ["one", "Ċ", "two", "Ċ", "end"]):
        monkeypatch.setattr(model_server, "tokens", lambda text, tokens=tokens: tokens)
        with pytest.raises(ModelServerUnavailable, match="line breaks"):
            models.token_counts(["one", "two"])


def test_prompt_size_counts_the_message_chat_sends(model_server):
    model_server.max_model_len = 500
    assert models.prompt_size("abcdefg") == (3, 500)
    (request,) = model_server.requests
    body = json.loads(request.content)
    models.chat(None, "abcdefg")
    chat = json.loads(model_server.requests[-1].content)
    assert request.url.path == "/tokenize"
    assert {k: chat[k] for k in ("model", "messages", "chat_template_kwargs")} == body
