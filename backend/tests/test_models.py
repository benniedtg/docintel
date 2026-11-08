import json

import httpx
import pytest

from docintel import models
from docintel.config import settings
from docintel.models import ModelServerUnavailable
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


def test_models_check_passes_against_a_server_that_ranks_sensibly(model_server):
    lines = models.check()
    assert len(lines) == 2 and "1024 dimensions" in lines[0]


def test_models_check_fails_when_the_reranker_ranks_backwards(model_server, monkeypatch):
    monkeypatch.setattr(models, "rerank", lambda query, docs: [0.1, 0.9])
    with pytest.raises(AssertionError, match="reranker"):
        models.check()
