"""Model-server client. Our own vLLM processes, OpenAI-compatible, one process and URL per model
(docs/model-server.md). Document text goes only to these servers: no hosted model sees it."""

import array
import base64
import math
import time
from dataclasses import dataclass

import httpx

from docintel.config import settings
from docintel.db import EMBEDDING_DIMENSIONS

BATCH = 64
INSTRUCTION = "Given a search query, retrieve passages of the document that answer it"

transport: httpx.BaseTransport | None = None  # tests swap in an httpx.MockTransport

# One client (connection pool) per server: a new connection costs a round trip or more (an SSH tunnel opens a
# channel per connection), and search makes two calls.
_clients: dict[tuple[str, int], httpx.Client] = {}


class ModelServerUnavailable(Exception):
    """Not configured, unreachable, timed out, or not serving what we expect. Indexing retries; search gives 503."""


@dataclass
class Embeddings:
    vectors: list[list[float]]
    tokens: int


def query_text(query: str) -> str:
    return f"Instruct: {INSTRUCTION}\nQuery:{query}"


def embed(texts: list[str], *, query: bool = False) -> Embeddings:
    """Embeds passages (indexing) or queries (search; given the instruction, with the search timeout)."""
    inputs = [query_text(t) for t in texts] if query else texts
    timeout = settings.search_timeout_s if query else settings.index_timeout_s
    vectors: list[list[float]] = []
    tokens = 0
    for start in range(0, len(inputs), BATCH):
        batch = inputs[start : start + BATCH]
        # base64 float32: a quarter of the bytes of JSON numbers, which matters over a long tunnel.
        request = {"model": settings.embedding_model, "input": batch, "encoding_format": "base64"}
        body = _post(settings.embedding_url, "/v1/embeddings", request, timeout)
        data = sorted(body["data"], key=lambda d: d["index"])
        if len(data) != len(batch):
            raise ModelServerUnavailable(f"embedding server returned {len(data)} vectors for {len(batch)} texts")
        for d in data:
            vector = array.array("f", base64.b64decode(d["embedding"])).tolist()
            if len(vector) != EMBEDDING_DIMENSIONS:
                raise ModelServerUnavailable(
                    f"embedding server returned {len(vector)} dimensions, expected {EMBEDDING_DIMENSIONS}"
                )
            vectors.append(vector)
        tokens += body.get("usage", {}).get("prompt_tokens", 0)
    return Embeddings(vectors, tokens)


def rerank(query: str, docs: list[str]) -> list[float]:
    """Relevance of each doc to the query (0-1), in the order given. The server wraps each pair in the Qwen3-Reranker
    prompt with its score template (docs/model-server.md); `instruction` fills that prompt's Instruct line."""
    if not docs:
        return []
    body = _post(
        settings.reranker_url,
        "/v1/rerank",
        {"model": settings.reranker_model, "query": query, "documents": docs, "instruction": INSTRUCTION},
        settings.search_timeout_s,
    )
    scores: list[float | None] = [None] * len(docs)
    for r in body["results"]:
        scores[r["index"]] = r["relevance_score"]
    if None in scores:
        raise ModelServerUnavailable(f"reranker returned {len(body['results'])} scores for {len(docs)} documents")
    return scores


def check() -> list[str]:
    """The model servers answer as search needs: 1,024-dimension vectors that put a query nearer its answer, and
    a reranker that scores the answer above an unrelated text. Raises ModelServerUnavailable or AssertionError."""
    query = "Which depot does the night sorting?"
    answer = "Night sorting for the whole region happens at the Perth hub between 10 pm and 4 am."
    other = "Drivers must wear a high-visibility vest when walking in the yard."
    started = time.monotonic()
    q = embed([query], query=True).vectors[0]
    a, o = embed([answer, other]).vectors
    embedded = time.monotonic() - started
    assert _cosine(q, a) > _cosine(q, o), "embedding: the query is not nearer its answer"
    started = time.monotonic()
    relevant, unrelated = rerank(query, [answer, other])
    reranked = time.monotonic() - started
    assert relevant > unrelated, f"reranker: answer {relevant:.3f} <= unrelated {unrelated:.3f}"
    return [
        f"embedding {settings.embedding_url}: {EMBEDDING_DIMENSIONS} dimensions, "
        f"cosine answer {_cosine(q, a):.3f} > other {_cosine(q, o):.3f} ({embedded * 1000:.0f} ms)",
        f"reranker {settings.reranker_url}: answer {relevant:.3f} > other {unrelated:.3f} ({reranked * 1000:.0f} ms)",
    ]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def _post(base_url: str, path: str, body: dict, timeout: float) -> dict:
    if not base_url:
        raise ModelServerUnavailable(f"no model server configured for {path}")
    headers = {"Authorization": f"Bearer {settings.model_api_key}"} if settings.model_api_key else {}
    key = (base_url, id(transport))
    if key not in _clients:
        # vLLM (uvicorn) closes a connection idle for 5 s, httpx's default expiry too: a request on one at that
        # moment fails with RemoteProtocolError. Drop idle connections well before the server does.
        _clients[key] = httpx.Client(base_url=base_url, transport=transport, limits=httpx.Limits(keepalive_expiry=2.0))
    request = {"json": body, "headers": headers, "timeout": httpx.Timeout(timeout, connect=3.0)}
    try:
        try:
            response = _clients[key].post(path, **request)
        except httpx.RemoteProtocolError:
            # The server closed the kept-alive connection as we reused it. Its idle clock starts when it hands a
            # response to the tunnel, seconds before a large one (an embedding batch) has arrived over a slow link,
            # so the expiry above cannot rule this out. Embedding and reranking change nothing: send again, on a
            # new connection.
            response = _clients[key].post(path, **request)
    except httpx.HTTPError as e:
        raise ModelServerUnavailable(f"{path}: {type(e).__name__}") from e
    # 5xx, overload, or a server that does not serve this model or key: not ours to fix per request.
    if response.status_code >= 500 or response.status_code in (401, 403, 404, 429):
        raise ModelServerUnavailable(f"{path}: HTTP {response.status_code}")
    response.raise_for_status()
    return response.json()
