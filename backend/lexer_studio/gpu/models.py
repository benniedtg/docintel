"""Model-server client. Our own vLLM processes, OpenAI-compatible, one process and URL per model
(docs/model-server.md). Document text goes only to these servers: no hosted model sees it."""

import array
import base64
import io
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import httpx

from lexer_studio.config import settings
from lexer_studio.db import EMBEDDING_DIMENSIONS

BATCH = 64
INSTRUCTION = "Given a search query, retrieve passages of the document that answer it"
NO_THINKING = {"enable_thinking": False}
_BREAK = "Ċ"  # a line break in a token's text, as a byte-level tokenizer writes it
CHECK_WORD = "HARBOUR"  # models-check draws it on an image and asks the VLM to read it

transport: httpx.BaseTransport | None = None  # tests swap in an httpx.MockTransport

# One client (connection pool) per server: a new connection costs a round trip or more (an SSH tunnel opens a
# channel per connection), and search makes two calls.
_clients: dict[tuple[str, int], httpx.Client] = {}


class ModelServerUnavailable(Exception):
    """Not configured, unreachable, timed out, or not serving what we expect. Indexing retries; search gives 503."""


class ModelServerTimeout(ModelServerUnavailable):
    """No reply in time: the server is down or starting, or it is still writing a long reply."""


@dataclass
class Embeddings:
    vectors: list[list[float]]
    tokens: int


@dataclass
class Reply:
    text: str
    mean_logprob: float | None  # over the reply's tokens; None when the server sent none
    finish_reason: str  # "length" when max_tokens cut the reply short
    prompt_tokens: int
    completion_tokens: int
    tokens: list[str] = field(default_factory=list)  # the reply's tokens, as the server sent them
    token_logprobs: list[float] = field(default_factory=list)  # each token's logprob, in the same order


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


def chat(
    image_png: bytes | None, prompt: str, *, choice: list[str] | None = None, regex: str | None = None,
    json_schema: dict | None = None, max_tokens: int = 64, timeout_s: float | None = None,
) -> Reply:
    """One VLM reply, thinking off, at temperature 0. With an image, the message holds it (a PNG data URL) and then
    the prompt; without one, the message is the prompt alone. At most one of choice, regex and json_schema constrains
    the reply (vLLM's structured_outputs). A prompt over the context limit is an HTTP 400 (httpx.HTTPStatusError)."""
    if image_png is None:
        content: str | list = prompt
    else:
        url = "data:image/png;base64," + base64.b64encode(image_png).decode()
        content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": prompt}]
    request = {
        "model": settings.vlm_model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
        "temperature": 0, "logprobs": True, "chat_template_kwargs": NO_THINKING,
    }
    constraint = {k: v for k, v in (("choice", choice), ("regex", regex), ("json", json_schema)) if v is not None}
    if constraint:
        request["structured_outputs"] = constraint
    body = _post(settings.vlm_url, "/v1/chat/completions", request,
                 settings.vlm_timeout_s if timeout_s is None else timeout_s)
    first = body["choices"][0]
    content_logprobs = (first.get("logprobs") or {}).get("content") or []
    logprobs = [t["logprob"] for t in content_logprobs]
    usage = body.get("usage") or {}
    return Reply(
        text=first["message"]["content"] or "", mean_logprob=sum(logprobs) / len(logprobs) if logprobs else None,
        finish_reason=first["finish_reason"], prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0), tokens=[t["token"] for t in content_logprobs],
        token_logprobs=logprobs,
    )


def prompt_size(prompt: str) -> tuple[int, int]:
    """The tokens `chat` sends for a prompt without an image, and the most a prompt and its reply may take together.
    The server counts both, so they are exact for whatever text, model and length it serves."""
    body = _post(settings.vlm_url, "/tokenize", {
        "model": settings.vlm_model, "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": NO_THINKING,
    }, settings.vlm_timeout_s)
    return body["count"], body["max_model_len"]


def token_counts(texts: Sequence[str]) -> list[int]:
    """Each text's tokens in a prompt that gives every text its own line, counted by the VLM's server in one request.
    A text may have several lines."""
    if not texts:
        return []
    body = _post(settings.vlm_url, "/tokenize", {
        "model": settings.vlm_model, "prompt": "\n".join(texts), "add_special_tokens": False, "return_token_strs": True,
    }, settings.vlm_timeout_s)
    counts = [0] * len(texts)
    inside = [text.count("\n") for text in texts]  # the line breaks still to come within each text
    k = 0
    for token in body["token_strs"]:
        counts[k] += 1
        breaks = token.count(_BREAK)
        while breaks > inside[k] and k + 1 < len(texts):  # past the text's own breaks: the one that ends it
            breaks -= inside[k] + 1
            k += 1
        inside[k] -= breaks
    if k + 1 < len(texts) or inside[k] != 0:
        raise ModelServerUnavailable("/tokenize: the tokens' line breaks don't match the text's")
    return counts


def check() -> list[str]:
    """The model servers answer as search and answers need: 1,024-dimension vectors that put a query nearer its
    answer, a reranker that scores the answer above an unrelated text, and (when vlm_url is set) a VLM that reads a
    word off an image. Raises ModelServerUnavailable or AssertionError."""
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
    lines = [
        f"embedding {settings.embedding_url}: {EMBEDDING_DIMENSIONS} dimensions, "
        f"cosine answer {_cosine(q, a):.3f} > other {_cosine(q, o):.3f} ({embedded * 1000:.0f} ms)",
        f"reranker {settings.reranker_url}: answer {relevant:.3f} > other {unrelated:.3f} ({reranked * 1000:.0f} ms)",
    ]
    if settings.vlm_url:
        started = time.monotonic()
        size, limit = prompt_size(query)
        assert 0 < token_counts([query])[0] <= size < limit, "VLM: token counts don't add up"
        prompt = "What word is written in this image? Answer with the word only."
        reply = chat(word_png(CHECK_WORD), prompt, max_tokens=8)
        read = time.monotonic() - started
        assert CHECK_WORD in reply.text.upper(), f"VLM: read {reply.text!r} for {CHECK_WORD!r}"
        lines.append(f"VLM {settings.vlm_url}: read {CHECK_WORD!r} off an image ({reply.prompt_tokens} prompt tokens, "
                     f"{read * 1000:.0f} ms)")
    return lines


def word_png(word: str) -> bytes:
    """A small PNG with one word on it, black on white."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("L", (320, 80), 255)
    ImageDraw.Draw(image).text((16, 16), word, fill=0, font=ImageFont.load_default(size=40))
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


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
    request = {"json": body, "headers": headers, "timeout": httpx.Timeout(timeout, connect=min(3.0, timeout))}
    try:
        try:
            response = _clients[key].post(path, **request)
        except httpx.RemoteProtocolError:
            # The server closed the kept-alive connection as we reused it. Its idle clock starts when it hands a
            # response to the tunnel, seconds before a large one (an embedding batch) has arrived over a slow link,
            # so the expiry above cannot rule this out. Embedding and reranking change nothing: send again, on a
            # new connection.
            response = _clients[key].post(path, **request)
    except httpx.ReadTimeout as e:
        raise ModelServerTimeout(f"{path}: {type(e).__name__}") from e
    except httpx.HTTPError as e:
        raise ModelServerUnavailable(f"{path}: {type(e).__name__}") from e
    # 5xx, overload, or a server that does not serve this model or key: not ours to fix per request.
    if response.status_code >= 500 or response.status_code in (401, 403, 404, 429):
        raise ModelServerUnavailable(f"{path}: HTTP {response.status_code}")
    response.raise_for_status()
    return response.json()
