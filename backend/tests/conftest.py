import json
import math
import os
import re
import tempfile
import zlib

# Point the app at the test database and a throwaway storage root before any lexer_studio import.
os.environ.setdefault("LEXER_STUDIO_DATABASE_URL", "postgresql+psycopg://postgres@localhost:5433/docintel_test")
os.environ["LEXER_STUDIO_STORAGE_DIR"] = tempfile.mkdtemp(prefix="lexer-studio-test-storage-")
os.environ["LEXER_STUDIO_DELETION_LEDGER"] = os.path.join(tempfile.mkdtemp(prefix="lexer-studio-test-ledger-"), "deletions.jsonl")
os.environ["LEXER_STUDIO_WRITER_LOCKS"] = tempfile.mkdtemp(prefix="lexer-studio-test-writer-locks-")

import httpx  # noqa: E402
import pytest  # noqa: E402
from sqlalchemy import text  # noqa: E402

from lexer_studio.auth import SCOPE_DELETE, create_org  # noqa: E402
from lexer_studio.config import settings  # noqa: E402
from lexer_studio.db import Base, Document, SessionLocal, engine, new_id  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _schema():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


@pytest.fixture(scope="session")
def parsed(tmp_path_factory):
    """Parse a generated fixture once per test session: (ParseResponse, its work directory)."""
    from lexer_studio.parse.ingest import sniff
    from lexer_studio.parse.pipeline import parse_document
    from tests.fixtures.make_fixtures import OUT

    cache = {}

    def get(name: str, data: bytes | None = None):
        if name not in cache:
            data = data or (OUT / name).read_bytes()
            workdir = tmp_path_factory.mktemp(re.sub(r"\W", "_", name))
            response = parse_document(data, sniff(data), workdir, document_id="doc_test", job_id="job_test")
            cache[name] = (response, workdir)
        return cache[name]

    return get


@pytest.fixture
def session():
    tables = ", ".join(t.name for t in Base.metadata.sorted_tables)
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {tables} CASCADE"))
    settings.deletion_ledger.unlink(missing_ok=True)
    with SessionLocal() as s:
        yield s


@pytest.fixture
def org(session):
    """(org_id, api_key) for a fresh organization."""
    org, key = create_org(session, "Org A")
    return org.id, key


def encode_vector(vector: list[float]) -> str:
    """As vLLM returns an embedding with encoding_format "base64": float32 bytes."""
    import array
    import base64

    return base64.b64encode(array.array("f", vector).tobytes()).decode()


def bag_vector(text: str) -> list[float]:
    """Deterministic stand-in embedding: hashed bag of words, unit length."""
    from lexer_studio.db import EMBEDDING_DIMENSIONS

    v = [0.0] * EMBEDDING_DIMENSIONS
    v[0] = 0.01  # never the zero vector
    for word in re.findall(r"\w+", text.split("\nQuery:", 1)[-1].lower()):
        v[zlib.crc32(word.encode()) % EMBEDDING_DIMENSIONS] += 1
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


class FakeModelServer:
    """Stands in for the vLLM servers: bag-of-words embeddings, word-overlap rerank scores, a tokenizer that makes a
    token of every `token_chars` characters of a line, and chat replies from `reply` (the request body in, the reply
    text out). By default it reads models-check's word off any image."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.down = False
        self.reply = None
        self.token_chars = 3
        self.max_model_len = 8192

    def tokens(self, text: str) -> list[str]:
        return [t.replace("\n", "Ċ") for t in re.findall(rf"\n|[^\n]{{1,{self.token_chars}}}", text)]

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.down:
            raise httpx.ConnectError("down", request=request)
        body = json.loads(request.content)
        if request.url.path == "/v1/embeddings":
            assert body["encoding_format"] == "base64"
            data = [{"index": i, "embedding": encode_vector(bag_vector(t))} for i, t in enumerate(body["input"])]
            usage = {"prompt_tokens": sum(len(t.split()) for t in body["input"])}
            return httpx.Response(200, json={"data": data[::-1], "usage": usage})
        if request.url.path == "/v1/rerank":
            query = set(re.findall(r"\w+", body["query"].lower()))
            results = []
            for i, d in enumerate(body["documents"]):
                words = set(re.findall(r"\w+", d.lower()))
                results.append({"index": i, "relevance_score": len(query & words) / (len(query) or 1)})
            return httpx.Response(200, json={"results": sorted(results, key=lambda r: -r["relevance_score"])})
        if request.url.path == "/tokenize":
            tokens = self.tokens(body["prompt"] if "prompt" in body else body["messages"][0]["content"])
            count = {"count": len(tokens), "max_model_len": self.max_model_len, "tokens": []}
            return httpx.Response(200, json=count | ({"token_strs": tokens} if body.get("return_token_strs") else {}))
        if request.url.path == "/v1/chat/completions":
            from lexer_studio.gpu.models import CHECK_WORD

            text = self.reply(body) if self.reply else CHECK_WORD
            tokens = text.split()
            logprobs = [{"token": t, "logprob": -0.5, "bytes": None, "top_logprobs": []} for t in tokens]
            choice = {
                "index": 0, "message": {"role": "assistant", "content": text},
                "finish_reason": "length" if len(tokens) > body["max_tokens"] else "stop",
                "logprobs": {"content": logprobs},
            }
            usage = {"prompt_tokens": len(json.dumps(body["messages"]).split()), "completion_tokens": len(tokens)}
            return httpx.Response(200, json={"choices": [choice], "usage": usage})
        return httpx.Response(404)


@pytest.fixture
def model_server(monkeypatch):
    """Indexing, search and chat against FakeModelServer (every URL set, so publish enqueues index jobs)."""
    from lexer_studio.gpu import models

    server = FakeModelServer()
    monkeypatch.setattr(settings, "embedding_url", "http://embedding.test")
    monkeypatch.setattr(settings, "reranker_url", "http://reranker.test")
    monkeypatch.setattr(settings, "vlm_url", "http://vlm.test")
    monkeypatch.setattr(models, "transport", httpx.MockTransport(server.handler))
    return server


@pytest.fixture
def client(session):
    from fastapi.testclient import TestClient

    from lexer_studio.api import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def orgs(session):
    """API keys (allowed to delete) for two separate organizations."""
    return create_org(session, "Org A", (SCOPE_DELETE,))[1], create_org(session, "Org B", (SCOPE_DELETE,))[1]


def auth(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


def upload(client, key: str, name: str, retrieval: dict | None = None):
    from tests.fixtures.make_fixtures import OUT, ground_truth

    ground_truth()
    form = {"retrieval": json.dumps(retrieval)} if retrieval else None
    return client.post("/v1/documents", headers=auth(key), files={"file": (name, (OUT / name).read_bytes())}, data=form)


_inline = None


def inline_converter():
    """Conversions in the test process, so monkeypatched parse internals apply (no models in a child)."""
    global _inline
    if _inline is None:
        from lexer_studio.conversion import InlineConverter

        _inline = InlineConverter()
    return _inline


def work_one():
    """Claim and process one job in-process, as a worker would."""
    from lexer_studio import jobs, worker

    with SessionLocal() as s:
        job = jobs.claim(s, settings.lease_s, settings.max_attempts)
    assert job is not None, "no job to process"
    worker.process(job, inline_converter())
    return job


def add_document(session, org_id: str, filename: str = "doc.pdf") -> Document:
    doc = Document(
        id=new_id("doc"), org_id=org_id, filename=filename, content_type="application/pdf", size_bytes=1, sha256="0" * 64
    )
    session.add(doc)
    session.commit()
    return doc


def add_parse(session, org_id: str, doc_id: str, status: str, phase: str | None = None):
    """A parse job in the given status; with `phase`, it also published a result of that phase."""
    from lexer_studio.db import Job, ParseResult

    job = Job(id=new_id("job"), org_id=org_id, document_id=doc_id, kind="parse", status=status, attempts=1)
    session.add(job)
    session.flush()
    if phase:
        session.add(ParseResult(id=new_id("pr"), org_id=org_id, document_id=doc_id, job_id=job.id, attempt=1,
                                status="succeeded", phase=phase, storage_prefix="x"))
    session.commit()
    return job
