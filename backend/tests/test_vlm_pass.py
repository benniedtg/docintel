import json

import httpx
import pytest
from sqlalchemy import select, update

from lexer_studio import conversion, deletion
from lexer_studio.config import settings
from lexer_studio.db import Job, ParseResult, SessionLocal
from lexer_studio.gpu import models
from lexer_studio.parse import vlm_pass
from lexer_studio.schema import BBox, Block, Chunk, FullResult, GranularConfidence, ParseResponse, Processing, Usage
from lexer_studio.storage import storage
from tests.conftest import auth, work_one
from tests.fixtures.make_fixtures import OUT


@pytest.fixture
def figure_parse(monkeypatch):
    def parse(data, content_type, workdir, *, document_id, job_id, **_):
        (workdir / "normalized.pdf").write_bytes(data)
        caption = "Figure 1. Annual revenue."
        block = Block(
            id="p1-b1", type="Figure", content=caption, figure_class="chart",
            bbox=BBox(left=0.1, top=0.1, width=0.3, height=0.3, page=1, original_page=1),
            confidence="high", granular_confidence=GranularConfidence(parse_confidence=0.98),
        )
        return ParseResponse(
            job_id=job_id, document_id=document_id, status="succeeded", duration=1, pages=[],
            result=FullResult(chunks=[Chunk(content=caption, embed=caption, blocks=[block])]),
            usage=Usage(num_pages=1),
            processing=Processing(budget_s=60, page_count=1, elapsed_s=1, preparation_s=0, passes=[],
                                  timeout_stage=None),
        )

    monkeypatch.setattr(conversion, "parse_document", parse)
    monkeypatch.setattr(settings, "parse_service", "")
    monkeypatch.setattr(settings, "embedding_url", "")


def _upload(client, key, config=None):
    form = {} if config is None else {"enhance": json.dumps(config)}
    response = client.post("/v1/documents", headers=auth(key), data=form,
                           files={"file": ("digital.pdf", (OUT / "digital.pdf").read_bytes())})
    assert response.status_code == 202
    return response.json()["document"]


def _parse(client, key, doc_id):
    return client.get(f"/v1/documents/{doc_id}/parse", headers=auth(key)).json()


def test_enhance_settings_survive_a_bodyless_reparse(client, orgs, model_server, figure_parse):
    key, _ = orgs
    config = {"summarize_figures": False, "correct": []}
    doc = _upload(client, key, config)
    assert doc["enhance"] == config
    work_one()
    assert client.post(f"/v1/documents/{doc['id']}/parse", headers=auth(key)).status_code == 202
    work_one()
    assert client.get(f"/v1/documents/{doc['id']}", headers=auth(key)).json()["enhance"] == config
    assert _parse(client, key, doc["id"])["result"]["chunks"][0]["content"] == "Figure 1. Annual revenue."
    assert not model_server.requests


def test_starting_vlm_keeps_preliminary_readable_and_publishes_final(client, orgs, model_server, figure_parse, monkeypatch):
    key, other = orgs
    doc = _upload(client, key)
    model_server.reply = lambda body: json.dumps({
        "description": "A chart shows annual revenue.", "figure_text": "Revenue", "chart": None,
    }) if isinstance(body["messages"][0]["content"], list) else "1"
    requests = 0
    observed = []

    def starting(request):
        nonlocal requests
        requests += 1
        if requests == 1:
            return httpx.Response(503)
        if isinstance(json.loads(request.content)["messages"][0]["content"], list):
            observed.append(_parse(client, key, doc["id"]))
        return model_server.handler(request)

    monkeypatch.setattr(models, "transport", httpx.MockTransport(starting))
    monkeypatch.setattr(settings, "backup_retention", "none")
    job = work_one()
    final = _parse(client, key, doc["id"])
    assert observed[0]["phase"] == "preliminary"
    assert final["phase"] == "final"
    assert final["processing"]["passes"][-1]["stage"] == "vlm"
    assert final["parse_result_id"] != observed[0]["parse_result_id"]
    assert client.get(f"/v1/jobs/{job.id}", headers=auth(key)).json()["attempts"] == 1
    chunk = final["result"]["chunks"][0]
    assert chunk["content"] == "A chart shows annual revenue."
    block = chunk["blocks"][0]
    assert block["vlm"]["before"] == "Figure 1. Annual revenue."
    crop = f"/v1/parse_results/{final['parse_result_id']}/blocks/{block['id']}/image"
    response = client.get(crop, headers=auth(key))
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-type"] == "image/webp"
    assert client.get(crop, headers=auth(other)).status_code == 404
    with SessionLocal() as session:
        prefix = session.get(ParseResult, final["parse_result_id"]).storage_prefix
    assert storage.exists(f"{prefix}/figures/{block['id']}.webp")
    assert client.delete(f"/v1/documents/{doc['id']}", headers=auth(key)).status_code == 202
    while deletion.process_one():
        pass
    assert not storage.exists(f"{prefix}/figures/{block['id']}.webp")


def test_vlm_outage_retries_and_keeps_previous_final_current(client, orgs, model_server, figure_parse, monkeypatch):
    key, _ = orgs
    doc = _upload(client, key, {"summarize_figures": False, "correct": []})
    work_one()
    before = _parse(client, key, doc["id"])
    rep = client.post(f"/v1/documents/{doc['id']}/parse", headers=auth(key),
                      json={"enhance": {"summarize_figures": True, "correct": []}})
    assert rep.status_code == 202
    model_server.down = True
    monkeypatch.setattr(settings, "vlm_wait_s", 0.01, raising=False)
    job = work_one()

    current = client.get(f"/v1/jobs/{job.id}", headers=auth(key)).json()
    assert current["status"] == "queued"
    assert current["error"]["code"] == "model_server_unavailable"
    preliminary = current["preliminary_parse_result_id"]
    preview = client.get(f"/v1/parse_results/{preliminary}", headers=auth(key)).json()
    assert preview["phase"] == "preliminary"
    assert _parse(client, key, doc["id"]) == before
    with SessionLocal() as session:
        assert session.scalars(select(ParseResult.phase).where(ParseResult.job_id == job.id)).all() == ["preliminary"]
        session.execute(update(Job).where(Job.id == job.id).values(locked_until=None))
        session.commit()
    model_server.down = False
    model_server.reply = lambda body: json.dumps({
        "description": "Annual revenue trend.", "figure_text": "", "chart": None,
    }) if isinstance(body["messages"][0]["content"], list) else "1"
    retried = work_one()
    assert retried.id == job.id
    current = client.get(f"/v1/jobs/{job.id}", headers=auth(key)).json()
    assert (current["status"], current["attempts"], current["error"]) == ("succeeded", 2, None)
    assert current["preliminary_parse_result_id"] == preliminary
    assert _parse(client, key, doc["id"])["phase"] == "final"


def test_reuse_matches_enhance_settings_and_model_revision(client, orgs, model_server, figure_parse, monkeypatch):
    key, _ = orgs
    model_server.reply = lambda body: json.dumps({
        "description": "Annual revenue trend.", "figure_text": "", "chart": None,
    }) if isinstance(body["messages"][0]["content"], list) else "1"
    first = _upload(client, key)
    work_one()
    result = _parse(client, key, first["id"])
    calls = len(model_server.requests)
    copy = _upload(client, key)
    reused = work_one()
    assert len(model_server.requests) == calls
    status = client.get(f"/v1/jobs/{reused.id}", headers=auth(key)).json()
    assert status["stats"]["reused_from"] == result["parse_result_id"]
    duplicate = _parse(client, key, copy["id"])
    crop = f"/v1/parse_results/{duplicate['parse_result_id']}/blocks/p1-b1/image"
    assert client.get(crop, headers=auth(key)).status_code == 200

    monkeypatch.setattr(settings, "vlm_revision", "new-revision")
    work = _upload(client, key)
    work_one()
    assert len(model_server.requests) > calls
    assert _parse(client, key, work["id"])["result"]["chunks"][0]["blocks"][0]["vlm"]["revision"] == "new-revision"

    disabled = _upload(client, key, {"summarize_figures": False, "correct": []})
    work_one()
    assert _parse(client, key, disabled["id"])["result"]["chunks"][0]["blocks"][0]["vlm"] is None


def _base_block(client, key, doc_id):
    final = _parse(client, key, doc_id)
    assert final["phase"] == "final"
    return final, final["result"]["chunks"][0]["blocks"][0]


@pytest.mark.parametrize("failure", ["slow", "rejected"])
def test_a_block_the_vlm_cannot_read_keeps_its_base_reading(client, orgs, model_server, figure_parse, monkeypatch, failure):
    key, _ = orgs

    def handler(request):
        if not isinstance(json.loads(request.content)["messages"][0]["content"], list):
            return model_server.handler(request)  # the probe: the server itself answers
        if failure == "slow":
            raise httpx.ReadTimeout("still writing", request=request)
        return httpx.Response(400, json={"error": {"message": "absolute aspect ratio must be smaller than 200"}})

    model_server.reply = lambda body: "1"
    monkeypatch.setattr(models, "transport", httpx.MockTransport(handler))
    doc = _upload(client, key)
    work_one()
    _, block = _base_block(client, key, doc["id"])
    assert (block["content"], block["vlm"]) == ("Figure 1. Annual revenue.", None)


def test_a_slow_read_with_the_server_gone_is_still_an_outage(client, orgs, model_server, figure_parse, monkeypatch):
    key, _ = orgs

    def handler(request):
        raise httpx.ReadTimeout("no answer", request=request)

    monkeypatch.setattr(models, "transport", httpx.MockTransport(handler))
    monkeypatch.setattr(settings, "vlm_wait_s", 0.01)
    _upload(client, key)
    job = work_one()
    current = client.get(f"/v1/jobs/{job.id}", headers=auth(key)).json()
    assert (current["status"], current["error"]["code"]) == ("queued", "model_server_unavailable")


def test_a_document_with_nothing_to_read_does_not_need_the_server(client, orgs, model_server, figure_parse, monkeypatch):
    key, _ = orgs
    model_server.down = True
    monkeypatch.setattr(settings, "vlm_wait_s", 0.01)
    doc = _upload(client, key, {"summarize_figures": False, "correct": ["text"]})
    job = work_one()
    assert client.get(f"/v1/jobs/{job.id}", headers=auth(key)).json()["status"] == "succeeded"
    assert _parse(client, key, doc["id"])["phase"] == "final"


def test_a_chunk_past_its_guard_is_published_with_its_base_readings(client, orgs, model_server, figure_parse, monkeypatch):
    key, _ = orgs
    model_server.reply = lambda body: "1"
    monkeypatch.setattr(vlm_pass, "vlm_chunk_timeout", lambda pages, deadline: 0.0)
    doc = _upload(client, key)
    work_one()
    final, block = _base_block(client, key, doc["id"])
    assert block["vlm"] is None
    read = final["processing"]["passes"][-1]
    assert (read["stage"], read["timed_out"], read["completed_pages"]) == ("vlm", True, 0)
    assert final["processing"]["timeout_stage"] == "vlm pages 1-1"


def test_a_gpu_result_of_another_parse_version_is_published_without_enhancement(
    client, orgs, model_server, figure_parse, monkeypatch
):
    key, _ = orgs
    parse, ids = conversion.parse_document, {}

    def call(data, content_type, **kwargs):
        ids.update(document_id=kwargs["document_id"], job_id=kwargs["job_id"])
        return {"ok": True, "summary": {"parse_s": 1, "archive_mb": 1, "parse_version": "older"},
                "client": {}, "container": {"devices": {}}}, b""

    monkeypatch.setattr(settings, "parse_service", "lexer-studio-parse-test")
    monkeypatch.setattr(conversion.remote, "call", call)
    monkeypatch.setattr(conversion.remote, "unpack", lambda archive, workdir, data, content_type: parse(
        data, content_type, workdir, **ids))
    monkeypatch.setattr(conversion, "parse_document", None)  # parsing here instead would fail
    model_server.reply = lambda body: "1"
    doc = _upload(client, key)
    job = work_one()
    _, block = _base_block(client, key, doc["id"])
    assert block["vlm"] is None
    with SessionLocal() as session:
        (published,) = session.scalars(select(ParseResult).where(ParseResult.job_id == job.id)).all()
        assert (published.parse_version, published.enhance_identity["model"]) == ("older", None)
