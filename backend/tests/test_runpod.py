import json

import httpx
import pytest

from docintel.gpu import runpod
from docintel.config import settings
from docintel.gpu.runpod import RunPodError


@pytest.fixture
def api(monkeypatch):
    """A fake RunPod REST API. `responses` maps (method, path) to a response; requests are recorded."""

    class Api:
        def __init__(self):
            self.requests: list[httpx.Request] = []
            self.responses: dict[tuple[str, str], httpx.Response] = {}

        def handler(self, request):
            self.requests.append(request)
            return self.responses.get((request.method, request.url.path), httpx.Response(404))

    fake = Api()
    monkeypatch.setattr(settings, "runpod_api_key", "rp-key")
    monkeypatch.setattr(settings, "runpod_network_volume_id", "vol123")
    monkeypatch.setattr(settings, "runpod_image", "runpod/pytorch:test")
    monkeypatch.setattr(runpod, "transport", httpx.MockTransport(fake.handler))
    return fake


POD = {"id": "pod1", "name": "docintel-models", "status": "RUNNING", "cost": 0.4,
       "ssh": {"proxy": None, "direct": {"host": "194.68.245.209", "port": 22008, "username": "root", "command": ""}}}
PAGE_END = {"nextCursor": None, "hasNextPage": False}


def test_create_asks_for_a_secure_cloud_pod_with_ssh_only_on_the_model_volume(api):
    api.responses[("POST", "/v2/pods")] = httpx.Response(201, json={**POD, "status": "PROVISIONING", "ssh": None})
    pod = runpod.create_pod()

    request = api.requests[0]
    body = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer rp-key"
    assert body["cloud"] == "SECURE"
    assert body["ports"] == ["22/tcp"]  # no HTTP port: no Jupyter, nothing behind RunPod's proxy
    assert body["mounts"] == {"network": [{"volumeId": "vol123", "path": "/workspace"}]}
    assert body["dataCenterIds"] == [settings.runpod_data_center]
    assert body["gpu"] == {"id": settings.runpod_gpu_types[0], "count": 1}  # any host: model_server.sh checks the driver
    assert body["image"] == "runpod/pytorch:test" and body["startSsh"] is True
    assert "env" not in body
    start = body["cmd"]
    assert start[:2] == ["bash", "-c"] and runpod.HOST_KEY in start[2] and start[2].endswith("exec /start.sh")
    assert pod == runpod.Pod("pod1", "PROVISIONING", None, None, 0.4)  # not booted yet: no address


def test_create_tries_the_gpu_types_in_order(api, monkeypatch):
    monkeypatch.setattr(settings, "runpod_gpu_types", ["A", "B", "C"])
    placed = iter([httpx.Response(400), httpx.Response(403), httpx.Response(201, json=POD)])
    api.handler = lambda request: (api.requests.append(request), next(placed))[1]
    monkeypatch.setattr(runpod, "transport", httpx.MockTransport(api.handler))
    assert runpod.create_pod().id == "pod1"
    assert [json.loads(r.content)["gpu"]["id"] for r in api.requests] == ["A", "B", "C"]


def test_create_stops_at_a_refusal_no_gpu_type_can_avoid(api, monkeypatch):
    monkeypatch.setattr(settings, "runpod_gpu_types", ["A", "B"])
    api.responses[("POST", "/v2/pods")] = httpx.Response(402, json={"error": "insufficient balance"})
    with pytest.raises(RunPodError, match="HTTP 402"):
        runpod.create_pod()
    assert len(api.requests) == 1

    api.responses[("POST", "/v2/pods")] = httpx.Response(400)  # no type can be placed: the last refusal
    with pytest.raises(RunPodError, match="HTTP 400"):
        runpod.create_pod()


def test_get_reads_the_ssh_address_and_none_once_gone(api):
    api.responses[("GET", "/v2/pods/pod1")] = httpx.Response(200, json=POD)
    assert runpod.get_pod("pod1") == runpod.Pod("pod1", "RUNNING", "194.68.245.209", 22008, 0.4)
    assert runpod.get_pod("gone") is None


def test_find_lists_the_managed_pods_by_name_over_every_page(api, monkeypatch):
    other = {**POD, "id": "other", "name": "someone-elses"}
    pages = iter([{"pods": [other], "pagination": {"nextCursor": "c2", "hasNextPage": True}},
                  {"pods": [POD], "pagination": PAGE_END}])
    api.handler = lambda request: (api.requests.append(request), httpx.Response(200, json=next(pages)))[1]
    monkeypatch.setattr(runpod, "transport", httpx.MockTransport(api.handler))
    assert [p.id for p in runpod.find_pods()] == ["pod1"]
    assert [r.url.params.get("cursor") for r in api.requests] == [None, "c2"]


def test_each_machine_creates_and_finds_only_pods_of_its_own_name(api, monkeypatch):
    monkeypatch.setattr(settings, "runpod_pod_name", "docintel-models-vps")
    api.responses[("POST", "/v2/pods")] = httpx.Response(201, json={**POD, "name": "docintel-models-vps"})
    runpod.create_pod()
    assert json.loads(api.requests[0].content)["name"] == "docintel-models-vps"

    mine = {**POD, "id": "vps", "name": "docintel-models-vps"}
    api.responses[("GET", "/v2/pods")] = httpx.Response(200, json={"pods": [POD, mine], "pagination": PAGE_END})
    assert [p.id for p in runpod.find_pods()] == ["vps"]  # the Mac's docintel-models pod is not this one's


def test_deleting_a_pod_that_is_gone_is_done(api):
    api.responses[("DELETE", "/v2/pods/pod1")] = httpx.Response(204)
    runpod.delete_pod("pod1")
    runpod.delete_pod("gone")  # 404
    assert [r.method for r in api.requests] == ["DELETE", "DELETE"]


def test_refusals_and_outages_raise(api, monkeypatch):
    api.responses[("POST", "/v2/pods")] = httpx.Response(500, json={"error": "no instances available"})
    with pytest.raises(RunPodError, match="HTTP 500"):
        runpod.create_pod()

    def down(request):
        raise httpx.ConnectError("down", request=request)

    monkeypatch.setattr(runpod, "transport", httpx.MockTransport(down))
    with pytest.raises(RunPodError, match="ConnectError"):
        runpod.get_pod("pod1")


def test_no_api_key_is_an_error(api, monkeypatch):
    monkeypatch.setattr(settings, "runpod_api_key", "")
    with pytest.raises(RunPodError, match="no RunPod API key"):
        runpod.find_pods()
    assert api.requests == []
