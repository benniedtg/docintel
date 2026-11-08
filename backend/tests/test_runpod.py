import json

import httpx
import pytest

from docintel import runpod
from docintel.config import settings
from docintel.runpod import RunPodError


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


POD = {"id": "pod1", "desiredStatus": "RUNNING", "publicIp": "194.68.245.209", "portMappings": {"22": 22008},
       "costPerHr": 0.4}


def test_create_asks_for_a_secure_cloud_pod_with_ssh_only_on_the_model_volume(api):
    api.responses[("POST", "/v1/pods")] = httpx.Response(201, json={**POD, "publicIp": "", "portMappings": None})
    pod = runpod.create_pod()

    request = api.requests[0]
    body = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer rp-key"
    assert body["cloudType"] == "SECURE"
    assert body["ports"] == ["22/tcp"]  # no HTTP port: no Jupyter, nothing behind RunPod's proxy
    assert body["networkVolumeId"] == "vol123" and body["volumeMountPath"] == "/workspace"
    assert body["dataCenterIds"] == [settings.runpod_data_center]
    assert body["gpuTypeIds"] == settings.runpod_gpu_types and body["gpuTypePriority"] == "custom"
    assert body["gpuCount"] == 1
    assert "allowedCudaVersions" not in body  # any host: model_server.sh checks the driver
    assert body["imageName"] == "runpod/pytorch:test"
    assert "env" not in body
    start = body["dockerStartCmd"]
    assert start[:2] == ["bash", "-c"] and runpod.HOST_KEY in start[2] and start[2].endswith("exec /start.sh")
    assert pod == runpod.Pod("pod1", "RUNNING", None, None, 0.4)  # not booted yet: no address


def test_get_reads_the_ssh_address_and_none_once_gone(api):
    api.responses[("GET", "/v1/pods/pod1")] = httpx.Response(200, json=POD)
    assert runpod.get_pod("pod1") == runpod.Pod("pod1", "RUNNING", "194.68.245.209", 22008, 0.4)
    assert runpod.get_pod("gone") is None


def test_find_lists_the_managed_pods_by_name(api):
    api.responses[("GET", "/v1/pods")] = httpx.Response(200, json=[POD])
    assert [p.id for p in runpod.find_pods()] == ["pod1"]
    assert api.requests[0].url.params["name"] == runpod.POD_NAME


def test_deleting_a_pod_that_is_gone_is_done(api):
    api.responses[("DELETE", "/v1/pods/pod1")] = httpx.Response(200)
    runpod.delete_pod("pod1")
    runpod.delete_pod("gone")  # 404
    assert [r.method for r in api.requests] == ["DELETE", "DELETE"]


def test_refusals_and_outages_raise(api, monkeypatch):
    api.responses[("POST", "/v1/pods")] = httpx.Response(500, json={"error": "no instances available"})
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
