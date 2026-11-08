"""RunPod REST client for the managed model server (docs/model-server.md): pods on the model volume, created when
retrieval needs them and deleted when idle. Only pod settings go through this API, never document text."""

from dataclasses import dataclass

import httpx

from docintel.config import settings

API = "https://rest.runpod.io/v1"
POD_NAME = "docintel-models"
HOST_KEY = "/workspace/docintel-models/ssh/ssh_host_ed25519_key"  # scripts/model_server.sh hostkey writes it

transport: httpx.BaseTransport | None = None  # tests swap in an httpx.MockTransport


class RunPodError(Exception):
    """The API refused the request (no GPU free, bad settings, bad key) or could not be reached."""


@dataclass(frozen=True)
class Pod:
    id: str
    status: str  # desiredStatus: RUNNING | EXITED | TERMINATED
    ssh_host: str | None  # None until the pod has booted
    ssh_port: int | None
    cost_per_hr: float | None


def create_body() -> dict:
    # Secure Cloud, SSH only: no HTTP port, so no Jupyter and nothing behind RunPod's proxy. Before the template's
    # /start.sh (which keeps host keys it finds), the volume's host key is installed, so every new pod presents the
    # key pinned in pod_known_hosts. Without one, /start.sh makes a new key and the supervisor refuses the pod.
    start = (
        f"if [ -f {HOST_KEY} ]; then install -m 600 {HOST_KEY} /etc/ssh/"
        f" && install -m 644 {HOST_KEY}.pub /etc/ssh/; fi; exec /start.sh"
    )
    return {
        "name": POD_NAME,
        "cloudType": "SECURE",
        "gpuTypeIds": settings.runpod_gpu_types,
        "gpuTypePriority": "custom",  # in the listed order, not whichever has the most stock
        "gpuCount": 1,
        "dataCenterIds": [settings.runpod_data_center],
        "networkVolumeId": settings.runpod_network_volume_id,
        "volumeMountPath": "/workspace",
        "ports": ["22/tcp"],
        "imageName": settings.runpod_image,
        "containerDiskInGb": 20,
        "dockerStartCmd": ["bash", "-c", start],
    } | ({"allowedCudaVersions": settings.runpod_cuda_versions} if settings.runpod_cuda_versions else {})


def create_pod() -> Pod:
    return _pod(_request("POST", "/pods", json=create_body()).json())


def get_pod(pod_id: str) -> Pod | None:
    """None once the pod is gone."""
    response = _request("GET", f"/pods/{pod_id}", missing_ok=True)
    return None if response.status_code == 404 else _pod(response.json())


def find_pods() -> list[Pod]:
    """The pods this server manages, by name: any left after a crash are deleted at startup."""
    return [_pod(p) for p in _request("GET", "/pods", params={"name": POD_NAME}).json()]


def delete_pod(pod_id: str) -> None:
    """Deleting a pod that is already gone is done, not an error."""
    _request("DELETE", f"/pods/{pod_id}", missing_ok=True)


def _pod(body: dict) -> Pod:
    port = (body.get("portMappings") or {}).get("22")
    return Pod(
        id=body["id"], status=body.get("desiredStatus", ""), ssh_host=body.get("publicIp") or None,
        ssh_port=int(port) if port else None, cost_per_hr=body.get("costPerHr"),
    )


def _request(method: str, path: str, *, missing_ok: bool = False, **kwargs) -> httpx.Response:
    if not settings.runpod_api_key:
        raise RunPodError("no RunPod API key configured (DOCINTEL_RUNPOD_API_KEY)")
    headers = {"Authorization": f"Bearer {settings.runpod_api_key}"}
    try:
        with httpx.Client(base_url=API, transport=transport, timeout=30) as client:
            response = client.request(method, path, headers=headers, **kwargs)
    except httpx.HTTPError as e:
        raise RunPodError(f"{method} {path}: {type(e).__name__}") from e
    if response.status_code == 404 and missing_ok:
        return response
    if response.status_code >= 400:
        raise RunPodError(f"{method} {path}: HTTP {response.status_code}: {response.text[:300]}")
    return response
