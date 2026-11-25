"""RunPod REST client (API v2) for the managed model server (docs/model-server.md): pods on the model volume, created
when retrieval needs them and deleted when idle. Only pod settings go through this API, never document text."""

from dataclasses import dataclass

import httpx

from docintel.config import settings

API = "https://api.runpod.io/v2"  # v1 (rest.runpod.io) was retired on 2026-11-15
HOST_KEY = "/workspace/docintel-models/ssh/ssh_host_ed25519_key"  # scripts/model_server.sh hostkey writes it

transport: httpx.BaseTransport | None = None  # tests swap in an httpx.MockTransport


class RunPodError(Exception):
    """The API refused the request (no GPU free, bad settings, bad key) or could not be reached."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status  # the HTTP status of a refusal; None when RunPod could not be reached


@dataclass(frozen=True)
class Pod:
    id: str
    status: str  # PROVISIONING | STARTING | RUNNING | EXITED | ERROR | TERMINATED
    ssh_host: str | None  # None until the pod has booted
    ssh_port: int | None
    cost_per_hr: float | None


def create_body(gpu: str) -> dict:
    # Secure Cloud, SSH only: no HTTP port, so no Jupyter and nothing behind RunPod's proxy. Before the template's
    # /start.sh (which keeps host keys it finds), the volume's host key is installed, so every new pod presents the
    # key pinned in pod_known_hosts. Without one, /start.sh makes a new key and the supervisor refuses the pod.
    # startSsh passes the account's SSH public keys to /start.sh (PUBLIC_KEY).
    start = (
        f"if [ -f {HOST_KEY} ]; then install -m 600 {HOST_KEY} /etc/ssh/"
        f" && install -m 644 {HOST_KEY}.pub /etc/ssh/; fi; exec /start.sh"
    )
    cuda = {"allowedCudaVersions": settings.runpod_cuda_versions} if settings.runpod_cuda_versions else {}
    return {
        "name": settings.runpod_pod_name,
        "cloud": "SECURE",
        "gpu": {"id": gpu, "count": 1, **cuda},
        "dataCenterIds": [settings.runpod_data_center],
        "mounts": {"network": [{"volumeId": settings.runpod_network_volume_id, "path": "/workspace"}]},
        "ports": ["22/tcp"],
        "image": settings.runpod_image,
        "disk": 20,
        "cmd": ["bash", "-c", start],
        "startSsh": True,
    }


def create_pod() -> Pod:
    """A pod on the first of runpod_gpu_types that can be placed. The API places one GPU type per request: a 400 (that
    type can't be placed in the data center) or a 403 (no access to its pool) moves on to the next; any other refusal
    (no balance, a bad request) ends the search."""
    error = RunPodError("no GPU types configured (DOCINTEL_RUNPOD_GPU_TYPES)")
    for gpu in settings.runpod_gpu_types:
        try:
            return _pod(_request("POST", "/pods", json=create_body(gpu)).json())
        except RunPodError as e:
            if e.status not in (400, 403):
                raise
            error = e
    raise error


def get_pod(pod_id: str) -> Pod | None:
    """None once the pod is gone."""
    response = _request("GET", f"/pods/{pod_id}", missing_ok=True)
    return None if response.status_code == 404 else _pod(response.json())


def find_pods() -> list[Pod]:
    """The pods this server manages, by name: any left after a crash are deleted at startup. Listed pods carry no SSH
    address (get_pod has it)."""
    pods, params = [], {}
    while True:
        body = _request("GET", "/pods", params=params).json()
        pods += [_pod(p) for p in body["pods"] if p.get("name") == settings.runpod_pod_name]
        if not body["pagination"]["nextCursor"]:
            return pods
        params = {"cursor": body["pagination"]["nextCursor"]}


def delete_pod(pod_id: str) -> None:
    """Deleting a pod that is already gone is done, not an error."""
    _request("DELETE", f"/pods/{pod_id}", missing_ok=True)


def _pod(body: dict) -> Pod:
    direct = (body.get("ssh") or {}).get("direct") or {}  # null until the pod runs with 22/tcp mapped
    return Pod(
        id=body["id"], status=body.get("status", ""), ssh_host=direct.get("host") or None,
        ssh_port=direct.get("port"), cost_per_hr=body.get("cost"),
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
        raise RunPodError(f"{method} {path}: HTTP {response.status_code}: {response.text[:300]}", response.status_code)
    return response
