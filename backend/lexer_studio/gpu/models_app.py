"""The model server on Modal (docs/modal-models-plan.md): the embedding model, the reranker and the VLM as three vLLM
processes in one container on one GPU (an A10, or an L40S when no A10 is free), with the versions, revisions, flags
and memory shares the RunPod pod ran (docs/model-server.md). nginx on the server's port sends each path to its process:
/v1/embeddings, /v1/rerank, /v1/chat/completions and the VLM's /tokenize, so LEXER_STUDIO_EMBEDDING_URL, _RERANKER_URL
and _VLM_URL all name this server's one URL. Modal's proxy auth stands in front of it: LEXER_STUDIO_MODEL_API_KEY holds a
proxy token, "<wk-id>.<ws-secret>", which models.py already sends as `Authorization: Bearer`. Nothing logs requests,
and no document text is written to disk.

A container's first start on a host saves a GPU memory snapshot (Modal's, in alpha), as Modal's vLLM example does:
the three processes start, answer one request each, and go to sleep (vLLM's sleep mode moves their weights to CPU
memory and drops their caches). Later starts restore that snapshot and wake the processes, instead of loading and
compiling the models again. A request starts a container when none runs and is answered 503 until it is ready; the
container stops a minute after its last request. From backend/:

    .venv/bin/modal deploy -m lexer_studio.gpu.models_app

LEXER_STUDIO_MODELS_APP, _ROUTING_REGION and _COMPUTE_REGION name other apps and regions for measurements (Phase 2 of the
plan). A routing region is fixed when an app is first deployed. For M3's measurements (docs/m3-plan.md, Phase 6),
LEXER_STUDIO_MODELS_GPUS narrows the GPU list (for example "A10") and LEXER_STUDIO_MODELS_VLM_ARGS adds `vllm serve` flags to
the VLM, a JSON list after its own flags, so a repeated option such as --max-model-len overrides them. An app named
otherwise keeps its compiled kernels in its own volume.
"""

import json
import os
import subprocess
import time
import urllib.request

import modal

from lexer_studio.gpu.contract import MODELS_APP


APP = os.environ.get("LEXER_STUDIO_MODELS_APP", MODELS_APP)
# Sydney ingress, Asia-Pacific compute (x1.15): the nearest to the VPS in Australia, which has no GPU capacity of
# these types (docs/model-server.md §4, 2026-11-25).
ROUTING_REGION = os.environ.get("LEXER_STUDIO_MODELS_ROUTING_REGION", "ap-southeast-2")
COMPUTE_REGION = os.environ.get("LEXER_STUDIO_MODELS_COMPUTE_REGION", "ap") or None

VLLM_VERSION = "0.32.0"
EMBEDDING = ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3")
RERANKER = ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473")
VLM = ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
# vLLM's score template for the original Qwen3-Reranker, from the same release as the server.
TEMPLATE_URL = ("https://raw.githubusercontent.com/vllm-project/vllm/"
                f"v{VLLM_VERSION}/examples/pooling/score/template/qwen3_reranker.jinja")
TEMPLATE = "/opt/qwen3_reranker.jinja"
PORT = 8000  # nginx; the processes listen on 127.0.0.1 only
EMBEDDING_PORT, RERANKER_PORT, VLM_PORT = 18001, 18002, 18003
PORTS = (EMBEDDING_PORT, RERANKER_PORT, VLM_PORT)
CACHE = "/cache"  # compiled kernels (vLLM, CUDA, Triton), kept for the next container
# 24 GB or more: the three models took 21,078 of 24,564 MiB on a 24 GB card (2026-11-17)
GPUS = os.environ.get("LEXER_STUDIO_MODELS_GPUS", "A10,L40S").split(",")
VLM_ARGS: list[str] = json.loads(os.environ.get("LEXER_STUDIO_MODELS_VLM_ARGS") or "[]")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("nginx", "curl")
    .pip_install("uv==0.13.5")
    .run_commands(f"uv pip install --system vllm=={VLLM_VERSION}")
    .env({"HF_HOME": "/opt/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"})
    .run_commands(*(f"hf download {model} --revision {revision}" for model, revision in (EMBEDDING, RERANKER, VLM)))
    .run_commands(f"curl -fsSL {TEMPLATE_URL} -o {TEMPLATE}")
    .env({"HF_HUB_OFFLINE": "1",  # serve exactly what the image holds
          "VLLM_CACHE_ROOT": f"{CACHE}/vllm", "CUDA_CACHE_PATH": f"{CACHE}/cuda", "CUDA_CACHE_MAXSIZE": "4294967296",
          "TRITON_CACHE_DIR": f"{CACHE}/triton",
          "VLLM_SERVER_DEV_MODE": "1",  # the /sleep and /wake_up routes, on 127.0.0.1 only: nginx doesn't pass them
          "TORCHINDUCTOR_COMPILE_THREADS": "1"})  # Modal's vLLM snapshot example: torch.compile fits snapshots
)
# start() reads the VLM flags in the container, and the cache volume follows the app: a measurement app's settings
# go into its image. Unset, the image is the production one.
MEASURING = {k: os.environ[k] for k in ("LEXER_STUDIO_MODELS_APP", "LEXER_STUDIO_MODELS_VLM_ARGS") if os.environ.get(k)}
if MEASURING:
    image = image.env(MEASURING)
cache = modal.Volume.from_name(f"{APP}-cache", create_if_missing=True)  # lexer-studio-models-cache in production
app = modal.App(APP)

NGINX = f"""
worker_processes 1;
pid /tmp/nginx.pid;
error_log stderr warn;
events {{ worker_connections 1024; }}
http {{
  access_log off;
  client_body_temp_path /tmp/nginx-body;
  proxy_temp_path /tmp/nginx-proxy;
  fastcgi_temp_path /tmp/nginx-fastcgi;
  uwsgi_temp_path /tmp/nginx-uwsgi;
  scgi_temp_path /tmp/nginx-scgi;
  client_max_body_size 64m;
  proxy_http_version 1.1;
  proxy_set_header Connection "";
  proxy_read_timeout 300s;
  proxy_send_timeout 300s;
  upstream embedding {{ server 127.0.0.1:{EMBEDDING_PORT}; keepalive 8; }}
  upstream reranker {{ server 127.0.0.1:{RERANKER_PORT}; keepalive 8; }}
  upstream vlm {{ server 127.0.0.1:{VLM_PORT}; keepalive 8; }}
  server {{
    listen {PORT};
    location = /v1/embeddings {{ proxy_pass http://embedding; }}
    location = /v1/rerank {{ proxy_pass http://reranker; }}
    location = /v1/chat/completions {{ proxy_pass http://vlm; }}
    location = /tokenize {{ proxy_pass http://vlm; }}
    location = /health {{ return 200 "ok\\n"; }}
    location / {{ return 404; }}
  }}
}}
"""


@app.server(image=image, gpu=GPUS, cpu=4.0, memory=32768, port=PORT, volumes={CACHE: cache},
            startup_timeout=900, scaledown_window=60, max_containers=1,
            routing_region=ROUTING_REGION, compute_region=COMPUTE_REGION,
            enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True})
class Models:
    @modal.enter(snap=True)
    def start(self):
        """Before the snapshot: the three processes one after another, each claiming its GPU memory before the next
        measures what is free (the VLM last, with half the GPU); one request each, so the snapshot holds what the
        first request compiles; then all three asleep."""
        self.started = time.time()
        self.procs: list[subprocess.Popen] = []
        common = ["--host", "127.0.0.1", "--disable-uvicorn-access-log", "--max-model-len", "8192",
                  "--enable-sleep-mode"]
        pooling = [*common, "--runner", "pooling", "--gpu-memory-utilization", "0.2"]
        self._serve("embedding", EMBEDDING, EMBEDDING_PORT, pooling)
        self._serve("reranker", RERANKER, RERANKER_PORT, [
            *pooling, "--chat-template", TEMPLATE, "--hf-overrides",
            '{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],'
            '"is_original_qwen3_reranker":true}',
        ])
        # One image per prompt, no video; thinking off server-wide. 16 sequences: at vLLM's default of 256, memory
        # profiling runs out in half of 24 GB. vLLM's own sampler: FlashInfer's compiles a kernel at warmup.
        self._serve("vlm", VLM, VLM_PORT, [
            *common, "--gpu-memory-utilization", "0.5", "--max-num-seqs", "16",
            "--limit-mm-per-prompt", '{"image": 1, "video": 0}',
            "--default-chat-template-kwargs", '{"enable_thinking": false}', *VLM_ARGS,
        ], env={"VLLM_USE_FLASHINFER_SAMPLER": "0"})
        _warm_up()
        for port in PORTS:
            _post(port, "/sleep?level=1")
        print(f"models started and asleep in {time.time() - self.started:.0f} s", flush=True)

    @modal.enter(snap=False)
    def wake(self):
        """After a restore, or right after start() on a start that saves the snapshot: wake the three processes,
        then open nginx. Modal sends no request before this returns."""
        began = time.time()
        for port in PORTS:
            _post(port, "/wake_up")
        for port in PORTS:
            _wait_healthy(port)
        with open("/tmp/nginx.conf", "w") as f:
            f.write(NGINX)
        self.procs.append(subprocess.Popen(["nginx", "-c", "/tmp/nginx.conf", "-g", "daemon off;"]))
        print(f"models awake in {time.time() - began:.0f} s", flush=True)

    def _serve(self, name: str, model: tuple[str, str], port: int, args: list[str], env: dict | None = None):
        began = time.time()
        proc = subprocess.Popen(["vllm", "serve", model[0], "--revision", model[1], "--port", str(port), *args],
                                env={**os.environ, **(env or {})})
        self.procs.append(proc)
        _wait_healthy(port, proc, name)
        print(f"{name} ready in {time.time() - began:.0f} s", flush=True)

    @modal.exit()
    def stop(self):
        for proc in reversed(self.procs):
            proc.terminate()
        for proc in self.procs:
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
        cache.commit()


def _post(port: int, path: str, body: dict | None = None, timeout: float = 120) -> bytes:
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST",
                                     data=json.dumps(body).encode() if body is not None else b"",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _wait_healthy(port: int, proc: subprocess.Popen | None = None, name: str = "", timeout_s: float = 600) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{name} exited ({proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"port {port} not healthy after {timeout_s:.0f} s")


def _warm_up() -> None:
    """One request per process, the kinds Lexer Studio sends, on synthetic text: an embedding, a rerank, and a VLM
    reply to a schema-constrained prompt and to an image. Both VLM requests ask for logprobs, as models.py's do: without
    them the first real request compiles a Triton kernel (_topk_log_softmax_kernel) after every restore."""
    import base64
    import io

    from PIL import Image

    _post(EMBEDDING_PORT, "/v1/embeddings", {"model": EMBEDDING[0], "input": ["warm up"], "encoding_format": "base64"})
    _post(RERANKER_PORT, "/v1/rerank", {"model": RERANKER[0], "query": "warm up", "documents": ["warm", "up"]})
    schema = {"type": "object", "properties": {"found": {"type": "boolean"}}, "required": ["found"]}
    _post(VLM_PORT, "/v1/chat/completions", {
        "model": VLM[0], "messages": [{"role": "user", "content": "Is the sky blue? Answer in JSON."}],
        "max_tokens": 16, "temperature": 0, "logprobs": True, "structured_outputs": {"json": schema},
    })
    png = io.BytesIO()
    Image.new("L", (64, 64), 255).save(png, "PNG")
    url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
    _post(VLM_PORT, "/v1/chat/completions", {
        "model": VLM[0], "max_tokens": 4, "temperature": 0, "logprobs": True,
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                  {"type": "text", "text": "What is in this image?"}]}],
    })
