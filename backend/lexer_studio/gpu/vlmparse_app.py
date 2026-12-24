"""The document VLMs of M4 Part B (docs/m4-plan.md), each in its own container on its own GPU. Vision parsing sends
pages to `ovisocr3` (docs/deploy.md, "Vision parsing"); `paddleocr-vl` stays for measurements. Nothing here is imported
by the parse path. Without LEXER_STUDIO_VLMPARSE_APP this deploys the dev app, lexer-studio-vlmparse-dev; production is
lexer-studio-vlmparse.

- `ovisocr3`: OvisOCR3 under `vllm serve` (OpenAI chat completions). The model's prompt files are served read-only at
  /prompts/<name>.txt so the capture tool records the exact text the pinned snapshot holds.
- `paddleocr-vl`: PaddleOCR-VL-1.6 under `vllm serve`, and PP-DocLayoutV3 under the PaddlePaddle runtime. They live in
  separate Python environments (Paddle pins CUDA libraries that vLLM's torch pins differently). /layout takes a page
  image and returns the layout model's boxes, labels, scores and reading order; the caller sends each crop to the VL
  model with PaddleOCR-VL's task prompts.

Both fetch only the three pinned repositories, at image build. The processes run offline (HF_HUB_OFFLINE) from local
directories, and Paddle's model-source check is off, so nothing else is downloaded. Neither model runs remote code.
Modal's proxy auth is in front (LEXER_STUDIO_MODEL_API_KEY, as models.py sends it). A container stops a minute after its
last request. From backend/:

    .venv/bin/modal deploy -m lexer_studio.gpu.vlmparse_app
    .venv/bin/modal app stop -y lexer-studio-vlmparse-dev
    LEXER_STUDIO_VLMPARSE_APP=lexer-studio-vlmparse .venv/bin/modal deploy -m lexer_studio.gpu.vlmparse_app  # production
"""

import os
import subprocess
import time
import urllib.request

import modal

APP = os.environ.get("LEXER_STUDIO_VLMPARSE_APP", "lexer-studio-vlmparse-dev")
ROUTING_REGION = os.environ.get("LEXER_STUDIO_MODELS_ROUTING_REGION", "ap-southeast-2")
COMPUTE_REGION = os.environ.get("LEXER_STUDIO_MODELS_COMPUTE_REGION", "ap") or None

VLLM_VERSION = "0.32.0"  # as models_app
PADDLEPADDLE_GPU = "3.3.1"  # CUDA 12.6 build, from Paddle's own index
PADDLEX = "3.8.0"
PADDLE_INDEX = "https://www.paddlepaddle.org.cn/packages/stable/cu126/"
OVIS = ("ATH-MaaS/OvisOCR3", "5836ee09721235682afe7229595b688e7ba750bb")
PADDLE_VL = ("PaddlePaddle/PaddleOCR-VL-1.6", "7eb299a0d1cc8368566523e2f75a2aea95033bb5")
PADDLE_LAYOUT = ("PaddlePaddle/PP-DocLayoutV3", "241f8bdfc77a7c7bee915a5057aaee58c235a8d3")
MODELS = "/opt/models"
OVIS_DIR, PADDLE_VL_DIR, PADDLE_LAYOUT_DIR = (f"{MODELS}/{name}" for name in ("ovisocr3", "paddleocr-vl", "pp-doclayoutv3"))
OVIS_NAME, PADDLE_VL_NAME = "ovisocr3", "paddleocr-vl"
PORT = 8000  # nginx; the processes listen on 127.0.0.1 only
VLLM_PORT, LAYOUT_PORT = 18003, 18004
CACHE = "/cache"  # compiled kernels, kept for the next container
# GPU types in order of preference, as parse_app: Modal tries an A10 first, then an L40S (about 1.5x the price per
# hour). `ap` had no free A10 for hours on 2026-12-13, and for over 10 minutes on 2026-12-14.
GPUS = ["A10", "L40S"]

base = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("nginx", "curl", "libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("uv==0.13.5")
    .run_commands(f"uv pip install --system vllm=={VLLM_VERSION}")
    .env({"HF_HOME": "/opt/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"})
)
offline = {
    "HF_HUB_OFFLINE": "1", "VLLM_CACHE_ROOT": f"{CACHE}/vllm", "CUDA_CACHE_PATH": f"{CACHE}/cuda",
    "CUDA_CACHE_MAXSIZE": "4294967296", "TRITON_CACHE_DIR": f"{CACHE}/triton", "TORCHINDUCTOR_COMPILE_THREADS": "1",
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}


def _download(model: tuple[str, str], directory: str) -> str:
    return f"hf download {model[0]} --revision {model[1]} --local-dir {directory}"


ovis_image = base.run_commands(_download(OVIS, OVIS_DIR)).env(offline)
paddle_image = (
    base.run_commands(_download(PADDLE_VL, PADDLE_VL_DIR), _download(PADDLE_LAYOUT, PADDLE_LAYOUT_DIR))
    .run_commands(
        "uv venv /opt/paddle --python 3.12",
        # Paddle's index carries the wheel; its CUDA runtime dependencies come from PyPI
        f"uv pip install --python /opt/paddle/bin/python paddlepaddle-gpu=={PADDLEPADDLE_GPU} "
        f"--index-url {PADDLE_INDEX} --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match",
        f"uv pip install --python /opt/paddle/bin/python 'paddlex[ocr-core]=={PADDLEX}'",
    )
    .env({**offline, "PADDLE_PDX_DISABLE_MODEL_SOURCE_CONNECTIVITY_CHECK": "True", "PADDLE_PDX_CACHE_HOME": "/tmp/pdx"})
)
cache = modal.Volume.from_name(f"{APP}-cache", create_if_missing=True)
app = modal.App(APP)


def _nginx(upstreams: dict[str, int], routes: str) -> str:
    servers = "\n".join(f"  upstream {name} {{ server 127.0.0.1:{port}; keepalive 8; }}" for name, port in upstreams.items())
    return f"""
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
  proxy_read_timeout 600s;
  proxy_send_timeout 600s;
{servers}
  server {{
    listen {PORT};
{routes}
    location = /health {{ return 200 "ok\\n"; }}
    location / {{ return 404; }}
  }}
}}
"""


OVIS_ROUTES = f"""    location = /v1/chat/completions {{ proxy_pass http://vlm; }}
    location /prompts/ {{ alias {OVIS_DIR}/prompts/; default_type "text/plain; charset=utf-8"; }}"""
PADDLE_ROUTES = """    location = /v1/chat/completions { proxy_pass http://vlm; }
    location = /layout { proxy_pass http://layout; }"""

# Runs in the Paddle environment: PP-DocLayoutV3 from its pinned directory, one page image in, boxes out.
LAYOUT_SERVER = f'''
import base64, io, json, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image
from paddlex import create_model

model = create_model(model_name="PP-DocLayoutV3", model_dir="{PADDLE_LAYOUT_DIR}", device="gpu:0")
lock = threading.Lock()


def plain(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body):
        data = body if isinstance(body, bytes) else json.dumps(body, default=plain).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, b'"ok"')

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        image = Image.open(io.BytesIO(base64.b64decode(request["image"]))).convert("RGB")
        with lock:
            results = list(model.predict(np.asarray(image)[:, :, ::-1], batch_size=1))
        self._send(200, {{"image_size": list(image.size), "results": [r.json for r in results]}})


ThreadingHTTPServer(("127.0.0.1", {LAYOUT_PORT}), Handler).serve_forever()
'''


class _Server:
    """Common start and stop: processes are started in order, stopped in reverse, nginx last."""

    procs: list[subprocess.Popen]

    def _vllm(self, directory: str, name: str, args: list[str]):
        began = time.time()
        proc = subprocess.Popen(["vllm", "serve", directory, "--served-model-name", name, "--host", "127.0.0.1",
                                 "--port", str(VLLM_PORT), "--disable-uvicorn-access-log", *args], env=dict(os.environ))
        self.procs.append(proc)
        _wait_healthy(VLLM_PORT, proc, "vllm")
        print(f"vllm ready in {time.time() - began:.0f} s", flush=True)

    def _nginx(self, upstreams: dict[str, int], routes: str):
        with open("/tmp/nginx.conf", "w") as f:
            f.write(_nginx(upstreams, routes))
        self.procs.append(subprocess.Popen(["nginx", "-c", "/tmp/nginx.conf", "-g", "daemon off;"]))

    def _stop(self):
        for proc in reversed(self.procs):
            proc.terminate()
        for proc in self.procs:
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
        cache.commit()


@app.server(image=ovis_image, gpu=GPUS, cpu=4.0, memory=32768, port=PORT, volumes={CACHE: cache}, name=OVIS_NAME,
            startup_timeout=900, scaledown_window=60, max_containers=1,
            routing_region=ROUTING_REGION, compute_region=COMPUTE_REGION)
class OvisOcr(_Server):
    @modal.enter()
    def start(self):
        self.procs = []
        # One or two images per prompt, as the card's example; its pixel limits go in each request (mm_processor_kwargs).
        self._vllm(OVIS_DIR, OVIS_NAME, [
            "--gpu-memory-utilization", "0.8", "--max-model-len", "24576", "--max-num-seqs", "8",
            "--gdn-prefill-backend", "triton", "--limit-mm-per-prompt", '{"image": 2, "video": 0}',
            "--default-chat-template-kwargs", '{"enable_thinking": false}',
        ])
        self._nginx({"vlm": VLLM_PORT}, OVIS_ROUTES)

    @modal.exit()
    def stop(self):
        self._stop()


@app.server(image=paddle_image, gpu=GPUS, cpu=4.0, memory=32768, port=PORT, volumes={CACHE: cache}, name=PADDLE_VL_NAME,
            startup_timeout=900, scaledown_window=60, max_containers=1,
            routing_region=ROUTING_REGION, compute_region=COMPUTE_REGION)
class PaddleOcrVl(_Server):
    @modal.enter()
    def start(self):
        self.procs = []
        # No --trust-remote-code: vLLM's own PaddleOCR-VL implementation, or the start fails. The VL model takes
        # 55% of the card and the layout model the rest; vLLM claims its share first.
        self._vllm(PADDLE_VL_DIR, PADDLE_VL_NAME, [
            "--gpu-memory-utilization", "0.55", "--max-model-len", "8192", "--max-num-seqs", "16",
            "--max-num-batched-tokens", "16384", "--no-enable-prefix-caching", "--mm-processor-cache-gb", "0",
        ])
        with open("/tmp/layout_server.py", "w") as f:
            f.write(LAYOUT_SERVER)
        began = time.time()
        layout = subprocess.Popen(["/opt/paddle/bin/python", "/tmp/layout_server.py"], env=dict(os.environ))
        self.procs.append(layout)
        _wait_healthy(LAYOUT_PORT, layout, "layout", path="/")
        print(f"layout ready in {time.time() - began:.0f} s", flush=True)
        self._nginx({"vlm": VLLM_PORT, "layout": LAYOUT_PORT}, PADDLE_ROUTES)

    @modal.exit()
    def stop(self):
        self._stop()


def _wait_healthy(port: int, proc: subprocess.Popen, name: str, path: str = "/health", timeout_s: float = 800) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited ({proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2):
                return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"{name} not healthy after {timeout_s:.0f} s")
