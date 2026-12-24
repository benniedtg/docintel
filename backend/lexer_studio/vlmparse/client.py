"""The document VLM server (lexer_studio/gpu/vlmparse_app.py) as a page reader: a page image in, the record that
vlmparse.page.parse_page reads out (tools/vlm_capture.py writes the same record). The model's own prompt text comes
from the server, once per process; none is kept in this repository."""

import base64
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from lexer_studio.config import settings
from lexer_studio.gpu.models import ModelServerTimeout, ModelServerUnavailable
from lexer_studio.vlmparse import image
from lexer_studio.vlmparse.page import OVIS, PADDLE

# The weights each server runs: the revisions lexer_studio/gpu/vlmparse_app.py pins (a test compares them).
REVISIONS = {OVIS: "5836ee09721235682afe7229595b688e7ba750bb", PADDLE: "7eb299a0d1cc8368566523e2f75a2aea95033bb5"}
LAYOUT_MODEL = {"name": "PP-DocLayoutV3", "revision": "241f8bdfc77a7c7bee915a5057aaee58c235a8d3"}
OVIS_PROMPT = "document_structured"
OVIS_MAX_TOKENS = 16384  # the model card's
CROP_MAX_TOKENS = 4096
CROP_WORKERS = 8
POLL_S = 1.0
# PaddleOCR-VL's task prompts by layout label; labels not listed read as text, and PADDLE_SKIP's carry no text.
PADDLE_TASKS = {"table": "Table Recognition:", "chart": "Chart Recognition:", "seal": "Seal Recognition:",
                "display_formula": "Formula Recognition:", "inline_formula": "Formula Recognition:"}
PADDLE_SKIP = {"image", "header_image", "footer_image"}
PADDLE_TEXT = "OCR:"
STARTING = {429, 502, 503, 504}  # a container that is starting, or full
_prompts: dict[tuple[str, str], str] = {}
_prompts_lock = threading.Lock()


class ServerDown(ModelServerUnavailable):
    """The server did not come up within the wait limit, or refuses this client: no page waits for it any more."""


class _Budget:
    """The time one page may take once the server answers: time spent waiting for it to start is added back."""

    def __init__(self, seconds: float):
        self.until = time.monotonic() + seconds

    def remaining(self) -> float:
        return self.until - time.monotonic()


class VlmClient:
    """One model's server. Safe to share between threads."""

    def __init__(self, url: str, model: str, *, api_key: str = "", timeout_s: float = 120.0, wait_s: float = 900.0,
                 transport: httpx.BaseTransport | None = None):
        if model not in REVISIONS:
            raise ValueError(f"no document VLM called {model!r}")
        self.url, self.model, self.revision = url.rstrip("/"), model, REVISIONS[model]
        self.timeout_s, self.wait_s = timeout_s, wait_s
        # vLLM closes a connection idle for 5 s: drop idle ones before it does (as gpu/models.py)
        self._http = httpx.Client(
            base_url=self.url, transport=transport, limits=httpx.Limits(keepalive_expiry=2.0),
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )
        self._lock = threading.Lock()
        self._refused_since: float | None = None  # the first refusal not yet followed by an answer
        self._down = False
        self.waited_s = 0.0  # time spent waiting for the server to start, in all

    def close(self) -> None:
        self._http.close()

    def _refused(self, began: float, budget: _Budget) -> None:
        with self._lock:
            now = time.monotonic()
            self._refused_since = self._refused_since or began
            if now - self._refused_since >= self.wait_s:
                self._down = True
        if self._down:
            raise ServerDown(f"the model server did not answer within {self.wait_s:.0f} s")
        time.sleep(POLL_S)
        budget.until += time.monotonic() - began

    def _answered(self) -> None:
        with self._lock:
            if self._refused_since is not None:
                self.waited_s += time.monotonic() - self._refused_since
                self._refused_since = None

    def _request(self, method: str, path: str, budget: _Budget, **kwargs) -> httpx.Response:
        """The server's answer. While it is starting (it refuses, or is unreachable) the call is repeated every
        second, until wait_s after the first refusal, then ServerDown for this and every later call. No answer within
        the page's time: ModelServerTimeout. Any other 5xx, or a 4xx, is for the caller (the page falls back)."""
        while True:
            if self._down:
                raise ServerDown("the model server is down")
            remaining = budget.remaining()
            if remaining <= 0:
                raise ModelServerTimeout(f"{path}: the page's {self.timeout_s:.0f} s ran out")
            began = time.monotonic()
            try:
                response = self._http.request(
                    method, path, timeout=httpx.Timeout(remaining, connect=min(3.0, remaining)), **kwargs
                )
            except httpx.ReadTimeout as e:
                raise ModelServerTimeout(f"{path}: {type(e).__name__}") from e
            except httpx.HTTPError:
                self._refused(began, budget)
                continue
            if response.status_code in STARTING:
                self._refused(began, budget)
                continue
            if response.status_code in (401, 403, 404):  # a wait does not fix a wrong key or URL
                with self._lock:
                    self._down = True
                raise ServerDown(f"{path}: HTTP {response.status_code}")
            if response.status_code >= 500:
                raise ModelServerUnavailable(f"{path}: HTTP {response.status_code}")
            self._answered()
            response.raise_for_status()
            return response

    def prompt(self, name: str, budget: _Budget) -> str:
        """A prompt of OvisOCR3's snapshot, as the server holds it; fetched once per process and server."""
        with _prompts_lock:
            if (found := _prompts.get((self.url, name))) is not None:
                return found
        text = self._request("GET", f"/prompts/{name}.txt", budget).content.decode("utf-8")
        with _prompts_lock:
            return _prompts.setdefault((self.url, name), text)

    def _chat(self, png: bytes, prompt: str, max_tokens: int, budget: _Budget) -> dict:
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        body = {"model": self.model, "max_tokens": max_tokens, "temperature": 0, "messages": [{
            "role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": prompt}],
        }]}
        reply = self._request("POST", "/v1/chat/completions", budget, json=body).json()
        usage = reply.get("usage") or {}
        return {"text": reply["choices"][0]["message"]["content"], "finish_reason": reply["choices"][0]["finish_reason"],
                "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0)}

    def ovis_record(self, png: bytes, size: tuple[int, int], prompt_name: str = OVIS_PROMPT,
                    timeout_s: float | None = None) -> dict:
        """One OvisOCR3 prompt over the page ("document_structured", or "word_spotting" for a scan's words)."""
        budget = _Budget(self.timeout_s if timeout_s is None else timeout_s)
        prompt = self.prompt(prompt_name, budget)
        began = time.monotonic()
        reply = self._chat(png, prompt, OVIS_MAX_TOKENS, budget)
        return {
            "model": self.model, "revision": self.revision, "prompt_name": prompt_name, "prompt_text": prompt,
            "raw": reply["text"], "finish_reason": reply["finish_reason"], "seconds": time.monotonic() - began,
            "tokens": {"prompt": reply["prompt_tokens"], "completion": reply["completion_tokens"]},
            "image": {"width": size[0], "height": size[1], "dpi": image.DPI},
        }

    def paddle_record(self, png: bytes, size: tuple[int, int], timeout_s: float | None = None) -> dict:
        """PP-DocLayoutV3's boxes for the page, then PaddleOCR-VL's reply for each box's crop."""
        budget = _Budget(self.timeout_s if timeout_s is None else timeout_s)
        began = time.monotonic()
        layout = self._request("POST", "/layout", budget, json={"image": base64.b64encode(png).decode()}).json()
        layout_seconds = time.monotonic() - began
        boxes = [b for r in layout["results"] for b in (r.get("res") or r).get("boxes", [])]
        jobs = [(i, b) for i, b in enumerate(boxes) if b.get("label") not in PADDLE_SKIP]

        def read(job: tuple[int, dict]) -> dict:
            index, box = job
            prompt = PADDLE_TASKS.get(box["label"], PADDLE_TEXT)
            reply = self._chat(image.crop_png(png, box["coordinate"]), prompt, CROP_MAX_TOKENS, budget)
            return {"box_index": index, "label": box["label"], "prompt_text": prompt, "raw": reply["text"],
                    "finish_reason": reply["finish_reason"],
                    "tokens": {"prompt": reply["prompt_tokens"], "completion": reply["completion_tokens"]}}

        with ThreadPoolExecutor(CROP_WORKERS) as pool:
            crops = list(pool.map(read, jobs))
        tokens = {k: sum(c["tokens"][k] for c in crops) for k in ("prompt", "completion")}
        return {
            "model": self.model, "revision": self.revision, "prompt_name": "layout+crops", "prompt_text": None,
            "raw": None, "layout": layout, "crops": crops, "layout_seconds": layout_seconds,
            "seconds": time.monotonic() - began, "tokens": tokens, "layout_model": LAYOUT_MODEL,
            "image": {"width": size[0], "height": size[1], "dpi": image.DPI},
        }

    def read_page(self, png: bytes, size: tuple[int, int], *, page: int = 0, timeout_s: float | None = None) -> dict:
        """The record vlmparse.page.parse_page reads, for a page image. `page` (1-based) is for readers that
        answer by page; this one ignores it."""
        if self.model == OVIS:
            return self.ovis_record(png, size, OVIS_PROMPT, timeout_s)
        return self.paddle_record(png, size, timeout_s)


def from_settings() -> VlmClient:
    """The client for parse mode "vision". ModelServerUnavailable when no server URL is set."""
    if not settings.vlm_parser_url:
        raise ModelServerUnavailable("no vlm_parser_url is set")
    return VlmClient(
        settings.vlm_parser_url, settings.vlm_parser_model, api_key=settings.model_api_key,
        timeout_s=settings.vlm_parser_page_timeout_s, wait_s=settings.vlm_parser_wait_s,
    )
