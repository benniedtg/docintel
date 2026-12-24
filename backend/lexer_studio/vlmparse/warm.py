"""Start the document VLM's server before a vision job needs it: a cold container takes minutes (docs/m4-plan.md, B5).

`start()` returns at once and never raises: one background thread asks the server's /health, which makes the platform
start a container if none runs. The job's own client waits for the server up to settings.vlm_parser_wait_s.
"""

import logging
import threading

import httpx

from lexer_studio.config import settings

log = logging.getLogger(__name__)


def ping(url: str, api_key: str, timeout_s: float, transport: httpx.BaseTransport | None = None) -> bool:
    """One request to the server's /health, with the authorization the parse client sends. False on any failure."""
    try:
        response = httpx.Client(
            base_url=url.rstrip("/"), timeout=timeout_s, transport=transport,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        ).get("/health")
        return response.is_success
    except Exception as e:  # noqa: BLE001 (a warm-up is best effort: the job waits for the server by itself)
        log.info("vision warm-up: the model server did not answer (%s)", type(e).__name__)
        return False


def start() -> None:
    """Warm the server in the background; does nothing when no vlm_parser_url is set."""
    try:
        if not settings.vlm_parser_url:
            return
        threading.Thread(
            target=ping, args=(settings.vlm_parser_url, settings.model_api_key, settings.vlm_parser_wait_s),
            name="vision-warm-up", daemon=True,
        ).start()
    except Exception as e:  # noqa: BLE001 (it must never fail the request that queued the job)
        log.info("vision warm-up not started (%s)", type(e).__name__)
