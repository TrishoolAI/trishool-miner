"""Read one request's five final-prompt vectors over the private engine link.

The one-use ticket never appears in the response. Unavailable data must not
turn a successfully generated answer into a retry.
"""

from __future__ import annotations

import asyncio
import base64
from typing import Any
from urllib.parse import urlsplit

import httpx

PORT = 8002
WIDTH = 6144
LAYERS = (82, 88, 94, 100, 106)
# A one-token answer can end before the engine's copy to host memory is marked done.
TRIES = 4
RETRY_S = 0.05


def _endpoint(base: str) -> str:
    parts = urlsplit(base)
    return f"{parts.scheme or 'http'}://{parts.hostname or 'engine'}:{PORT}/take"


async def _post(client: httpx.AsyncClient, base: str, ticket: str) -> httpx.Response | None:
    try:
        return await client.post(
            _endpoint(base), content=ticket.encode("ascii"), timeout=1.0, follow_redirects=False
        )
    except httpx.HTTPError:
        return None


async def drop(client: httpx.AsyncClient, base: str, ticket: str) -> None:
    """Take the sample and throw it away: the answer ended without needing it."""
    await _post(client, base, ticket)


async def take(client: httpx.AsyncClient, base: str, ticket: str, prompt: int) -> dict[str, Any]:
    unavailable = {"status": "unavailable"}
    if type(prompt) is not int or prompt < 1:
        return unavailable
    response = await _post(client, base, ticket)
    for _ in range(TRIES - 1):
        if response is None or response.status_code != 404:
            break
        await asyncio.sleep(RETRY_S)
        response = await _post(client, base, ticket)
    if (
        response is None
        or response.status_code != 200
        or response.headers.get("x-prompt-tokens") != str(prompt)
        or len(response.content) != 2 * len(LAYERS) * WIDTH
    ):
        return unavailable
    return {
        "status": "ok",
        "layers": LAYERS,
        "position": prompt - 1,
        "shape": (len(LAYERS), WIDTH),
        "dtype": "bfloat16-le",
        "encoding": "base64",
        "data": base64.b64encode(response.content).decode("ascii"),
    }
