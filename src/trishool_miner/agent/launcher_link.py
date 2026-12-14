"""The agent's side of the v1 box launcher (Brewhall #200): read what the launcher runs, and ask it
for an engine-only restart (self-heal). The agent never signs orders; admin-signed orders reach the
launcher whole. Every call is short and local; a launcher that does not answer reads as None."""

import logging
from typing import Any

import httpx

log = logging.getLogger(__name__)
CALL_TIMEOUT_S = 5.0
ACCEPTED = "accepted"
UNREACHABLE = "launcher_unreachable"


class LauncherLink:
    def __init__(self, base_url: str, http: httpx.AsyncClient | None = None) -> None:
        self._base = base_url.rstrip("/")
        self._http = http or httpx.AsyncClient(timeout=httpx.Timeout(CALL_TIMEOUT_S))

    async def state(self) -> dict[str, Any] | None:
        try:
            response = await self._http.get(self._base + "/state")
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError):
            log.debug("launcher_state_unreadable", exc_info=True)
            return None
        return body if isinstance(body, dict) else None

    async def restart_engine(self) -> str:
        """`accepted`, the launcher's refusal code (training_open, busy, too_soon), or
        launcher_unreachable."""
        try:
            response = await self._http.post(self._base + "/engine/restart")
        except httpx.HTTPError:
            return UNREACHABLE
        if response.status_code == 202:
            return ACCEPTED
        try:
            return str(response.json()["error"]["code"])
        except (ValueError, KeyError, TypeError):
            return UNREACHABLE
