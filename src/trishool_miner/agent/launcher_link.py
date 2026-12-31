"""The agent's side of the v1 box launcher: read what the launcher runs, ask it
for an engine-only restart (self-heal), and relay an admin-signed order the platform carried. The
agent never signs, reads or changes an order: its bytes reach /order whole, and the launcher alone
checks them. Every call is short and local; a launcher that does not answer reads as None."""

import logging
from typing import Any

import httpx

log = logging.getLogger(__name__)
CALL_TIMEOUT_S = 5.0
ACCEPTED = "accepted"
UNREACHABLE = "launcher_unreachable"
# The launcher's refusals a relayed order's result names (box_protocol_v1.md "Launcher order
# relay"); any other answer is launcher_error.
REFUSALS = frozenset(
    {
        "bad_signature",
        "not_this_launcher",
        "expired",
        "bad_order",
        "replay",
        "busy",
        "training_open",
        "training_open_now",
        "training_not_open",
        "v2_not_configured",
        "permit_mismatch",
        "permit_expired",
        "permit_bad_challenge",
        "permit_bad_origin",
        "permit_bad_rp",
        "permit_no_user_check",
        "permit_bad_signature",
        "permit_used",
        "admin_unknown",
        "admin_list_behind",
        "job_ended",
        "engine_not_listed",
        "engine_list_missing",
        "admin_list_bad_signature",
        "admin_list_bad_version",
        "admin_list_bad_prev_hash",
        "admin_list_too_small",
        "engine_list_bad_signature",
        "engine_list_bad_version",
    }
)


def relay_code(answer: str) -> str:
    """The order_result code for the launcher's answer to a relayed order."""
    if answer == ACCEPTED:
        return "ok"
    if answer == UNREACHABLE:
        return "launcher_unavailable"
    return f"launcher_{answer}" if answer in REFUSALS else "launcher_error"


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

    async def send_order(self, text: str) -> str:
        """Relays an admin-signed order's text, byte for byte: `accepted`, the launcher's
        refusal code, or launcher_unreachable."""
        try:
            response = await self._http.post(
                self._base + "/order",
                content=text.encode(),
                headers={"Content-Type": "application/json"},
            )
        except httpx.HTTPError:
            return UNREACHABLE
        return _answer(response)

    async def restart_engine(self) -> str:
        """`accepted`, the launcher's refusal code (training_open, busy, too_soon), or
        launcher_unreachable."""
        try:
            response = await self._http.post(self._base + "/engine/restart")
        except httpx.HTTPError:
            return UNREACHABLE
        return _answer(response)


def _answer(response: httpx.Response) -> str:
    if response.status_code == 202:
        return ACCEPTED
    try:
        return str(response.json()["error"]["code"])
    except (ValueError, KeyError, TypeError):
        return UNREACHABLE
