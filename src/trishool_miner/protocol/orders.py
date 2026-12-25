"""The box's check of orders from the platform (drain, load model, restart engine,
re-check), signed by its control key. Each names the box's session key and expires 60 s
after it was made; a box obeys an order once, and only while it is fresh."""

from typing import Any

from trishool_miner.protocol import signing
from trishool_miner.protocol.errors import ProtocolError
from trishool_miner.protocol.messages import check_body

ORDER_TTL_MS = 60_000
CLOCK_SKEW_MS = 30_000
ACTIONS = frozenset(
    {
        "drain",
        "load_model",
        "restart_engine",
        "recheck",
        "clean",
        "training",
        "launcher_order",
        "served_name_update",
    }
)


def within_clock(expires_at: int, now_ms: int) -> bool:
    """True when `expires_at` is at most 30 s in the past, or at most 90 s in the future.

    The platform sets `expires_at` to now + 60 s. The extra 30 s each way is clock drift.
    """
    return now_ms - CLOCK_SKEW_MS <= expires_at <= now_ms + ORDER_TTL_MS + CLOCK_SKEW_MS


class OrderGuard:
    """The box's check of each order: our control key, addressed to this box, fresh, and
    not seen before. Seen orders are forgotten once they could no longer be fresh."""

    def __init__(self, control_public_key: str, session_public_key: str) -> None:
        self._control_public_key = control_public_key
        self._session_public_key = session_public_key
        self._seen: dict[str, int] = {}

    def check(self, order: dict[str, Any], *, now_ms: int) -> dict[str, Any]:
        signing.verify(self._control_public_key, order)
        body = order["body"]
        check_body("order", body)
        if body["action"] not in ACTIONS:
            raise ProtocolError("bad_field", "action")
        if body["to"] != self._session_public_key:
            raise ProtocolError("wrong_recipient")
        if not within_clock(body["expires_at"], now_ms):
            raise ProtocolError("stale_order")
        self._seen = {
            key: until for key, until in self._seen.items() if within_clock(until, now_ms)
        }
        if body["order_id"] in self._seen:
            raise ProtocolError("replayed_order")
        self._seen[body["order_id"]] = body["expires_at"]
        return order
