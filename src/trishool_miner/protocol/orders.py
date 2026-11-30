"""The box's check of orders from the platform (drain, load model, restart engine,
re-check), signed by its control key. Each names the box's session key and expires 60 s
after it was made; a box obeys an order once, and only while it is fresh."""

from typing import Any

from trishool_miner.protocol import signing
from trishool_miner.protocol.errors import ProtocolError
from trishool_miner.protocol.messages import check_body

ORDER_TTL_MS = 60_000
ACTIONS = frozenset({"drain", "load_model", "restart_engine", "recheck"})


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
        if now_ms > body["expires_at"] or body["expires_at"] - now_ms > ORDER_TTL_MS:
            raise ProtocolError("stale_order")
        self._seen = {key: until for key, until in self._seen.items() if until >= now_ms}
        if body["order_id"] in self._seen:
            raise ProtocolError("replayed_order")
        self._seen[body["order_id"]] = body["expires_at"]
        return order
