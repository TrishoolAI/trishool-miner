"""The launcher's HTTP API, on `launcher_net` only (the agent is its one peer).
- GET  /state           what runs: engine container, digest, release, training, recent events.
- POST /order           an order (orders.py, orders_v2.py), checked, then run in the background
                        (202).
- POST /engine/restart  the agent's own engine-only restart (self-heal). Unsigned: the agent can
                        already stop or restart the engine through its control files, so this
                        gives it no new power; it cannot change the image, and D27 still applies.
One order runs at a time; a second gets 409 busy. An order is checked and its seq stored under the
same lock, before it runs, so two orders sent together can never both use one seq or permit."""

import json
import logging
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from trishool_miner.launcher.box import Launcher, RefusedError
from trishool_miner.launcher.orders import ENGINE_RESTART, OrderError
from trishool_miner.launcher.orders_v2 import Pins, after, check

log = logging.getLogger(__name__)
MAX_BODY = 64 * 1024
# The agent's heal waits are 10/60/300 s; nothing legitimate asks faster than this.
AGENT_RESTART_GAP_S = 5.0
STATUS = {
    "bad_signature": 403,
    "not_this_launcher": 403,
    "expired": 403,
    "bad_order": 400,
    "not_found": 404,
    "replay": 409,
    "busy": 409,
    "too_soon": 409,
    "training_open": 409,
    "training_open_now": 409,
    "training_not_open": 409,
    "v2_not_configured": 403,
    "permit_mismatch": 403,
    "permit_expired": 403,
    "permit_bad_challenge": 403,
    "permit_bad_origin": 403,
    "permit_bad_rp": 403,
    "permit_no_user_check": 403,
    "permit_bad_signature": 403,
    "admin_unknown": 403,
    "admin_list_behind": 409,
    "job_ended": 409,
    "permit_used": 409,
    "engine_not_listed": 403,
    "engine_list_missing": 409,
    "admin_list_bad_signature": 403,
    "admin_list_bad_version": 409,
    "admin_list_bad_prev_hash": 409,
    "admin_list_too_small": 403,
    "engine_list_bad_signature": 403,
    "engine_list_bad_version": 409,
}


def _thread(work: Callable[[], None]) -> None:
    threading.Thread(target=work, daemon=True).start()


class Api:
    def __init__(
        self,
        launcher: Launcher,
        pins: Pins,
        *,
        spawn: Callable[[Callable[[], None]], None] = _thread,
        now_ms: Callable[[], int] = lambda: int(time.time() * 1000),
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.launcher = launcher
        self.pins = pins
        self._spawn = spawn
        self._now_ms = now_ms
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._last_agent_restart: float | None = None

    def handle(self, method: str, path: str, body: bytes) -> tuple[int, dict[str, Any]]:
        try:
            if method == "GET" and path == "/state":
                return 200, self.launcher.state()
            if method == "POST" and path == "/order":
                return self._order(body)
            if method == "POST" and path == "/engine/restart":
                return self._agent_restart()
            raise RefusedError("not_found")
        except (OrderError, RefusedError) as refusal:
            self.launcher.log("order_refused", code=refusal.code)
            return STATUS[refusal.code], {"error": {"code": refusal.code, "message": refusal.code}}

    def _order(self, body: bytes) -> tuple[int, dict[str, Any]]:
        try:
            signed = json.loads(body)
        except ValueError:
            raise OrderError("bad_order") from None
        order = self._start(lambda: self._accept(signed))
        return 202, {"accepted": order["kind"], "seq": order["seq"]}

    def _accept(self, signed: Any) -> dict[str, Any]:
        counter = self.launcher.counter
        order = check(signed, self.pins, counter.memory, self._now_ms())
        self.launcher.check_allowed(order["kind"], ends_job=order.get("final", False))
        counter.remember(after(counter.memory, order))
        return order

    def _accept_agent_restart(self) -> dict[str, Any]:
        self.launcher.check_allowed(ENGINE_RESTART)
        return {"kind": ENGINE_RESTART, "by": "agent"}

    def _agent_restart(self) -> tuple[int, dict[str, Any]]:
        now = self._monotonic()
        if (
            self._last_agent_restart is not None
            and now - self._last_agent_restart < AGENT_RESTART_GAP_S
        ):
            raise RefusedError("too_soon")
        self._start(self._accept_agent_restart)
        self._last_agent_restart = now
        return 202, {"accepted": ENGINE_RESTART}

    def _start(self, accept: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        if not self._lock.acquire(blocking=False):
            raise RefusedError("busy")
        try:
            order = accept()
        except BaseException:
            self._lock.release()
            raise
        self.launcher.log(
            "order_accepted",
            kind=order["kind"],
            seq=order.get("seq"),
            release_id=order.get("release_id"),
            by=order.get("by", "order"),
        )
        self.launcher.phase = order["kind"]
        self._spawn(lambda: self._run(order))
        return order

    def _run(self, order: dict[str, Any]) -> None:
        try:
            self.launcher.run(order)
        except Exception as error:  # one order failing must not stop the launcher
            log.exception("order_failed")
            self.launcher.log("order_failed", kind=order["kind"], why=str(error)[:300])
        finally:
            self._lock.release()


def serve(api: Api, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def _answer(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                status, payload = 400, {"error": {"code": "bad_order", "message": "too large"}}
            else:
                status, payload = api.handle(method, self.path, self.rfile.read(length))
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            self._answer("GET")

        def do_POST(self) -> None:
            self._answer("POST")

        def log_message(self, *args: Any) -> None:
            return

    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()  # noqa: S104 (launcher_net only)
