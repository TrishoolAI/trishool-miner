from __future__ import annotations

from pathlib import Path
from typing import Any

from trishool_miner.agent.interfaces import SendFn
from trishool_miner.protocol.messages import Request


class StubEngine:
    def __init__(self) -> None:
        self.model_release_id: str | None = None
        self.ready = False
        self.started: list[tuple[Path, str, dict[str, Any]]] = []
        self.restarts: list[str] = []
        self.fail_start: Exception | None = None

    async def start(
        self, model_dir: Path, model_release_id: str, engine_settings: dict[str, Any]
    ) -> None:
        if self.fail_start is not None:
            raise self.fail_start
        self.started.append((model_dir, model_release_id, engine_settings))
        self.model_release_id = model_release_id
        self.ready = True

    async def restart(self, reason: str) -> None:
        self.restarts.append(reason)

    async def wait_ready(self, timeout_s: float) -> None:
        return None

    async def is_ready(self) -> bool:
        return self.ready

    async def served_model(self) -> str | None:
        return self.model_release_id


class StubServer:
    def __init__(self) -> None:
        self.in_flight = 0
        self.accepting = True
        self.handled: list[Request] = []
        self.drains: list[float] = []
        self.resumes = 0

    async def handle(self, req: Request, send: SendFn) -> None:
        self.handled.append(req)
        text = "".join(str(m.get("content", "")) for m in req.messages)
        await send(
            "chunk", {"request_id": req.request_id, "index": 0, "data": {"text": text.upper()}}
        )
        await send("done", {"request_id": req.request_id, "receipt": {"v": "stub"}, "usage": {}})

    async def drain(self, deadline_s: float) -> None:
        self.drains.append(deadline_s)
        self.accepting = False

    def resume(self) -> None:
        self.resumes += 1
        self.accepting = True


class StubGateway:
    host_public_key = "ssh-ed25519 AAAAFAKE"

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def on_open(self, session_id: str) -> None:
        self.calls.append(("open", (session_id,)))

    async def on_data(self, session_id: str, data: bytes) -> None:
        self.calls.append(("data", (session_id, data)))

    async def on_close(self, session_id: str, reason: str | None) -> None:
        self.calls.append(("close", (session_id, reason)))

    async def close_all(self, reason: str) -> None:
        self.calls.append(("close_all", (reason,)))
