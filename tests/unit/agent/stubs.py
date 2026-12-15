from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from trishool_miner.agent.engine_liveness import EngineLook
from trishool_miner.agent.interfaces import ChatRequest, SendFn


class StubEngine:
    def __init__(self) -> None:
        self.model_release_id: str | None = None
        self.engine_settings: dict[str, Any] = {}
        self.ready = False
        self.started: list[tuple[Path, str, dict[str, Any]]] = []
        self.restarts: list[str] = []
        self.stops: list[float] = []
        self.fail_start: Exception | None = None
        self.fail_restart: Exception | None = None
        self.exit_code: str | None = None
        self.start_gate: asyncio.Event | None = None  # when set, start waits for it
        # A release an engine started by an earlier agent process still serves (model resume).
        self.running: str | None = None
        self.adopted: list[str] = []
        # What the supervisor says about a start in progress (phase, counter, CPU ticks).
        self.progress: dict[str, Any] = {}
        # The supervisor's report of the last crash (codes and numbers), as the controller reads it.
        self.crash: dict[str, Any] | None = None
        # (the run's key, automatic restarts so far, the crash it last came back from), as read.
        self.restart_record: tuple[str, int, dict[str, Any]] | None = None
        self.ready_waits: list[float] = []  # each wait_ready's timeout
        self.ready_gate: asyncio.Event | None = None  # when set, wait_ready waits for it
        # What a stuck check reads (slow vs stuck S1): healthy, token counters.
        self.look = EngineLook(healthy=True, tokens=0)
        # The supervisor is restarting a crashed engine by itself (its one automatic restart).
        self.restarting_now = False
        # Start-up steps wait_ready reports through on_step (engine_up, warm-up tries), in order;
        # `step_gate`, when set, holds wait_ready after them.
        self.on_step: Any = None
        self.ready_steps: list[tuple[str, dict[str, Any]]] = []
        self.step_gate: asyncio.Event | None = None
        # The engine's supervisor has booted since a container start (v1 box launcher).
        self.supervisor_booted = True

    async def adopt(
        self, model_dir: Path, model_release_id: str, engine_settings: dict[str, Any]
    ) -> bool:
        if self.running != model_release_id:
            return False
        self.adopted.append(model_release_id)
        self.model_release_id = model_release_id
        self.engine_settings = dict(engine_settings)
        self.ready = True
        return True

    async def start(
        self, model_dir: Path, model_release_id: str, engine_settings: dict[str, Any]
    ) -> None:
        if self.start_gate is not None:
            await self.start_gate.wait()
        if self.fail_start is not None:
            raise self.fail_start
        self.started.append((model_dir, model_release_id, engine_settings))
        self.model_release_id = model_release_id
        self.engine_settings = dict(engine_settings)
        self.ready = True

    async def stop(self, timeout_s: float) -> None:
        self.stops.append(timeout_s)
        self.model_release_id = None
        self.ready = False

    async def restart(self, reason: str) -> None:
        self.restarts.append(reason)
        if self.fail_restart is not None:
            raise self.fail_restart
        self.exit_code = None

    async def wait_ready(self, timeout_s: float) -> None:
        self.ready_waits.append(timeout_s)
        if self.ready_gate is not None:
            await self.ready_gate.wait()
        for step, detail in self.ready_steps:
            await self.on_step(step, dict(detail))
        if self.step_gate is not None:
            await self.step_gate.wait()

    async def liveness(self, timeout_s: float) -> EngineLook:
        return self.look

    async def start_progress(self) -> dict[str, Any]:
        return dict(self.progress)

    async def is_ready(self) -> bool:
        return self.ready

    async def served_model(self) -> str | None:
        return self.model_release_id

    async def serving_release(self) -> str:
        if not self.ready or self.model_release_id is None:
            return ""
        started = [path for path, rid, _ in self.started if rid == self.model_release_id]
        return started[-1].name if started else self.model_release_id

    def exit_error(self) -> str | None:
        return self.exit_code

    def crash_report(self) -> dict[str, Any] | None:
        return self.crash

    def restart_report(self) -> tuple[str, int, dict[str, Any]] | None:
        return self.restart_record

    def restarting(self) -> bool:
        return self.restarting_now

    def booted_since(self, epoch: float) -> bool:
        return self.supervisor_booted


class StubLauncher:
    """The v1 box launcher as the agent sees it: a state it polls and an engine restart."""

    def __init__(self, training: str = "closed") -> None:
        self.n = 0
        self.started = 1000.0
        self.value: dict[str, Any] = {
            "launcher_id": "launcher-test",
            "seq": 0,
            "boot": "b1",
            "phase": "idle",
            "training": training,
            "engine": {
                "status": "running",
                "started_epoch": self.started,
                "digest": "sha256:" + "1" * 64,
                "release_id": "compose",
            },
            "events": [],
        }
        self.restarts = 0
        self.restart_answer = "accepted"
        self.orders: list[str] = []  # relayed launcher orders, as the agent sent them
        self.order_answer = "accepted"
        # How many of the next restarted containers exit once the agent has seen them running.
        self.dying_starts = 0
        self._dies_next_look = False

    def event(self, event: str, **detail: Any) -> None:
        self.n += 1
        self.value["events"] = [*self.value["events"], {"n": self.n, "event": event, **detail}][
            -12:
        ]

    def container_started(self, digest: str | None = None) -> None:
        self.started += 1.0
        self.value["engine"] = {
            **self.value["engine"],
            "started_epoch": self.started,
            "status": "running",
        }
        if digest:
            self.value["engine"]["digest"] = digest
        self.event("engine_container_started")

    async def state(self) -> dict[str, Any] | None:
        seen = json.loads(json.dumps(self.value))
        if self._dies_next_look:
            self._dies_next_look = False
            self.value["engine"] = {**self.value["engine"], "status": "exited"}
        return seen

    async def send_order(self, text: str) -> str:
        self.orders.append(text)
        return self.order_answer

    async def restart_engine(self) -> str:
        self.restarts += 1
        if self.restart_answer == "accepted":
            self.container_started()
            self._dies_next_look = self.dying_starts > 0
            self.dying_starts = max(self.dying_starts - 1, 0)
        return self.restart_answer


class StubServer:
    def __init__(self) -> None:
        self.in_flight = 0
        self.accepting = True
        self.handled: list[ChatRequest] = []
        self.cancelled: list[str] = []
        self.drains: list[float] = []
        self.resumes = 0

    async def handle(self, req: ChatRequest, send: SendFn) -> None:
        self.handled.append(req)
        text = "".join(str(m.get("content", "")) for m in req.messages)
        event = "data: " + json.dumps({"text": text.upper()}) + "\n\n"
        await send("chunk", {"request_id": req.request_id, "index": 0, "data": event})
        await send("done", {"request_id": req.request_id, "receipt": {"v": "stub"}})

    def cancel(self, request_id: str) -> None:
        self.cancelled.append(request_id)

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
