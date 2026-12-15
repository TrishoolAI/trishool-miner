from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.config import AgentConfig
from trishool_miner.agent.line.watchdog import Watchdog
from trishool_miner.agent.runtime import AgentRuntime

from .line.fakeplat import FakePlatform
from .stubs import StubEngine, StubGateway, StubServer

MINER_KEY = "trmk_FAKE_TEST_KEY_0123456789"


@dataclass
class Box:
    runtime: AgentRuntime
    engine: StubEngine
    server: StubServer
    gateway: StubGateway
    task: asyncio.Task[None]
    exits: list[int] = field(default_factory=list)


def make_config(plat: FakePlatform, tmp_path: Path, **kw: Any) -> AgentConfig:
    params: dict[str, Any] = {
        "line_url": plat.url,
        "control_pubkey": plat.control_pubkey,
        "miner_key": MINER_KEY,
        "box_release_id": "box-1",
        "data_dir": tmp_path / "data",
        "state_file": tmp_path / "state.json",
        "tee_mode": "fake",
        "allow_insecure": True,
        "backoff_base_s": 0.02,
        "backoff_cap_s": 0.1,
        "refusal_backoff_s": 0.02,
        "refusal_backoff_cap_s": 0.1,
        "weights_key_timeout_s": 5.0,
        "open_timeout_s": 2.0,
    }
    params.update(kw)
    return AgentConfig(**params)


@pytest.fixture
async def plat() -> AsyncIterator[FakePlatform]:
    p = FakePlatform()
    await p.start()
    try:
        yield p
    finally:
        await p.stop()


@pytest.fixture
async def make_box(tmp_path: Path) -> AsyncIterator[Callable[..., Box]]:
    boxes: list[Box] = []

    def factory(plat: FakePlatform, **kw: Any) -> Box:
        http = kw.pop("http", None)
        gpu_health_fn = kw.pop("gpu_health_fn", None)
        engine_watch_s = kw.pop("engine_watch_s", None)
        heal_delays_s = kw.pop("heal_delays_s", (60.0,))
        recheck_budget_s = kw.pop("recheck_budget_s", None)
        dstack = kw.pop("dstack", None)
        clock_ms = kw.pop("clock_ms", None)
        gpu_reader = kw.pop("gpu_reader", None)
        engine_progress_s = kw.pop("engine_progress_s", None)
        serving_check_s = kw.pop("serving_check_s", None)
        # An engine passed in outlives the agent: an agent restart keeps the engine running.
        engine = kw.pop("engine", None) or StubEngine()
        launcher_kw = {key: kw.pop(key) for key in ("launcher", "launcher_poll_s") if key in kw}
        cfg = make_config(plat, tmp_path, **kw)
        server, gw = StubServer(), StubGateway()
        exits: list[int] = []
        wd = Watchdog(cfg.state_file, cfg.restart_after_s, cfg.reboot_after_s, exit_fn=exits.append)
        extra: dict[str, Any] = {"heal_delays_s": heal_delays_s, **launcher_kw}
        if engine_watch_s is not None:
            extra["engine_watch_s"] = engine_watch_s
        if recheck_budget_s is not None:
            extra["recheck_budget_s"] = recheck_budget_s
        if gpu_reader is not None:
            extra["gpu_reader"] = gpu_reader
        if engine_progress_s is not None:
            extra["engine_progress_s"] = engine_progress_s
        if serving_check_s is not None:
            extra["serving_check_s"] = serving_check_s

        rt = AgentRuntime(
            cfg,
            engine,
            server,
            ssh_gateway=gw,
            watchdog=wd,
            http=http,
            gpu_health_fn=gpu_health_fn,
            dstack=dstack,
            clock_ms=clock_ms,
            **extra,
        )
        task = asyncio.create_task(rt.run())
        box = Box(rt, engine, server, gw, task, exits)
        boxes.append(box)
        return box

    yield factory
    for b in boxes:
        if not b.task.done():
            b.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await b.task
