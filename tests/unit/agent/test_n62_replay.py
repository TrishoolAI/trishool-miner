"""N62 replay: re-sent load orders and a network cut never make the box forget what it serves.

Night13: plain-4 served r4, a keep load of r5 stalled (network cut) and was re-sent; after an
agent restart the box no longer knew its engine still served r4, so the return to r4 needed a
download, which failed, and the box was `failed` for good. The truth is the running engine, not
the agent's memory: these tests replay that sequence.
"""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import Any

import pytest

from .line.fakeplat import FakePlatform, PlatConn
from .test_runtime import (
    MakeBox,
    Release,
    do_load,
    load_second,
    order_and_wait,
    start_box,
    statuses,
)
from .weights.conftest import RID


@pytest.fixture
def release(tmp_path: Path, plat: FakePlatform) -> Release:
    return Release(tmp_path, plat)


def cut_network(release: Release) -> None:
    """Every weights download from now on fails, as with the network cut in D4."""
    release.server.fail = lambda *_: "404"


async def restart_agent(plat: FakePlatform, make_box: MakeBox, release: Release, box: Any) -> Any:
    """Stop the agent and start a new one; the engine container keeps serving."""
    admitted = sum(c.admitted for c in plat.conns)
    box.task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await box.task
    box.engine.running = box.engine.model_release_id  # its control files name the release
    again = make_box(plat, http=release.server.client(), engine=box.engine)
    return again, await plat.wait_admitted(admitted + 1)


def steps_since(conn: PlatConn, before: int) -> list[tuple[str, str]]:
    return [(s["state"], s["step"]) for s in statuses(conn)[before:]]


async def test_a_keep_load_resent_during_a_network_cut_then_a_return_takes_the_engine_back(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """S1-1: the keep load of r2 fails (network cut) and is re-sent; the return to r1 takes the
    still-running engine back at once: no file check, no download, no engine start."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    cut_network(release)
    second, failed = await load_second(plat, conn, release, tmp_path)
    assert failed["ok"] is False
    again = await order_and_wait(plat, conn, "load_model", second.load_args(conn))
    assert again["ok"] is False
    requests_before, sent_before = len(release.server.requests), len(statuses(conn))

    result = await do_load(plat, conn, release)

    assert result["ok"], result
    assert steps_since(conn, sent_before) == [
        ("starting", "returning"),
        ("starting", "proof"),
        ("active", "engine_ready"),
    ]
    assert len(release.server.requests) == requests_before
    assert len(box.engine.started) == 1
    assert box.runtime.loaded_release == RID


async def test_after_an_agent_restart_a_return_takes_the_running_engine_back_without_a_download(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """S1-1 (the N62 path): the agent restarts while its engine still serves r1, so nothing
    is in its memory. A keep load of r2 fails in a network cut and is re-sent; the return to r1
    reads the engine and takes it over. Its files are checked on disk (receipts need their
    hashes, D62), but nothing downloads and the engine is never started again."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    box, conn = await restart_agent(plat, make_box, release, box)
    cut_network(release)
    second, failed = await load_second(plat, conn, release, tmp_path)
    assert failed["ok"] is False
    again = await order_and_wait(plat, conn, "load_model", second.load_args(conn))
    assert again["ok"] is False
    requests_before, sent_before = len(release.server.requests), len(statuses(conn))

    result = await do_load(plat, conn, release)

    assert result["ok"], result
    assert len(release.server.requests) == requests_before
    assert box.engine.adopted == [RID] and len(box.engine.started) == 1
    assert ("starting", "downloading") not in steps_since(conn, sent_before)
    assert box.runtime.loaded_release == RID


async def test_a_failed_keep_load_never_deletes_the_release_the_engine_serves(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """S1-1: however often the failing keep load is re-sent, before or after an agent restart,
    the folder of the release the engine serves stays on disk."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    cut_network(release)
    second, _ = await load_second(plat, conn, release, tmp_path)
    box, conn = await restart_agent(plat, make_box, release, box)

    for _ in range(2):
        await order_and_wait(plat, conn, "load_model", second.load_args(conn))

    served = box.runtime.config.data_dir / "models" / RID
    assert (served / "a.bin").is_file()
    assert box.engine.stops == []
