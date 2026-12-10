"""Loud steps (9 Dec 2026): each box flow sends exactly these statuses, in this order, happy path
and each failure. A step added, dropped or reordered fails here, so no step goes silent.
Repeated `downloading` progress statuses are folded into one (they repeat by time)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.engine.errors import EngineError

from .test_runtime import (
    FakePlatform,
    MakeBox,
    Release,
    do_load,
    load_second,
    model_bytes,
    small_disk,
    start_box,
    statuses,
)


@pytest.fixture
def release(tmp_path: Path, plat: FakePlatform) -> Release:
    return Release(tmp_path, plat)


def sequence(conn: Any) -> list[tuple[str, str, str]]:
    """(state, step, error_code) of every status after the one sent when admitted, with
    back-to-back repeats folded and the periodic health status left out."""
    return sequence_after(conn, 1)


def sequence_after(conn: Any, skip: int) -> list[tuple[str, str, str]]:
    """The same, from the status numbered `skip` on (what a later order sent)."""
    out: list[tuple[str, str, str]] = []
    for status in statuses(conn)[skip:]:
        if "gpu_health" in status["detail"]:
            continue
        seen = (status["state"], status["step"], status["error_code"])
        if not out or out[-1] != seen:
            out.append(seen)
    return out


async def test_a_load_says_every_step(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    _box, conn = await start_box(plat, make_box, release)

    await do_load(plat, conn, release)

    assert sequence(conn) == [
        ("starting", "proof", ""),
        ("starting", "downloading", ""),
        ("starting", "ready", ""),
        ("starting", "engine_starting", ""),
        ("active", "engine_ready", ""),
    ]


async def test_a_replace_says_unload_and_delete_before_the_download(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)
    small_disk(box, model_bytes(release) * 3 // 2)
    loaded = len(statuses(conn))

    await load_second(plat, conn, release, tmp_path, disk="replace")

    assert sequence_after(conn, loaded) == [
        ("draining", "switching_model", ""),
        ("starting", "proof", ""),
        ("starting", "unloading_old_model", ""),
        ("starting", "making_room", ""),
        ("starting", "deleting_old_model", ""),
        ("starting", "old_model_deleted", ""),
        ("starting", "delete_verified", ""),
        ("starting", "downloading", ""),
        ("starting", "ready", ""),
        ("starting", "engine_starting", ""),
        ("active", "engine_ready", ""),
    ]


async def test_a_replace_whose_engine_will_not_stop_fails_loudly(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)
    small_disk(box, model_bytes(release) * 3 // 2)

    async def never_stops(_timeout_s: float) -> None:
        raise EngineError("engine_stop_timeout")

    box.engine.stop = never_stops  # type: ignore[method-assign]
    loaded = len(statuses(conn))

    await load_second(plat, conn, release, tmp_path, disk="replace")

    assert sequence_after(conn, loaded) == [
        ("draining", "switching_model", ""),
        ("starting", "proof", ""),
        ("starting", "unloading_old_model", ""),
        ("failed", "", "engine_stop_timeout"),
    ]


async def test_a_load_that_does_not_fit_says_disk_full(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)
    small_disk(box, model_bytes(release) * 3 // 2)
    loaded = len(statuses(conn))

    await load_second(plat, conn, release, tmp_path)

    assert sequence_after(conn, loaded) == [
        ("draining", "switching_model", ""),
        ("starting", "proof", ""),
        ("failed", "", "disk_full"),
    ]


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        (EngineError("engine_start_timeout"), "engine_start_timeout"),
        (EngineError("spawn_failed"), "spawn_failed"),
        (RuntimeError("boom"), "engine_failed"),
    ],
)
async def test_an_engine_that_does_not_start_says_why(
    plat: FakePlatform, make_box: MakeBox, release: Release, failure: Exception, code: str
) -> None:
    box, conn = await start_box(plat, make_box, release)
    box.engine.fail_start = failure

    await do_load(plat, conn, release)

    assert sequence(conn) == [
        ("starting", "proof", ""),
        ("starting", "downloading", ""),
        ("starting", "ready", ""),
        ("starting", "engine_starting", ""),
        ("failed", "", code),
    ]


async def test_a_crash_the_engine_cannot_heal_ends_in_gave_up(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box = make_box(
        plat, http=release.server.client(), engine_watch_s=0.01, heal_delays_s=(0.0, 0.0, 0.0)
    )
    conn = await plat.wait_admitted()
    await do_load(plat, conn, release)
    loaded = len(statuses(conn))
    box.engine.fail_restart = RuntimeError("still broken")

    box.engine.exit_code = "engine_crash"
    await plat.wait_for(
        lambda: statuses(conn)[-1]["error_code"] == "engine_heal_gave_up", timeout=2
    )

    tries = [("starting", "engine_restart", ""), ("failed", "", "engine_failed")] * 3
    assert sequence_after(conn, loaded) == [
        ("failed", "", "engine_crash"),
        *tries,
        ("failed", "", "engine_heal_gave_up"),
    ]


async def test_a_failed_box_repeats_its_reason_after_a_reconnect(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    box.engine.fail_start = RuntimeError("boom")
    await do_load(plat, conn, release)

    await plat.drop_connections()
    conn2 = await plat.wait_admitted(2)
    await plat.wait_for(lambda: statuses(conn2) != [])

    assert (statuses(conn2)[0]["state"], statuses(conn2)[0]["error_code"]) == (
        "failed",
        "engine_failed",
    )
