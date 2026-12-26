"""The `clean` order: the platform's keep-list is the only way model folders go besides making
room for a load. Exactly the keep-list stays; the folder the engine serves is never deleted
(box state design §2.3, §2.4, §5)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.engine.errors import EngineError

from .line.fakeplat import FakePlatform, PlatConn
from .test_runtime import (
    MakeBox,
    Release,
    do_load,
    fake_cached_model,
    order_and_wait,
    small_disk,
    start_box,
    statuses,
)
from .weights.conftest import RID


@pytest.fixture
def release(tmp_path: Path, plat: FakePlatform) -> Release:
    return Release(tmp_path, plat)


async def clean(plat: FakePlatform, conn: PlatConn, keep: list[str], gen: int) -> dict[str, Any]:
    return await order_and_wait(plat, conn, "clean", {"target_gen": gen, "keep": keep})


def measured_disk(box: Any) -> None:
    """The delete check compares free space before and after: on the real disk other writers
    move it, so tests that assert `delete_verified` use a disk holding only the models."""
    small_disk(box, 10**9)


def folders(box: Any) -> set[str]:
    return set(box.runtime.cache.report())


async def test_clean_keeps_exactly_the_keep_list(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """S3-2: every folder not kept goes, partials in it too; the kept ones stay untouched."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    fake_cached_model(box, "rel-old", 100)
    fake_cached_model(box, "rel-fallback", 100)
    stale = fake_cached_model(box, "rel-gone", 100)
    (stale / "w2.bin.partial").write_bytes(b"x" * 10)

    result = await clean(plat, conn, [RID, "rel-fallback"], 3)

    assert result["ok"], result
    assert folders(box) == {RID, "rel-fallback"}
    assert box.runtime.state == "active" and box.engine.stops == []
    last = statuses(conn)[-1]
    assert last["observed_gen"] == 3
    assert set(last["inventory"]["folders"]) == {RID, "rel-fallback"}
    assert last["inventory"]["partials"] == []


async def test_clean_says_its_delete_and_check_without_leaving_the_state(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """A clean on a serving box never reports `starting`: the box keeps serving meanwhile."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    measured_disk(box)
    fake_cached_model(box, "rel-old", 100)
    sent_before = len(statuses(conn))

    assert (await clean(plat, conn, [RID], 3))["ok"]

    after = [(s["state"], s["step"]) for s in statuses(conn)[sent_before:]]
    assert ("active", "deleting_old_model") in after
    assert ("active", "delete_verified") in after
    assert all(state == "active" for state, _ in after)


async def test_clean_that_leaves_out_the_serving_release_is_refused_and_deletes_nothing(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """The fallback a failed keep load left running is still served: never deleted."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    fake_cached_model(box, "rel-old", 100)

    result = await clean(plat, conn, ["rel-old"], 3)

    assert (result["ok"], result["code"]) == (False, "refused")
    assert folders(box) == {RID, "rel-old"}


async def test_clean_while_a_load_runs_is_busy(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Never races a download or deletes the fallback before the new release has served."""
    box, conn = await start_box(plat, make_box, release)
    box.engine.start_gate = asyncio.Event()
    load = await plat.order(conn, "load_model", release.load_args(conn))
    await plat.wait_for(lambda: any(s["step"] == "engine_starting" for s in statuses(conn)))

    result = await clean(plat, conn, [], 3)
    box.engine.start_gate.set()
    await plat.wait_for(lambda: plat.result_of(conn, load["order_id"]) is not None)

    assert (result["ok"], result["code"]) == (False, "busy")
    assert RID in folders(box)


async def test_clean_sent_again_with_its_gen_is_only_reported(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    fake_cached_model(box, "rel-old", 100)
    assert (await clean(plat, conn, [RID], 3))["ok"]
    sent_before = len(statuses(conn))

    result = await clean(plat, conn, [RID], 3)

    assert result["ok"], result
    assert [s["step"] for s in statuses(conn)[sent_before:]] == ["serving"]


async def test_clean_on_an_empty_box_deletes_everything_listed_nowhere(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """No engine runs: an empty keep-list empties the models folder (training's `emptying`)."""
    box, conn = await start_box(plat, make_box, release)
    fake_cached_model(box, "rel-a", 100)
    fake_cached_model(box, "rel-b", 100)

    result = await clean(plat, conn, [], 1)

    assert result["ok"], result
    assert folders(box) == set()
    assert statuses(conn)[-1]["state"] == "hardware_verified"


@pytest.mark.parametrize("bad", ["../etc", "a/b", "", ".hidden"])
async def test_clean_with_a_keep_name_that_is_not_a_model_folder_is_refused(
    plat: FakePlatform, make_box: MakeBox, release: Release, bad: str
) -> None:
    box, conn = await start_box(plat, make_box, release)
    fake_cached_model(box, "rel-a", 100)

    result = await clean(plat, conn, [bad], 1)

    assert (result["ok"], result["code"]) == (False, "refused")
    assert folders(box) == {"rel-a"}


# ---- full reset: the staff action "Empty this box" (vectors rev 10, clean_cases reset_*) ------


def reset_args(gen: int, **over: Any) -> dict[str, Any]:
    return {"target_gen": gen, "keep": [], "reset": True, "then": "empty", **over}


async def test_a_reset_stops_the_engine_empties_the_disk_and_goes_idle(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """`reset_empties_the_box`: same box, no re-join; it waits Unassigned for a model."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    measured_disk(box)
    fake_cached_model(box, "rel-2", 100)
    partial = box.runtime.config.data_dir / "models" / "rel-2" / "x.bin.partial"
    partial.write_bytes(b"x" * 10)
    sent_before = len(statuses(conn))

    result = await order_and_wait(plat, conn, "clean", reset_args(4))

    assert result["ok"], result
    assert folders(box) == set() and not partial.exists()
    assert box.engine.stops != [] and box.engine.started[-1][1] == RID
    # Running answers get the platform's 3 minutes (SELF_DRAIN_S), not the 15-minute order cap.
    assert box.server.drains == [180.0]
    steps = [(s["state"], s["step"]) for s in statuses(conn)[sent_before:]]
    assert [step for _, step in steps[:5]] == [
        "draining",  # before the wait for running answers
        "unloading_old_model",
        "deleting_old_model",
        "old_model_deleted",
        "delete_verified",
    ]
    last = statuses(conn)[-1]
    assert (last["state"], last["step"], last["serving_release"]) == (
        "hardware_verified",
        "idle",
        "",
    )
    assert last["inventory"]["folders"] == {} and last["inventory"]["partials"] == []
    assert last["observed_gen"] == 4
    assert box.runtime.state == "hardware_verified" and box.runtime.loaded_release is None
    assert len(plat.conns) == 1  # no re-join


async def test_after_a_reset_the_box_takes_a_model_by_the_normal_path(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    assert (await order_and_wait(plat, conn, "clean", reset_args(4)))["ok"]

    result = await do_load(plat, conn, release)

    assert result["ok"], result
    assert statuses(conn)[-1]["serving_release"] == RID and box.runtime.state == "active"


async def test_a_reset_while_a_model_job_runs_is_busy(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """`reset_while_a_model_job_runs_busy`."""
    box, conn = await start_box(plat, make_box, release)
    box.engine.start_gate = asyncio.Event()
    load = await plat.order(conn, "load_model", release.load_args(conn))
    await plat.wait_for(lambda: any(s["step"] == "engine_starting" for s in statuses(conn)))

    result = await order_and_wait(plat, conn, "clean", reset_args(4))
    box.engine.start_gate.set()
    await plat.wait_for(lambda: plat.result_of(conn, load["order_id"]) is not None)

    assert (result["ok"], result["code"]) == (False, "busy")
    assert RID in folders(box) and box.engine.stops == []


@pytest.mark.parametrize(
    "args",
    [
        {"target_gen": 4, "keep": [], "reset": True},  # reset without then
        reset_args(4, keep=[RID]),  # reset with a keep-list
        reset_args(4, reset=False),
        {"target_gen": 4, "keep": [], "then": "empty"},  # then without reset
        reset_args(4, then="other"),
    ],
)
async def test_a_reset_that_is_not_exactly_the_explicit_form_is_refused(
    plat: FakePlatform, make_box: MakeBox, release: Release, args: dict[str, Any]
) -> None:
    """`reset_with_a_keep_list_refused` and the shape rules: nothing is stopped or deleted."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]

    result = await order_and_wait(plat, conn, "clean", args)

    assert (result["ok"], result["code"]) == (False, "refused")
    assert RID in folders(box) and box.engine.stops == []
    assert box.runtime.state == "active"


async def test_a_reset_whose_engine_will_not_stop_deletes_nothing(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """An open file's space is not freed: the folder is never deleted under a live engine."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]

    async def never_stops(_timeout_s: float) -> None:
        raise EngineError("engine_stop_timeout")

    box.engine.stop = never_stops  # type: ignore[method-assign]

    result = await order_and_wait(plat, conn, "clean", reset_args(4))

    assert (result["ok"], result["code"]) == (False, "engine_error")
    assert RID in folders(box)
    assert statuses(conn)[-1]["error_code"] == "engine_stop_timeout"


async def test_a_reset_whose_delete_check_fails_ends_failed_with_the_cause(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Review (#74): no exit leaves the box `draining` with its engine stopped. A folder that
    survives its delete ends `failed` with `delete_failed`, said in a status."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    measured_disk(box)
    box.runtime.cache.remove = lambda names: None  # type: ignore[method-assign]

    result = await order_and_wait(plat, conn, "clean", reset_args(4))

    assert (result["ok"], result["code"]) == (False, "engine_error")
    last = statuses(conn)[-1]
    assert (last["state"], last["error_code"], last["serving_release"]) == (
        "failed",
        "delete_failed",
        "",
    )
    assert box.runtime.state == "failed"


async def test_a_reset_of_a_serving_box_says_draining_before_it_waits(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Review (#74): the platform sees the drain before the wait for running answers."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    measured_disk(box)
    sent_before = len(statuses(conn))

    assert (await order_and_wait(plat, conn, "clean", reset_args(4)))["ok"]

    first = statuses(conn)[sent_before]
    assert first["state"] == "draining"
    assert box.server.drains != []
