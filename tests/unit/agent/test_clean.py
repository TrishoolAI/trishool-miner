"""The `clean` order: the platform's keep-list is the only way model folders go besides making
room for a load. Exactly the keep-list stays; the folder the engine serves is never deleted
(box state design §2.3, §2.4, §5)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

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


# ---- full reset (vectors rev 10): built in its own change; this box refuses it --------------


async def test_a_full_reset_is_refused_and_deletes_nothing_in_this_build(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    args = {"target_gen": 4, "keep": [], "reset": True, "then": "empty"}

    result = await order_and_wait(plat, conn, "clean", args)

    assert (result["ok"], result["code"]) == (False, "refused")
    assert RID in folders(box) and box.engine.stops == []
    assert box.runtime.state == "active"
