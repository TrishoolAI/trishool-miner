"""GPU hardware faults (design §12a, vectors rev 12): the box latches the worst severe XID of this
boot, says it in every heartbeat and at join, and refuses model orders until a reboot. A model
action can't fix a GPU; only a fresh join after a reboot re-proves it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from .line.fakeplat import FakePlatform, PlatConn
from .test_runtime import MakeBox, Release, do_load, order_and_wait, start_box, statuses
from .weights.conftest import RID

GPU = "0000:3b:00"


@pytest.fixture
def release(tmp_path: Path, plat: FakePlatform) -> Release:
    return Release(tmp_path, plat)


async def faulty(plat: FakePlatform, box: Any, *xids: int) -> None:
    """XIDs on one GPU, once the watcher (started right after admission) is there."""
    await plat.wait_for(lambda: box.runtime.client.xid_watcher() is not None)
    for xid in xids:
        box.runtime.client.xid_watcher().record(GPU, xid)


async def next_heartbeat(plat: FakePlatform, conn: PlatConn) -> dict[str, Any]:
    seen = len(conn.of("heartbeat"))
    await plat.wait_for(lambda: len(conn.of("heartbeat")) > seen)
    return conn.of("heartbeat")[-1]


async def test_every_heartbeat_says_no_gpu_fault_on_a_healthy_box(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    _box, conn = await start_box(plat, make_box, release)

    beat = await next_heartbeat(plat, conn)

    assert beat["gpu_fault_xid"] == 0


async def test_a_latch_it_cannot_read_leaves_the_field_out_of_the_heartbeat(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """Vectors rev 14 (I7): every wire integer is >= 0, so "unknown" is the field left out,
    never 0 (which says "no fault")."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "gpu_fault.json").write_text("not json")
    _box, conn = await start_box(plat, make_box, release)

    beat = await next_heartbeat(plat, conn)

    assert "gpu_fault_xid" not in beat


async def test_a_fault_seen_after_an_unreadable_latch_is_named(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "gpu_fault.json").write_text("not json")
    box, conn = await start_box(plat, make_box, release)

    await faulty(plat, box, 79)

    await plat.wait_for(lambda: any(b.get("gpu_fault_xid") == 79 for b in conn.of("heartbeat")))


async def test_the_heartbeat_keeps_the_first_severe_xid_of_the_boot(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """R15 (rev 12.1): latched; a later XID, severe or mild, never replaces or hides it."""
    box, conn = await start_box(plat, make_box, release)

    await faulty(plat, box, 63, 79, 13, 94)
    await plat.wait_for(lambda: any(b.get("gpu_fault_xid") == 63 for b in conn.of("heartbeat")))

    assert (await next_heartbeat(plat, conn))["gpu_fault_xid"] == 63


async def test_the_hello_declares_the_fault_latched_earlier_in_this_boot(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """R17: a restarted agent in the same boot still says its GPU fault at join."""
    boot = tmp_path / "boot_id"
    boot.write_text("boot-a\n")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "gpu_fault.json").write_text(json.dumps({"boot_id": "boot-a", "xid": 79}))

    make_box(plat, http=release.server.client(), boot_id_file=boot)
    conn = await plat.wait_admitted()

    assert conn.hello["declared"]["gpu_fault_xid"] == 79


async def test_a_box_that_cannot_tell_leaves_the_field_out_at_join(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """R17 (rev 12.1): no latch and no since-boot kernel log yet (a fresh first join): absent,
    and the platform admits it on its GPU proof as today."""
    _box, conn = await start_box(plat, make_box, release)

    assert "gpu_fault_xid" not in conn.hello["declared"]


@pytest.mark.parametrize(("last", "declared"), [(13, 0), (79, 79)])
async def test_without_a_latch_the_join_states_the_engines_since_boot_kernel_log(
    plat: FakePlatform,
    make_box: MakeBox,
    release: Release,
    tmp_path: Path,
    last: int,
    declared: int,
) -> None:
    from trishool_miner.agent.engine import controlfile as cf

    control = tmp_path / "data" / "engine" / "control"
    control.mkdir(parents=True)
    cf.write_xid(control, "kmsg", {GPU: {"count": 1, "last": last, "seq": 1}})

    make_box(plat, http=release.server.client())
    conn = await plat.wait_admitted()

    assert conn.hello["declared"]["gpu_fault_xid"] == declared


@pytest.mark.parametrize(
    ("action", "args"),
    [
        ("restart_engine", {"reason": "settings"}),
        ("clean", {"target_gen": 3, "keep": []}),
    ],
)
async def test_after_a_gpu_fault_model_orders_are_refused_and_nothing_is_touched(
    plat: FakePlatform, make_box: MakeBox, release: Release, action: str, args: dict[str, Any]
) -> None:
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    await faulty(plat, box, 79)

    result = await order_and_wait(plat, conn, action, args)

    assert (result["ok"], result["code"]) == (False, "gpu_fault")
    last = statuses(conn)[-1]
    assert (last["state"], last["error_code"]) == ("failed", "gpu_broken")
    assert box.engine.restarts == [] and box.engine.stops == []
    assert RID in box.runtime.cache.report()


async def test_after_a_gpu_fault_a_load_is_refused_before_any_proof(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await faulty(plat, box, 48)
    proofs = len(conn.of("evidence"))

    result = await do_load(plat, conn, release)

    assert (result["ok"], result["code"]) == (False, "gpu_fault")
    assert len(conn.of("evidence")) == proofs and box.engine.started == []


async def test_after_a_gpu_fault_a_drain_and_the_staff_reset_still_run(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    await faulty(plat, box, 79)

    drained = await order_and_wait(plat, conn, "drain", {"deadline_s": 1})
    emptied = await order_and_wait(
        plat, conn, "clean", {"target_gen": 4, "keep": [], "reset": True, "then": "empty"}
    )

    assert drained["ok"] and emptied["ok"], (drained, emptied)
    assert box.runtime.cache.report() == {}


async def test_a_milder_xid_does_not_refuse_model_orders(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await faulty(plat, box, 13, 61)

    result = await do_load(plat, conn, release)

    assert result["ok"], result


async def test_the_watchdog_sees_the_latched_fault(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """§12a B: the box's own hourly reboot after a confirmed GPU fault reads the same latch."""
    box, _conn = await start_box(plat, make_box, release)
    probe = box.runtime.watchdog._hardware_fault
    assert probe is not None and probe() is False

    await faulty(plat, box, 94)

    assert probe() is True
