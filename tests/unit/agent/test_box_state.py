"""Box state, stage 1: the box reports what it really runs and holds, and model orders are
idempotent through the platform's `target_gen` (box state + reconcile design §2, §5)."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.runtime import proof_kind

from .line.fakeplat import FakePlatform, PlatConn
from .test_n62_replay import restart_agent
from .test_runtime import (
    MakeBox,
    Release,
    do_load,
    order_and_wait,
    request_body,
    start_box,
    statuses,
)
from .weights.conftest import RID


@pytest.fixture
def release(tmp_path: Path, plat: FakePlatform) -> Release:
    return Release(tmp_path, plat)


async def load(plat: FakePlatform, conn: PlatConn, release: Release, gen: int) -> dict[str, Any]:
    return await order_and_wait(
        plat, conn, "load_model", {**release.load_args(conn), "target_gen": gen}
    )


def last_status(conn: PlatConn) -> dict[str, Any]:
    return statuses(conn)[-1]


async def first_status(plat: FakePlatform, conn: PlatConn) -> dict[str, Any]:
    """The status the box sends once admitted."""
    await plat.wait_for(lambda: len(statuses(conn)) > 0)
    return statuses(conn)[0]


# ---- what every status says -----------------------------------------------------------------


async def test_the_status_after_admitted_says_gen_serving_release_inventory_and_proof_kind(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    _box, conn = await start_box(plat, make_box, release)

    first = await first_status(plat, conn)

    assert first["observed_gen"] == 0
    assert first["serving_release"] == ""
    assert first["inventory"]["folders"] == {} and first["inventory"]["partials"] == []
    assert first["inventory"]["free_bytes"] > 0
    assert first["proof_kind"] == "nras"


@pytest.mark.parametrize(
    ("tee_mode", "kind"), [("dstack", "nras"), ("fake", "nras"), ("operator", "self_report")]
)
def test_the_proof_kind_follows_the_tee_mode(tee_mode: str, kind: str) -> None:
    assert proof_kind(tee_mode) == kind


async def test_a_load_reports_its_gen_and_the_release_the_engine_serves(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    _box, conn = await start_box(plat, make_box, release)

    result = await load(plat, conn, release, 5)

    assert result["ok"], result
    assert last_status(conn)["observed_gen"] == 5
    assert last_status(conn)["serving_release"] == RID


async def test_a_restarted_agent_reports_gen_0_and_what_its_engine_really_serves(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """S1-2: the gen is never saved; the content comes from the engine, not memory."""
    box, conn = await start_box(plat, make_box, release)
    assert (await load(plat, conn, release, 5))["ok"]

    box, conn = await restart_agent(plat, make_box, release, box)

    first = await first_status(plat, conn)
    assert first["observed_gen"] == 0
    assert first["serving_release"] == RID
    assert first["inventory"]["folders"] == {RID: box.runtime.cache.folder_bytes(RID)}


async def test_serving_release_follows_the_engine_not_the_agents_memory(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """S1-4: the engine stopped serving behind the agent's back; the next order's status says
    so, whatever the agent last loaded."""
    box, conn = await start_box(plat, make_box, release)
    assert (await load(plat, conn, release, 5))["ok"]
    box.engine.ready = False

    await order_and_wait(plat, conn, "drain", {"deadline_s": 1})

    assert last_status(conn)["serving_release"] == ""


# ---- target_gen -------------------------------------------------------------------------------


async def test_the_same_gen_sent_again_after_it_is_done_is_reported_and_nothing_else(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """S1-1: a re-send (new order id, same gen) of a load already serving: no proof, no new
    `starting`, the engine untouched; one status says where the box is."""
    box, conn = await start_box(plat, make_box, release)
    assert (await load(plat, conn, release, 5))["ok"]
    evidence_before, sent_before = len(conn.of("evidence")), len(statuses(conn))

    result = await load(plat, conn, release, 5)

    assert result == {**result, "ok": True, "code": "ok"}
    assert len(conn.of("evidence")) == evidence_before
    after = statuses(conn)[sent_before:]
    assert [(s["state"], s["observed_gen"], s["serving_release"]) for s in after] == [
        ("active", 5, RID)
    ]
    assert len(box.engine.started) == 1 and box.server.drains == []


async def test_the_same_gen_sent_again_while_it_runs_is_not_a_second_job(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """S1-1: the platform re-sends while the engine is still starting. The box says it is on
    it (not `busy`, which reads as a failure) and the first order still finishes."""
    box, conn = await start_box(plat, make_box, release)
    box.engine.start_gate = asyncio.Event()
    first = await plat.order(conn, "load_model", {**release.load_args(conn), "target_gen": 5})
    await plat.wait_for(lambda: any(s["step"] == "engine_starting" for s in statuses(conn)))

    again = await load(plat, conn, release, 5)
    box.engine.start_gate.set()
    await plat.wait_for(lambda: plat.result_of(conn, first["order_id"]) is not None)

    assert again["ok"] is False and again["code"] == "in_progress"
    assert plat.result_of(conn, first["order_id"])["ok"]  # type: ignore[index]
    assert len(box.engine.started) == 1


async def test_a_lower_gen_is_answered_stale_and_nothing_is_done(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """S1-3: nothing is done; one status says where the box is."""
    box, conn = await start_box(plat, make_box, release)
    assert (await load(plat, conn, release, 5))["ok"]
    evidence_before, sent_before = len(conn.of("evidence")), len(statuses(conn))

    result = await load(plat, conn, release, 4)

    assert result["ok"] is False and result["code"] == "stale"
    assert len(conn.of("evidence")) == evidence_before
    assert [s["observed_gen"] for s in statuses(conn)[sent_before:]] == [5]
    assert len(box.engine.started) == 1


async def test_the_same_gen_after_a_failure_runs_again(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Vectors rev 7 `same_gen_job_failed_content_differs`: every recovery re-sends the same
    gen (design §12); the box runs the job again. Loops are the platform's to stop."""
    box, conn = await start_box(plat, make_box, release)
    box.engine.fail_start = RuntimeError("boom")
    assert (await load(plat, conn, release, 5))["ok"] is False
    box.engine.fail_start = None

    again = await load(plat, conn, release, 5)

    assert again["ok"], again
    assert last_status(conn)["observed_gen"] == 5
    assert last_status(conn)["serving_release"] == RID


async def test_the_next_gen_for_the_same_release_reuses_the_files_on_disk(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Platform B2 re-send (operator D5, 11 Dec): a failed load is re-sent at the NEXT gen with
    the same target. The box takes it as a new job and finds the weights already on disk: it
    loads again with no new download (an HF release says `weights_reused`)."""
    box, conn = await start_box(plat, make_box, release)
    box.engine.fail_start = RuntimeError("boom")
    assert (await load(plat, conn, release, 5))["ok"] is False
    box.engine.fail_start = None
    downloaded = len(release.server.requests)

    again = await load(plat, conn, release, 6)

    assert again["ok"], again
    assert downloaded > 0
    assert len(release.server.requests) == downloaded
    assert (last_status(conn)["observed_gen"], last_status(conn)["serving_release"]) == (6, RID)


async def test_serving_release_is_empty_once_a_replace_has_stopped_the_engine(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """Review P1: from the unload on, the old release is not served; every later status says so
    until the new one serves."""
    _box, conn = await start_box(plat, make_box, release)
    assert (await load(plat, conn, release, 1))["ok"]
    second = Release(tmp_path, plat, rid="rel-2")
    release.server.root = second.server.root
    sent_before = len(statuses(conn))
    args = {**second.load_args(conn), "target_gen": 2, "disk": "replace", "gives_up": RID}

    assert (await order_and_wait(plat, conn, "load_model", args))["ok"]

    after = statuses(conn)[sent_before:]
    steps = [s["step"] for s in after]
    unloaded = steps.index("unloading_old_model") + 1
    served = steps.index("engine_ready")
    assert all(s["serving_release"] == "" for s in after[unloaded:served])
    assert after[served]["serving_release"] == "rel-2"


async def test_the_same_gen_runs_again_when_the_engine_no_longer_serves_it(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Content is the truth (§2.1): a done gen whose release is not served any more is redone."""
    box, conn = await start_box(plat, make_box, release)
    assert (await load(plat, conn, release, 5))["ok"]
    box.engine.ready = False
    box.engine.model_release_id = None

    result = await load(plat, conn, release, 5)

    assert result["ok"], result
    assert len(box.engine.started) == 2


async def test_a_new_server_row_starts_the_gen_again(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Review R2: admitted as another server row, the box's gen belongs to the old row; the new
    row's gen 1 is a new job, never `stale`."""
    _box, conn = await start_box(plat, make_box, release)
    assert (await load(plat, conn, release, 7))["ok"]
    plat.server_id = "srv-2"
    await plat.drop_connections()
    conn = await plat.wait_admitted(2)

    result = await load(plat, conn, release, 1)

    assert (await first_status(plat, conn))["observed_gen"] == 0
    assert result["ok"], result


async def test_orders_without_a_gen_work_as_before(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """V7: a platform that sends no `target_gen` still loads; the box reports gen 0."""
    _box, conn = await start_box(plat, make_box, release)

    result = await order_and_wait(plat, conn, "load_model", release.load_args(conn))

    assert result["ok"], result
    assert last_status(conn)["observed_gen"] == 0


# ---- inventory --------------------------------------------------------------------------------


async def test_inventory_goes_out_on_each_new_starting_step_and_not_on_byte_ticks(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """S1-7 (review R7)."""
    _box, conn = await start_box(plat, make_box, release)

    assert (await load(plat, conn, release, 5))["ok"]

    starting = [s for s in statuses(conn) if s["state"] == "starting"]
    steps = [s["step"] for s in starting]
    changed = [n for n, step in enumerate(steps) if n == 0 or step != steps[n - 1]]
    assert all("inventory" in starting[n] for n in changed)
    assert all("inventory" not in s for n, s in enumerate(starting) if n not in changed)


# ---- start-up sweep ---------------------------------------------------------------------------


def _aged(path: Path, data: bytes, hours: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    stamp = time.time() - hours * 3600
    os.utime(path, (stamp, stamp))
    return path


async def test_the_start_up_sweep_removes_only_old_partials_inside_models(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """S1-5 (review R1): old `.partial` files and their sidecars go; a young one stays for the
    download to resume; finished files, folders and anything outside `models` are never
    touched."""
    models = tmp_path / "data" / "models"
    old = _aged(models / "rel-old" / "a.bin.partial", b"x" * 10, 30)
    old_sidecar = _aged(models / "rel-old" / "a.bin.partial.json", b"{}", 30)
    young = _aged(models / "rel-new" / "a.bin.partial", b"x" * 10, 1)
    finished = _aged(models / "rel-old" / "b.bin", b"x" * 10, 30)
    outside = _aged(tmp_path / "data" / "keep.partial", b"x", 30)

    _box, conn = await start_box(plat, make_box, release)

    assert not old.exists() and not old_sidecar.exists()
    assert young.exists() and finished.exists() and outside.exists()
    assert (models / "rel-old").is_dir()
    assert (await first_status(plat, conn))["inventory"]["partials"] == [
        {"name": "rel-new/a.bin.partial", "bytes": 10, "active": False}
    ]


async def test_the_sweep_never_follows_a_link_out_of_models(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    outside = _aged(tmp_path / "elsewhere" / "x.partial", b"x", 30)
    models = tmp_path / "data" / "models"
    models.mkdir(parents=True)
    (models / "linked").symlink_to(outside.parent, target_is_directory=True)

    await start_box(plat, make_box, release)

    assert outside.exists()


async def test_a_resend_after_the_line_drops_mid_load_finds_the_job_still_running(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """A line drop cancels the line's wait for the answer, never the job or its gen."""
    box, conn = await start_box(plat, make_box, release)
    box.engine.start_gate = asyncio.Event()
    await plat.order(conn, "load_model", {**release.load_args(conn), "target_gen": 5})
    await plat.wait_for(lambda: any(s["step"] == "engine_starting" for s in statuses(conn)))
    await plat.drop_connections()
    conn = await plat.wait_admitted(2)

    again = await load(plat, conn, release, 5)
    box.engine.start_gate.set()
    await plat.wait_for(lambda: last_status(conn)["state"] == "active")

    assert (again["ok"], again["code"]) == (False, "in_progress")
    assert last_status(conn)["observed_gen"] == 5
    assert len(box.engine.started) == 1


async def test_a_replace_that_gives_up_another_folder_is_refused_and_deletes_nothing(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """R10 + review U1: the platform approved deleting `gives_up`; the engine serves something
    else. Nothing is deleted and the box keeps serving what it served: a bookkeeping difference
    on a normal update must not take it Down. Its own load-class code lets the platform re-send
    with `gives_up` from the reported `serving_release`."""
    box, conn = await start_box(plat, make_box, release)
    assert (await load(plat, conn, release, 1))["ok"]
    second = Release(tmp_path, plat, rid="rel-2")
    args = {**second.load_args(conn), "target_gen": 2, "disk": "replace", "gives_up": "rel-other"}

    result = await order_and_wait(plat, conn, "load_model", args)
    await plat.send(conn, "request", request_body("r1"))
    await plat.wait_for(lambda: len(conn.of("done")) == 1)

    assert (result["ok"], result["code"]) == (False, "gives_up_mismatch")
    said = last_status(conn)
    assert (said["state"], said["error_code"]) == ("active", "gives_up_mismatch")
    assert said["serving_release"] == RID
    assert box.engine.stops == [] and box.server.drains == []
    assert RID in box.runtime.cache.report() and box.runtime.state == "active"


async def test_the_status_naming_what_serves_goes_out_before_the_gives_up_mismatch_answer(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """Vectors rev 11: the hub re-sends once with the last serving_release it holds, so the
    status must reach it before the order_result."""
    _box, conn = await start_box(plat, make_box, release)
    assert (await load(plat, conn, release, 1))["ok"]
    second = Release(tmp_path, plat, rid="rel-2")
    args = {**second.load_args(conn), "target_gen": 2, "disk": "replace", "gives_up": "rel-other"}

    body = await plat.order(conn, "load_model", args)
    await plat.wait_for(lambda: plat.result_of(conn, body["order_id"]) is not None)

    sent = [(t, b) for t, b in conn.received if t in ("status", "order_result")]
    answer = next(
        n
        for n, (t, b) in enumerate(sent)
        if t == "order_result" and b == plat.result_of(conn, body["order_id"])
    )
    kind, before = sent[answer - 1]
    assert kind == "status" and before["serving_release"] == RID
    assert before["error_code"] == "gives_up_mismatch"


async def test_a_replace_that_gives_up_the_served_folder_runs(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    _box, conn = await start_box(plat, make_box, release)
    assert (await load(plat, conn, release, 1))["ok"]
    second = Release(tmp_path, plat, rid="rel-2")
    release.server.root = second.server.root
    args = {**second.load_args(conn), "target_gen": 2, "disk": "replace", "gives_up": RID}

    result = await order_and_wait(plat, conn, "load_model", args)

    assert result["ok"], result
    assert last_status(conn)["serving_release"] == "rel-2"


async def test_the_hello_declares_box_state(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Vectors rev 16: box_state is a level, the highest the box supports. This box also takes
    clean with reset (staff Empty this box), so it declares 2; the platform sends that order only
    at 2 or more."""
    _box, conn = await start_box(plat, make_box, release)

    assert conn.hello["declared"]["box_state"] == 2


async def test_a_plain_drain_says_the_draining_step(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Vectors rev 12: `draining` (heartbeat `finishing_requests`); a switch keeps
    `switching_model`."""
    _box, conn = await start_box(plat, make_box, release)
    assert (await load(plat, conn, release, 1))["ok"]

    await order_and_wait(plat, conn, "drain", {"deadline_s": 1})

    assert (last_status(conn)["state"], last_status(conn)["step"]) == ("draining", "draining")


# ---- job_gen (out-of-step N4 = Q11): which gen the running job works on -----------------------


async def test_every_status_while_a_job_runs_names_its_gen(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """The platform tells "behind" (the job runs) from "lost" (no job) without guessing."""
    box, conn = await start_box(plat, make_box, release)
    box.engine.start_gate = asyncio.Event()
    sent_before = len(statuses(conn))
    first = await plat.order(conn, "load_model", {**release.load_args(conn), "target_gen": 5})
    await plat.wait_for(lambda: any(s["step"] == "engine_starting" for s in statuses(conn)))

    box.engine.start_gate.set()
    await plat.wait_for(lambda: plat.result_of(conn, first["order_id"]) is not None)

    during = [s for s in statuses(conn)[sent_before:] if s["state"] == "starting"]
    assert during and all(s["job_gen"] == 5 for s in during)


async def test_a_status_with_no_job_running_leaves_job_gen_out(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    assert (await load(plat, conn, release, 5))["ok"]
    await box.runtime.report_status({})
    await plat.wait_for(lambda: statuses(conn)[-1]["step"] == "serving")

    assert "job_gen" not in statuses(conn)[-1]


# ---- engine start progress (out-of-step N2, N3, N5) --------------------------------------------


class FakeGpu:
    """Whole-box NVML fields as the heartbeat reads them; `used` moves as a test says."""

    def __init__(self) -> None:
        self.used = 1000

    async def read(self) -> dict[str, int]:
        return {"gpu_mem_used_mib": self.used, "gpu_mem_total_mib": 80_000, "gpu_power_w": 70}


async def test_an_engine_start_reports_gpu_memory_loaded_and_its_phase(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """A long start says it is moving, so the platform never judges it on a clock."""
    gpu = FakeGpu()
    box, conn = await start_box(plat, make_box, release, gpu_reader=gpu, engine_progress_s=0.01)
    box.engine.start_gate = asyncio.Event()
    order = await plat.order(conn, "load_model", release.load_args(conn))
    await plat.wait_for(lambda: any(s["step"] == "engine_starting" for s in statuses(conn)))

    gpu.used = 21_000
    box.engine.progress = {"phase": "loading_weights", "done": 9, "total": 20, "cpu_ticks": 5}
    await plat.wait_for(
        lambda: any(s["detail"].get("engine_phase") == "loading_weights" for s in statuses(conn))
    )
    heartbeat = box.runtime.step_report()
    box.engine.start_gate.set()
    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)

    [detail] = [
        s["detail"] for s in statuses(conn) if s["detail"].get("engine_phase") == "loading_weights"
    ][:1]
    assert detail["gpu_mem_loaded_bytes"] == 20_000 * 1024 * 1024
    assert (detail["engine_phase_done"], detail["engine_phase_total"]) == (9, 20)
    assert detail["idle_s"] == 0
    assert heartbeat == {
        "step": "engine_starting",
        "gpu_mem_loaded_bytes": 20_000 * 1024 * 1024,
        "engine_phase": "loading_weights",
    }
    assert plat.result_of(conn, order["order_id"])["ok"]  # type: ignore[index]


def quiet_clock(box: Any, step_s: float = 120.0) -> None:
    """Every read of the box's clock is `step_s` later; nothing else moves."""
    clock = [0.0]

    def tick() -> float:
        clock[0] += step_s
        return clock[0]

    box.runtime._monotonic = tick


async def test_an_engine_silent_for_the_window_is_restarted_once_then_failed(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Slow vs stuck U1 (N5 live): no sign of life for 10 min, one restart; silent again, the
    start fails engine_start_stalled and the engine is stopped (never ready later, unreported)."""
    box, conn = await start_box(
        plat, make_box, release, gpu_reader=FakeGpu(), engine_progress_s=0.01
    )
    quiet_clock(box)
    box.engine.ready_gate = asyncio.Event()
    order = await plat.order(conn, "load_model", release.load_args(conn))

    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None, timeout=5)

    assert not plat.result_of(conn, order["order_id"])["ok"]  # type: ignore[index]
    assert box.engine.restarts == ["engine_start_stalled"]
    assert any(s["step"] == "engine_restart" for s in statuses(conn))
    assert statuses(conn)[-1]["state"] == "failed"
    assert statuses(conn)[-1]["error_code"] == "engine_start_stalled"
    assert box.engine.stops


async def test_an_engine_that_comes_up_after_its_one_restart_serves(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(
        plat, make_box, release, gpu_reader=FakeGpu(), engine_progress_s=0.01
    )
    quiet_clock(box)
    box.engine.ready_gate = asyncio.Event()
    order = await plat.order(conn, "load_model", release.load_args(conn))
    await plat.wait_for(lambda: box.engine.restarts == ["engine_start_stalled"], timeout=5)

    box.engine.ready_gate.set()
    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)

    assert plat.result_of(conn, order["order_id"])["ok"]  # type: ignore[index]
    assert statuses(conn)[-1]["state"] == "active"


async def stall_an_update(
    plat: FakePlatform, conn: PlatConn, box: Any, release: Release, args: dict[str, Any]
) -> dict[str, Any]:
    """Serving, then an update whose engine never shows life: the update's result."""
    quiet_clock(box)
    box.engine.ready_gate = asyncio.Event()
    order = await plat.order(conn, "load_model", args)
    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None, timeout=5)
    return plat.result_of(conn, order["order_id"])  # type: ignore[return-value]


@pytest.mark.parametrize("update", ["model_switch", "settings_change"])
async def test_an_engine_stuck_during_an_update_fails_the_update_and_takes_no_customers(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path, update: str
) -> None:
    """Slow vs stuck, updates (VarKrishin 13 Dec): a model switch (rollout, rollback) and a
    settings change start the engine like a join does, so U1 holds there too. The update's step
    fails engine_start_stalled, cleanly, so the platform's own rules (auto-fix, a rollout's
    pause or rollback) take over; the box never accepts a customer on the stuck engine."""
    box, conn = await start_box(
        plat, make_box, release, gpu_reader=FakeGpu(), engine_progress_s=0.01
    )
    assert (await do_load(plat, conn, release))["ok"]
    if update == "model_switch":
        second = Release(tmp_path, plat, rid="rel-2")
        release.server.root = second.server.root  # the box's CDN now serves rel-2's files
        args = second.load_args(conn)
    else:
        release.manifest["engine_settings"] = {"max_num_seqs": 8}
        args = release.load_args(conn)

    result = await stall_an_update(plat, conn, box, release, args)

    assert not result["ok"]
    assert box.engine.restarts == ["engine_start_stalled"]
    assert statuses(conn)[-1]["state"] == "failed"
    assert statuses(conn)[-1]["error_code"] == "engine_start_stalled"
    assert box.engine.stops
    assert not box.server.accepting


async def test_a_slow_start_whose_cpu_time_rises_is_never_called_stalled(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """A cold CPU start (156 s first answer on Phala) keeps its CPU busy: it waits, uncut."""
    box, conn = await start_box(
        plat, make_box, release, gpu_reader=FakeGpu(), engine_progress_s=0.01
    )
    quiet_clock(box)
    box.engine.ready_gate = asyncio.Event()
    ticks = [0]

    async def busy() -> dict[str, Any]:
        ticks[0] += 12_000 * 4  # four cores busy for the 120 s between reads
        return {"phase": "compiling", "cpu_ticks": ticks[0]}

    box.engine.start_progress = busy  # type: ignore[method-assign]
    order = await plat.order(conn, "load_model", release.load_args(conn))
    await plat.wait_for(lambda: ticks[0] >= 48_000 * 30)  # an hour of reads

    box.engine.ready_gate.set()
    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)

    assert plat.result_of(conn, order["order_id"])["ok"]  # type: ignore[index]
    assert box.engine.restarts == []


# ---- engine failures without any log text (operator 10 Dec) -----------------------------------


async def test_a_start_up_crash_says_the_gpu_memory_in_use_when_it_failed(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    from trishool_miner.agent.engine.errors import EngineError

    gpu = FakeGpu()
    box, conn = await start_box(plat, make_box, release, gpu_reader=gpu, engine_progress_s=0.01)
    box.engine.start_gate = asyncio.Event()
    crash = {"reason": "cuda_error", "exit_code": 1, "phase": "loading_weights"}
    box.engine.fail_start = EngineError("engine_crash", crash=crash)
    order = await plat.order(conn, "load_model", release.load_args(conn))
    await plat.wait_for(lambda: any(s["step"] == "engine_starting" for s in statuses(conn)))
    gpu.used = 30_000
    await plat.wait_for(lambda: box.runtime._engine_gpu_mib == 30_000)

    box.engine.start_gate.set()
    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)

    last = statuses(conn)[-1]
    assert last["detail"]["crash"] == {**crash, "numbers": {"gpu_mem_used_mib": 30_000}}


async def test_a_crash_while_serving_carries_the_engine_s_report(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box = make_box(plat, http=release.server.client(), engine_watch_s=0.01)
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]
    box.engine.crash = {"reason": "nccl_error", "exit_code": 1, "phase": "api_up"}

    box.engine.exit_code = "engine_crash"
    await plat.wait_for(
        lambda: any(s["error_code"] == "engine_crash" for s in statuses(conn)), timeout=2
    )

    [failed] = [s for s in statuses(conn) if s["error_code"] == "engine_crash"][:1]
    assert failed["detail"]["crash"] == {"reason": "nccl_error", "exit_code": 1, "phase": "api_up"}


async def test_a_crash_the_engine_recovered_from_is_said_once(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Operator 10 Dec (b): one status, "engine restarted after a crash", with the cause code;
    the box keeps serving (state active, no error code)."""
    box = make_box(plat, http=release.server.client(), engine_watch_s=0.01)
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]
    crash = {
        "reason": "gpu_out_of_memory",
        "exit_code": 137,
        "signal": "sigkill",
        "phase": "api_up",
    }

    box.engine.restart_record = ("1:a1", 1, crash)
    await plat.wait_for(lambda: any(s["step"] == "engine_restarted" for s in statuses(conn)))
    await asyncio.sleep(0.1)  # more watch polls: still one status for this restart
    box.engine.restart_record = ("1:a1", 2, crash)
    await plat.wait_for(
        lambda: len([s for s in statuses(conn) if s["step"] == "engine_restarted"]) == 2
    )

    said = [s for s in statuses(conn) if s["step"] == "engine_restarted"]
    assert [(s["state"], s["error_code"], s["detail"]) for s in said] == [
        ("active", "", {"crash": crash, "restarts": 1, "restart_id": "1:a1"}),
        ("active", "", {"crash": crash, "restarts": 2, "restart_id": "1:a1"}),
    ]
    assert box.runtime.state == "active"


async def test_a_restart_said_before_the_agent_restarted_is_not_said_again(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """Vectors rev 15 (a291e143): each restart is said exactly once, also across an agent
    restart. The box keeps the last one it said on the data disk."""
    (tmp_path / "data").mkdir(exist_ok=True)
    said_file = tmp_path / "data" / "engine_restart_said.json"
    said_file.write_text('{"run": "1:a1", "count": 1}')
    box = make_box(plat, http=release.server.client(), engine_watch_s=0.01)
    conn = await plat.wait_admitted()
    crash = {"reason": "cuda_error", "exit_code": 1, "phase": "api_up"}
    box.engine.restart_record = ("1:a1", 1, crash)  # said by the agent process before this one
    assert (await do_load(plat, conn, release))["ok"]
    await asyncio.sleep(0.1)  # several watch polls while active

    box.engine.restart_record = ("1:a1", 2, crash)
    await plat.wait_for(lambda: any(s["step"] == "engine_restarted" for s in statuses(conn)))

    said = [s["detail"]["restarts"] for s in statuses(conn) if s["step"] == "engine_restarted"]
    assert said == [2]
    assert said_file.read_text() == '{"run": "1:a1", "count": 2}'


async def test_a_restart_while_the_agent_was_down_is_still_said(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box = make_box(plat, http=release.server.client(), engine_watch_s=0.01)
    conn = await plat.wait_admitted()
    box.engine.restart_record = (
        "1:a1",
        1,
        {"reason": "nccl_error", "exit_code": 1, "phase": "api_up"},
    )

    assert (await do_load(plat, conn, release))["ok"]

    await plat.wait_for(lambda: any(s["step"] == "engine_restarted" for s in statuses(conn)))


async def test_a_new_supervisor_run_s_first_restart_is_said(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """The engine container restarted: its count starts at 1 again, but it is another run."""
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "data" / "engine_restart_said.json").write_text('{"run": "1:a1", "count": 1}')
    box = make_box(plat, http=release.server.client(), engine_watch_s=0.01)
    conn = await plat.wait_admitted()
    box.engine.restart_record = ("1:b2", 1, {"reason": "cuda_error", "exit_code": 1})

    assert (await do_load(plat, conn, release))["ok"]

    await plat.wait_for(lambda: any(s["step"] == "engine_restarted" for s in statuses(conn)))


async def test_a_restart_whose_status_did_not_go_out_is_said_on_the_next_look(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """Review of #79 (N3): marked as said only after the status went out; a line that was down
    means it is said again on the next look, never lost."""
    from trishool_miner.agent.interfaces import LineDownError

    box = make_box(plat, http=release.server.client(), engine_watch_s=0.01)
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]
    send, failed = box.runtime._send, []

    async def first_one_fails(kind: str, body: dict[str, Any]) -> None:
        if kind == "status" and body["step"] == "engine_restarted" and not failed:
            failed.append(body)
            raise LineDownError("line_down")
        await send(kind, body)

    box.runtime._send = first_one_fails  # type: ignore[method-assign]
    crash = {"reason": "cuda_error", "exit_code": 1, "phase": "api_up"}
    box.engine.restart_record = ("1:a1", 1, crash)

    await plat.wait_for(lambda: any(s["step"] == "engine_restarted" for s in statuses(conn)))

    assert failed and len([s for s in statuses(conn) if s["step"] == "engine_restarted"]) == 1
    assert (tmp_path / "data" / "engine_restart_said.json").read_text() == (
        '{"run": "1:a1", "count": 1}'
    )


async def test_the_last_restart_is_said_again_after_the_line_comes_back(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """bsr-test crash-5: a status written into a line the hub already closed is lost, and
    nothing acknowledges it. So after every admitted the box says its last restart once more;
    the platform drops repeats by (restart_id, restarts)."""
    box = make_box(plat, http=release.server.client(), engine_watch_s=0.01)
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]
    crash = {"reason": "cuda_error", "exit_code": 1, "phase": "api_up"}
    box.engine.restart_record = ("1:a1", 1, crash)
    await plat.wait_for(lambda: any(s["step"] == "engine_restarted" for s in statuses(conn)))

    await plat.drop_connections()
    conn = await plat.wait_admitted(2)
    await plat.wait_for(lambda: any(s["step"] == "engine_restarted" for s in statuses(conn)))

    again = [s["detail"] for s in statuses(conn) if s["step"] == "engine_restarted"]
    assert again == [{"crash": crash, "restarts": 1, "restart_id": "1:a1"}]


async def test_a_restart_the_engine_has_moved_on_from_is_not_said_again(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box = make_box(plat, http=release.server.client(), engine_watch_s=0.01)
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]
    box.engine.restart_record = ("1:a1", 1, {"reason": "cuda_error", "exit_code": 1})
    await plat.wait_for(lambda: any(s["step"] == "engine_restarted" for s in statuses(conn)))
    box.engine.restart_record = None  # a new engine start: that restart is history

    await plat.drop_connections()
    conn = await plat.wait_admitted(2)
    await asyncio.sleep(0.1)

    assert not any(s["step"] == "engine_restarted" for s in statuses(conn))


# ---- Stage 3 ladder on the box (reference §5a): the reload rung -------------------------------


async def test_a_reload_with_the_next_gen_restarts_a_serving_engine(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Reference §5a: restart_engine with T + 1 is a new job, so a serving engine really restarts
    (same T would only answer ok)."""
    box, conn = await start_box(plat, make_box, release)
    assert (await load(plat, conn, release, 5))["ok"]

    same = await order_and_wait(plat, conn, "restart_engine", {"reason": "c", "target_gen": 5})
    reload = await order_and_wait(plat, conn, "restart_engine", {"reason": "c", "target_gen": 6})

    assert (same["ok"], reload["ok"]) == (True, True)
    assert box.engine.restarts == ["c"]  # only the T + 1 one restarted
    assert box.runtime.state == "active" and statuses(conn)[-1]["observed_gen"] == 6


async def test_a_reload_waits_as_long_as_the_release_allows(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Design §13 item 12 / reference Q6: the engine wait comes from the signed manifest
    (ready_timeout_s, computed from the model's size). A reload of a big model must not give
    up at the old fixed hour."""
    release.manifest["engine_settings"] = {"ready_timeout_s": 7200}
    box, conn = await start_box(plat, make_box, release)
    assert (await load(plat, conn, release, 5))["ok"]

    assert (await order_and_wait(plat, conn, "restart_engine", {"reason": "c", "target_gen": 6}))[
        "ok"
    ]

    assert box.engine.ready_waits == [7200.0, 7200.0]  # the load's wait, then the reload's


async def test_a_taken_over_engine_s_reload_waits_as_long_as_its_release_allows(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Review of #80 (N1): after an agent restart the engine is taken over (model resume) by the
    re-sent load, which reads the release's wait; a reload then waits as long."""
    release.manifest["engine_settings"] = {"ready_timeout_s": 7200}
    box, conn = await start_box(plat, make_box, release)
    box.engine.running = RID  # an engine still serving from before this agent process
    assert (await load(plat, conn, release, 5))["ok"]
    assert box.engine.adopted == [RID]

    assert (await order_and_wait(plat, conn, "restart_engine", {"reason": "c", "target_gen": 6}))[
        "ok"
    ]

    assert box.engine.ready_waits[-1] == 7200.0


# ---- stuck while serving (slow vs stuck S1, D1) ------------------------------------------------


async def serving_box(plat: FakePlatform, make_box: MakeBox, release: Release) -> tuple[Any, Any]:
    box = make_box(plat, http=release.server.client(), serving_check_s=0.01)
    quiet_clock(box, step_s=10.0)  # every check is 10 s later
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]
    return box, conn


def hung(conn: Any) -> list[dict[str, Any]]:
    return [s for s in statuses(conn) if s["error_code"] == "engine_hung"]


async def test_work_in_flight_and_no_token_for_30_s_fails_engine_hung_and_heals(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await serving_box(plat, make_box, release)
    box.server.in_flight = 2

    await plat.wait_for(lambda: bool(hung(conn)), timeout=2)

    assert hung(conn)[0]["state"] == "failed"
    assert box.runtime.state == "failed"


async def test_a_cpu_box_s_longer_no_progress_window_keeps_a_slow_first_step_serving(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """#154 B7 (13 Dec): a fresh CPU engine moves no token counter for minutes on its first
    steps; with TRISHOOL_ENGINE_NO_PROGRESS_S=1800 ten minutes of that is not stuck."""
    box = make_box(
        plat, http=release.server.client(), serving_check_s=0.01, engine_no_progress_s=1800.0
    )
    quiet_clock(box, step_s=10.0)
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]
    box.server.in_flight = 1
    looks = [0]
    frozen = box.engine.liveness

    async def counted(timeout_s: float) -> Any:
        looks[0] += 1
        return await frozen(timeout_s)

    box.engine.liveness = counted  # type: ignore[method-assign]
    await plat.wait_for(lambda: looks[0] >= 60)  # 600 s of checks, no token moved

    assert not hung(conn)
    assert box.runtime.state == "active"


async def test_a_frozen_health_check_three_times_fails_engine_hung(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    from trishool_miner.agent.engine_liveness import EngineLook

    box, conn = await serving_box(plat, make_box, release)
    box.engine.look = EngineLook(healthy=False, tokens=None)

    await plat.wait_for(lambda: bool(hung(conn)), timeout=2)


async def test_an_engine_crash_the_supervisor_restarts_is_one_restart_said_as_a_crash(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """GPU-4 (13 Dec, G6): EngineCore killed, vLLM's API server exits 0 and the supervisor
    restarts the engine by itself. `/health` fails while it does: the serving watch stands down,
    so no `engine_hung` and no second (self-heal) restart; once back, the one restart is said as
    "engine restarted after a crash" with exit code 0."""
    from trishool_miner.agent.engine_liveness import EngineLook

    box = make_box(plat, http=release.server.client(), serving_check_s=0.01, engine_watch_s=0.01)
    quiet_clock(box, step_s=10.0)
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]
    box.server.in_flight = 1
    looks = [0]

    async def down(timeout_s: float) -> EngineLook:
        looks[0] += 1
        return EngineLook(healthy=False, tokens=None)

    box.engine.restarting_now = True
    box.engine.liveness = down  # type: ignore[method-assign]
    await plat.wait_for(lambda: looks[0] >= 12)  # 120 s of failed checks while it restarts

    assert not hung(conn)
    assert box.runtime.state == "active"
    assert box.engine.restarts == []

    crash = {"reason": "unknown", "exit_code": 0, "phase": "api_up"}
    del box.engine.liveness  # healthy again
    box.server.in_flight = 0  # the crash ended the answers in flight
    box.engine.restarting_now = False
    box.engine.restart_record = ("1:a1", 1, crash)
    await plat.wait_for(lambda: any(s["step"] == "engine_restarted" for s in statuses(conn)))
    await asyncio.sleep(0.1)

    said = [s for s in statuses(conn) if s["step"] == "engine_restarted"]
    assert [(s["state"], s["error_code"], s["detail"]) for s in said] == [
        ("active", "", {"crash": crash, "restarts": 1, "restart_id": "1:a1"}),
    ]
    assert not hung(conn)
    assert box.engine.restarts == []  # exactly one restart: the supervisor's own


async def test_a_supervisor_restart_that_never_comes_back_is_still_called_hung(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """The serving watch stands down for a supervisor restart only as long as any engine start
    may take (the release's ready wait); past that a dead `/health` fails `engine_hung` again."""
    from trishool_miner.agent.engine_liveness import EngineLook

    box, conn = await serving_box(plat, make_box, release)
    box.engine.restarting_now = True
    box.engine.look = EngineLook(healthy=False, tokens=None)

    await plat.wait_for(lambda: bool(hung(conn)), timeout=10)

    assert box.runtime.state == "failed"


async def test_a_slow_engine_moving_tokens_keeps_serving(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    from trishool_miner.agent.engine_liveness import EngineLook

    box, conn = await serving_box(plat, make_box, release)
    box.server.in_flight = 1
    looks = [0]

    async def slow(timeout_s: float) -> EngineLook:
        looks[0] += 1
        return EngineLook(healthy=True, tokens=looks[0])  # one token a check

    box.engine.liveness = slow  # type: ignore[method-assign]
    await plat.wait_for(lambda: looks[0] >= 50)

    assert not hung(conn)
    assert box.runtime.state == "active"


async def test_an_idle_engine_is_never_called_hung(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await serving_box(plat, make_box, release)
    looks = [0]
    healthy = box.engine.liveness

    async def counted(timeout_s: float) -> Any:
        looks[0] += 1
        return await healthy(timeout_s)

    box.engine.liveness = counted  # type: ignore[method-assign]
    await plat.wait_for(lambda: looks[0] >= 50)

    assert not hung(conn)


# ---- engine start-up steps (Brewhall #108, VarKrishin 13 Dec) ------------------------------------

START_STEPS = [
    ("engine_up", {}),
    ("warm_up", {"attempt": 1}),
    ("warm_up_cut", {"attempt": 1, "after_ms": 120_000, "reason": "timeout"}),
    ("warm_up", {"attempt": 2}),
    ("warmed_up", {"attempt": 2, "took_ms": 900}),
]


def sent_steps(conn: PlatConn, after: int = 0) -> list[str]:
    return [s["step"] for s in statuses(conn)[after:] if s["state"] == "starting"]


@pytest.mark.parametrize("load", ["join", "model_switch", "settings_change"])
async def test_a_start_sends_engine_up_and_each_warm_up_try_before_the_engine_serves(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path, load: str
) -> None:
    """The steps go out on a join and on every update that starts the engine (a model switch for
    a rollout or rollback, a settings change), in order, between engine_starting and engine_ready,
    each under the heartbeat word engine_starting."""
    box, conn = await start_box(plat, make_box, release)
    args = release.load_args(conn)
    before = 0
    if load != "join":
        assert (await do_load(plat, conn, release))["ok"]
        before = len(statuses(conn))
        if load == "model_switch":
            second = Release(tmp_path, plat, rid="rel-2")
            release.server.root = second.server.root
            args = second.load_args(conn)
        else:
            release.manifest["engine_settings"] = {"max_num_seqs": 8}
            args = release.load_args(conn)
    box.engine.ready_steps = START_STEPS

    order = await plat.order(conn, "load_model", args)
    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)

    steps = sent_steps(conn, before)
    news = [step for step, _ in START_STEPS]
    at = steps.index("engine_up")
    assert steps[at : at + len(news)] == news
    assert {"engine_starting", "engine_settings", "engine_restart"} & set(steps[:at])
    assert statuses(conn)[-1]["step"] == "engine_ready"
    assert [s["detail"] for s in statuses(conn) if s["step"] == "warm_up_cut"] == [
        START_STEPS[2][1]
    ]


async def test_a_slow_warm_up_keeps_saying_warm_up_with_its_time_so_far(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """While a try runs, the start's regular status repeats warm_up (not engine_starting) with how
    long the try has run: a rising time is progress, never a stuck step."""
    box, conn = await start_box(
        plat, make_box, release, gpu_reader=FakeGpu(), engine_progress_s=0.01
    )
    box.engine.ready_steps = START_STEPS[:2]
    box.engine.step_gate = asyncio.Event()
    order = await plat.order(conn, "load_model", release.load_args(conn))
    await plat.wait_for(
        lambda: any("elapsed_ms" in s["detail"] for s in statuses(conn) if s["step"] == "warm_up")
    )
    heartbeat = box.runtime.step_report()

    box.engine.step_gate.set()
    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)

    repeats = [s["detail"] for s in statuses(conn) if s["step"] == "warm_up"]
    assert all(detail["attempt"] == 1 for detail in repeats)
    assert heartbeat["step"] == "engine_starting"
    assert plat.result_of(conn, order["order_id"])["ok"]  # type: ignore[index]
