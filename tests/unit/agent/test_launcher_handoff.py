"""The agent with the v1 box launcher: it re-sends the engine's
start as soon as a new engine container's supervisor has booted, reports the running digest,
turns swap/rollback/training into status steps, holds its engine checks while training is open,
and heals the engine through the launcher, never twice."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.attest.dstack import AttestError

from .stubs import StubLauncher
from .test_runtime import FakePlatform, MakeBox, Release, do_load, statuses

NEW = "sha256:" + "2" * 64

NO_LISTS = {"admin_list_version": 0, "engine_list_version": 0}


@pytest.fixture
def release(tmp_path: Path, plat: FakePlatform) -> Release:
    return Release(tmp_path, plat)


async def loaded(
    plat: FakePlatform, make_box: MakeBox, release: Release, launcher: StubLauncher, **kw: Any
) -> tuple[Any, Any]:
    box = make_box(
        plat, http=release.server.client(), launcher=launcher, launcher_poll_s=0.01, **kw
    )
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]
    await asyncio.sleep(0.05)  # the watch has had its first look
    return box, conn


def rolled_back(conn: Any) -> dict[str, Any] | None:
    return next((s for s in statuses(conn) if s["step"] == "engine_rolled_back"), None)


def ready_after(conn: Any, step: str) -> bool:
    """Whether the box reported engine_ready after its last `step` status."""
    names = [s["step"] for s in statuses(conn)]
    return step in names and "engine_ready" in names[len(names) - names[::-1].index(step) :]


def steps(conn: Any) -> list[tuple[str, str, str]]:
    return [(s["state"], s["step"], s["error_code"]) for s in statuses(conn)]


async def test_a_swap_resends_the_start_and_reports_the_new_digest(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    box, conn = await loaded(plat, make_box, release, launcher)

    launcher.event("swap_started", release_id="c14s", digest=NEW)
    launcher.container_started(digest=NEW)
    await plat.wait_for(lambda: box.engine.restarts == ["engine_swap"], timeout=2)
    # The load already left an engine_ready: wait for the one after the swap's own status.
    await plat.wait_for(lambda: ready_after(conn, "engine_swap"), timeout=2)

    assert ("starting", "engine_swap", "") in steps(conn)
    assert statuses(conn)[-1]["state"] == "active"
    assert statuses(conn)[-1]["detail"]["engine_digest"] == NEW


async def test_a_rollback_right_after_a_swap_resends_the_start_once(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """#202 T4: the broken release's container starts, exits, and the kept one starts again
    before any supervisor booted: one start for the engine that serves, not one per start."""
    launcher = StubLauncher()
    box, _ = await loaded(plat, make_box, release, launcher)
    box.engine.supervisor_booted = False

    launcher.event("swap_started", release_id="broken", digest=NEW)
    launcher.container_started(digest=NEW)
    await asyncio.sleep(0.05)
    launcher.container_started()
    await asyncio.sleep(0.05)
    box.engine.supervisor_booted = True
    await plat.wait_for(lambda: len(box.engine.restarts) == 1, timeout=2)
    await asyncio.sleep(0.1)

    assert box.engine.restarts == ["engine_swap"]


async def test_the_start_waits_for_the_new_supervisor_to_boot(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    box, _ = await loaded(plat, make_box, release, launcher)
    box.engine.supervisor_booted = False

    launcher.container_started()
    await asyncio.sleep(0.1)
    assert box.engine.restarts == []
    box.engine.supervisor_booted = True

    await plat.wait_for(lambda: box.engine.restarts == ["engine_restart"], timeout=2)


async def test_the_first_look_after_an_agent_start_resends_nothing(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    launcher.container_started()
    box, _ = await loaded(plat, make_box, release, launcher)

    await asyncio.sleep(0.1)

    assert box.engine.restarts == []


async def test_a_rollback_says_engine_release_failed_and_keeps_serving_the_kept_release(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    box, conn = await loaded(plat, make_box, release, launcher)

    launcher.event("swap_started", release_id="bad", digest=NEW)
    launcher.event("swap_failed", release_id="bad", why="engine_exited")
    launcher.container_started()
    await plat.wait_for(
        lambda: box.engine.restarts == ["engine_swap"] and box.runtime.state == "active",
        timeout=2,
    )
    launcher.event("rolled_back", release_id="bad", digest="sha256:" + "1" * 64)
    await plat.wait_for(lambda: rolled_back(conn) is not None, timeout=2)

    last = rolled_back(conn)
    assert last is not None
    assert (last["state"], last["error_code"]) == ("active", "engine_release_failed")
    assert last["detail"] == {
        "release_id": "bad",
        "engine_digest": "sha256:" + "1" * 64,
        "launcher": {"id": "launcher-test", "seq": 0, "phase": "idle", **NO_LISTS},
    }


async def test_training_holds_the_engine_checks_and_the_self_heal(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    box, conn = await loaded(
        plat, make_box, release, launcher, engine_watch_s=0.01, heal_delays_s=(0.0, 0.0, 0.0)
    )

    launcher.event("training_opened")
    launcher.value["training"] = "open"
    await plat.wait_for(lambda: box.runtime.state == "training", timeout=2)
    box.engine.exit_code = "engine_crash"
    await asyncio.sleep(0.1)

    assert ("training", "training_open", "") in steps(conn)
    assert all(s["state"] != "failed" for s in statuses(conn))
    assert box.engine.restarts == [] and launcher.restarts == 0


async def test_a_status_while_training_is_open_keeps_saying_training_open(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """TS7: the platform opens access only after the box said `training_open` since the claim, so
    a later plain status (the heartbeat's GPU status) must not wipe that step."""
    launcher = StubLauncher()
    box, conn = await loaded(plat, make_box, release, launcher)
    launcher.event("training_opened")
    launcher.value["training"] = "open"
    await plat.wait_for(lambda: box.runtime.state == "training", timeout=2)

    before = len(statuses(conn))
    await box.runtime._status(observe=False)
    await plat.wait_for(lambda: len(statuses(conn)) > before, timeout=2)

    assert steps(conn)[-1] == ("training", "training_open", "")


async def test_training_close_brings_the_engine_back_with_a_ready_status(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    box, conn = await loaded(plat, make_box, release, launcher)
    launcher.event("training_opened")
    launcher.value["training"] = "open"
    await plat.wait_for(lambda: steps(conn)[-1][0] == "training", timeout=2)

    launcher.value["training"] = "closed"
    launcher.event("training_closed", scratch_files=0)
    launcher.container_started()
    await plat.wait_for(lambda: steps(conn)[-1][1] == "engine_ready", timeout=2)

    assert ("starting", "training_closed", "") in steps(conn)
    assert box.engine.restarts == ["training_closed"]
    assert box.runtime.state == "active"


WIPE_FAILED = {"job_id": "job-1", "scratch_files": 3}


def wipe_failures(conn: Any) -> list[dict[str, Any]]:
    return [s for s in statuses(conn) if s["error_code"] == "training_wipe_failed"]


async def test_a_failed_wipe_seen_as_it_happens_is_not_said_late_too(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    _, conn = await loaded(plat, make_box, release, launcher)

    launcher.value["wipe_failed"] = WIPE_FAILED
    launcher.event("training_wipe_failed", scratch_files=3)
    launcher.container_started()
    await plat.wait_for(lambda: ready_after(conn, "training_closed"), timeout=2)
    await asyncio.sleep(0.1)

    said = wipe_failures(conn)
    assert (said[0]["step"], said[0]["detail"]["scratch_files"]) == ("training_closed", 3)
    assert {s["state"] for s in said} == {"starting"}  # the close's own; none once it serves


async def test_an_agent_that_missed_a_failed_wipe_says_so_when_it_starts(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    launcher.value["wipe_failed"] = WIPE_FAILED  # no event: the launcher restarted since
    box = make_box(plat, http=release.server.client(), launcher=launcher, launcher_poll_s=0.01)
    conn = await plat.wait_admitted()

    await plat.wait_for(lambda: wipe_failures(conn), timeout=2)
    await asyncio.sleep(0.1)

    [said] = wipe_failures(conn)
    assert (said["step"], said["detail"]["scratch_files"]) == ("training_closed", 3)
    assert said["state"] == box.runtime.state
    # The platform reads a last step of training_closed as the launcher still holding the engine.
    assert statuses(conn)[-1]["step"] != "training_closed"


async def test_a_new_training_job_is_not_interrupted_by_an_old_failed_wipe(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher(training="open")
    launcher.value["wipe_failed"] = WIPE_FAILED
    make_box(plat, http=release.server.client(), launcher=launcher, launcher_poll_s=0.01)
    conn = await plat.wait_admitted()

    await plat.wait_for(lambda: any(s["state"] == "training" for s in statuses(conn)), timeout=2)
    await asyncio.sleep(0.1)

    assert wipe_failures(conn) == []


def wipes_said(conn: Any) -> list[tuple[str, str]]:
    return [(s["state"], s["error_code"]) for s in statuses(conn) if s["step"] == "training_closed"]


@pytest.mark.parametrize(
    ("event", "mark", "code"),
    [
        ("training_closed", None, ""),
        ("training_wipe_failed", WIPE_FAILED, "training_wipe_failed"),
    ],
)
async def test_wiping_again_reports_its_result_and_the_box_keeps_serving(
    plat: FakePlatform,
    make_box: MakeBox,
    release: Release,
    event: str,
    mark: dict[str, Any] | None,
    code: str,
) -> None:
    """No engine start follows this wipe, so a box that said `starting` would never leave it."""
    launcher = StubLauncher()
    box, conn = await loaded(plat, make_box, release, launcher)

    launcher.value["wipe_failed"] = mark
    launcher.event(event, scratch_files=3 if mark else 0, again=True)
    await plat.wait_for(lambda: wipes_said(conn), timeout=2)
    await asyncio.sleep(0.1)

    assert wipes_said(conn) == [("active", code)]
    assert statuses(conn)[-1]["step"] != "training_closed"
    assert (box.runtime.state, box.engine.restarts) == ("active", [])


async def test_a_second_failed_wipe_is_said_even_when_nothing_changed(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    launcher.value["wipe_failed"] = WIPE_FAILED
    _, conn = await loaded(plat, make_box, release, launcher)
    await plat.wait_for(lambda: wipes_said(conn), timeout=2)
    before = len(wipes_said(conn))

    launcher.event("training_wipe_failed", scratch_files=3, again=True)
    await plat.wait_for(lambda: len(wipes_said(conn)) > before, timeout=2)
    await asyncio.sleep(0.1)

    assert len(wipes_said(conn)) == before + 1


async def test_a_failed_box_says_a_clean_wipe_and_keeps_its_own_failure(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    box, conn = await loaded(plat, make_box, release, launcher)
    box.runtime.state = "failed"
    await box.runtime._status("failed", error_code="engine_crash")

    launcher.event("training_closed", scratch_files=0, again=True)
    await plat.wait_for(lambda: wipes_said(conn), timeout=2)

    assert wipes_said(conn) == [("failed", "engine_crash")]


async def test_a_failed_wipe_never_replaces_a_failed_boxs_own_failure(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    box, conn = await loaded(plat, make_box, release, launcher)
    box.runtime.state = "failed"
    await box.runtime._status("failed", error_code="engine_crash")

    launcher.value["wipe_failed"] = WIPE_FAILED
    launcher.event("training_wipe_failed", scratch_files=3, again=True)
    await asyncio.sleep(0.1)
    while_failed = wipes_said(conn)
    box.runtime.state = "active"
    await plat.wait_for(lambda: wipes_said(conn), timeout=2)

    assert while_failed == []
    assert wipes_said(conn) == [("active", "training_wipe_failed")]


async def test_a_failed_wipe_with_no_mark_beside_it_is_never_said_clean(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    _, conn = await loaded(plat, make_box, release, launcher)

    launcher.event("training_wipe_failed", scratch_files=-1, again=True)
    await plat.wait_for(lambda: wipes_said(conn), timeout=2)
    await asyncio.sleep(0.1)

    assert wipes_said(conn) == [("active", "training_wipe_failed")]


async def test_a_close_that_failed_with_training_still_open_leaves_the_box_in_training(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    box, conn = await loaded(plat, make_box, release, launcher)
    launcher.value["training"] = "open"
    launcher.event("training_opened")
    await plat.wait_for(lambda: box.runtime.state == "training", timeout=2)

    launcher.value["wipe_failed"] = {"job_id": "job-1", "scratch_files": -1}
    launcher.event("training_wipe_failed", scratch_files=-1, still_open=True)
    await asyncio.sleep(0.1)

    assert box.runtime.state == "training"
    assert wipes_said(conn) == []


async def test_a_clean_result_that_waited_is_not_said_after_a_newer_failure(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """It would clear the platform's record of a box whose scratch is not empty."""
    launcher = StubLauncher()
    box, conn = await loaded(plat, make_box, release, launcher)
    box.runtime.state = "training"
    launcher.event("training_closed", scratch_files=0, again=True)
    await asyncio.sleep(0.05)

    launcher.value["wipe_failed"] = WIPE_FAILED
    launcher.event("training_wipe_failed", scratch_files=3)
    launcher.container_started()
    await plat.wait_for(lambda: ready_after(conn, "training_closed"), timeout=2)
    await asyncio.sleep(0.1)

    assert {code for _, code in wipes_said(conn)} == {"training_wipe_failed"}


async def test_no_status_after_a_failed_wipe_reads_as_a_clean_one(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """The engine's start after the close, and any launcher change meanwhile, repeat the step."""
    launcher = StubLauncher()
    _, conn = await loaded(plat, make_box, release, launcher)

    launcher.value["wipe_failed"] = WIPE_FAILED
    launcher.event("training_wipe_failed", scratch_files=3)
    await plat.wait_for(lambda: wipes_said(conn), timeout=2)
    launcher.value["seq"] = 7
    await plat.wait_for(lambda: len(wipes_said(conn)) > 1, timeout=2)
    launcher.container_started()
    await plat.wait_for(lambda: ready_after(conn, "training_closed"), timeout=2)

    assert {code for _, code in wipes_said(conn)} == {"training_wipe_failed"}


async def test_an_agent_started_during_training_says_training(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher(training="open")
    box = make_box(plat, http=release.server.client(), launcher=launcher, launcher_poll_s=0.01)
    conn = await plat.wait_admitted()

    await plat.wait_for(lambda: any(s["state"] == "training" for s in statuses(conn)), timeout=2)

    assert box.runtime.state == "training"


async def test_self_heal_restarts_the_engine_container_through_the_launcher_once(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    box, conn = await loaded(
        plat, make_box, release, launcher, engine_watch_s=0.01, heal_delays_s=(0.0, 0.0, 0.0)
    )

    box.engine.exit_code = "engine_crash"
    await plat.wait_for(lambda: box.runtime.state == "active" and launcher.restarts == 1, timeout=2)
    await asyncio.sleep(0.1)

    assert launcher.restarts == 1
    assert box.engine.restarts == ["self_heal"]  # the start re-sent once, not twice
    assert statuses(conn)[-1]["step"] == "engine_ready"


async def test_a_heal_try_ends_when_the_restarted_container_exits_not_at_the_ready_timeout(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """#202 T6: an engine container that dies while the agent waits for it to be ready fails
    that try at once (engine_crash); the next try follows, not the release's ready timeout."""
    launcher = StubLauncher()
    launcher.dying_starts = 1
    box, conn = await loaded(
        plat, make_box, release, launcher, engine_watch_s=0.01, heal_delays_s=(0.0, 0.0, 0.0)
    )
    box.engine.ready_gate = asyncio.Event()  # never ready on its own: only an exit ends a try

    box.engine.exit_code = "engine_crash"
    await plat.wait_for(lambda: launcher.restarts == 2, timeout=2)
    box.engine.ready_gate.set()
    # Active on the box first, then its engine_ready reaches the platform.
    await plat.wait_for(
        lambda: box.runtime.state == "active" and statuses(conn)[-1]["step"] == "engine_ready",
        timeout=2,
    )

    assert ("failed", "", "engine_crash") in steps(conn)[-6:]
    assert statuses(conn)[-1]["step"] == "engine_ready"
    assert all(s["error_code"] != "engine_heal_gave_up" for s in statuses(conn))


async def test_the_heal_gives_up_after_three_restarted_containers_exit(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    launcher.dying_starts = 3
    box, conn = await loaded(
        plat, make_box, release, launcher, engine_watch_s=0.01, heal_delays_s=(0.0, 0.0, 0.0)
    )
    box.engine.ready_gate = asyncio.Event()

    box.engine.exit_code = "engine_crash"
    await plat.wait_for(
        lambda: any(s["error_code"] == "engine_heal_gave_up" for s in statuses(conn)), timeout=2
    )

    assert launcher.restarts == 3
    assert box.runtime.state == "failed"


async def test_self_heal_stops_when_the_launcher_says_training_is_open(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    launcher.restart_answer = "training_open"
    box, conn = await loaded(
        plat, make_box, release, launcher, engine_watch_s=0.01, heal_delays_s=(0.0, 0.0, 0.0)
    )

    box.engine.exit_code = "engine_crash"
    await plat.wait_for(lambda: launcher.restarts == 1, timeout=2)
    await asyncio.sleep(0.1)

    assert launcher.restarts == 1
    assert all(s["error_code"] != "engine_heal_gave_up" for s in statuses(conn))


async def test_an_engine_stop_during_a_launcher_swap_is_not_a_crash(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    box, conn = await loaded(
        plat, make_box, release, launcher, engine_watch_s=0.01, heal_delays_s=(0.0, 0.0, 0.0)
    )

    launcher.value["phase"] = "engine_release"
    await asyncio.sleep(0.05)
    box.engine.exit_code = "engine_exited"
    await asyncio.sleep(0.1)

    assert all(s["state"] != "failed" for s in statuses(conn))
    assert launcher.restarts == 0


class _Answers:
    """A launcher link that answers each state poll from a list, in order."""

    def __init__(self, *answers: dict[str, Any] | None) -> None:
        self.answers = list(answers)
        self.polls = 0

    async def state(self) -> dict[str, Any] | None:
        self.polls += 1
        return self.answers.pop(0)


async def test_a_launcher_that_does_not_answer_does_not_end_a_heal_try() -> None:
    from trishool_miner.agent.launcher_watch import LauncherWatch

    running = {"engine": {"started_epoch": 5.0, "status": "running"}}
    exited = {"engine": {"started_epoch": 5.0, "status": "exited"}}
    link = _Answers(None, running, None, exited)
    watch = LauncherWatch(runtime=None, link=link, poll_s=0.0)  # type: ignore[arg-type]

    await asyncio.wait_for(watch._gone(5.0), timeout=1)

    assert link.polls == 4


async def test_a_new_list_sends_a_status_naming_its_version(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """The platform sends the lists a box is missing before an order that needs them."""
    launcher = StubLauncher()
    _, conn = await loaded(plat, make_box, release, launcher)

    launcher.value |= {"admin_list_version": 3, "engine_list_version": 7}

    await plat.wait_for(
        lambda: (
            launcher_views(conn)[-1].items()
            >= {"admin_list_version": 3, "engine_list_version": 7}.items()
        ),
        timeout=2,
    )


def launcher_views(conn: Any) -> list[dict[str, Any]]:
    return [s["detail"]["launcher"] for s in statuses(conn) if "launcher" in s["detail"]]


async def test_every_status_says_the_launcher_id_seq_and_phase(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Staff address a signed order with the launcher's id and the next seq; on a sealed box
    only the box's own status can tell them."""
    launcher = StubLauncher()
    _, conn = await loaded(plat, make_box, release, launcher)

    want = {"id": "launcher-test", "seq": 0, "phase": "idle", **NO_LISTS}
    await plat.wait_for(lambda: want in launcher_views(conn), timeout=2)

    assert statuses(conn)[-1]["detail"]["launcher"] == want


async def test_a_new_seq_or_phase_sends_a_status_at_once(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    _, conn = await loaded(plat, make_box, release, launcher)
    before = len(statuses(conn))

    launcher.value["seq"] = 7
    launcher.value["phase"] = "swapping"
    await plat.wait_for(
        lambda: (
            {"id": "launcher-test", "seq": 7, "phase": "swapping", **NO_LISTS}
            in launcher_views(conn)
        ),
        timeout=2,
    )

    assert len(statuses(conn)) > before
    assert statuses(conn)[-1]["state"] == "active"


async def test_the_launcher_status_keeps_a_failed_box_failed(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    box, conn = await loaded(plat, make_box, release, launcher)
    box.runtime.state, box.runtime._failure = "failed", "engine_error"

    launcher.value["seq"] = 3
    await plat.wait_for(lambda: launcher_views(conn)[-1]["seq"] == 3, timeout=2)

    assert (statuses(conn)[-1]["state"], statuses(conn)[-1]["error_code"]) == (
        "failed",
        "engine_error",
    )


# ---- binding 2 fallback (23 Dec, option A) ------------------------------------------------------


async def test_the_bound_engine_of_a_launcher_that_does_not_answer_is_silent() -> None:
    from trishool_miner.agent.attest.collector import EngineSilent
    from trishool_miner.agent.launcher_watch import LauncherWatch

    watch = LauncherWatch(runtime=None, link=_Answers(None), poll_s=0.0)  # type: ignore[arg-type]

    with pytest.raises(EngineSilent) as caught:
        await watch.bound_engine()

    assert caught.value.reason == "launcher_no_answer"


async def test_the_bound_engine_of_a_launcher_too_slow_to_answer_is_silent() -> None:
    from trishool_miner.agent.attest.collector import EngineSilent
    from trishool_miner.agent.launcher_watch import LauncherWatch

    class Slow:
        async def state(self) -> dict[str, Any] | None:
            await asyncio.sleep(5)
            return None

    watch = LauncherWatch(runtime=None, link=Slow(), poll_s=0.0, proof_wait_s=0.05)  # type: ignore[arg-type]

    with pytest.raises(EngineSilent) as caught:
        await watch.bound_engine()

    assert caught.value.reason == "launcher_timeout"


async def test_a_launcher_that_answers_without_an_engine_still_gives_no_proof() -> None:
    """It answered: not a fallback. No engine runs (training, an emptied box): engine_unknown."""
    from trishool_miner.agent.launcher_watch import LauncherWatch

    watch = LauncherWatch(runtime=None, link=_Answers({"engine": {}}), poll_s=0.0)  # type: ignore[arg-type]

    with pytest.raises(AttestError) as caught:
        await watch.bound_engine()

    assert caught.value.code == "engine_unknown"


async def test_a_launcher_naming_an_engine_is_bound_whatever_it_names() -> None:
    """A different engine is never a fallback: it is bound, and the platform judges it."""
    from trishool_miner.agent.launcher_watch import LauncherWatch

    other = {"engine": {"release_id": "c99", "digest": "sha256:" + "9" * 64}}
    watch = LauncherWatch(runtime=None, link=_Answers(other), poll_s=0.0)  # type: ignore[arg-type]

    engine = await watch.bound_engine()

    assert (engine.release_id, engine.digest) == ("c99", "sha256:" + "9" * 64)


async def test_the_dev_drill_makes_the_launcher_silent_for_its_window_only() -> None:
    from trishool_miner.agent.attest.collector import EngineSilent
    from trishool_miner.agent.launcher_watch import LauncherWatch

    now = [100.0]
    running = {"engine": {"release_id": "compose", "digest": "sha256:" + "1" * 64}}
    watch = LauncherWatch(
        runtime=None,  # type: ignore[arg-type]
        link=_Answers(running, running),
        poll_s=0.0,
        fallback_drill=(10.0, 60.0),
        clock=lambda: now[0],
    )
    assert (await watch.bound_engine()).release_id == "compose"  # before the window
    now[0] = 115.0
    with pytest.raises(EngineSilent) as caught:
        await watch.bound_engine()
    assert caught.value.reason == "fallback_drill"
    now[0] = 175.0
    assert (await watch.bound_engine()).release_id == "compose"  # after it


async def test_a_staff_engine_restart_says_starting_as_soon_as_the_launcher_begins_it(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """The box stops taking requests the moment its engine is going down, so the platform waits
    for it instead of booking a request the box must refuse (24 Dec, 503 after a restart)."""
    launcher = StubLauncher()
    box, conn = await loaded(plat, make_box, release, launcher)

    launcher.value["phase"] = "engine_restart"
    await plat.wait_for(lambda: ("starting", "engine_restart", "") in steps(conn), timeout=2)

    assert box.runtime.state == "starting"


async def test_a_restart_that_starts_no_new_engine_says_active_again(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    box, conn = await loaded(plat, make_box, release, launcher)
    launcher.value["phase"] = "engine_restart"
    await plat.wait_for(lambda: ("starting", "engine_restart", "") in steps(conn), timeout=2)

    launcher.value["phase"] = "idle"
    await plat.wait_for(lambda: steps(conn)[-1] == ("active", "engine_ready", ""), timeout=2)

    assert box.runtime.state == "active"


async def test_a_staff_engine_restart_comes_back_ready(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    launcher = StubLauncher()
    box, conn = await loaded(plat, make_box, release, launcher)
    launcher.value["phase"] = "engine_restart"
    await plat.wait_for(lambda: ("starting", "engine_restart", "") in steps(conn), timeout=2)

    launcher.container_started()
    launcher.value["phase"] = "idle"
    await plat.wait_for(lambda: ready_after(conn, "engine_restart"), timeout=5)

    assert box.runtime.state == "active"
