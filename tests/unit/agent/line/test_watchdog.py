from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from pathlib import Path

from trishool_miner.agent.line.watchdog import (
    EXIT_REBOOT_FAILED,
    EXIT_RESTART,
    FAULT_REBOOT_LIMITED,
    Watchdog,
)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def make(
    path: Path, clock: Clock, boot_id: str = "boot-a", **kw: object
) -> tuple[Watchdog, list[int], list[int]]:
    exits: list[int] = []
    reboots: list[int] = []

    def reboot() -> bool:
        reboots.append(1)
        return True

    wd = Watchdog(
        path,
        300,
        900,
        exit_fn=exits.append,
        reboot_fn=reboot,
        clock=clock,
        wall=clock,
        boot_id=boot_id,
        **kw,
    )
    return wd, exits, reboots


def test_line_down_restarts_and_does_not_reboot(tmp_path: Path) -> None:
    clock = Clock()
    wd, exits, reboots = make(tmp_path / "s.json", clock)
    wd.mark_down()
    clock.t += 299
    wd.check()
    assert exits == [] and reboots == []
    clock.t += 2
    wd.check()
    assert exits == [EXIT_RESTART] == [75]
    wd.check()  # no second restart within the same outage
    assert exits == [75]
    assert json.loads((tmp_path / "s.json").read_text())["restarted"] is True
    clock.t += 700  # 1001 s down: the old 900 s outage reboot must not fire
    wd.check()
    assert reboots == []


def test_line_up_clears(tmp_path: Path) -> None:
    clock = Clock()
    wd, exits, _ = make(tmp_path / "s.json", clock)
    wd.mark_down()
    clock.t += 200
    wd.mark_up()
    clock.t += 1000
    wd.check()
    assert exits == []
    assert "down_since_wall" not in json.loads((tmp_path / "s.json").read_text())


def test_state_survives_new_instance(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "s.json"
    wd, _, _ = make(path, clock)
    wd.mark_down()
    clock.t += 310
    wd.check()
    wd2, exits2, reboots2 = make(path, clock)
    assert wd2.is_down and wd2.restarted
    wd2.mark_down()  # agent restart: must not reset the timer
    wd2.check()
    assert exits2 == []  # already restarted for this outage
    clock.t += 600  # past the old 900 s reboot
    wd2.check()
    assert reboots2 == []


def test_timer_continues_after_restart_before_threshold(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "s.json"
    wd, _, _ = make(path, clock)
    wd.mark_down()
    clock.t += 250
    wd2, exits, _ = make(path, clock)
    wd2.mark_down()
    clock.t += 60
    wd2.check()
    assert exits == [75]


def test_other_boot_ignored(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "s.json"
    wd, _, _ = make(path, clock, boot_id="boot-a")
    wd.mark_down()
    clock.t += 1000
    wd2, exits, reboots = make(path, clock, boot_id="boot-b")
    assert not wd2.is_down
    wd2.check()
    assert exits == [] and reboots == []


def test_reboot_failure_exits_76(tmp_path: Path) -> None:
    clock = Clock()
    exits: list[int] = []
    wd = Watchdog(
        tmp_path / "s.json",
        300,
        900,
        exit_fn=exits.append,
        reboot_fn=lambda: False,
        clock=clock,
        wall=clock,
        boot_id="b",
        expect_gpus=True,
    )
    wd.note_gpus(None)  # probe failed: a local fault, not an outage
    wd.check()
    assert exits == [EXIT_REBOOT_FAILED] == [76]


def test_reboot_command_hook(tmp_path: Path) -> None:
    from trishool_miner.agent.line.watchdog import make_reboot_fn

    marker = tmp_path / "rebooted"
    assert make_reboot_fn(f"touch {marker}")() is True
    assert marker.exists()
    assert make_reboot_fn("/nonexistent/binary")() is False


def test_reboot_requests_host_via_data_dir_file(tmp_path: Path) -> None:
    from trishool_miner.agent.line.watchdog import make_reboot_fn, read_boot_id

    assert make_reboot_fn("", tmp_path)() is True
    req = json.loads((tmp_path / ".trishool" / "reboot-request").read_text())
    assert req["boot_id"] == read_boot_id()
    assert isinstance(req["ts"], float)
    assert [p.name for p in (tmp_path / ".trishool").iterdir()] == ["reboot-request"]


def test_reboot_command_wins_over_request_file(tmp_path: Path) -> None:
    from trishool_miner.agent.line.watchdog import make_reboot_fn

    marker = tmp_path / "rebooted"
    assert make_reboot_fn(f"touch {marker}", tmp_path)() is True
    assert marker.exists()
    assert not (tmp_path / ".trishool").exists()


def test_restart_keeps_down_since_and_reboots_from_first_down(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / ".trishool" / "line-state.json"
    wd, exits, _ = make(path, clock)
    wd.mark_down()
    clock.t += 301
    wd.check()
    assert exits == [75]
    clock.t += 5
    wd2, exits2, reboots2 = make(path, clock)
    assert wd2.is_down and wd2.restarted
    assert wd2.down_for == 306
    wd2.check()
    assert exits2 == [] and reboots2 == []
    clock.t += 900 - 306  # the old outage reboot point
    wd2.check()
    assert reboots2 == []


def test_new_boot_id_resets_state(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "s.json"
    wd, _, _ = make(path, clock, boot_id="boot-a")
    wd.mark_down()
    clock.t += 1000
    wd2, exits2, reboots2 = make(path, clock, boot_id="boot-b")
    assert not wd2.is_down and not wd2.restarted
    wd2.check()
    assert exits2 == [] and reboots2 == []


def _past_fifteen_minutes(tmp_path: Path) -> None:
    """Offline long enough for the old 900 s reboot. A hub outage and a refusal both mark_down."""
    clock = Clock()
    wd, exits, reboots = make(tmp_path / "s.json", clock)
    wd.mark_down()
    clock.t += 300
    wd.check()
    assert exits == [75] and reboots == []
    clock.t += 601  # 901 s down
    wd.check()
    assert exits == [75] and reboots == []


def test_hub_outage_past_fifteen_minutes_restarts_without_reboot(tmp_path: Path) -> None:
    _past_fifteen_minutes(tmp_path)


def test_hub_refusal_past_fifteen_minutes_restarts_without_reboot(tmp_path: Path) -> None:
    # client._stand_down stops dialling and the line stays down. That is not a fault.
    _past_fifteen_minutes(tmp_path)


def test_engine_dead_reboots(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "s.json"
    wd, _, reboots = make(path, clock)
    wd.note_engine("idle", 0)  # never started
    clock.t += 10_000
    wd.check()
    assert reboots == []
    wd.note_engine("exited", 4)
    wd.check()  # the clock starts when this generation stays exited
    clock.t += 599
    wd.check()
    assert reboots == []
    clock.t += 1
    wd.check()
    assert reboots == [1]


def test_engine_dead_clock_survives_process_restart(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "s.json"
    wd, _, reboots = make(path, clock)
    wd.note_engine("exited", 4)
    wd.check()
    clock.t += 500
    assert reboots == []
    wd2, _, reboots2 = make(path, clock)
    wd2.note_engine("exited", 4)
    clock.t += 100
    wd2.check()
    assert reboots2 == [1]


def test_restart_engine_order_is_not_a_fault(tmp_path: Path) -> None:
    clock = Clock()
    wd, _, reboots = make(tmp_path / "s.json", clock)
    wd.note_engine("exited", 2)
    wd.check()
    clock.t += 500
    wd.note_engine("starting", 3)  # hub restart_engine: a new generation, not a fault
    wd.check()
    clock.t += 600
    wd.check()
    assert reboots == []
    wd.note_engine("exited", 3)
    wd.check()
    clock.t += 600
    wd.check()
    assert reboots == [1]


def test_gpu_gone_reboots_when_gpus_are_expected(tmp_path: Path) -> None:
    clock = Clock()
    wd, _, reboots = make(tmp_path / "s.json", clock, expect_gpus=True)
    wd.note_gpus(None)  # nvidia-smi failed
    wd.check()
    assert reboots == [1]


def test_gpu_broken_reboots_on_uncorrected_ecc(tmp_path: Path) -> None:
    clock = Clock()
    wd, _, reboots = make(tmp_path / "s.json", clock, expect_gpus=True)
    wd.note_gpus(
        [
            {
                "index": 0,
                "ecc_errors": 1,
                "xid_errors": 4,
                "temp_c": 95,
                "throttle_reasons": ["hw_thermal_slowdown"],
            }
        ]
    )
    wd.check()
    assert reboots == [1]


def test_cpu_box_and_temperature_do_not_reboot(tmp_path: Path) -> None:
    clock = Clock()
    wd, _, reboots = make(tmp_path / "s.json", clock, expect_gpus=False)
    wd.note_gpus(None)
    wd.note_gpus([])
    wd.check()
    assert reboots == []
    hot, _, reboots_hot = make(tmp_path / "hot.json", clock, expect_gpus=True)
    hot.note_gpus(
        [
            {
                "index": 0,
                "ecc_errors": 0,
                "xid_errors": 9,
                "temp_c": 100,
                "throttle_reasons": ["hw_thermal_slowdown"],
            }
        ]
    )
    hot.check()
    assert reboots_hot == []
    empty, _, reboots_empty = make(tmp_path / "empty.json", clock, expect_gpus=True)
    empty.note_gpus([])  # probe returned no GPUs
    empty.check()
    assert reboots_empty == [1]


def test_three_crashes_in_an_hour_reboot(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "s.json"
    reboots: list[int] = []
    for _ in range(3):
        wd, _, reboots = make(path, clock)
        wd.note_process_start()
        assert reboots == []
    wd, _, reboots = make(path, clock)
    wd.note_process_start()  # the start that sees three deaths
    assert reboots == [1]


def test_exit_75_and_clean_shutdown_are_not_crashes(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "s.json"
    wd, exits, _ = make(path, clock)
    wd.note_process_start()
    wd.mark_down()
    clock.t += 301
    wd.check()
    assert exits == [75]
    wd2, _, reboots2 = make(path, clock)
    wd2.note_process_start()
    assert json.loads(path.read_text())["crashes"] == []
    wd2.mark_clean_shutdown()
    wd3, _, _ = make(path, clock)
    wd3.note_process_start()
    assert json.loads(path.read_text())["crashes"] == []
    assert reboots2 == []


def test_crashes_survive_a_new_boot_id(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "s.json"
    first, _, _ = make(path, clock, boot_id="boot-a")
    first.note_process_start()
    second, _, reboots = make(path, clock, boot_id="boot-a")
    second.note_process_start()
    assert len(json.loads(path.read_text())["crashes"]) == 1 and reboots == []
    clock.t += 10
    third, _, reboots = make(path, clock, boot_id="boot-b")
    third.note_process_start()
    assert len(json.loads(path.read_text())["crashes"]) == 2 and reboots == []
    fourth, _, reboots = make(path, clock, boot_id="boot-b")
    fourth.note_process_start()
    assert reboots == [1]


def test_crashes_older_than_an_hour_do_not_count(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "s.json"
    make(path, clock)[0].note_process_start()
    make(path, clock)[0].note_process_start()  # one crash
    clock.t += 3600
    wd, _, reboots = make(path, clock)
    wd.note_process_start()  # the hour-old crash has dropped
    assert len(json.loads(path.read_text())["crashes"]) == 1 and reboots == []


def test_loop_frozen_twice_in_an_hour_reboots(tmp_path: Path) -> None:
    clock = Clock()
    wd, _, reboots = make(tmp_path / "s.json", clock)
    wd.beat()
    clock.t += 119
    wd.check_freeze()
    assert reboots == []
    clock.t += 1
    wd.check_freeze()  # one episode
    clock.t += 1000
    wd.check_freeze()  # still the same freeze
    assert reboots == []
    wd.beat()  # the loop moved; a later stall can count
    clock.t += 120
    wd.check_freeze()
    assert reboots == [1]


async def test_freeze_detector_is_a_thread(tmp_path: Path) -> None:
    wd, _, _ = make(tmp_path / "s.json", Clock())
    task = asyncio.create_task(wd.run(0.01))
    await asyncio.sleep(0.05)
    thread = wd._freeze_thread
    assert isinstance(thread, threading.Thread)
    assert thread is not None and thread.is_alive() and thread.name == "watchdog-freeze"
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert thread.is_alive() is False


def test_second_fault_inside_the_hour_does_not_reboot_and_reports_failed(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "s.json"
    reports: list[str] = []
    first, _, reboots = make(path, clock, expect_gpus=True, report_fn=reports.append)
    first.note_gpus([{"ecc_errors": 1}])
    first.check()
    assert reboots == [1] and reports == []
    clock.t += 30
    second, _, reboots2 = make(
        path, clock, boot_id="boot-b", expect_gpus=True, report_fn=reports.append
    )
    assert second._last_fault_reboot_wall is not None  # the quota survived the reboot
    second.note_engine("exited", 7)
    second.check()
    clock.t += 600
    second.check()
    assert reboots2 == []
    assert reports == [FAULT_REBOOT_LIMITED]
    assert second.pending_report == "reboot_limited"


def test_safety_net_fires_once_at_the_stored_moment(tmp_path: Path) -> None:
    clock = Clock()
    calls = {"n": 0}

    def offset() -> int:
        calls["n"] += 1
        return 1800

    path = tmp_path / "s.json"
    wd, _, _ = make(path, clock, safety_offset_s=offset)
    wd.mark_down()
    moment = wd.safety_at
    assert moment == 1000 + 4 * 3600 + 1800
    assert calls["n"] == 1
    wd2, exits, reboots = make(path, clock, safety_offset_s=lambda: 1)
    assert wd2.safety_at == moment and calls["n"] == 1  # restart does not re-roll
    clock.t = 1000 + 4 * 3600 - 1
    wd2.check()
    wd2.check()
    assert exits == [75] and reboots == []
    clock.t = 1000 + 4 * 3600
    wd2.check()
    assert reboots == []  # not before the stored moment, and not at 4 hours sharp
    clock.t = moment
    wd2.check()
    assert reboots == [1]
    wd2.check()
    assert reboots == [1]
    wd2.expect_gpus = True
    wd2.note_gpus([{"ecc_errors": 1}])
    wd2.check()
    assert reboots == [1, 1]  # the safety net does not use the fault-reboot quota


def test_safety_net_does_not_fire_if_the_line_returns(tmp_path: Path) -> None:
    clock = Clock()
    path = tmp_path / "s.json"
    wd, _, reboots = make(path, clock, safety_offset_s=lambda: 0)
    wd.mark_down()
    moment = wd.safety_at
    assert moment is not None
    clock.t = moment - 1
    wd.mark_up()
    clock.t = moment + 10
    wd.check()
    assert reboots == []
    assert "safety_at_wall" not in json.loads(path.read_text())


async def test_limited_fault_is_held_until_the_line_is_up(plat, make_box) -> None:  # type: ignore[no-untyped-def]
    box = make_box(plat)
    conn = await plat.wait_admitted()
    await plat.wait_for(lambda: conn.of("status") != [])
    wd = box.runtime.watchdog
    wd._last_fault_reboot_wall = wd._wall()
    wd.expect_gpus = True
    await plat.stop()
    await plat.wait_for(lambda: wd.is_down)
    wd.note_gpus([{"index": 0, "ecc_errors": 2}])
    wd.check()
    assert box.runtime.state == "failed"
    assert box.runtime._held_fault == "reboot_limited"
    assert all(s["error_code"] != "reboot_limited" for s in conn.of("status"))
    await plat.start()
    conn2 = await plat.wait_admitted(2)

    def failed(body: dict[str, object]) -> bool:
        return body["state"] == "failed" and body["error_code"] == "reboot_limited"

    await plat.wait_for(lambda: any(failed(s) for s in conn2.of("status")))
