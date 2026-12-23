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
    GPU_FAULT_SAMPLES,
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

    kw.setdefault("reboot_fn", reboot)
    wd = Watchdog(
        path,
        300,
        900,
        exit_fn=exits.append,
        clock=clock,
        wall=clock,
        boot_id=boot_id,
        **kw,
    )
    return wd, exits, reboots


def bad_samples(wd: Watchdog, health: object, count: int = GPU_FAULT_SAMPLES) -> None:
    """The same bad GPU sample `count` times in a row: a confirmed fault."""
    for _ in range(count):
        wd.note_gpus(health)  # type: ignore[arg-type]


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


def test_no_host_reboot_falls_back_to_a_container_restart(tmp_path: Path) -> None:
    """23 Dec: no host helper in releases. A fault with no way to reboot the host restarts the
    engine container through the launcher and then the agent's own container (exit 75)."""
    clock = Clock()
    exits: list[int] = []
    heals: list[int] = []
    wd = Watchdog(
        tmp_path / "s.json",
        300,
        900,
        exit_fn=exits.append,
        reboot_fn=lambda: False,
        heal_fn=lambda: heals.append(1) or True,
        clock=clock,
        wall=clock,
        boot_id="b",
        expect_gpus=True,
    )
    bad_samples(wd, None)  # probe failed: a local fault, not an outage
    wd.check()
    assert heals == [1]
    assert exits == [EXIT_RESTART]
    assert wd.exit_kind == "restart"  # an asked-for restart, never counted as a crash


def test_a_failed_engine_restart_still_restarts_the_agent(tmp_path: Path) -> None:
    clock = Clock()
    exits: list[int] = []
    wd = Watchdog(
        tmp_path / "s.json",
        300,
        900,
        exit_fn=exits.append,
        reboot_fn=lambda: False,
        heal_fn=lambda: False,
        clock=clock,
        wall=clock,
        boot_id="b",
        expect_gpus=True,
    )
    bad_samples(wd, None)
    wd.check()
    assert exits == [EXIT_RESTART]


def test_without_the_container_heal_a_failed_reboot_still_exits_76(tmp_path: Path) -> None:
    """Phala and older releases (TRISHOOL_FAULT_HEAL unset): unchanged."""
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
    bad_samples(wd, None)
    wd.check()
    assert exits == [EXIT_REBOOT_FAILED] == [76]


def test_a_written_request_file_is_logged_as_requested_never_as_a_reboot(
    tmp_path: Path, caplog
) -> None:  # type: ignore[no-untyped-def]
    """Unchanged behaviour (the process keeps running), honest log: only the file was written."""
    clock = Clock()
    exits: list[int] = []
    wd = Watchdog(
        tmp_path / "s.json",
        300,
        900,
        exit_fn=exits.append,
        reboot_fn=lambda: "requested",
        clock=clock,
        wall=clock,
        boot_id="b",
        expect_gpus=True,
    )
    with caplog.at_level("INFO", logger="trishool_miner.agent.watchdog"):
        bad_samples(wd, None)
        wd.check()
    events = [r.getMessage() for r in caplog.records]
    assert exits == []
    assert "host_reboot_requested" in events and "reboot" not in events


def test_reboot_command_hook(tmp_path: Path) -> None:
    from trishool_miner.agent.line.watchdog import make_reboot_fn

    marker = tmp_path / "rebooted"
    assert make_reboot_fn(f"touch {marker}")() == "done"
    assert marker.exists()
    assert make_reboot_fn("/nonexistent/binary")() == "failed"


def test_reboot_requests_host_via_data_dir_file(tmp_path: Path) -> None:
    from trishool_miner.agent.line.watchdog import make_reboot_fn, read_boot_id

    assert make_reboot_fn("", tmp_path)() == "requested"
    req = json.loads((tmp_path / ".trishool" / "reboot-request").read_text())
    assert req["boot_id"] == read_boot_id()
    assert isinstance(req["ts"], float)


def test_reboot_command_wins_over_request_file(tmp_path: Path) -> None:
    from trishool_miner.agent.line.watchdog import make_reboot_fn

    marker = tmp_path / "rebooted"
    assert make_reboot_fn(f"touch {marker}", tmp_path)() == "done"
    assert not (tmp_path / ".trishool").exists()


def test_with_the_container_heal_only_a_command_can_reboot(tmp_path: Path) -> None:
    """Own-host releases have no host helper: no request file, no sysrq, no reboot -f."""
    from trishool_miner.agent.line.watchdog import make_reboot_fn

    assert make_reboot_fn("", tmp_path, host_fallbacks=False)() == "failed"
    assert not (tmp_path / ".trishool").exists()


def test_the_container_heal_asks_the_launcher_for_an_engine_restart() -> None:
    import http.server

    from trishool_miner.agent.line.watchdog import make_container_heal_fn

    asked: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            asked.append(self.path)
            self.send_response(202)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        assert make_container_heal_fn(url)() is True
        assert asked == ["/engine/restart"]
        assert make_container_heal_fn("")() is False
        assert make_container_heal_fn("http://127.0.0.1:9")() is False
    finally:
        server.shutdown()


def test_a_fault_drill_fires_once_per_boot_after_the_box_first_comes_up(tmp_path: Path) -> None:
    """Dev only (TRISHOOL_FAULT_DRILL_AFTER_S): a synthetic local fault, to prove the heal live
    on a sealed box with no shell. It counts from the first line up of this boot and survives a
    process restart, so the restarted agent does not fire it again."""
    clock = Clock()
    wd, exits, _ = make(
        tmp_path / "s.json",
        clock,
        reboot_fn=lambda: False,
        heal_fn=lambda: True,
        fault_drill_after_s=60,
    )
    wd.check()
    assert exits == []
    wd.mark_up()
    clock.t += 59
    wd.check()
    assert exits == []
    clock.t += 2
    wd.check()
    assert exits == [EXIT_RESTART]

    again, exits2, _ = make(
        tmp_path / "s.json",
        clock,
        reboot_fn=lambda: False,
        heal_fn=lambda: True,
        fault_drill_after_s=60,
    )
    again.mark_up()
    clock.t += 3600
    again.check()
    assert exits2 == []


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
    # A refusal that may clear: the box redials with back-off and the line stays down. Not a
    # fault. (A permanent refusal holds the watchdog instead: see the stood-down tests.)
    _past_fifteen_minutes(tmp_path)


def test_an_engine_that_stays_exited_never_reboots(tmp_path: Path) -> None:
    """A new model or new settings that crash the engine: the agent reports it, the box stays."""
    clock = Clock()
    wd, exits, reboots = make(tmp_path / "s.json", clock, expect_gpus=True)
    for _ in range(10):
        wd.note_gpus([{"index": 0, "ecc_errors": 0}])
        clock.t += 600
        wd.check()

    assert reboots == [] and exits == []


def test_gpu_gone_reboots_when_gpus_are_expected(tmp_path: Path) -> None:
    clock = Clock()
    wd, _, reboots = make(tmp_path / "s.json", clock, expect_gpus=True)
    bad_samples(wd, None)  # nvidia-smi failed
    wd.check()
    assert reboots == [1]


def test_gpu_broken_reboots_on_uncorrected_ecc(tmp_path: Path) -> None:
    clock = Clock()
    wd, _, reboots = make(tmp_path / "s.json", clock, expect_gpus=True)
    bad_samples(
        wd,
        [
            {
                "index": 0,
                "ecc_errors": 1,
                "xid_errors": 4,
                "temp_c": 95,
                "throttle_reasons": ["hw_thermal_slowdown"],
            }
        ],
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
    bad_samples(empty, [])  # probe returned no GPUs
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
    bad_samples(first, [{"ecc_errors": 1}])
    first.check()
    assert reboots == [1] and reports == []
    clock.t += 30
    second, _, reboots2 = make(
        path, clock, boot_id="boot-b", expect_gpus=True, report_fn=reports.append
    )
    assert second._last_fault_reboot_wall is not None  # the quota survived the reboot
    bad_samples(second, None)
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
    bad_samples(wd2, [{"ecc_errors": 1}])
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
    bad_samples(wd, [{"index": 0, "ecc_errors": 2}])
    wd.check()
    assert box.runtime.state == "failed"
    assert box.runtime._held_fault == "reboot_limited"
    assert all(s["error_code"] != "reboot_limited" for s in conn.of("status"))
    await plat.start()
    conn2 = await plat.wait_admitted(2)

    def failed(body: dict[str, object]) -> bool:
        return body["state"] == "failed" and body["error_code"] == "reboot_limited"

    await plat.wait_for(lambda: any(failed(s) for s in conn2.of("status")))


def test_fewer_bad_gpu_samples_than_the_limit_do_not_reboot(tmp_path: Path) -> None:
    clock = Clock()
    wd, _, reboots = make(tmp_path / "s.json", clock, expect_gpus=True)
    bad_samples(wd, None, GPU_FAULT_SAMPLES - 1)
    wd.note_gpus([{"index": 0, "ecc_errors": 0}])  # a good sample resets the run
    bad_samples(wd, None, GPU_FAULT_SAMPLES - 1)

    wd.check()

    assert reboots == []


def test_bad_gpu_samples_during_a_load_never_count(tmp_path: Path) -> None:
    clock = Clock()
    busy = [True]
    wd, _, reboots = make(tmp_path / "s.json", clock, expect_gpus=True, busy_probe=lambda: busy[0])
    bad_samples(wd, None, GPU_FAULT_SAMPLES * 4)
    wd.check()
    assert reboots == []
    busy[0] = False

    bad_samples(wd, None)
    wd.check()

    assert reboots == [1]  # confirmed again after the load, from zero


def test_line_down_during_a_load_waits_for_the_load_to_end(tmp_path: Path) -> None:
    clock = Clock()
    busy = [True]
    wd, exits, _ = make(tmp_path / "s.json", clock, busy_probe=lambda: busy[0])
    wd.mark_down()
    clock.t += 3000
    wd.check()
    assert exits == []
    busy[0] = False

    wd.check()

    assert exits == [EXIT_RESTART]


def test_a_frozen_loop_during_a_load_is_not_counted(tmp_path: Path) -> None:
    clock = Clock()
    wd, _, reboots = make(tmp_path / "s.json", clock, busy_probe=lambda: True)
    for _ in range(3):
        wd.beat()
        clock.t += 200
        wd.check_freeze()

    assert reboots == []


async def test_a_hung_gpu_probe_is_a_failed_sample_not_a_stall(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from trishool_miner.agent.line import watchdog as module

    monkeypatch.setattr(module, "GPU_PROBE_TIMEOUT_S", 0.01)

    async def hangs() -> list[dict[str, object]]:
        await asyncio.sleep(60)
        return []

    clock = Clock()
    wd, _, _ = make(tmp_path / "s.json", clock, expect_gpus=True, gpu_probe=hangs)

    await wd._sample()

    assert wd._gpu_bad == "gpu_gone" and wd._gpu_bad_samples == 1


def test_a_stood_down_box_is_neither_restarted_nor_rebooted(tmp_path: Path) -> None:
    """The box re-checks on its own every 15 min to 1 h: a restart or the 4-hour reboot would
    only redial at once and fight that schedule."""
    clock = Clock()
    wd, exits, reboots = make(tmp_path / "s.json", clock, safety_offset_s=lambda: 0)
    wd.mark_down()
    wd.hold("wrong_compose")
    for _ in range(12):  # 12 hours down
        clock.t += 3600
        wd.check()

    assert exits == [] and reboots == []
    assert wd.held == "wrong_compose"


def test_the_hold_survives_a_process_restart_on_the_same_boot(tmp_path: Path) -> None:
    """Otherwise a crashed agent comes back with an old down clock and exits 75 at once."""
    path = tmp_path / "s.json"
    clock = Clock()
    wd, _, _ = make(path, clock)
    wd.mark_down()
    wd.hold("unknown_miner")
    clock.t += 600

    wd2, exits, reboots = make(path, clock)
    wd2.check()

    assert wd2.held == "unknown_miner" and exits == [] and reboots == []


def test_the_hold_does_not_survive_a_new_boot(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    clock = Clock()
    wd, _, _ = make(path, clock)
    wd.mark_down()
    wd.hold("unknown_miner")

    wd2, _, _ = make(path, clock, boot_id="boot-b")

    assert wd2.held is None


def test_released_hold_starts_a_fresh_outage_clock(tmp_path: Path) -> None:
    """A re-check that ends some other way (network, a refusal that may clear) gives the box
    back to the normal watchdog, timed from then: hours stood down must not turn into an
    instant restart or safety-net reboot."""
    clock = Clock()
    wd, exits, reboots = make(tmp_path / "s.json", clock, safety_offset_s=lambda: 0)
    wd.mark_down()
    wd.hold("server_deleted")
    clock.t += 6 * 3600
    wd.check()

    wd.release()
    wd.check()
    assert exits == [] and reboots == [] and wd.held is None

    clock.t += 300
    wd.check()
    wd.check()
    assert exits == [EXIT_RESTART] and reboots == []


def test_line_up_clears_the_hold(tmp_path: Path) -> None:
    clock = Clock()
    wd, exits, _ = make(tmp_path / "s.json", clock)
    wd.mark_down()
    wd.hold("wrong_compose")
    wd.mark_up()

    wd.mark_down()
    clock.t += 300
    wd.check()

    assert wd.held is None and exits == [EXIT_RESTART]


def test_a_stood_down_box_still_reboots_for_a_local_fault(tmp_path: Path) -> None:
    clock = Clock()
    wd, _, reboots = make(tmp_path / "s.json", clock, expect_gpus=True)
    wd.mark_down()
    wd.hold("wrong_compose")
    bad_samples(wd, None)

    wd.check()

    assert reboots == [1]


# ---- design §12a B: a latched hardware XID is a confirmed GPU fault --------------------------

HEALTHY = [{"index": 0, "ecc_errors": 0, "xid_errors": 0}]


def test_a_latched_hardware_xid_reboots_though_the_gpus_look_fine(tmp_path: Path) -> None:
    """XID 94 / 63 / 74 / 119 often leave nvidia-smi happy and the ECC count at 0: the latch
    is the proof. The hourly reboot rule then applies as for any GPU fault."""
    clock = Clock()
    wd, _, reboots = make(tmp_path / "s.json", clock, expect_gpus=True)
    wd.set_hardware_fault(lambda: True)

    bad_samples(wd, HEALTHY)
    wd.check()

    assert reboots == [1]


def test_a_latched_xid_during_a_load_never_reboots(tmp_path: Path) -> None:
    clock = Clock()
    wd, _, reboots = make(tmp_path / "s.json", clock, expect_gpus=True, busy_probe=lambda: True)
    wd.set_hardware_fault(lambda: True)

    bad_samples(wd, HEALTHY, GPU_FAULT_SAMPLES * 4)
    wd.check()

    assert reboots == []


def test_no_latched_xid_and_healthy_gpus_never_reboot(tmp_path: Path) -> None:
    clock = Clock()
    wd, _, reboots = make(tmp_path / "s.json", clock, expect_gpus=True)
    wd.set_hardware_fault(lambda: False)

    bad_samples(wd, HEALTHY, GPU_FAULT_SAMPLES * 4)
    wd.check()

    assert reboots == []


def test_a_box_that_expects_no_gpus_never_reboots_for_a_latch(tmp_path: Path) -> None:
    clock = Clock()
    wd, _, reboots = make(tmp_path / "s.json", clock, expect_gpus=False)
    wd.set_hardware_fault(lambda: True)

    bad_samples(wd, HEALTHY, GPU_FAULT_SAMPLES * 4)
    wd.check()

    assert reboots == []
