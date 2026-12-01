from __future__ import annotations

import json
from pathlib import Path

from trishool_miner.agent.line.watchdog import EXIT_REBOOT_FAILED, EXIT_RESTART, Watchdog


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


def test_restart_then_reboot(tmp_path: Path) -> None:
    clock = Clock()
    wd, exits, reboots = make(tmp_path / "s.json", clock)
    wd.mark_down()
    clock.t += 299
    wd.check()
    assert exits == []
    clock.t += 2
    wd.check()
    assert exits == [EXIT_RESTART] == [75]
    wd.check()  # no second restart within the same outage
    assert exits == [75]
    assert json.loads((tmp_path / "s.json").read_text())["restarted"] is True
    clock.t += 700
    wd.check()
    assert reboots == [1]
    wd.check()
    assert reboots == [1]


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
    clock.t += 600
    wd2.check()
    assert reboots2 == [1]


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
    )
    wd.mark_down()
    clock.t += 901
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
    clock.t += 900 - 306
    wd2.check()
    assert reboots2 == [1]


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
