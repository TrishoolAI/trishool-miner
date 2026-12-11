"""The one-container box's process handling with real child processes and a real folder: one
child ending ends the box with its code (signals as 128 + N), a stop ends both, the data folders
are made and handed to the agent."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from trishool_miner.agent import one_box

pytestmark = pytest.mark.integration


def test_prepare_data_makes_the_dirs_and_hands_them_to_the_agent(tmp_path: Path) -> None:
    owned: list[Path] = []

    one_box.prepare_data(tmp_path, (10001, 10001), chown=lambda path, uid, gid: owned.append(path))

    assert (tmp_path / "models").is_dir() and (tmp_path / ".trishool").is_dir()
    assert owned == [tmp_path, tmp_path / "models", tmp_path / ".trishool"]


def _child(code: str) -> one_box.Child:
    return one_box.Child("child", [sys.executable, "-c", code], {"PATH": "/usr/bin"}, None)


def test_one_child_ending_stops_the_other_and_passes_its_code() -> None:
    box = one_box.Box([_child("import time; time.sleep(60)"), _child("raise SystemExit(3)")])

    assert box.run(kill_after_s=5) == 3


def test_a_child_killed_by_a_signal_exits_like_a_shell() -> None:
    box = one_box.Box(
        [_child("import time; time.sleep(60)"), _child("import os; os.kill(os.getpid(), 9)")]
    )

    assert box.run(kill_after_s=5) == 137


def test_stop_ends_both_cleanly() -> None:
    box = one_box.Box(
        [_child("import time; time.sleep(60)"), _child("import time; time.sleep(60)")]
    )
    box.start()

    box.stop()

    assert box.wait(kill_after_s=5) == 0
