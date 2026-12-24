"""Dev-only engine fault drill (TRISHOOL_ENGINE_DRILL): its parsing and the SGLang child it
kills. The supervisor's end-to-end runs are in test_supervisor_sglang.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from trishool_miner.agent.engine import supervisor as sup


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("kill9_after_s=120", ("kill9", 120.0)),
        ("child_after_s=2.5", ("child", 2.5)),
        (" child_after_s=0 ", ("child", 0.0)),
    ],
)
def test_a_drill_names_its_kind_and_seconds(value: str, expected: tuple[str, float]) -> None:
    assert sup.drill_from_env({"TRISHOOL_ENGINE_DRILL": value}) == expected


def test_no_drill_by_default() -> None:
    assert sup.drill_from_env({}) is None
    assert sup.drill_from_env({"TRISHOOL_ENGINE_DRILL": ""}) is None


@pytest.mark.parametrize(
    "value", ["kill9", "kill9_after_s=", "kill9_after_s=-1", "reboot_after_s=5", "child=5", "x=y"]
)
def test_a_malformed_drill_is_ignored(value: str) -> None:
    assert sup.drill_from_env({"TRISHOOL_ENGINE_DRILL": value}) is None


def test_the_drill_setting_never_reaches_the_engine() -> None:
    env = sup.engine_env({"TRISHOOL_ENGINE_DRILL": "kill9_after_s=5"}, cache_root="/c")

    assert "TRISHOOL_ENGINE_DRILL" not in env
    assert sup.unreviewed_env({"TRISHOOL_ENGINE_DRILL": "x"}) == []


def fake_proc(root: Path, pid: int, ppid: int, cmdline: bytes) -> None:
    d = root / str(pid)
    d.mkdir(parents=True)
    (d / "stat").write_text(f"{pid} (x y) S {ppid} 1 1 0 -1\n")
    (d / "cmdline").write_bytes(cmdline)


def test_the_child_drill_picks_the_engine_s_detokenizer(tmp_path: Path) -> None:
    fake_proc(tmp_path, 100, 1, b"python3\x00-m\x00sglang.launch_server\x00")
    fake_proc(tmp_path, 101, 100, b"sglang::scheduler_TP0\x00")
    fake_proc(tmp_path, 102, 100, b"sglang::detokenizer_router\x00")
    fake_proc(tmp_path, 103, 100, b"sglang::detokenizer\x00\x00\x00")
    fake_proc(tmp_path, 200, 1, b"sglang::detokenizer\x00")  # not the engine's

    assert sup.drill_child(tmp_path, 100) == 103


def test_the_child_drill_falls_back_to_a_scheduler_below_the_engine(tmp_path: Path) -> None:
    fake_proc(tmp_path, 100, 1, b"python3\x00")
    fake_proc(tmp_path, 101, 100, b"python3\x00-c\x00spawn\x00")
    fake_proc(tmp_path, 105, 101, b"sglang::scheduler_TP0\x00")

    assert sup.drill_child(tmp_path, 100) == 105


def test_the_child_drill_finds_nothing_without_an_sglang_child(tmp_path: Path) -> None:
    fake_proc(tmp_path, 100, 1, b"python3\x00")
    fake_proc(tmp_path, 101, 100, b"VLLM::EngineCore\x00")

    assert sup.drill_child(tmp_path, 100) is None
    assert sup.drill_child(tmp_path / "missing", 100) is None


def test_the_child_drill_sigkills_the_child_it_found(tmp_path: Path) -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    fake_proc(tmp_path, 100, 1, b"python3\x00")
    fake_proc(tmp_path, child.pid, 100, b"sglang::detokenizer\x00")

    killed = sup.fire_child_drill(tmp_path, 100)

    assert killed == child.pid
    assert child.wait(10) == -9
