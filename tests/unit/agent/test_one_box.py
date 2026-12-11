"""The one-container box (non-TEE): one `docker run` starts the engine supervisor as root and the
agent as its own user; the Miner Key reaches only the agent; one child ending ends the box."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from trishool_miner.agent import one_box

ENV = {
    "TRISHOOL_MINER_KEY": "trmk_secret",
    "TRISHOOL_DEFAULTS_DIR": "/nonexistent",
    "PYTHONPATH": "/opt/trishool-agent",
    "PATH": "/usr/bin",
}


def test_miner_key_reaches_only_the_agent() -> None:
    supervisor, agent = one_box.plan(ENV)

    assert "TRISHOOL_MINER_KEY" not in supervisor.env
    assert "PYTHONPATH" not in supervisor.env
    assert supervisor.user is None
    assert supervisor.command == ["/usr/bin/python3", "/opt/trishool/supervisor.py"]
    assert agent.command == [sys.executable, "-m", "trishool_miner.agent"]
    assert agent.env["TRISHOOL_MINER_KEY"] == "trmk_secret"
    assert agent.env["PYTHONPATH"] == "/opt/trishool-agent"
    assert agent.user == (10001, 10001)


def test_image_defaults_reach_both(tmp_path: Path) -> None:
    (tmp_path / "box.env").write_text("TRISHOOL_WEIGHTS_DIR=/data/models\n")
    supervisor, agent = one_box.plan({**ENV, "TRISHOOL_DEFAULTS_DIR": str(tmp_path)})

    assert supervisor.env["TRISHOOL_WEIGHTS_DIR"] == "/data/models"
    assert agent.env["TRISHOOL_WEIGHTS_DIR"] == "/data/models"


@pytest.mark.parametrize("env", [{}, {"TRISHOOL_MINER_KEY": ""}])
def test_no_miner_key_starts_nothing(env: dict[str, str]) -> None:
    with pytest.raises(one_box.StartError, match="TRISHOOL_MINER_KEY"):
        one_box.plan({**ENV, **env, "TRISHOOL_MINER_KEY": env.get("TRISHOOL_MINER_KEY", "")})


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


def test_stop_ends_both_cleanly() -> None:
    box = one_box.Box(
        [_child("import time; time.sleep(60)"), _child("import time; time.sleep(60)")]
    )
    box.start()

    box.stop()

    assert box.wait(kill_after_s=5) == 0
