"""The one-container box (non-TEE): one `docker run` starts the engine supervisor as root and the
agent as its own user; the Miner Key reaches only the agent; one child ending ends the box."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from trishool_miner.agent import one_box
from trishool_miner.agent.config import AgentConfig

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


def test_image_defaults_reach_the_supervisor_and_the_agent_reads_them_itself(
    tmp_path: Path,
) -> None:
    (tmp_path / "box.env").write_text("TRISHOOL_WEIGHTS_DIR=/data/models\n")
    supervisor, agent = one_box.plan({**ENV, "TRISHOOL_DEFAULTS_DIR": str(tmp_path)})

    assert supervisor.env["TRISHOOL_WEIGHTS_DIR"] == "/data/models"
    assert "TRISHOOL_WEIGHTS_DIR" not in agent.env  # the agent reads the defaults file itself


@pytest.mark.parametrize("env", [{}, {"TRISHOOL_MINER_KEY": ""}])
def test_no_miner_key_starts_nothing(env: dict[str, str]) -> None:
    with pytest.raises(one_box.StartError, match="TRISHOOL_MINER_KEY"):
        one_box.plan({**ENV, **env, "TRISHOOL_MINER_KEY": env.get("TRISHOOL_MINER_KEY", "")})


def test_only_the_key_names_nothing_redundant(tmp_path: Path) -> None:
    (tmp_path / "box.env").write_text("TRISHOOL_TEE_MODE=operator\n")
    (tmp_path / "env").mkdir()
    (tmp_path / "env" / "dev.env").write_text(
        "TRISHOOL_LINE_URL=wss://l.example/v1/box/connect\n"
        "TRISHOOL_CONTROL_PUBKEY=AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgI\n"
    )
    _, agent = one_box.plan({**ENV, "TRISHOOL_DEFAULTS_DIR": str(tmp_path), "TRISHOOL_ENV": "dev"})

    assert AgentConfig.from_env(agent.env).redundant_env == ()


@pytest.mark.parametrize(("returncode", "code"), [(3, 3), (0, 0), (-9, 137), (-15, 143)])
def test_exit_code_like_a_shell(returncode: int, code: int) -> None:
    assert one_box.exit_code(returncode) == code


def test_data_dir_follows_the_image_defaults(tmp_path: Path) -> None:
    (tmp_path / "box.env").write_text("TRISHOOL_DATA_DIR=/srv/box\n")
    supervisor, _ = one_box.plan({**ENV, "TRISHOOL_DEFAULTS_DIR": str(tmp_path)})

    assert one_box.data_dir(supervisor) == Path("/srv/box")


IMAGE = Path(__file__).parents[3] / "image"


def test_the_one_container_box_binds_its_engine_to_loopback() -> None:
    """Agent and engine share one container: the engine listens on 127.0.0.1 only, so nothing
    on the host's Docker bridge can reach vLLM. The agent already uses 127.0.0.1."""
    supervisor, _ = one_box.plan({**ENV, "TRISHOOL_DEFAULTS_DIR": str(IMAGE / "defaults")})

    assert supervisor.env["TRISHOOL_ENGINE_LOOPBACK"] == "1"
    assert supervisor.env["TRISHOOL_ENGINE_URL"] == "http://127.0.0.1:8000"


@pytest.mark.parametrize(
    "compose",
    [
        "docker-compose.template.yml",
        "docker-compose.operator.template.yml",
        "docker-compose.cpu.template.yml",
    ],
)
def test_a_two_container_box_keeps_its_engine_reachable_on_the_box_network(compose: str) -> None:
    """There the agent reaches the engine as `engine:8000` on the internal network."""
    assert "TRISHOOL_ENGINE_LOOPBACK" not in (IMAGE / "compose" / compose).read_text()
