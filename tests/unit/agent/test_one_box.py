"""The one-container box (non-TEE): one `docker run` starts the engine supervisor as root and the
agent as its own user; the Miner Key reaches only the agent; a dead agent is restarted in place
(bounded) while the engine keeps serving; the engine ending ends the box."""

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
    assert agent.restart and not supervisor.restart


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


class FakeProcess:
    """Ends with `code` after `polls` polls (never, when `polls` is None)."""

    def __init__(self, code: int = 0, polls: int | None = None) -> None:
        self.returncode: int | None = None
        self._code, self._polls = code, polls
        self.terminated = False

    def poll(self) -> int | None:
        if self.returncode is None and self._polls is not None:
            self._polls -= 1
            if self._polls < 0:
                self.returncode = self._code
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        if self.returncode is None:
            self.returncode = -15

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode if self.returncode is not None else -15

    def kill(self) -> None:
        self.returncode = -9


class FakeLauncher:
    """Hands out scripted processes per child name and records every start."""

    def __init__(self, scripts: dict[str, list[FakeProcess]]) -> None:
        self.scripts = scripts
        self.started: list[tuple[str, FakeProcess]] = []

    def __call__(self, child: one_box.Child) -> FakeProcess:
        process = self.scripts[child.name].pop(0)
        self.started.append((child.name, process))
        return process


def make_box(scripts: dict[str, list[FakeProcess]], clock: list[float]) -> tuple:
    supervisor, agent = one_box.plan(ENV)
    launcher = FakeLauncher(scripts)
    box = one_box.Box(
        [supervisor, agent], launch=launcher, clock=lambda: clock[0], sleep=lambda _s: None
    )
    return box, launcher


def test_a_dead_agent_is_restarted_and_the_engine_keeps_running() -> None:
    """M3: the agent's planned restart after a long hub outage (exit 75) or a crash restarts
    only the agent; the engine (and its loaded model) is never stopped for it."""
    engine = FakeProcess(code=1, polls=6)
    first, second = FakeProcess(code=75, polls=1), FakeProcess()
    box, launcher = make_box({"engine": [engine], "agent": [first, second]}, [0.0])

    code = box.run(kill_after_s=1)

    assert [name for name, _ in launcher.started] == ["engine", "agent", "agent"]
    assert engine.returncode == 1  # it ended by itself; nothing stopped it earlier
    assert second.terminated  # stopped only once the engine itself ended
    assert code == 1


def test_an_agent_that_keeps_dying_ends_the_box_after_five_restarts_an_hour() -> None:
    """M3: the restarts are bounded; past the limit the box exits as before, so Docker's own
    restart policy takes over."""
    engine = FakeProcess()
    agents = [FakeProcess(code=3, polls=0) for _ in range(6)]
    box, launcher = make_box({"engine": [engine], "agent": agents}, [0.0])

    code = box.run(kill_after_s=1)

    assert [name for name, _ in launcher.started].count("agent") == 6
    assert engine.terminated
    assert code == 3


def test_the_restart_limit_is_per_hour() -> None:
    clock = [0.0]
    engine = FakeProcess()
    box, _ = make_box({"engine": [engine], "agent": [FakeProcess()]}, clock)
    box.start()

    allowed = []
    for at in (0, 600, 1200, 1800, 2400, 3000, 3700):
        clock[0] = at
        allowed.append(box.take_restart(box.children[1]))

    assert allowed == [True, True, True, True, True, False, True]


def test_a_stop_request_restarts_nothing_and_exits_zero() -> None:
    engine, agent = FakeProcess(), FakeProcess(code=0, polls=0)
    box, launcher = make_box({"engine": [engine], "agent": [agent]}, [0.0])
    box.stopping = True

    code = box.run(kill_after_s=1)

    assert [name for name, _ in launcher.started] == ["engine", "agent"]
    assert code == 0 and engine.terminated
