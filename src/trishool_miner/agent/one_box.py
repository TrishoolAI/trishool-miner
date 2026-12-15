"""The one-container box (non-TEE, `docker run` with only the Miner Key): starts the engine
supervisor as root and the agent as uid 10001, both with the image's defaults. The Miner Key is
never in the supervisor's or vLLM's environment (it stays in this process's start-up environment,
which root in the container can read: on a non-TEE box the miner owns the host anyway). A dead
agent (its planned restart after a long time offline, or a crash) is restarted in place, at most
RESTARTS_PER_HOUR times an hour, and the engine keeps serving: the new agent adopts it. When the
engine supervisor ends, or the agent passes that limit, the other child is stopped and the
container exits with that code, so Docker's restart policy restarts the box.
Never used on a TEE box: there the agent and engine stay two containers on separate networks."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trishool_miner.agent.config import DEFAULTS_DIR, ConfigError, layered_env
from trishool_miner.agent.logs import configure_logging, log_event

log = logging.getLogger("trishool_miner.agent.one_box")

AGENT_USER = (10001, 10001)
SUPERVISOR = "/opt/trishool/supervisor.py"
# The supervisor runs on the engine image's own Python (vLLM's); the agent on its own Python 3.12.
ENGINE_PYTHON = "/usr/bin/python3"
AGENT_ONLY = ("TRISHOOL_MINER_KEY", "TRISHOOL_MINER_KEY_FILE", "PYTHONPATH")
RESTARTS_PER_HOUR = 5


class StartError(RuntimeError):
    pass


@dataclass
class Child:
    name: str
    command: list[str]
    env: dict[str, str]
    user: tuple[int, int] | None  # None: stay root
    restart: bool = False  # restarted in place when it ends, within RESTARTS_PER_HOUR


def plan(environ: Mapping[str, str]) -> tuple[Child, Child]:
    if not environ.get("TRISHOOL_MINER_KEY") and not environ.get("TRISHOOL_MINER_KEY_FILE"):
        raise StartError("TRISHOOL_MINER_KEY is required (docker run -e TRISHOOL_MINER_KEY=...)")
    try:
        env = layered_env(environ, Path(environ.get("TRISHOOL_DEFAULTS_DIR") or DEFAULTS_DIR))
    except ConfigError as exc:
        raise StartError(str(exc)) from exc
    engine_env = {name: value for name, value in env.items() if name not in AGENT_ONLY}
    supervisor = Child("engine", [ENGINE_PYTHON, SUPERVISOR], engine_env, None)
    # The agent applies the image defaults itself, so it can tell what the miner really set.
    agent = Child(
        "agent",
        [sys.executable, "-m", "trishool_miner.agent"],
        dict(environ),
        AGENT_USER,
        restart=True,
    )
    return supervisor, agent


def data_dir(supervisor: Child) -> Path:
    """From the supervisor's settings: they have the image defaults applied (the agent's don't)."""
    return Path(supervisor.env.get("TRISHOOL_DATA_DIR", "/data"))


def prepare_data(
    data_dir: Path,
    user: tuple[int, int],
    chown: Callable[[Path, int, int], None] = lambda path, uid, gid: os.chown(path, uid, gid),
) -> None:
    """Host folders mounted by `docker run -v` start root-owned; the agent writes its state and
    the weights there. Only these three are handed over: never a walk through the weights."""
    paths = [data_dir, data_dir / "models", data_dir / ".trishool"]
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
        chown(path, *user)


def exit_code(returncode: int) -> int:
    """A child killed by a signal reports -N; a shell would say 128 + N."""
    return 128 - returncode if returncode < 0 else returncode


def launch(child: Child) -> subprocess.Popen[bytes]:
    uid, gid = child.user if child.user else (None, None)
    return subprocess.Popen(  # noqa: S603 - fixed commands from plan()
        child.command,
        env=child.env,
        user=uid,
        group=gid,
        extra_groups=[] if child.user else None,
    )


class Box:
    def __init__(
        self,
        children: list[Child],
        launch: Callable[[Child], Any] = launch,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.children = children
        self.processes: list[Any] = []
        self.stopping = False
        self._launch = launch
        self._clock = clock
        self._sleep = sleep
        self._restarts: list[float] = []

    def start(self) -> None:
        for child in self.children:
            self.processes.append(self._launch(child))
            log_event(log, "box_child_started", child=child.name)

    def stop(self) -> None:
        self.stopping = True
        for process in self.processes:
            if process.poll() is None:
                process.terminate()

    def take_restart(self, child: Child) -> bool:
        """Whether `child` may be restarted now; a yes counts against this hour's limit."""
        if self.stopping or not child.restart:
            return False
        now = self._clock()
        self._restarts = [at for at in self._restarts if now - at < 3600]
        if len(self._restarts) >= RESTARTS_PER_HOUR:
            return False
        self._restarts.append(now)
        return True

    def wait(self, kill_after_s: float) -> int:
        """Restart a dead agent in place; otherwise the first child to end decides the exit code
        (0 when we were asked to stop)."""
        code: int | None = None
        while code is None:
            for index, (child, process) in enumerate(
                zip(self.children, self.processes, strict=True)
            ):
                if process.poll() is None:
                    continue
                log_event(log, "box_child_exited", child=child.name, code=process.returncode)
                if self.take_restart(child):
                    self.processes[index] = self._launch(child)
                    log_event(
                        log, "box_child_restarted", child=child.name, count=len(self._restarts)
                    )
                    continue
                code = 0 if self.stopping else exit_code(process.returncode)
                break
            else:
                self._sleep(0.2)
        self.stop()
        deadline = self._clock() + kill_after_s
        for process in self.processes:
            try:
                process.wait(timeout=max(deadline - self._clock(), 0.1))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        return code

    def run(self, kill_after_s: float) -> int:
        self.start()
        return self.wait(kill_after_s)


def main() -> int:
    configure_logging()
    try:
        supervisor, agent = plan(os.environ)
    except StartError as exc:
        log_event(log, "config_error", level=logging.ERROR, reason=str(exc))
        return 2
    prepare_data(data_dir(supervisor), AGENT_USER)
    box = Box([supervisor, agent])
    signal.signal(signal.SIGTERM, lambda *_: box.stop())
    signal.signal(signal.SIGINT, lambda *_: box.stop())
    return box.run(kill_after_s=30)


if __name__ == "__main__":
    sys.exit(main())
