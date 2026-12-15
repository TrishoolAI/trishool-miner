"""Keeps the engine stopped for as long as training is open (D23). dstack's boot runs
`docker compose up`, which may start the engine after the launcher's own start-up hold, so the
launcher watches Docker for engine starts and re-checks every few seconds besides."""

import time
from collections.abc import Callable
from typing import Protocol

from trishool_miner.launcher.box import Launcher
from trishool_miner.launcher.docker_api import DockerError

RECHECK_S = 2.0


class EngineEvents(Protocol):
    def engine_started(self, project: str, service: str, wait_s: float) -> bool: ...


def watch_hold(
    launcher: Launcher,
    events: EngineEvents,
    *,
    recheck_s: float = RECHECK_S,
    sleep: Callable[[float], None] = time.sleep,
    keep_going: Callable[[], bool] = lambda: True,
) -> None:
    """Wake on an engine start or after `recheck_s`, whichever comes first, then hold."""
    while keep_going():
        try:
            events.engine_started(launcher.project, launcher.engine_service, recheck_s)
            launcher.hold_engine_for_training()
        except DockerError as error:
            # One failed look must not end the watch; the next one may succeed.
            launcher.log("engine_hold_check_failed", why=str(error)[:120])
            sleep(recheck_s)
