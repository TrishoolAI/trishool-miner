"""While training is open the launcher keeps the engine stopped all the time, not only at its
own start: dstack's boot `compose up` may start the engine after the launcher recovered
(rehearsal E). The watch wakes on an engine start event, and on a short re-check besides."""

from typing import Any

import pytest

from tests.unit.launcher.fake_docker import FakeDocker
from tests.unit.launcher.test_box import OLD, SELF, P, engine, launcher
from trishool_miner.launcher.docker_api import DockerError
from trishool_miner.launcher.hold_watch import watch_hold


@pytest.fixture
def docker() -> FakeDocker:
    d = FakeDocker()
    for ref in (OLD, SELF):
        d.add_image(ref)
    d.add_container(f"{P}-engine-1", OLD, {"com.docker.compose.project": P})
    d.add_container(f"{P}-training-1", OLD, {"com.docker.compose.project": P})
    return d


class Events:
    """Docker's event stream for the engine: each wait answers from a script (True: compose
    started the engine meanwhile), and the watch stops when the script ends."""

    def __init__(self, docker: FakeDocker, script: list[Any]) -> None:
        self.docker = docker
        self.script = script
        self.waits: list[tuple[str, str, float]] = []

    def engine_started(self, project: str, service: str, wait_s: float) -> bool:
        self.waits.append((project, service, wait_s))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        if step:
            engine(self.docker)["State"]["Status"] = "running"
        return bool(step)

    def more(self) -> bool:
        return bool(self.script)


def held(box: Any) -> list[int]:
    return [e["count"] for e in box.events if e["event"] == "engine_held_for_training"]


def test_an_engine_started_while_training_is_open_is_stopped_again(docker: FakeDocker) -> None:
    box = launcher(docker)
    box.run({"kind": "training_open", "seq": 1})
    events = Events(docker, [True, False, True])

    watch_hold(box, events, recheck_s=2.0, sleep=lambda s: None, keep_going=events.more)

    assert engine(docker)["State"]["Status"] == "exited"
    assert held(box) == [1, 2]
    assert events.waits[0] == (box.project, "engine", 2.0)


def test_the_watch_never_stops_an_engine_while_training_is_closed(docker: FakeDocker) -> None:
    box = launcher(docker)
    events = Events(docker, [True])

    watch_hold(box, events, recheck_s=2.0, sleep=lambda s: None, keep_going=events.more)

    assert engine(docker)["State"]["Status"] == "running"
    assert held(box) == []


def test_a_failed_docker_call_is_logged_and_the_watch_goes_on(docker: FakeDocker) -> None:
    box = launcher(docker)
    box.run({"kind": "training_open", "seq": 1})
    slept: list[float] = []
    events = Events(docker, [DockerError("GET /events: ReadError"), True])

    watch_hold(box, events, recheck_s=2.0, sleep=slept.append, keep_going=events.more)

    assert "engine_hold_check_failed" in [e["event"] for e in box.events]
    assert slept == [2.0]
    assert held(box) == [1]
