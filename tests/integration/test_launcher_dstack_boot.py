"""A swapped engine across a dstack boot, on a real Docker and a real `docker compose`. At every
boot dstack 0.6.7 (`app-compose.sh`) runs `docker compose up --remove-orphans -d` on the measured
compose, then `docker image prune -af`: an engine the compose does not name must still be the one
serving afterwards, and the kept previous release must keep its image for a rollback without a
download. The prune is replayed only on the test's own images (each one no container uses is
deleted with all its names, as `prune -a` does), so the test never touches other images on the
host."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.integration.test_launcher_docker import BASE, api, docker, images, inspect, order
from trishool_miner.launcher.hold_watch import watch_hold

__all__ = ["images"]  # the module's registry and engine images, shared with this file
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("docker") is None, reason="needs docker"),
]

COMPOSE = """
services:
  engine:
    image: {image}
    restart: always
    read_only: true
    cap_drop: [ALL]
    networks:
      box:
        aliases: [engine]
networks:
  box:
    internal: true
"""


def compose(project: str, file: Path, *args: str) -> None:
    docker("compose", "-p", project, "-f", str(file), *args)


@pytest.fixture
def dstack_box(images: dict[str, str], tmp_path: Path) -> Iterator[tuple[str, Path]]:
    project = f"ldb{uuid.uuid4().hex[:8]}"
    file = tmp_path / "docker-compose.yaml"
    file.write_text(COMPOSE.format(image=images["v1"]))
    compose(project, file, "up", "-d")
    yield project, file
    leftovers = docker("ps", "-aq", "--filter", f"name={project}-")
    for cid in leftovers.split():
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)  # noqa: S603, S607
    markers = docker("ps", "-aq", "--filter", f"label=trishool.launcher.state={project}")
    for cid in markers.split():
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)  # noqa: S603, S607
    compose(project, file, "down", "--remove-orphans")


def reboot(project: str, file: Path, test_images: list[str]) -> None:
    """Docker stops everything; at start it brings back `restart: always` containers; then
    dstack's compose up and image prune run."""
    ids = docker("ps", "-aq", "--filter", f"name={project}-").split()
    for cid in ids:
        docker("stop", "-t", "5", cid)
    for cid in ids:
        policy = json.loads(docker("inspect", cid))[0]["HostConfig"]["RestartPolicy"]["Name"]
        if policy == "always":
            docker("start", cid)
    compose(project, file, "up", "--remove-orphans", "-d")
    for ref in test_images:
        if has_image(ref):
            image_id = docker("image", "inspect", "--format", "{{.Id}}", ref)
            if not docker("ps", "-aq", "--filter", f"ancestor={image_id}"):
                docker("rmi", "-f", image_id)


def has_image(ref: str) -> bool:
    done = subprocess.run(["docker", "image", "inspect", ref], capture_output=True)  # noqa: S603, S607
    return done.returncode == 0


def test_a_swapped_engine_is_still_serving_after_a_dstack_boot(
    dstack_box: tuple[str, Path], images: dict[str, str]
) -> None:
    project, file = dstack_box
    a = api(project)
    swap = order(a, "engine_release", 1, release_id="v2", image=images["v2"])
    assert a.handle("POST", "/order", swap)[0] == 202

    reboot(project, file, [images["v1"], images["v2"]])
    after = api(project)  # the launcher's container starts again with the box
    after.launcher.recover()

    engine = inspect(f"{project}-engine-1")
    assert (engine["Config"]["Image"], engine["State"]["Status"]) == (images["v2"], "running")
    assert engine["Config"]["Labels"]["trishool.release"] == "v2"
    assert after.launcher.state()["kept_release"] == "compose"
    assert has_image(images["v1"])  # the rollback needs no download


def test_a_rollback_after_a_dstack_boot_needs_no_download(
    dstack_box: tuple[str, Path], images: dict[str, str]
) -> None:
    project, file = dstack_box
    a = api(project)
    a.handle("POST", "/order", order(a, "engine_release", 1, release_id="v2", image=images["v2"]))
    reboot(project, file, [images["v1"], images["v2"]])
    after = api(project)
    after.launcher.recover()

    back = order(after, "engine_release", 2, release_id="compose", image=images["v1"])
    assert after.handle("POST", "/order", back)[0] == 202

    assert after.launcher.events[-1]["event"] == "swap_serving"
    assert not any(e["event"] == "image_pulled" for e in after.launcher.events)
    reboot(project, file, [images["v1"], images["v2"]])
    engine = inspect(f"{project}-engine-1")
    assert (engine["Config"]["Image"], engine["State"]["Status"]) == (images["v1"], "running")


def test_after_two_swaps_a_boot_still_has_the_composes_engine_and_needs_no_download(
    dstack_box: tuple[str, Path], images: dict[str, str]
) -> None:
    project, file = dstack_box
    a = api(project)
    a.handle("POST", "/order", order(a, "engine_release", 1, release_id="v2", image=images["v2"]))
    a.handle("POST", "/order", order(a, "engine_release", 2, release_id="v3", image=images["v3"]))

    reboot(project, file, [images["v1"], images["v2"], images["v3"]])

    engine = inspect(f"{project}-engine-1")
    assert (engine["Config"]["Image"], engine["State"]["Status"]) == (images["v3"], "running")
    assert (has_image(images["v1"]), has_image(images["v2"])) == (True, True)


@pytest.fixture
def idle_box(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    """A box whose engine is any local image that keeps running: the hold needs no registry."""
    project = f"ldh{uuid.uuid4().hex[:8]}"
    file = tmp_path / "docker-compose.yaml"
    # init: a bare `sleep` as PID 1 ignores SIGTERM, so a stop would wait out its full timeout.
    idle = COMPOSE.format(image=BASE).replace(
        "read_only: true", 'command: ["sleep", "3600"]\n    init: true'
    )
    file.write_text(idle)
    compose(project, file, "up", "-d")
    yield project, file
    markers = docker("ps", "-aq", "--filter", f"label=trishool.launcher.state={project}")
    for cid in markers.split():
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)  # noqa: S603, S607
    compose(project, file, "down", "--remove-orphans")


def test_an_engine_the_boot_starts_after_the_launcher_recovered_is_held_for_training(
    idle_box: tuple[str, Path],
) -> None:
    """Rehearsal E: with training open, the launcher comes up and recovers before dstack's
    `compose up`, which then starts the stopped engine. The hold watch stops it again."""
    project, file = idle_box
    a = api(project)
    a.launcher.counter.set_training(True)
    engine_id = inspect(f"{project}-engine-1")["Id"]
    docker("update", "--restart", "no", engine_id)
    docker("stop", "-t", "5", engine_id)
    a.launcher.recover()  # the launcher is up first, training open: nothing to hold yet
    running = threading.Event()
    watch = threading.Thread(
        target=watch_hold,
        args=(a.launcher, a.launcher.docker),
        kwargs={"recheck_s": 2.0, "keep_going": lambda: not running.is_set()},
        daemon=True,
    )
    watch.start()

    compose(project, file, "up", "--remove-orphans", "-d")  # dstack's boot, after recover
    deadline = time.monotonic() + 15
    while inspect(f"{project}-engine-1")["State"]["Status"] == "running":
        assert time.monotonic() < deadline, "the engine kept running beside an open training"
        time.sleep(0.2)
    running.set()
    watch.join(10)

    held = [e for e in a.launcher.events if e["event"] == "engine_held_for_training"]
    assert [e["count"] for e in held] == [1]
    assert inspect(f"{project}-engine-1")["HostConfig"]["RestartPolicy"]["Name"] == "no"
