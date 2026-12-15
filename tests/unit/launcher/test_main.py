"""The launcher's compose project at start. dstack names the project itself (`docker compose
config`, the name it records in /run/dstack/app-compose-runtime.json), and Compose labels every
container it creates with it, so the launcher reads its own container's label instead."""

import threading
from typing import Any

import pytest

from trishool_miner.launcher import __main__ as launcher_main
from trishool_miner.launcher.__main__ import project_name
from trishool_miner.protocol import signing

from ..bootstrap.test_release import ORDER_KEY, rel, values
from .fake_docker import FakeDocker

PROJECT_LABEL = "com.docker.compose.project"


def me(labels: dict[str, str]) -> dict[str, object]:
    return {"Config": {"Image": "reg/agent@sha256:" + "3" * 64, "Labels": labels}}


def test_an_operator_box_names_its_project_in_the_environment() -> None:
    found = project_name({"TRISHOOL_LAUNCHER_PROJECT": "trishool-box"}, me({PROJECT_LABEL: "x"}))

    assert found == "trishool-box"


def test_a_sealed_box_reads_its_project_from_its_own_compose_label() -> None:
    found = project_name({}, me({PROJECT_LABEL: "dstack"}))

    assert found == "dstack"


def test_a_launcher_with_no_project_does_not_start() -> None:
    with pytest.raises(SystemExit, match="project"):
        project_name({}, me({}))


# What the sealed compose gives the launcher: its lint allows exactly this environment.
SEALED_ENV = {
    "TRISHOOL_LAUNCHER_ORDER_PUBKEY": signing.public_key_text(
        signing.private_key_from_bytes(bytes(range(32)))
    )
}


def start(monkeypatch: pytest.MonkeyPatch, environ: dict[str, str]) -> list[Any]:
    """Run the launcher's start-up against a fake Docker; return what it serves."""
    docker = FakeDocker()
    docker.add_image("reg/agent:1")
    docker.add_image("reg/engine:1")
    docker.add_container("me", "reg/agent:1", labels={PROJECT_LABEL: "dstack"})
    docker.add_container(
        "dstack-engine-1",
        "reg/engine:1",
        labels={PROJECT_LABEL: "dstack", "com.docker.compose.service": "engine"},
    )
    served: list[Any] = []
    watched = threading.Event()
    monkeypatch.delenv("TRISHOOL_LAUNCHER_PROJECT", raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(launcher_main, "DockerApi", lambda: docker)
    monkeypatch.setattr(launcher_main.socket, "gethostname", lambda: "me")
    monkeypatch.setattr(launcher_main, "serve", lambda api, port: served.append(api))
    monkeypatch.setattr(launcher_main, "watch_hold", lambda box, events: watched.set())
    launcher_main.main()
    assert watched.wait(2.0), "the engine hold watch did not start"
    return served


def test_the_launcher_starts_with_only_what_the_sealed_compose_gives_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    [api] = start(monkeypatch, SEALED_ENV)

    assert api.launcher.project == "dstack"


def test_the_launcher_starts_from_the_rendered_sealed_compose_with_two_admin_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    second = signing.public_key_text(signing.private_key_from_bytes(bytes(range(1, 33))))
    keys = f"{ORDER_KEY},{second}"
    compose = rel.build_compose(values(LAUNCHER_ORDER_PUBKEY=keys))

    [api] = start(monkeypatch, compose["services"]["launcher"]["environment"])

    assert api.launcher.project == "dstack"
    assert api.admin_public_keys == (ORDER_KEY, second)
