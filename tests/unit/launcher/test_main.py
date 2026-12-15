"""The launcher's compose project at start. dstack names the project itself (`docker compose
config`, the name it records in /run/dstack/app-compose-runtime.json), and Compose labels every
container it creates with it, so the launcher reads its own container's label instead."""

import pytest

from trishool_miner.launcher.__main__ import project_name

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
