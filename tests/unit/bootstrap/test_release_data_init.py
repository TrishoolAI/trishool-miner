"""Two dev render options for a sealed box started without the measured pre_launch_script:
DATA_INIT adds a one-shot root step that creates and owns /data/models (the script's job, without
which Docker refuses the engine's /weights subpath mount), and ENGINE_NO_PROGRESS_S sets the agent's
stuck-engine window. Both need --allow-tags; the data-init step must match its one shape exactly."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from .test_release import D_AGENT, good_compose, rel, values

DATA_INIT_SERVICE = {
    "image": D_AGENT,
    "user": "0:0",
    "entrypoint": [
        "/bin/sh",
        "-c",
        "mkdir -p /data/models && chown 10001:10001 /data /data/models",
    ],
    "restart": "no",
    "network_mode": "none",
    "read_only": True,
    "cap_drop": ["ALL"],
    "cap_add": ["CHOWN", "DAC_OVERRIDE"],
    "security_opt": ["no-new-privileges:true"],
    "volumes": ["trishool-data:/data"],
}
DONE = {"condition": "service_completed_successfully"}


def dev_compose(**over: Any) -> dict[str, Any]:
    return rel.build_compose(values(DATA_INIT=True, **over), allow_tags=True)  # type: ignore[no-any-return]


def test_data_init_is_dev_only() -> None:
    with pytest.raises(rel.ReleaseError, match="DATA_INIT is dev only"):
        rel.build_compose(values(DATA_INIT=True))


def test_no_data_init_by_default() -> None:
    compose = good_compose()

    assert rel.DATA_INIT not in compose["services"]
    assert compose["services"][rel.AGENT]["depends_on"] == [rel.ENGINE]


def test_data_init_adds_the_step_and_both_services_wait_for_it() -> None:
    compose = dev_compose()

    assert compose["services"][rel.DATA_INIT] == DATA_INIT_SERVICE
    assert compose["services"][rel.ENGINE]["depends_on"] == {rel.DATA_INIT: DONE}
    assert compose["services"][rel.AGENT]["depends_on"] == {
        rel.DATA_INIT: DONE,
        rel.ENGINE: {"condition": "service_started"},
    }


def test_a_dev_render_with_data_init_lints_clean() -> None:
    text = rel.render(values(DATA_INIT=True), allow_tags=True)

    assert '"data-init":' in text


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("image", "registry.example/other@sha256:" + "c" * 64),
        ("user", "10001:10001"),
        ("entrypoint", ["/bin/sh", "-c", "rm -rf /data"]),
        ("network_mode", "bridge"),
        ("cap_add", ["CHOWN", "DAC_OVERRIDE", "SYS_ADMIN"]),
        ("restart", "always"),
        ("volumes", ["trishool-data:/data", "/var/run/docker.sock:/var/run/docker.sock"]),
        ("privileged", True),
    ],
)
def test_lint_refuses_a_changed_data_init_step(key: str, value: Any) -> None:
    compose = dev_compose()
    compose["services"][rel.DATA_INIT][key] = value

    with pytest.raises(rel.ReleaseError, match="data-init: must be exactly"):
        rel.lint_compose(compose, allow_tags=True)


@pytest.mark.parametrize("service", ["trishool-agent", "engine"])
def test_lint_refuses_data_init_when_a_service_does_not_wait_for_it(service: str) -> None:
    compose = dev_compose()
    compose["services"][service]["depends_on"] = [rel.ENGINE] if service == rel.AGENT else {}

    with pytest.raises(rel.ReleaseError, match=f"{service}: depends_on must wait for data-init"):
        rel.lint_compose(compose, allow_tags=True)


def test_lint_refuses_data_init_in_a_release() -> None:
    compose = dev_compose()

    with pytest.raises(rel.ReleaseError, match="data-init is dev only"):
        rel.lint_compose(compose, allow_tags=False)


def test_engine_no_progress_is_dev_only() -> None:
    with pytest.raises(rel.ReleaseError, match="ENGINE_NO_PROGRESS_S is dev only"):
        rel.build_compose(values(ENGINE_NO_PROGRESS_S="1800"))


def test_engine_no_progress_reaches_the_agent_and_the_record() -> None:
    dev = values(ENGINE_NO_PROGRESS_S="1800")

    env = rel.build_compose(dev, allow_tags=True)["services"][rel.AGENT]["environment"]
    record = rel.build_release(dev, allow_tags=True)["record"]

    assert env["TRISHOOL_ENGINE_NO_PROGRESS_S"] == "1800"
    assert record["engine_no_progress_s"] == "1800"


def test_engine_no_progress_must_be_seconds() -> None:
    with pytest.raises(rel.ReleaseError, match="ENGINE_NO_PROGRESS_S must be a number"):
        rel.build_compose(values(ENGINE_NO_PROGRESS_S="soon"), allow_tags=True)


def test_a_gpu_render_has_no_engine_no_progress_by_default() -> None:
    env = good_compose()["services"][rel.AGENT]["environment"]

    assert "TRISHOOL_ENGINE_NO_PROGRESS_S" not in env


def test_lint_refuses_engine_no_progress_in_a_release() -> None:
    compose = copy.deepcopy(good_compose())
    compose["services"][rel.AGENT]["environment"]["TRISHOOL_ENGINE_NO_PROGRESS_S"] = "1800"

    with pytest.raises(rel.ReleaseError, match="TRISHOOL_ENGINE_NO_PROGRESS_S is dev only"):
        rel.lint_compose(compose)
