"""Every sealed release prepares its data volume with the one-shot `data-init` step: it creates and
owns /data/models (without which Docker refuses the engine's /weights subpath mount). Releases
carry no pre-launch script of ours (14 Dec ruling, 23 Dec), so the step is always there and must
match its one shape exactly. ENGINE_NO_PROGRESS_S (the agent's stuck-engine window) is dev only."""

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
    return rel.build_compose(values(**over), allow_tags=True)  # type: ignore[no-any-return]


def test_a_release_always_has_the_data_init_step() -> None:
    compose = good_compose()

    assert compose["services"][rel.DATA_INIT] == DATA_INIT_SERVICE


@pytest.mark.parametrize("value", [True, "true"])
def test_data_init_true_is_still_accepted(value: Any) -> None:
    assert rel.DATA_INIT in rel.build_compose(values(DATA_INIT=value))["services"]


def test_data_init_cannot_be_turned_off() -> None:
    with pytest.raises(rel.ReleaseError, match="DATA_INIT is always on"):
        rel.build_compose(values(DATA_INIT=False))


def test_data_init_adds_the_step_and_both_services_wait_for_it() -> None:
    compose = good_compose()

    assert compose["services"][rel.DATA_INIT] == DATA_INIT_SERVICE
    assert compose["services"][rel.ENGINE]["depends_on"] == {rel.DATA_INIT: DONE}
    assert compose["services"][rel.AGENT]["depends_on"] == {
        rel.DATA_INIT: DONE,
        rel.ENGINE: {"condition": "service_started"},
    }


def test_a_release_render_with_data_init_lints_clean() -> None:
    text = rel.render(values())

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


def test_lint_refuses_a_release_without_data_init() -> None:
    compose = copy.deepcopy(good_compose())
    del compose["services"][rel.DATA_INIT]

    with pytest.raises(rel.ReleaseError, match="data-init: missing"):
        rel.lint_compose(compose)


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


def test_the_fault_drill_is_dev_only_and_reaches_the_agent() -> None:
    with pytest.raises(rel.ReleaseError, match="FAULT_DRILL_AFTER_S is dev only"):
        rel.build_compose(values(FAULT_DRILL_AFTER_S="5400"))
    env = rel.build_compose(values(FAULT_DRILL_AFTER_S="5400"), allow_tags=True)["services"][
        rel.AGENT
    ]["environment"]
    assert env["TRISHOOL_FAULT_DRILL_AFTER_S"] == "5400"
    compose = copy.deepcopy(good_compose())
    compose["services"][rel.AGENT]["environment"]["TRISHOOL_FAULT_DRILL_AFTER_S"] = "60"
    with pytest.raises(rel.ReleaseError, match="TRISHOOL_FAULT_DRILL_AFTER_S is dev only"):
        rel.lint_compose(compose)


def test_an_own_host_release_heals_at_container_level() -> None:
    built = rel.build_release(values())
    assert '"TRISHOOL_FAULT_HEAL": "container"' in built["docker_compose"]


def test_a_phala_render_keeps_the_agents_default_fault_handling(tmp_path: Any) -> None:
    built = rel.build_release(values(), host="phala")
    assert "TRISHOOL_FAULT_HEAL" not in built["docker_compose"]


def test_fault_heal_takes_only_container() -> None:
    with pytest.raises(rel.ReleaseError, match="FAULT_HEAL must be"):
        rel.build_compose(values(FAULT_HEAL="reboot"))


def test_the_binding_fallback_drill_is_dev_only() -> None:
    with pytest.raises(rel.ReleaseError, match="BINDING_FALLBACK_DRILL_AFTER_S is dev only"):
        rel.build_compose(values(BINDING_FALLBACK_DRILL_AFTER_S="2400"))
    env = rel.build_compose(values(BINDING_FALLBACK_DRILL_AFTER_S="2400"), allow_tags=True)[
        "services"
    ][rel.AGENT]["environment"]
    assert env["TRISHOOL_BINDING_FALLBACK_DRILL_AFTER_S"] == "2400"


def test_the_engine_drill_is_dev_only_and_reaches_the_engine() -> None:
    with pytest.raises(rel.ReleaseError, match="ENGINE_DRILL is dev only"):
        rel.build_compose(values(ENGINE_DRILL="kill9_after_s=600"))
    built = rel.build_compose(values(ENGINE_DRILL="kill9_after_s=600"), allow_tags=True)

    assert built["services"][rel.ENGINE]["environment"]["TRISHOOL_ENGINE_DRILL"] == (
        "kill9_after_s=600"
    )
    assert "TRISHOOL_ENGINE_DRILL" not in built["services"][rel.AGENT]["environment"]


@pytest.mark.parametrize("drill", ["kill9", "reboot_after_s=5", "child_after_s=-1"])
def test_a_malformed_engine_drill_is_refused(drill: str) -> None:
    with pytest.raises(rel.ReleaseError, match="ENGINE_DRILL must be"):
        rel.build_compose(values(ENGINE_DRILL=drill), allow_tags=True)


def test_lint_refuses_the_engine_drill_in_a_release() -> None:
    compose = copy.deepcopy(good_compose())
    compose["services"][rel.ENGINE]["environment"]["TRISHOOL_ENGINE_DRILL"] = "child_after_s=5"

    with pytest.raises(rel.ReleaseError, match="TRISHOOL_ENGINE_DRILL is dev only"):
        rel.lint_compose(compose)


def test_no_engine_drill_by_default() -> None:
    assert "TRISHOOL_ENGINE_DRILL" not in good_compose()["services"][rel.ENGINE]["environment"]
