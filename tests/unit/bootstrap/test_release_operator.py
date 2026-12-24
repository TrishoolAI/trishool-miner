"""Operator-attested box compose (plain Docker Compose, no TEE): the lint refuses a dstack socket,
missing or wrong image digests, tag-only images and a Miner Key in the environment; the rendered
file pins both images by digest, writes the digests in, passes the key as a secret file and
keeps the box key on the data volume. The dstack compose bytes are unchanged."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.engine import supervisor
from trishool_miner.bootstrap import hardening
from trishool_miner.protocol import signing

from .test_release import (
    CURRENT_APP_COMPOSE_HASH,
    CURRENT_COMPOSE_SHA256,
    D_AGENT,
    D_ENGINE,
    PINNED_DAY,
    ROOT,
    rel,
    values,
)

KEY_FILE = "/etc/trishool/secrets/miner_key"


ORDER_KEY = signing.public_key_text(signing.private_key_from_bytes(bytes(range(32))))


D_TRAINING = "registry.example/trishool-training@sha256:" + "c" * 64


def operator_values(**over: Any) -> dict[str, Any]:
    return values(
        **{
            "MINER_KEY_FILE": KEY_FILE,
            "LAUNCHER_ORDER_PUBKEY": ORDER_KEY,
            "TRAINING_IMAGE": D_TRAINING,
            **over,
        }
    )


def good() -> dict[str, Any]:
    return rel.build_operator_compose(operator_values())  # type: ignore[no-any-return]


def agent(compose: dict[str, Any]) -> dict[str, Any]:
    return compose["services"][rel.AGENT]  # type: ignore[no-any-return]


def prepare(compose: dict[str, Any]) -> dict[str, Any]:
    return compose["services"][rel.PREPARE]  # type: ignore[no-any-return]


def env(compose: dict[str, Any]) -> dict[str, Any]:
    return agent(compose)["environment"]  # type: ignore[no-any-return]


# ---- refusals ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("needle", "mutate"),
    [
        (
            "dstack socket",
            lambda c: agent(c)["volumes"].append(f"{rel.DSTACK_SOCKET}:{rel.DSTACK_SOCKET}"),
        ),
        (
            "dstack socket",
            lambda c: c["services"][rel.ENGINE]["volumes"].append(
                f"{rel.DSTACK_SOCKET}:{rel.DSTACK_SOCKET}"
            ),
        ),
        ("dstack socket", lambda c: env(c).update(TRISHOOL_DSTACK_SOCKET=rel.DSTACK_SOCKET)),
        ("TRISHOOL_AGENT_IMAGE_DIGEST", lambda c: env(c).pop("TRISHOOL_AGENT_IMAGE_DIGEST")),
        ("TRISHOOL_ENGINE_IMAGE_DIGEST", lambda c: env(c).pop("TRISHOOL_ENGINE_IMAGE_DIGEST")),
        (
            "TRISHOOL_AGENT_IMAGE_DIGEST",
            lambda c: env(c).update(TRISHOOL_AGENT_IMAGE_DIGEST="sha256:" + "c" * 64),
        ),
        ("not referenced by digest", lambda c: agent(c).update(image="trishool-agent:dev")),
        (
            "not referenced by digest",
            lambda c: c["services"][rel.ENGINE].update(image="trishool-engine:latest"),
        ),
        ("TRISHOOL_TEE_MODE", lambda c: env(c).update(TRISHOOL_TEE_MODE="dstack")),
        ("TRISHOOL_MINER_KEY", lambda c: env(c).update(TRISHOOL_MINER_KEY="${TRISHOOL_MINER_KEY}")),
        ("TRISHOOL_MINER_KEY_FILE", lambda c: env(c).pop("TRISHOOL_MINER_KEY_FILE")),
        ("secret", lambda c: agent(c).pop("secrets")),
        ("secret", lambda c: c["services"][rel.ENGINE].update(secrets=["miner_key"])),
        ("secret", lambda c: c.update(secrets={"miner_key": {"environment": "X"}})),
        ("privileged", lambda c: agent(c).update(privileged=True)),
        ("core dumps", lambda c: agent(c).pop("ulimits")),
        ("core dumps", lambda c: c["services"][rel.ENGINE].update(ulimits={"core": 1})),
        ("forbidden key 'ports'", lambda c: agent(c).update(ports=["8000:8000"])),
        ("docker socket", lambda c: agent(c)["volumes"].append("/var/run/docker.sock:/x")),
        ("must be false", lambda c: env(c).update(TRISHOOL_ALLOW_INSECURE_LINE="true")),
        ("reserve GPUs", lambda c: agent(c).pop("deploy")),
        ("data volume", lambda c: agent(c).update(volumes=[])),
        ("read-only", lambda c: c["services"][rel.ENGINE].update(read_only=False)),
        ("cap_drop", lambda c: c["services"][rel.ENGINE].pop("cap_drop")),
        ("seccomp", lambda c: agent(c).update(security_opt=["no-new-privileges:true"])),
        ("forbidden key 'cap_add'", lambda c: c["services"][rel.ENGINE].update(cap_add=["SYSLOG"])),
        ("tmpfs", lambda c: c["services"][rel.ENGINE].update(tmpfs=["/tmp", "/run/trishool"])),  # noqa: S108
        ("services must be exactly", lambda c: c["services"].pop(rel.PREPARE)),
        ("restart", lambda c: prepare(c).update(restart="always")),
        ("agent image", lambda c: prepare(c).update(image=c["services"][rel.ENGINE]["image"])),
        ("entrypoint", lambda c: prepare(c).update(entrypoint=["sh", "-c", "id"])),
        ("entrypoint", lambda c: agent(c).update(entrypoint=rel.PREPARE_ENTRYPOINT)),
        ("data volume", lambda c: prepare(c)["volumes"].append("/:/host")),
        ("secret", lambda c: prepare(c).update(secrets=["miner_key"])),
        ("networks", lambda c: prepare(c).update(networks=["egress"])),
        ("GPU", lambda c: prepare(c).update(deploy=agent(c)["deploy"])),
        ("depends_on", lambda c: c["services"][rel.ENGINE].pop("depends_on")),
    ],
)
def test_the_operator_lint_refuses(needle: str, mutate: Any) -> None:
    compose = good()
    mutate(compose)

    with pytest.raises(rel.ReleaseError, match=needle):
        rel.lint_operator_compose(compose)


@pytest.mark.parametrize("image", ["trishool-agent:dev", "trishool-agent"])
def test_rendering_refuses_tag_only_images(image: str) -> None:
    with pytest.raises(rel.ReleaseError, match="digest"):
        rel.render_operator(operator_values(AGENT_IMAGE=image))


def test_rendering_refuses_confidential_because_it_would_switch_training_off() -> None:
    # A confidential agent never declares training, so the training service the operator
    # compose always carries would sit unusable with no error (TS7 dev run, F5).
    with pytest.raises(rel.ReleaseError, match=r"CONFIDENTIAL.*training"):
        rel.build_operator_compose(operator_values(CONFIDENTIAL=True))


def test_rendering_refuses_without_a_miner_key_file() -> None:
    with pytest.raises(rel.ReleaseError, match="MINER_KEY_FILE"):
        rel.render_operator(values())


@pytest.mark.parametrize(
    "over",
    [
        {"DEV_MINER_KEY": "trmk_FAKE_TEST_KEY_0123456789"},
        {"RESTART_AFTER_S": "5"},
        {"GPU": False},
    ],
)
def test_rendering_refuses_dev_only_options(over: dict[str, Any]) -> None:
    with pytest.raises(rel.ReleaseError):
        rel.render_operator(operator_values(**over))


# ---- what it renders ----------------------------------------------------------------------------


def test_the_operator_compose_lints_and_pins_both_images_by_digest() -> None:
    compose = good()

    rel.lint_operator_compose(compose)
    assert agent(compose)["image"] == D_AGENT
    assert compose["services"][rel.ENGINE]["image"] == D_ENGINE
    assert env(compose)["TRISHOOL_AGENT_IMAGE_DIGEST"] == "sha256:" + "a" * 64
    assert env(compose)["TRISHOOL_ENGINE_IMAGE_DIGEST"] == "sha256:" + "b" * 64
    assert env(compose)["TRISHOOL_TEE_MODE"] == "operator"


def test_the_miner_key_is_a_secret_file_never_an_env_value() -> None:
    compose = good()

    assert "TRISHOOL_MINER_KEY" not in env(compose)
    assert env(compose)["TRISHOOL_MINER_KEY_FILE"] == "/run/secrets/miner_key"
    assert agent(compose)["secrets"] == ["miner_key"]
    assert compose["secrets"] == {"miner_key": {"file": KEY_FILE}}
    assert "secrets" not in compose["services"][rel.ENGINE]


def test_no_dstack_socket_and_the_box_key_stays_on_the_data_volume() -> None:
    text = rel.render_operator(operator_values())

    assert rel.DSTACK_SOCKET not in text
    assert agent(good())["volumes"][0] == f"{rel.DATA_VOLUME}:/data"
    assert agent(good())["volumes"][1:] == rel.AGENT_TRAINING_VOLUMES
    assert env(good())["TRISHOOL_DATA_DIR"] == "/data"


def test_the_engine_differs_from_the_sealed_one_only_by_hardening() -> None:
    sealed = copy.deepcopy(rel.build_compose(values())["services"][rel.ENGINE])
    engine = copy.deepcopy(good()["services"][rel.ENGINE])
    for key in ("cap_add", "devices"):  # the kernel-log grant needs root; XIDs come from NVML
        sealed.pop(key)
    for key in ("read_only", "cap_drop", "security_opt", "tmpfs", "user", "depends_on"):
        sealed.pop(key, None)
        engine.pop(key)
    engine["environment"].pop("HOME")

    assert engine == sealed
    assert good()["networks"] == {
        **rel.build_compose(values())["networks"],
        **rel.LAUNCHER_NETWORKS,
    }


@pytest.mark.parametrize(
    "service", [rel.AGENT, rel.ENGINE, rel.PREPARE, rel.LAUNCHER, rel.TRAINING]
)
def test_every_operator_service_is_hardened(service: str) -> None:
    assert hardening.violations(service, good()["services"][service]) == []


def test_the_engine_runs_as_the_box_user_with_a_writable_home_in_memory() -> None:
    engine = good()["services"][rel.ENGINE]

    assert engine["user"] == "10001:10001"
    assert engine["environment"]["HOME"] == rel.ENGINE_HOME
    assert engine["tmpfs"] == [
        "/tmp:mode=1777",  # noqa: S108
        f"{rel.ENGINE_HOME}:uid=10001,gid=10001,mode=0700",
        f"{rel.ENGINE_RUN_DIR}:uid=10001,gid=10001,mode=0700",
    ]


def test_the_agent_can_write_tmp_after_a_restart() -> None:
    """Docker 29 brings a tmpfs with no options back as root 755 after a container restart."""
    assert agent(good())["tmpfs"] == ["/tmp:mode=1777"]  # noqa: S108


def test_a_cpu_box_keeps_an_executable_tmp_with_its_mode() -> None:
    engine = rel.build_operator_compose(operator_values(GPU=False))["services"][rel.ENGINE]

    assert engine["tmpfs"][0] == "/tmp:exec,mode=1777"  # noqa: S108


def test_a_clean_host_gets_the_models_folder_before_the_engine_is_created() -> None:
    """The engine's read-only /weights is the data volume's `models` subpath, which Docker refuses
    while that folder does not exist. A one-shot step in the agent image (its /data is owned by
    the box user, so a fresh volume takes that owner) makes it first; no host step."""
    compose = good()
    step = prepare(compose)

    assert step["image"] == agent(compose)["image"]
    assert step["entrypoint"] == ["mkdir", "-p", "/data/models"]
    assert step["volumes"] == [f"{rel.DATA_VOLUME}:/data"]
    assert "restart" not in step
    assert compose["services"][rel.ENGINE]["depends_on"] == {
        rel.PREPARE: {"condition": "service_completed_successfully"}
    }


def test_the_render_asks_for_no_host_step_on_a_clean_host() -> None:
    header = rel.render_operator(operator_values()).split('"name"')[0]

    assert "docker volume create" not in header
    assert "mkdir" not in header


def test_the_render_asks_for_no_host_install_of_the_profile() -> None:
    header = rel.render_operator(operator_values()).split('"name"')[0]

    assert "/etc/trishool" not in header
    assert f"{hardening.SECCOMP_FILE_NAME} next to this file" in header


def test_the_engine_can_write_its_engine_file_under_a_read_only_root() -> None:
    engine = good()["services"][rel.ENGINE]
    run_dir = str(Path(supervisor.ENGINE_FILE).parent)

    assert any(mount.split(":")[0] == run_dir for mount in engine["tmpfs"])


def test_the_operator_render_is_deterministic_and_names_the_project() -> None:
    first = rel.render_operator(operator_values())

    assert rel.render_operator(operator_values()) == first
    assert first.startswith("# Operator-attested Trishool box")
    assert '"name": "trishool-box"' in first


def test_the_cli_writes_the_operator_compose(tmp_path: Path) -> None:
    source = tmp_path / "values.json"
    source.write_text(json.dumps(operator_values()))

    code = rel.main(["render-operator", "--values", str(source), "--out", str(tmp_path / "out")])

    assert code == 0
    assert (tmp_path / "out" / "docker-compose.yml").read_text() == rel.render_operator(
        operator_values()
    )
    assert (tmp_path / "out" / hardening.SECCOMP_FILE_NAME).read_text() == (
        ROOT / "image" / "seccomp" / hardening.SECCOMP_FILE_NAME
    ).read_text()


def test_the_dstack_compose_bytes_are_unchanged() -> None:
    text = rel.render(values())

    assert hashlib.sha256(text.encode()).hexdigest() == CURRENT_COMPOSE_SHA256
    assert rel.build_release(values(), release_day=PINNED_DAY)["compose_hash"] == (
        CURRENT_APP_COMPOSE_HASH
    )


def test_the_sealed_lint_still_refuses_an_operator_compose() -> None:
    compose = copy.deepcopy(good())

    with pytest.raises(rel.ReleaseError, match="dstack socket"):
        rel.lint_compose(compose)


def test_the_committed_operator_template_is_in_sync() -> None:
    template = ROOT / "image" / "compose" / "docker-compose.operator.template.yml"

    assert template.read_text() == rel.render_operator_template()


@pytest.mark.parametrize("key", ["AGENT_IMAGE", "ENGINE_IMAGE"])
def test_a_tag_only_image_names_the_value_and_offers_no_dev_flag(key: str) -> None:
    # render-operator has no --allow-tags: the message must not point at one.
    with pytest.raises(rel.ReleaseError) as refused:
        rel.render_operator(operator_values(**{key: "trishool-agent:dev"}))

    assert key in str(refused.value) and "--allow-tags" not in str(refused.value)


@pytest.mark.parametrize("cmd", ["render", "render-operator"])
def test_the_cli_refuses_values_that_are_not_an_object(
    tmp_path: Path, cmd: str, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "values.json"
    source.write_text("[]")

    code = rel.main([cmd, "--values", str(source), "--out", str(tmp_path / "out")])

    assert code == 1
    assert "must be a JSON object" in capsys.readouterr().err


def test_the_render_operator_help_says_confidential_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        rel.main(["render-operator", "--help"])

    out = " ".join(capsys.readouterr().out.split())
    assert "CONFIDENTIAL=true is refused here" in out


def test_an_operator_box_refuses_the_engine_drill() -> None:
    with pytest.raises(rel.ReleaseError, match="ENGINE_DRILL is dev only"):
        rel.build_operator_compose(operator_values(ENGINE_DRILL="kill9_after_s=60"))
