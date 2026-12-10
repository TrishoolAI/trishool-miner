"""Training service on an operator-attested box (design §4a, P1 by construction): its own container,
uid 20001, read-only root, no capabilities, no-new-privileges, no data volume, no secrets, no
environment, its own networks; only the GPUs and an in-memory /scratch. Every way of weakening it
is refused by the lint. A box without TRAINING_IMAGE renders exactly as before; a TEE box never
gets it."""

from __future__ import annotations

from typing import Any

import pytest

from .test_release import ROOT, rel
from .test_release_operator import operator_values

D_TRAINING = "sha256:" + "d" * 64
TRAINING_IMAGE = f"registry.example/trishool-training@{D_TRAINING}"


def with_training(**over: Any) -> dict[str, Any]:
    return rel.build_operator_compose(  # type: ignore[no-any-return]
        operator_values(TRAINING_IMAGE=TRAINING_IMAGE, **over)
    )


def training(compose: dict[str, Any]) -> dict[str, Any]:
    return compose["services"][rel.TRAINING]  # type: ignore[no-any-return]


def agent(compose: dict[str, Any]) -> dict[str, Any]:
    return compose["services"][rel.AGENT]  # type: ignore[no-any-return]


def test_the_training_service_has_exactly_the_separated_shape() -> None:
    compose = with_training()

    assert training(compose) == {
        "image": TRAINING_IMAGE,
        "restart": "always",
        "user": "20001:20001",
        "read_only": True,
        "tmpfs": ["/scratch:uid=20001,gid=20001,mode=0700,size=64g"],
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
        "networks": ["training-ctl", "training-egress"],
        "shm_size": "16gb",
        "logging": {"driver": "json-file", "options": {"max-size": "10m", "max-file": "2"}},
        "deploy": {
            "resources": {
                "reservations": {
                    "devices": [
                        {
                            "driver": "nvidia",
                            "count": "all",
                            "capabilities": ["gpu", "compute", "utility"],
                        }
                    ]
                }
            }
        },
    }
    rel.lint_operator_compose(compose)


def test_only_the_agent_joins_the_internal_training_network() -> None:
    compose = with_training()

    assert compose["networks"]["training-ctl"] == {"driver": "bridge", "internal": True}
    assert compose["networks"]["training-egress"] == {"driver": "bridge"}
    assert sorted(agent(compose)["networks"]) == ["box", "egress", "training-ctl"]
    assert compose["services"][rel.ENGINE]["networks"] == ["box"]
    assert agent(compose)["environment"]["TRISHOOL_TRAINING_RELAY"] == "training:7022"


def test_the_scratch_size_is_a_value() -> None:
    compose = with_training(TRAINING_SCRATCH_SIZE="200g")

    assert training(compose)["tmpfs"] == ["/scratch:uid=20001,gid=20001,mode=0700,size=200g"]


@pytest.mark.parametrize("size", ["", "64", "1t;rm", "64g,uid=0"])
def test_a_bad_scratch_size_is_refused(size: str) -> None:
    with pytest.raises(rel.ReleaseError, match="TRAINING_SCRATCH_SIZE"):
        with_training(TRAINING_SCRATCH_SIZE=size)


def test_a_box_without_a_training_image_renders_as_before() -> None:
    compose = rel.build_operator_compose(operator_values())

    assert rel.TRAINING not in compose["services"]
    assert set(compose["networks"]) == {"egress", "box"}
    assert "TRISHOOL_TRAINING_RELAY" not in agent(compose)["environment"]


def test_a_tag_only_training_image_is_refused() -> None:
    with pytest.raises(rel.ReleaseError, match="TRAINING_IMAGE"):
        rel.build_operator_compose(operator_values(TRAINING_IMAGE="trishool-training:dev"))


@pytest.mark.parametrize(
    ("needle", "mutate"),
    [
        ("training: data volume", lambda c: training(c).update(volumes=["trishool-data:/data"])),
        ("training: data volume", lambda c: training(c).update(volumes=["trishool-data:/x:ro"])),
        ("docker socket", lambda c: training(c).update(volumes=["/var/run/docker.sock:/s"])),
        ("training: volumes", lambda c: training(c).update(volumes=["/:/host"])),
        ("training: user", lambda c: training(c).update(user="0:0")),
        ("training: user", lambda c: training(c).update(user="10001:10001")),
        ("training: user", lambda c: training(c).pop("user")),
        ("training: read_only", lambda c: training(c).update(read_only=False)),
        ("training: cap_drop", lambda c: training(c).pop("cap_drop")),
        ("training: security_opt", lambda c: training(c).update(security_opt=[])),
        ("training: tmpfs", lambda c: training(c).update(tmpfs=["/tmp", "/scratch"])),  # noqa: S108
        ("training: environment", lambda c: training(c).update(environment={"A": "1"})),
        ("training: secrets", lambda c: training(c).update(secrets=["miner_key"])),
        ("training: networks", lambda c: training(c).update(networks=["box", "training-ctl"])),
        ("training: networks", lambda c: training(c).update(networks=["egress", "training-ctl"])),
        ("training-ctl must be internal", lambda c: c["networks"]["training-ctl"].pop("internal")),
        (
            "engine must be on network 'box' only",
            lambda c: c["services"][rel.ENGINE].update(networks=["box", "training-ctl"]),
        ),
        (f"{rel.AGENT} must be on networks", lambda c: agent(c).update(networks=["box", "egress"])),
        ("forbidden key 'privileged'", lambda c: training(c).update(privileged=True)),
        ("forbidden key 'pid'", lambda c: training(c).update(pid="host")),
        ("forbidden key 'ports'", lambda c: training(c).update(ports=["7022:7022"])),
        ("forbidden key 'cap_add'", lambda c: training(c).update(cap_add=["SYS_ADMIN"])),
        ("forbidden key 'devices'", lambda c: training(c).update(devices=["/dev/kmsg"])),
        ("not referenced by digest", lambda c: training(c).update(image="training:dev")),
    ],
)
def test_the_lint_refuses_every_weakened_training_service(needle: str, mutate: Any) -> None:
    compose = with_training()
    mutate(compose)

    with pytest.raises(rel.ReleaseError, match=needle):
        rel.lint_operator_compose(compose)


def test_the_sealed_lint_refuses_a_training_service() -> None:
    compose = with_training()

    with pytest.raises(rel.ReleaseError, match="services must be exactly"):
        rel.lint_compose(compose)


def test_the_committed_training_template_is_in_sync() -> None:
    path = ROOT / "image" / "compose" / "docker-compose.operator-training.template.yml"

    assert path.read_text() == rel.render_operator_template(training=True)


def test_a_training_render_tells_the_operator_to_install_the_reboot_helper() -> None:
    """Every job ends in a reboot (P4); the agent can only ask for it, a root helper does it."""
    text = rel.render_operator(operator_values(TRAINING_IMAGE=TRAINING_IMAGE, NAME="box7"))

    assert "reboot helper" in text
    assert rel.operator_reboot_helper("box7") in text
    assert "box7_trishool-data" in rel.operator_reboot_helper("box7")
    assert ".trishool/reboot-request" in rel.operator_reboot_helper("box7")


def test_a_render_without_training_is_unchanged() -> None:
    assert "reboot helper" not in rel.render_operator(operator_values())
