"""The sealed (dstack TEE) box compose with the launcher and an idle training container (TEE
training, 15 Dec). The launcher alone holds the Docker socket, the agent alone the dstack socket;
training runs its pinned image as the training user on its own internal network. The sealed
compose has no seccomp file beside it (dstack writes only the compose), so its services keep
Docker's default profile and the other hardening rules."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from trishool_miner.bootstrap import hardening
from trishool_miner.protocol import signing

from .test_release import D_TRAINING, ORDER_KEY, good_compose, rel, values


def services(compose: dict[str, Any]) -> dict[str, Any]:
    return compose["services"]  # type: ignore[no-any-return]


def launcher(compose: dict[str, Any]) -> dict[str, Any]:
    return services(compose)[rel.LAUNCHER]  # type: ignore[no-any-return]


def training(compose: dict[str, Any]) -> dict[str, Any]:
    return services(compose)[rel.TRAINING]  # type: ignore[no-any-return]


def agent(compose: dict[str, Any]) -> dict[str, Any]:
    return services(compose)[rel.AGENT]  # type: ignore[no-any-return]


@pytest.mark.parametrize("confidential", [False, True])
def test_the_sealed_box_has_agent_engine_launcher_and_training_and_lints_clean(
    confidential: bool,
) -> None:
    ssh = [] if confidential else ["ssh-ed25519 AAAA ca1"]
    compose = rel.build_compose(values(CONFIDENTIAL=confidential, SSH_CA_PUBKEYS=ssh))

    rel.lint_compose(compose)

    assert sorted(services(compose)) == sorted(
        [rel.AGENT, rel.ENGINE, rel.LAUNCHER, rel.TRAINING, rel.DATA_INIT]
    )


def test_the_launcher_runs_the_agent_image_with_the_order_key_and_the_measured_engine() -> None:
    compose = good_compose()

    service = launcher(compose)

    assert service["image"] == agent(compose)["image"]
    assert service["entrypoint"] == ["python", "-m", "trishool_miner.launcher"]
    assert service["user"] == "0:0"
    # No project name: on dstack the launcher reads it from its own container's compose label.
    assert service["environment"] == {"TRISHOOL_LAUNCHER_ORDER_PUBKEY": ORDER_KEY}
    assert service["volumes"] == [f"{hardening.DOCKER_SOCKET}:{hardening.DOCKER_SOCKET}"]
    assert service["networks"] == [hardening.LAUNCHER_NET]
    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in service["security_opt"]


def test_the_agent_reaches_the_launcher_and_the_training_sshd() -> None:
    compose = good_compose()

    service = agent(compose)

    assert service["environment"]["TRISHOOL_LAUNCHER_URL"] == "http://launcher:8080"
    assert service["environment"]["TRISHOOL_TRAINING_SSHD"] == "training:2222"
    assert sorted(service["networks"]) == sorted(
        ["egress", "box", hardening.LAUNCHER_NET, rel.TRAINING_NET]
    )
    assert service["volumes"][-2:] == rel.AGENT_TRAINING_VOLUMES


def test_training_is_idle_pinned_isolated_and_hardened() -> None:
    compose = good_compose()

    service = training(compose)

    assert service["image"] == D_TRAINING
    assert service["user"] == "20001:20001"
    assert service["init"] is True
    assert service["restart"] == "always"
    assert "entrypoint" not in service and "command" not in service
    assert service["volumes"] == rel.TRAINING_VOLUMES
    assert service["networks"] == [rel.TRAINING_NET, rel.TRAINING_EGRESS_NET]
    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert service["security_opt"] == ["no-new-privileges:true"]
    assert service["ulimits"] == {"core": 0}
    assert compose["networks"][rel.TRAINING_NET]["internal"] is True
    assert compose["networks"][rel.TRAINING_EGRESS_NET] == {"driver": "bridge"}
    assert compose["networks"][hardening.LAUNCHER_NET]["internal"] is True
    for name, want in rel.TRAINING_MEMORY_VOLUMES.items():
        assert compose["volumes"][name] == want
    assert compose["volumes"][rel.SCRATCH_VOLUME] == {}


def test_training_gets_the_gpus_on_a_gpu_box_and_none_on_a_cpu_box() -> None:
    gpu = training(rel.build_compose(values()))
    cpu = training(rel.build_compose(values(GPU=False), allow_tags=True))

    assert rel._devices(gpu)[0]["capabilities"] == ["gpu", "compute", "utility"]
    assert "deploy" not in cpu


def test_the_training_image_must_be_pinned_by_digest_in_a_release() -> None:
    with pytest.raises(rel.ReleaseError, match="TRAINING_IMAGE"):
        rel.render(values(TRAINING_IMAGE="trishool-training:dev"))
    rel.render(
        values(AGENT_IMAGE="a:dev", ENGINE_IMAGE="e:dev", TRAINING_IMAGE="t:dev"), allow_tags=True
    )


@pytest.mark.parametrize(
    "key", ["", "not-a-key", f"{ORDER_KEY},", f"{ORDER_KEY},{ORDER_KEY}", f"{ORDER_KEY},bad"]
)
def test_every_order_key_must_be_a_distinct_ed25519_public_key(key: str) -> None:
    with pytest.raises(rel.ReleaseError, match="LAUNCHER_ORDER_PUBKEY"):
        rel.build_compose(values(LAUNCHER_ORDER_PUBKEY=key))


def test_a_confidential_release_still_has_no_ssh_ca_key() -> None:
    with pytest.raises(rel.ReleaseError, match="SSH CA"):
        rel.render(values(CONFIDENTIAL=True))


def _mutations() -> list[tuple[str, Any]]:
    return [
        ("must have the launcher and training", lambda c: services(c).pop(rel.LAUNCHER)),
        ("must have the launcher and training", lambda c: services(c).pop(rel.TRAINING)),
        ("exactly", lambda c: services(c).__setitem__("sshd", copy.deepcopy(training(c)))),
        (
            "only the launcher may mount the Docker socket",
            lambda c: agent(c)["volumes"].append("/var/run/docker.sock:/var/run/docker.sock"),
        ),
        (
            "only the launcher may mount the Docker socket",
            lambda c: training(c)["volumes"].append("/var/run/docker.sock:/var/run/docker.sock"),
        ),
        (
            "dstack socket must be mounted into trishool-agent only",
            lambda c: launcher(c)["volumes"].append("/var/run/dstack.sock:/var/run/dstack.sock"),
        ),
        (
            "dstack socket must be mounted into trishool-agent only",
            lambda c: training(c)["volumes"].append("/var/run/dstack.sock:/var/run/dstack.sock"),
        ),
        ("launcher: privileged", lambda c: launcher(c).update(privileged=True)),
        ("launcher: forbidden key 'pid'", lambda c: launcher(c).update(pid="host")),
        ("launcher: must be on launcher_net only", lambda c: launcher(c)["networks"].append("box")),
        ("launcher: must use the agent image", lambda c: launcher(c).update(image=D_TRAINING)),
        ("launcher: entrypoint", lambda c: launcher(c).update(entrypoint=["sh"])),
        ("launcher: user", lambda c: launcher(c).update(user="10001:10001")),
        (
            "launcher: environment",
            lambda c: launcher(c)["environment"].update(TRISHOOL_LAUNCHER_PROJECT="x"),
        ),
        ("launcher: must have a read-only root", lambda c: launcher(c).pop("read_only")),
        ("launcher: must drop every capability", lambda c: launcher(c).pop("cap_drop")),
        ("launcher: key 'cap_add'", lambda c: launcher(c).update(cap_add=["SYS_ADMIN"])),
        (
            "launcher: must keep Docker's default seccomp",
            lambda c: launcher(c)["security_opt"].append("seccomp=unconfined"),
        ),
        (
            "training: must keep Docker's default seccomp",
            lambda c: training(c)["security_opt"].append("seccomp=unconfined"),
        ),
        ("training: networks", lambda c: training(c)["networks"].append("box")),
        ("training: networks", lambda c: training(c)["networks"].append("egress")),
        ("training: networks", lambda c: training(c)["networks"].remove(rel.TRAINING_EGRESS_NET)),
        ("training: key 'ports'", lambda c: training(c).update(ports=["2222:2222"])),
        (
            "exactly one network with a way out",
            lambda c: c["networks"][rel.TRAINING_NET].pop("internal"),
        ),
        (
            "exactly one network with a way out",
            lambda c: c["networks"][rel.TRAINING_EGRESS_NET].update(internal=True),
        ),
        (
            "network 'training_egress' is the training container's alone",
            lambda c: agent(c)["networks"].append(rel.TRAINING_EGRESS_NET),
        ),
        (
            "network 'training_egress' is the training container's alone",
            lambda c: services(c)[rel.ENGINE]["networks"].append(rel.TRAINING_EGRESS_NET),
        ),
        (
            "network 'training_egress' is the training container's alone",
            lambda c: launcher(c)["networks"].append(rel.TRAINING_EGRESS_NET),
        ),
        ("training: volumes", lambda c: training(c)["volumes"].append("trishool-data:/data")),
        ("training: key 'entrypoint'", lambda c: training(c).update(entrypoint=["sh"])),
        ("training: key 'devices'", lambda c: training(c).update(devices=["/dev/kmsg"])),
        ("training: key 'cap_add'", lambda c: training(c).update(cap_add=["SYS_ADMIN"])),
        ("training: image", lambda c: training(c).update(image="x/y:latest")),
        ("training: user", lambda c: training(c).update(user="0:0")),
        ("training: init", lambda c: training(c).pop("init")),
        ("training: must have a read-only root", lambda c: training(c).pop("read_only")),
        (
            "training: must set no-new-privileges",
            lambda c: training(c).update(security_opt=[]),
        ),
        ("training: core dumps", lambda c: training(c).pop("ulimits")),
        ("training: key 'privileged'", lambda c: training(c).update(privileged=True)),
        (
            "network 'training_net' must be internal",
            lambda c: c["networks"][rel.TRAINING_NET].pop("internal"),
        ),
        (
            "network 'launcher_net' must be internal",
            lambda c: c["networks"][hardening.LAUNCHER_NET].pop("internal"),
        ),
        (
            "launcher_net",
            lambda c: services(c)[rel.ENGINE]["networks"].append(hardening.LAUNCHER_NET),
        ),
        (
            "top-level volume training-access",
            lambda c: c["volumes"].__setitem__(rel.ACCESS_VOLUME, {}),
        ),
        (
            "TRISHOOL_TRAINING_SSHD",
            lambda c: agent(c)["environment"].update(TRISHOOL_TRAINING_SSHD="training:22"),
        ),
        (
            "TRISHOOL_LAUNCHER_URL",
            lambda c: agent(c)["environment"].update(TRISHOOL_LAUNCHER_URL="http://x:1"),
        ),
        ("training volumes", lambda c: agent(c)["volumes"].pop()),
    ]


@pytest.mark.parametrize(("needle", "mutate"), _mutations())
def test_the_sealed_lint_refuses(needle: str, mutate: Any) -> None:
    compose = copy.deepcopy(good_compose())
    mutate(compose)

    with pytest.raises(rel.ReleaseError, match=needle):
        rel.lint_compose(compose)


def test_the_ssh_rule_is_relaxed_for_the_training_service_only() -> None:
    compose = good_compose()
    training(compose)["image"] = "registry.example/trishool-training-sshd@sha256:" + "d" * 64

    rel.lint_compose(compose)

    agent(compose)["image"] = "registry.example/openssh@sha256:" + "e" * 64
    with pytest.raises(rel.ReleaseError, match="'ssh'"):
        rel.lint_compose(compose)


def test_the_sealed_compose_pins_every_admin_order_key() -> None:
    second = signing.public_key_text(signing.private_key_from_bytes(bytes(range(1, 33))))

    compose = rel.build_compose(values(LAUNCHER_ORDER_PUBKEY=f"{ORDER_KEY} , {second}"))

    environment = compose["services"]["launcher"]["environment"]
    assert environment == {"TRISHOOL_LAUNCHER_ORDER_PUBKEY": f"{ORDER_KEY},{second}"}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c["networks"][rel.TRAINING_NET].pop("internal"),
        lambda c: agent(c)["networks"].append(rel.TRAINING_EGRESS_NET),
    ],
)
def test_a_training_network_with_a_wrong_way_out_is_refused_as_training_network_open(
    mutate: Any,
) -> None:
    compose = copy.deepcopy(good_compose())
    mutate(compose)

    with pytest.raises(rel.ReleaseError, match="training_network_open"):
        rel.lint_compose(compose)
