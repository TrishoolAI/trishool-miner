"""The operator-attested (non-TEE) box compose with the launcher and the training container
(v1 box, D24: agent, launcher, engine, training, one compose, one command). The launcher runs the
agent image, alone holds the Docker socket and shares launcher_net with the agent only; training
is idle, on its own internal network, with only its scratch volume."""

from __future__ import annotations

from typing import Any

import pytest

from trishool_miner.bootstrap import hardening
from trishool_miner.protocol import signing

from .test_release import D_AGENT, rel
from .test_release_operator import D_TRAINING, good, operator_values

ORDER_KEY = signing.public_key_text(signing.private_key_from_bytes(bytes(range(32))))


def services(compose: dict[str, Any]) -> dict[str, Any]:
    return compose["services"]  # type: ignore[no-any-return]


def launcher(compose: dict[str, Any]) -> dict[str, Any]:
    return services(compose)[rel.LAUNCHER]  # type: ignore[no-any-return]


def training(compose: dict[str, Any]) -> dict[str, Any]:
    return services(compose)[rel.TRAINING]  # type: ignore[no-any-return]


def test_the_box_has_five_services_and_lints_clean() -> None:
    compose = good()

    rel.lint_operator_compose(compose)

    assert sorted(services(compose)) == sorted(
        [rel.AGENT, rel.ENGINE, rel.PREPARE, rel.LAUNCHER, rel.TRAINING]
    )
    assert hardening.launcher_violations(compose) == []


def test_the_launcher_runs_the_agent_image_with_the_order_key_and_project() -> None:
    compose = good()

    service = launcher(compose)

    assert service["image"] == services(compose)[rel.AGENT]["image"]
    assert service["entrypoint"] == ["python", "-m", "trishool_miner.launcher"]
    assert service["user"] == "0:0"
    assert service["environment"] == {
        "TRISHOOL_LAUNCHER_ORDER_PUBKEY": ORDER_KEY,
        "TRISHOOL_LAUNCHER_PROJECT": compose["name"],
    }
    assert service["volumes"] == [f"{hardening.DOCKER_SOCKET}:{hardening.DOCKER_SOCKET}"]
    assert service["networks"] == [hardening.LAUNCHER_NET]


def test_the_agent_reaches_the_launcher() -> None:
    compose = good()

    agent = services(compose)[rel.AGENT]

    assert agent["environment"]["TRISHOOL_LAUNCHER_URL"] == "http://launcher:8080"
    assert hardening.LAUNCHER_NET in agent["networks"]


def test_training_runs_its_own_image_as_the_training_user_isolated_and_hardened() -> None:
    compose = good()

    service = training(compose)

    assert service["image"] == D_TRAINING
    assert service["user"] == "20001:20001"
    assert service["init"] is True
    assert "entrypoint" not in service  # the image's own: OpenSSH once the job's files are in
    assert service["volumes"] == [
        f"{rel.SCRATCH_VOLUME}:/scratch",
        f"{rel.ACCESS_VOLUME}:/run/trishool-training:ro",
        f"{rel.SSHD_LOG_VOLUME}:/run/trishool-training-log",
    ]
    assert service["networks"] == [rel.TRAINING_NET, rel.TRAINING_EGRESS_NET]
    assert compose["networks"][rel.TRAINING_NET]["internal"] is True
    assert compose["networks"][rel.TRAINING_EGRESS_NET] == {"driver": "bridge"}
    assert "ports" not in service
    assert rel.SCRATCH_VOLUME in compose["volumes"]
    assert hardening.violations(rel.TRAINING, service) == []


def test_the_agent_reaches_the_training_sshd_and_owns_its_files() -> None:
    compose = good()

    agent = services(compose)[rel.AGENT]

    assert agent["environment"]["TRISHOOL_TRAINING_SSHD"] == "training:2222"
    assert rel.TRAINING_NET in agent["networks"]
    assert f"{rel.ACCESS_VOLUME}:/run/trishool-training" in agent["volumes"]
    assert f"{rel.SSHD_LOG_VOLUME}:/run/trishool-training-log:ro" in agent["volumes"]


def test_the_sshd_files_live_in_memory_owned_by_their_writer() -> None:
    volumes = good()["volumes"]

    access, log = volumes[rel.ACCESS_VOLUME], volumes[rel.SSHD_LOG_VOLUME]

    assert access["driver_opts"]["type"] == "tmpfs"
    assert "uid=10001" in access["driver_opts"]["o"]
    assert log["driver_opts"]["type"] == "tmpfs"
    assert "uid=20001" in log["driver_opts"]["o"]


def test_the_training_image_must_be_pinned_by_digest() -> None:
    with pytest.raises(rel.ReleaseError, match="TRAINING_IMAGE"):
        rel.build_operator_compose(operator_values(TRAINING_IMAGE="trishool-training:dev"))


def test_the_order_key_is_required() -> None:
    with pytest.raises(rel.ReleaseError, match="LAUNCHER_ORDER_PUBKEY"):
        rel.build_operator_compose(operator_values(LAUNCHER_ORDER_PUBKEY=""))


def test_the_order_key_must_be_an_ed25519_public_key() -> None:
    with pytest.raises(rel.ReleaseError, match="LAUNCHER_ORDER_PUBKEY"):
        rel.build_operator_compose(operator_values(LAUNCHER_ORDER_PUBKEY="not-a-key"))


@pytest.mark.parametrize(
    ("needle", "mutate"),
    [
        ("training: networks", lambda c: training(c)["networks"].append("box")),
        ("training: volumes", lambda c: training(c)["volumes"].append("trishool-data:/data")),
        ("training: key 'entrypoint'", lambda c: training(c).update(entrypoint=["sh"])),
        ("training: image", lambda c: training(c).update(image="x/y:latest")),
        ("training: user", lambda c: training(c).update(user="0:0")),
        ("training: init", lambda c: training(c).pop("init")),
        (
            "training: volumes",
            lambda c: training(c)["volumes"].__setitem__(
                1, "training-access:/run/trishool-training"
            ),
        ),
        ("internal", lambda c: c["networks"][rel.TRAINING_NET].pop("internal")),
        ("training: key 'ports'", lambda c: training(c).update(ports=["2222:2222"])),
        ("training: networks", lambda c: training(c)["networks"].remove(rel.TRAINING_EGRESS_NET)),
        (
            "exactly one network with a way out",
            lambda c: c["networks"][rel.TRAINING_EGRESS_NET].update(internal=True),
        ),
        (
            "network 'training_egress' is the training container's alone",
            lambda c: services(c)[rel.AGENT]["networks"].append(rel.TRAINING_EGRESS_NET),
        ),
        (
            "network 'training_egress' is the training container's alone",
            lambda c: services(c)[rel.ENGINE]["networks"].append(rel.TRAINING_EGRESS_NET),
        ),
        (
            "launcher: must use the agent image",
            lambda c: launcher(c).update(image="x/y@sha256:" + "f" * 64),
        ),
        ("launcher: entrypoint", lambda c: launcher(c).update(entrypoint=["sh"])),
        ("launcher: environment", lambda c: launcher(c)["environment"].update(X="1")),
        ("launcher: user", lambda c: launcher(c).update(user="10001")),
        (
            "only the launcher",
            lambda c: training(c)["volumes"].append("/var/run/docker.sock:/var/run/docker.sock"),
        ),
        ("launcher_net is shared only", lambda c: training(c)["networks"].append("launcher_net")),
        (
            "TRISHOOL_LAUNCHER_URL",
            lambda c: services(c)[rel.AGENT]["environment"].pop("TRISHOOL_LAUNCHER_URL"),
        ),
    ],
)
def test_the_lint_refuses(needle: str, mutate: Any) -> None:
    compose = good()
    mutate(compose)

    with pytest.raises(rel.ReleaseError, match=needle):
        rel.lint_operator_compose(compose)


def test_the_agent_image_digest_still_pins_the_launcher() -> None:
    assert launcher(good())["image"].endswith(D_AGENT)


SECOND_KEY = signing.public_key_text(signing.private_key_from_bytes(bytes(range(1, 33))))


def test_the_compose_pins_every_admin_order_key() -> None:
    compose = rel.build_operator_compose(
        operator_values(LAUNCHER_ORDER_PUBKEY=f"{ORDER_KEY}, {SECOND_KEY}")
    )

    assert launcher(compose)["environment"]["TRISHOOL_LAUNCHER_ORDER_PUBKEY"] == (
        f"{ORDER_KEY},{SECOND_KEY}"
    )


@pytest.mark.parametrize(
    "keys", [f"{ORDER_KEY},", f"{ORDER_KEY},{ORDER_KEY}", f"{ORDER_KEY},not-a-key"]
)
def test_every_listed_order_key_must_be_a_distinct_ed25519_key(keys: str) -> None:
    with pytest.raises(rel.ReleaseError, match="LAUNCHER_ORDER_PUBKEY"):
        rel.build_operator_compose(operator_values(LAUNCHER_ORDER_PUBKEY=keys))
