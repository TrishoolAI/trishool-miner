"""The operator-attested (non-TEE) box compose with the launcher and the training container
(v1 box, D24: agent, launcher, engine, training, one compose, one command). The launcher runs the
agent image, alone holds the Docker socket and shares launcher_net with the agent only; training
is idle, on its own internal network, with only its scratch volume."""

from __future__ import annotations

from typing import Any

import pytest

from trishool_miner.bootstrap import hardening
from trishool_miner.protocol import signing

from .test_release import D_AGENT, D_ENGINE, rel
from .test_release_operator import good, operator_values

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


def test_training_is_idle_isolated_and_hardened() -> None:
    compose = good()

    service = training(compose)

    assert service["image"].endswith(D_ENGINE)
    assert service["entrypoint"] == ["sleep", "infinity"]
    assert service["volumes"] == [f"{rel.SCRATCH_VOLUME}:/scratch"]
    assert service["networks"] == [rel.TRAINING_NET]
    assert compose["networks"][rel.TRAINING_NET]["internal"] is True
    assert rel.SCRATCH_VOLUME in compose["volumes"]
    assert hardening.violations(rel.TRAINING, service) == []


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
        ("training: entrypoint", lambda c: training(c).update(entrypoint=["sh"])),
        ("training: image", lambda c: training(c).update(image="x/y@sha256:" + "f" * 64)),
        ("internal", lambda c: c["networks"][rel.TRAINING_NET].pop("internal")),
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
