"""Container hardening for non-TEE boxes (TS6): the strict seccomp profile is Docker's default with
capability-only rules and the cross-process memory calls taken out; a hardened service is
read-only, drops every capability, cannot gain privileges and runs under that profile; the check
names every missing piece, so a new service (the training container) cannot skip one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.bootstrap import hardening

ROOT = Path(__file__).resolve().parents[3]
SECCOMP_DIR = ROOT / "image" / "seccomp"


def docker_default() -> dict[str, Any]:
    return json.loads((SECCOMP_DIR / "docker-default.json").read_text())  # type: ignore[no-any-return]


def allowed(profile: dict[str, Any]) -> set[str]:
    return {
        name
        for rule in profile["syscalls"]
        if rule["action"] == "SCMP_ACT_ALLOW"
        for name in rule["names"]
    }


def hardened() -> dict[str, Any]:
    service: dict[str, Any] = {"image": "x", "user": "10001:10001", "tmpfs": ["/tmp"]}  # noqa: S108
    hardening.harden(service, writable=["/home/engine"])
    return service


# ---- seccomp profile ------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(hardening.REMOVED_SYSCALLS))
def test_the_strict_profile_refuses_the_removed_calls(name: str) -> None:
    assert name not in allowed(hardening.strict_profile(docker_default()))


@pytest.mark.parametrize("name", ["unshare", "setns", "mount", "bpf", "kcmp", "pidfd_getfd"])
def test_the_strict_profile_never_grants_a_call_by_capability(name: str) -> None:
    profile = hardening.strict_profile(docker_default())

    assert name not in allowed(profile)
    assert not [rule for rule in profile["syscalls"] if (rule.get("includes") or {}).get("caps")]


@pytest.mark.parametrize("name", ["read", "mmap", "ioctl", "futex", "clone", "socket", "openat"])
def test_the_strict_profile_keeps_what_a_gpu_engine_needs(name: str) -> None:
    assert name in allowed(hardening.strict_profile(docker_default()))


def test_the_strict_profile_refuses_by_default() -> None:
    profile = hardening.strict_profile(docker_default())

    assert profile["defaultAction"] == "SCMP_ACT_ERRNO"


def test_the_committed_strict_profile_is_in_sync() -> None:
    committed = json.loads((SECCOMP_DIR / hardening.SECCOMP_FILE_NAME).read_text())

    assert committed == hardening.strict_profile(docker_default())


def test_compose_reads_the_profile_next_to_the_compose_file() -> None:
    """Compose resolves a relative seccomp path from the compose file's folder (checked on Compose
    2.40 from an empty /etc): no host step for the miner."""
    assert f"./{hardening.SECCOMP_FILE_NAME}" == hardening.SECCOMP_COMPOSE_REF


def test_the_box_image_carries_the_profile_where_the_run_command_reads_it() -> None:
    dockerfile = (ROOT / "image" / "box.Dockerfile").read_text()

    assert (
        f"image/seccomp/{hardening.SECCOMP_FILE_NAME} {hardening.SECCOMP_IMAGE_PATH}" in dockerfile
    )


# ---- a hardened service -----------------------------------------------------------------------


def test_harden_makes_a_service_read_only_with_no_capabilities() -> None:
    service = hardened()

    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert service["security_opt"] == [
        "no-new-privileges:true",
        f"seccomp={hardening.SECCOMP_COMPOSE_REF}",
    ]
    assert service["tmpfs"] == [
        "/tmp:mode=1777",  # noqa: S108
        "/home/engine:uid=10001,gid=10001,mode=0700",
    ]


def test_harden_keeps_existing_tmpfs_options() -> None:
    service: dict[str, Any] = {"image": "x", "tmpfs": ["/tmp:exec"]}  # noqa: S108

    hardening.harden(service, writable=[])

    assert service["tmpfs"] == ["/tmp:exec,mode=1777"]  # noqa: S108


def test_harden_refuses_a_private_tmpfs_without_a_user() -> None:
    """Docker 29 remounts a tmpfs with no options as root 755 after a restart: a private folder
    needs the owner written in, so the service must name its user."""
    with pytest.raises(ValueError, match="user"):
        hardening.harden({"image": "x"}, writable=["/home/engine"])


def test_a_hardened_service_passes_the_check() -> None:
    assert hardening.violations("engine", hardened()) == []


@pytest.mark.parametrize(
    ("needle", "mutate"),
    [
        ("read-only", lambda s: s.pop("read_only")),
        ("read-only", lambda s: s.update(read_only=False)),
        ("cap_drop", lambda s: s.pop("cap_drop")),
        ("cap_drop", lambda s: s.update(cap_drop=["NET_RAW"])),
        ("no-new-privileges", lambda s: s["security_opt"].remove("no-new-privileges:true")),
        ("seccomp", lambda s: s.update(security_opt=["no-new-privileges:true"])),
        ("seccomp", lambda s: s["security_opt"].append("seccomp=unconfined")),
        ("apparmor", lambda s: s["security_opt"].append("apparmor=unconfined")),
        ("tmpfs", lambda s: s["tmpfs"].append("/run/trishool")),
        ("tmpfs", lambda s: s["tmpfs"].append("/run/trishool:mode=0700")),
        ("tmpfs", lambda s: s["tmpfs"].append("/run/trishool:uid=0,gid=0,mode=0700")),
        ("tmpfs", lambda s: s["tmpfs"].append("/run/trishool:uid=10001,mode=0700")),
    ],
)
def test_the_check_names_each_missing_piece(needle: str, mutate: Any) -> None:
    service = hardened()
    mutate(service)

    assert any(needle in error for error in hardening.violations("engine", service))


# ---- the launcher (added by TS4): the only service with the Docker socket ---------------------

SOCKET_MOUNT = f"{hardening.DOCKER_SOCKET}:{hardening.DOCKER_SOCKET}"


def compose_with_launcher() -> dict[str, Any]:
    launcher: dict[str, Any] = {
        "image": "launcher",
        "volumes": [SOCKET_MOUNT],
        "networks": [hardening.LAUNCHER_NET],
    }
    hardening.harden(launcher, writable=[])
    return {
        "services": {
            "trishool-agent": {"networks": ["egress", "box", hardening.LAUNCHER_NET]},
            "engine": {"networks": ["box"]},
            "training": {"networks": ["training"]},
            hardening.LAUNCHER: launcher,
        },
        "networks": {hardening.LAUNCHER_NET: {"driver": "bridge", "internal": True}},
    }


def launcher(compose: dict[str, Any]) -> dict[str, Any]:
    return compose["services"][hardening.LAUNCHER]  # type: ignore[no-any-return]


def test_a_compose_without_a_launcher_has_no_launcher_findings() -> None:
    compose = compose_with_launcher()
    del compose["services"][hardening.LAUNCHER]
    del compose["networks"][hardening.LAUNCHER_NET]

    assert hardening.launcher_violations(compose) == []


def test_a_hardened_launcher_on_its_own_network_passes() -> None:
    assert hardening.launcher_violations(compose_with_launcher()) == []


@pytest.mark.parametrize(
    ("needle", "mutate"),
    [
        ("read-only", lambda c: launcher(c).pop("read_only")),
        ("seccomp", lambda c: launcher(c).update(security_opt=["no-new-privileges:true"])),
        ("privileged", lambda c: launcher(c).update(privileged=True)),
        ("network_mode", lambda c: launcher(c).update(network_mode="host")),
        ("pid", lambda c: launcher(c).update(pid="host")),
        ("userns_mode", lambda c: launcher(c).update(userns_mode="host")),
        ("only the Docker socket", lambda c: launcher(c)["volumes"].append("/:/host")),
        ("only the Docker socket", lambda c: launcher(c).update(volumes=[])),
        ("launcher_net only", lambda c: launcher(c)["networks"].append("egress")),
        ("internal", lambda c: c["networks"][hardening.LAUNCHER_NET].pop("internal")),
        ("internal", lambda c: c.update(networks={})),
        (
            "shared only with",
            lambda c: c["services"]["engine"]["networks"].append(hardening.LAUNCHER_NET),
        ),
        (
            "shared only with",
            lambda c: c["services"]["training"]["networks"].append(hardening.LAUNCHER_NET),
        ),
        (
            "agent must be on",
            lambda c: c["services"]["trishool-agent"]["networks"].remove(hardening.LAUNCHER_NET),
        ),
        (
            "Docker socket",
            lambda c: c["services"]["training"].update(volumes=[SOCKET_MOUNT]),
        ),
        (
            "Docker socket",
            lambda c: c["services"]["engine"].update(volumes=["/run/docker.sock:/s"]),
        ),
    ],
)
def test_the_launcher_check_refuses(needle: str, mutate: Any) -> None:
    compose = compose_with_launcher()
    mutate(compose)

    assert any(needle in error for error in hardening.launcher_violations(compose))
