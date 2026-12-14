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
    service: dict[str, Any] = {"image": "x", "tmpfs": ["/tmp"]}  # noqa: S108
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


def test_the_box_image_carries_the_profile_where_the_run_command_reads_it() -> None:
    dockerfile = (ROOT / "image" / "box.Dockerfile").read_text()

    assert (
        f"image/seccomp/{hardening.SECCOMP_FILE_NAME} {hardening.SECCOMP_HOST_PATH}" in dockerfile
    )


# ---- a hardened service -----------------------------------------------------------------------


def test_harden_makes_a_service_read_only_with_no_capabilities() -> None:
    service = hardened()

    assert service["read_only"] is True
    assert service["cap_drop"] == ["ALL"]
    assert service["security_opt"] == [
        "no-new-privileges:true",
        f"seccomp={hardening.SECCOMP_HOST_PATH}",
    ]
    assert service["tmpfs"] == ["/tmp", "/home/engine"]  # noqa: S108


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
    ],
)
def test_the_check_names_each_missing_piece(needle: str, mutate: Any) -> None:
    service = hardened()
    mutate(service)

    assert any(needle in error for error in hardening.violations("engine", service))
