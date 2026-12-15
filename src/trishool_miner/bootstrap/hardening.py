"""Container hardening for non-TEE boxes: every service read-only, no capabilities, no privilege
gain, and a strict seccomp profile. The sealed (TEE) compose uses it only for its launcher and
training services, without the profile file (`seccomp=False`); changing it changes the measured
compose hash. The training container must be passed through `harden` too; the operator
lint runs `violations` on every service, so a service added without it is refused.
The launcher (added by TS4) is the one service that may hold the Docker socket;
`launcher_violations` keeps it hardened, socket-only and on a network shared with the agent alone.

The strict profile is Docker's default (image/seccomp/docker-default.json, from moby/profiles,
Apache-2.0) with two changes: no call is allowed because a capability is held (our containers hold
none; if one ever did, the call stays refused), and REMOVED_SYSCALLS are refused outright."""

from __future__ import annotations

import copy
from typing import Any

SECCOMP_FILE_NAME = "trishool-strict.json"
# Docker reads a seccomp profile on the client when the container is created, so no host step is
# needed: compose finds it next to the compose file (a relative path resolves from the compose
# file's folder), and the one-container `docker run` is fed it on stdin from the box image itself.
SECCOMP_COMPOSE_REF = f"./{SECCOMP_FILE_NAME}"
SECCOMP_IMAGE_PATH = f"/etc/trishool/{SECCOMP_FILE_NAME}"
NO_NEW_PRIVILEGES = "no-new-privileges:true"

REMOVED_SYSCALLS = {
    # Read or write another process's memory: in the one-container box the engine runs beside
    # the agent that holds the Miner Key. Docker's default allows these on any kernel >= 4.8.
    "ptrace": "trace another process",
    "process_vm_readv": "read another process's memory",
    "process_vm_writev": "write another process's memory",
    # One half of the open-by-handle container escape ("shocker"); nothing in a box needs it.
    "name_to_handle_at": "file handles outside the container's view",
}


def strict_profile(docker_default: dict[str, Any]) -> dict[str, Any]:
    profile = copy.deepcopy(docker_default)
    rules = []
    for rule in profile["syscalls"]:
        if (rule.get("includes") or {}).get("caps"):
            continue
        names = [name for name in rule["names"] if name not in REMOVED_SYSCALLS]
        if names:
            rules.append({**rule, "names": names})
    profile["syscalls"] = rules
    return profile


# Docker 29 mounts a tmpfs with no options as 1777 on the first start but as root 755 after any
# container restart, so a non-root service lost its scratch folders (restart: always, a reboot,
# a rollback). Every tmpfs names its mode, and a private one its owner.
SHARED_TMPFS_MODE = "mode=1777"
PRIVATE_TMPFS_MODE = "mode=0700"


def _with_option(mount: str, option: str) -> str:
    return f"{mount},{option}" if ":" in mount else f"{mount}:{option}"


def _tmpfs_options(mount: str) -> dict[str, str]:
    _, _, options = mount.partition(":")
    return dict(item.partition("=")[::2] for item in options.split(",") if item)


def harden(service: dict[str, Any], writable: list[str], seccomp: bool = True) -> None:
    """Make `service` read-only with no capabilities. Its existing tmpfs mounts stay shared
    scratch (1777); `writable` paths become tmpfs private to the service's user. `seccomp=False`
    leaves Docker's default profile (the sealed compose, see `violations`)."""
    if writable and not service.get("user"):
        raise ValueError("a private tmpfs needs the service's user, to write in its owner")
    uid, _, gid = str(service.get("user", "")).partition(":")
    service["read_only"] = True
    service["tmpfs"] = [
        *(_with_option(mount, SHARED_TMPFS_MODE) for mount in service.get("tmpfs", [])),
        *(f"{path}:uid={uid},gid={gid or uid},{PRIVATE_TMPFS_MODE}" for path in writable),
    ]
    service["cap_drop"] = ["ALL"]
    service["security_opt"] = [NO_NEW_PRIVILEGES] + (
        [f"seccomp={SECCOMP_COMPOSE_REF}"] if seccomp else []
    )


def violations(name: str, service: dict[str, Any], seccomp: bool = True) -> list[str]:
    """`seccomp=False` is the sealed (dstack) compose: dstack writes only the compose, so no
    profile file can sit beside it and the service keeps Docker's default profile."""
    errors = []
    options = list(service.get("security_opt") or [])
    if service.get("read_only") is not True:
        errors.append(f"{name}: must have a read-only root (read_only: true)")
    if service.get("cap_drop") != ["ALL"]:
        errors.append(f"{name}: must drop every capability (cap_drop: [ALL])")
    if NO_NEW_PRIVILEGES not in options:
        errors.append(f"{name}: must set {NO_NEW_PRIVILEGES}")
    seccomp_options = [option for option in options if option.startswith("seccomp=")]
    if seccomp and seccomp_options != [f"seccomp={SECCOMP_COMPOSE_REF}"]:
        errors.append(f"{name}: must use the strict seccomp profile {SECCOMP_COMPOSE_REF} only")
    if not seccomp and seccomp_options:
        errors.append(f"{name}: must keep Docker's default seccomp profile")
    if any(option.startswith(("apparmor=unconfined", "label=disable")) for option in options):
        errors.append(f"{name}: apparmor/label confinement must not be switched off")
    errors += _tmpfs_violations(name, service)
    return errors


def _tmpfs_violations(name: str, service: dict[str, Any]) -> list[str]:
    uid, _, gid = str(service.get("user", "")).partition(":")
    errors = []
    for mount in service.get("tmpfs") or []:
        options = _tmpfs_options(str(mount))
        if "mode" not in options:
            errors.append(f"{name}: tmpfs {mount} must name its mode (and owner unless 1777)")
        elif options["mode"] != "1777" and (
            "uid" not in options
            or "gid" not in options
            or (uid and (options["uid"], options["gid"]) != (uid, gid or uid))
        ):
            errors.append(f"{name}: tmpfs {mount} must name the service user as uid and gid")
    return errors


# ---- the launcher (added by TS4) ----------------------------------------------------------------
# It stops, starts and recreates the engine and training containers, so it alone holds the Docker
# socket (root on the host). Only the agent may reach it: the engine and training containers must
# never be able to ask it for anything.
LAUNCHER = "launcher"
LAUNCHER_NET = "launcher_net"
LAUNCHER_PEER = "trishool-agent"
DOCKER_SOCKET = "/var/run/docker.sock"
HOST_NAMESPACE_KEYS = ("network_mode", "pid", "ipc", "uts", "userns_mode")


def launcher_violations(compose: dict[str, Any], seccomp: bool = True) -> list[str]:
    services = compose.get("services") or {}
    errors = [
        f"{name}: only the {LAUNCHER} may mount the Docker socket"
        for name, service in services.items()
        if name != LAUNCHER and "docker.sock" in str(service.get("volumes") or [])
    ]
    if LAUNCHER not in services:
        return errors
    launcher = services[LAUNCHER]
    errors += violations(LAUNCHER, launcher, seccomp)
    if launcher.get("privileged"):
        errors.append(f"{LAUNCHER}: privileged")
    errors += [
        f"{LAUNCHER}: forbidden key '{key}'" for key in HOST_NAMESPACE_KEYS if key in launcher
    ]
    if list(launcher.get("volumes") or []) != [f"{DOCKER_SOCKET}:{DOCKER_SOCKET}"]:
        errors.append(f"{LAUNCHER}: must mount only the Docker socket ({DOCKER_SOCKET})")
    if list(launcher.get("networks") or []) != [LAUNCHER_NET]:
        errors.append(f"{LAUNCHER}: must be on {LAUNCHER_NET} only")
    if not ((compose.get("networks") or {}).get(LAUNCHER_NET) or {}).get("internal"):
        errors.append(f"network '{LAUNCHER_NET}' must be internal: true")
    for name, service in services.items():
        on_net = LAUNCHER_NET in (service.get("networks") or [])
        if name not in (LAUNCHER, LAUNCHER_PEER) and on_net:
            errors.append(f"{name}: {LAUNCHER_NET} is shared only with {LAUNCHER_PEER}")
        if name == LAUNCHER_PEER and not on_net:
            errors.append(f"{LAUNCHER_PEER}: the agent must be on {LAUNCHER_NET}")
    return errors
