"""Container hardening for non-TEE boxes: every service read-only, no capabilities, no privilege
gain, and a strict seccomp profile. The sealed (TEE) compose does not use this: changing it changes
the measured compose hash. The training container must be passed through `harden` too; the operator
lint runs `violations` on every service, so a service added without it is refused.

The strict profile is Docker's default (image/seccomp/docker-default.json, from moby/profiles,
Apache-2.0) with two changes: no call is allowed because a capability is held (our containers hold
none; if one ever did, the call stays refused), and REMOVED_SYSCALLS are refused outright."""

from __future__ import annotations

import copy
from typing import Any

SECCOMP_FILE_NAME = "trishool-strict.json"
# Fixed host path: Docker reads the profile on the host when the container is created, so the
# miner installs it once (extracted from the box image) and both `docker run` and compose name it.
SECCOMP_HOST_PATH = f"/etc/trishool/{SECCOMP_FILE_NAME}"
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


def harden(service: dict[str, Any], writable: list[str]) -> None:
    """Make `service` read-only with no capabilities; `writable` paths become tmpfs."""
    service["read_only"] = True
    service["tmpfs"] = [*service.get("tmpfs", []), *writable]
    service["cap_drop"] = ["ALL"]
    service["security_opt"] = [NO_NEW_PRIVILEGES, f"seccomp={SECCOMP_HOST_PATH}"]


def violations(name: str, service: dict[str, Any]) -> list[str]:
    errors = []
    options = list(service.get("security_opt") or [])
    if service.get("read_only") is not True:
        errors.append(f"{name}: must have a read-only root (read_only: true)")
    if service.get("cap_drop") != ["ALL"]:
        errors.append(f"{name}: must drop every capability (cap_drop: [ALL])")
    if NO_NEW_PRIVILEGES not in options:
        errors.append(f"{name}: must set {NO_NEW_PRIVILEGES}")
    if [option for option in options if option.startswith("seccomp=")] != [
        f"seccomp={SECCOMP_HOST_PATH}"
    ]:
        errors.append(f"{name}: must use the strict seccomp profile {SECCOMP_HOST_PATH} only")
    if any(option.startswith(("apparmor=unconfined", "label=disable")) for option in options):
        errors.append(f"{name}: apparmor/label confinement must not be switched off")
    return errors
