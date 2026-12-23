"""The host check a training claim runs first (non-TEE boxes). Every container on the machine shares
the host's kernel, so a container escape is a kernel bug: a kernel older than MIN_TRAINING_KERNEL
refuses the claim, and so does a version that cannot be read (fail closed). Whether the box runs in
a remapped user namespace (Docker `userns-remap`) is reported, never required: not every host
allows it. Distribution kernels backport fixes without changing the version, so this is a floor,
not proof that a kernel is patched."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

# The oldest upstream long-term kernel line a box host is expected to run (Ubuntu 22.04's 5.15).
MIN_TRAINING_KERNEL = (5, 15)
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)")


class HostRefusedError(Exception):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code


@dataclass(frozen=True)
class HostCheck:
    kernel: str
    kernel_ok: bool
    user_namespace_remapped: bool


def _kernel_release() -> str:
    return os.uname().release


def _uid_map() -> str:
    return Path("/proc/self/uid_map").read_text()


def _kernel_version(release: str) -> tuple[int, int] | None:
    match = _VERSION_RE.match(release)
    return (int(match[1]), int(match[2])) if match else None


def _remapped(uid_map: str) -> bool:
    """Root here is not host root when the first range does not start at host uid 0."""
    fields = uid_map.split()
    return len(fields) >= 3 and fields[0] == "0" and fields[1].isdecimal() and fields[1] != "0"


def require_training_host(release: str | None = None, uid_map: str | None = None) -> HostCheck:
    release = _kernel_release() if release is None else release
    uid_map = _uid_map() if uid_map is None else uid_map
    version = _kernel_version(release)
    if version is None or version < MIN_TRAINING_KERNEL:
        minimum = ".".join(map(str, MIN_TRAINING_KERNEL))
        raise HostRefusedError("host_kernel_too_old", f"kernel {release!r} is older than {minimum}")
    return HostCheck(kernel=release, kernel_ok=True, user_namespace_remapped=_remapped(uid_map))
