from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

SendFn = Callable[[str, dict[str, Any]], Awaitable[None]]


@dataclass
class SshConfig:
    ca_public_keys: list[str]  # OpenSSH-format CA public keys
    principal: str = "trishool-ops"
    shell_command: list[str] = field(default_factory=lambda: ["/bin/sh", "-l"])
    allowed_env: tuple[str, ...] = ()  # names copied from the agent env into the ops shell
    max_sessions: int = 2
    idle_timeout_s: float = 1800
    recording_flush_bytes: int = 32768
    recording_flush_interval_s: float = 5.0
    # extras
    max_session_bytes: int | None = None  # total bytes (both directions) per session
    login_timeout_s: float = 30
    max_auth_attempts: int = 3
    home: str = "/data"  # the agent runs as uid 10001, which cannot enter /root
    lang: str = "C.UTF-8"
    path: str = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
