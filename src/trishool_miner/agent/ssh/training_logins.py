"""Which key each training session logged in with (training design §7.1, Cut access at the box).
The training sshd logs every accepted login with the client's port and the key's fingerprint; the
agent's connection to sshd has its own local port, so the two meet there. The log is written in the
training user's container, so it can only keep a session open, never protect one: a session it
cannot place on a key that is still allowed is closed. The door's cut (lock 1) never relies on
it."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

_ACCEPTED = re.compile(
    rb"Accepted publickey for \S+ from \S+ port (\d{1,5}) ssh2: \S+ (SHA256:[A-Za-z0-9+/]{43})"
)
MAX_READ = 4 << 20


class SshdLogins:
    def __init__(self, log_file: Path) -> None:
        self._log_file = log_file
        self._offset = 0
        self._ports: dict[int, str] = {}

    def by_port(self) -> dict[int, str]:
        """Each client port's newest accepted key fingerprint, as far as the log shows."""
        try:
            with self._log_file.open("rb") as handle:
                if handle.seek(0, 2) < self._offset:
                    self._offset, self._ports = 0, {}  # replaced or cut short: read it again
                handle.seek(self._offset)
                data = handle.read(MAX_READ)
        except FileNotFoundError:
            return {}
        complete = data.rfind(b"\n") + 1
        self._offset += complete
        for match in _ACCEPTED.finditer(data[:complete]):
            self._ports[int(match[1])] = match[2].decode()
        return dict(self._ports)


def sessions_to_cut(
    ports: Mapping[str, int | None], logins: Mapping[int, str], allowed: set[str]
) -> list[str]:
    """Every session not shown to be on a key that is still allowed."""
    return [
        session_id
        for session_id, port in ports.items()
        if port is None or logins.get(port) not in allowed
    ]
