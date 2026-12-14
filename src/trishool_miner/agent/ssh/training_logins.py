"""Which key each training session logged in with (training design §7.1, Cut access at the box):
sshd logs each accepted login's client port and key fingerprint, and the agent's connection to sshd
has its own local port. The log is the training user's to write, so it can only keep a session open:
one it cannot place on a still-allowed key is closed. The door's cut (lock 1) never relies on it."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from trishool_miner.agent.ssh.training_pipe import TrainingPipe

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


async def close_cut_sessions(
    pipe: TrainingPipe, logins: SshdLogins, allowed: set[str]
) -> list[str]:
    """Close every open session not on a key in `allowed`, telling the platform `access_cut`."""
    ports = {session_id: pipe.local_port(session_id) for session_id in pipe.session_ids()}
    cut = sessions_to_cut(ports, logins.by_port(), allowed)
    for session_id in cut:
        await pipe.close(session_id, "access_cut")
    return cut
