"""What the launcher must remember across its own restart, a compose recreate and a host reboot
(F3, 14 Dec): the highest order seq it obeyed, its own id (orders name it in `to`), and whether
training is open (D27 must hold after a restart). The launcher may hold no volume, so this lives
in the labels of a marker container it owns: created, never started, outside the compose project
(so `docker compose up/down` never touch it). A new marker is written before the old one goes;
on reading, the highest seq wins, so a crash in between loses nothing."""

import secrets
from dataclasses import dataclass, replace
from typing import Any, Protocol

MARKER_LABEL = "trishool.launcher.state"
SEQ_LABEL = "trishool.launcher.seq"
ID_LABEL = "trishool.launcher.id"
TRAINING_LABEL = "trishool.launcher.training"


class MarkerDocker(Protocol):
    def containers(self, label: str) -> list[dict[str, Any]]: ...
    def create(self, name: str, body: dict[str, Any]) -> str: ...
    def remove(self, container: str) -> None: ...


@dataclass(frozen=True)
class Memory:
    launcher_id: str
    seq: int
    training_open: bool


class Counter:
    def __init__(self, docker: MarkerDocker, project: str, marker_image: str) -> None:
        self._docker = docker
        self._project = project
        self._image = marker_image
        self.memory = self._read() or self._write(
            Memory(launcher_id="launcher-" + secrets.token_hex(8), seq=0, training_open=False)
        )

    def _markers(self) -> list[dict[str, Any]]:
        return self._docker.containers(f"{MARKER_LABEL}={self._project}")

    def _read(self) -> Memory | None:
        found = [_memory(marker["Labels"]) for marker in self._markers()]
        found = [memory for memory in found if memory is not None]
        return max(found, key=lambda memory: memory.seq) if found else None

    def _write(self, memory: Memory) -> Memory:
        old = self._markers()
        self._docker.create(
            f"{self._project}-launcher-state-{memory.seq}-{secrets.token_hex(3)}",
            {
                "Image": self._image,
                "Entrypoint": ["true"],
                "Labels": {
                    MARKER_LABEL: self._project,
                    ID_LABEL: memory.launcher_id,
                    SEQ_LABEL: str(memory.seq),
                    TRAINING_LABEL: "open" if memory.training_open else "closed",
                },
                "HostConfig": {"NetworkMode": "none"},
            },
        )
        for marker in old:
            self._docker.remove(marker["Id"])
        self.memory = memory
        return memory

    def take_seq(self, seq: int) -> None:
        self._write(replace(self.memory, seq=seq))

    def set_training(self, is_open: bool) -> None:
        self._write(replace(self.memory, training_open=is_open))


def _memory(labels: dict[str, str]) -> Memory | None:
    try:
        return Memory(
            launcher_id=labels[ID_LABEL],
            seq=int(labels[SEQ_LABEL]),
            training_open=labels[TRAINING_LABEL] == "open",
        )
    except (KeyError, ValueError):
        return None
