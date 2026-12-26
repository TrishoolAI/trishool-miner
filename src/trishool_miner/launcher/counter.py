"""What the launcher must remember across its own restart, a compose recreate and a host reboot
(F3, 14 Dec): the highest order seq it obeyed, its own id (orders name it in `to`), and whether
training is open (D27 must hold after a restart), which training jobs ended for good, which
engine permits were used, the lists of admins and engines (lists.py), and a training wipe that
failed (until one succeeds). The launcher may hold no volume, so this lives in the labels of a
marker container it owns: created, never started, outside the compose project (so `docker compose
up/down` never touch it). A new marker is written before the old one goes; on reading, the highest
seq wins, so a crash in between loses nothing."""

import json
import secrets
from dataclasses import dataclass, replace
from typing import Any, Protocol

MARKER_LABEL = "trishool.launcher.state"
SEQ_LABEL = "trishool.launcher.seq"
ID_LABEL = "trishool.launcher.id"
TRAINING_LABEL = "trishool.launcher.training"
ENDED_JOBS_LABEL = "trishool.launcher.ended-jobs"
ENDED_BEFORE_LABEL = "trishool.launcher.ended-before"
USED_PERMITS_LABEL = "trishool.launcher.used-permits"
ADMIN_LIST_LABEL = "trishool.launcher.admin-list"
ENGINE_LIST_LABEL = "trishool.launcher.engine-list"
ROOT_LABEL = "trishool.launcher.root"
WIPE_FAILED_LABEL = "trishool.launcher.wipe-failed"


class MarkerDocker(Protocol):
    def containers(self, label: str) -> list[dict[str, Any]]: ...
    def create(self, name: str, body: dict[str, Any]) -> str: ...
    def remove(self, container: str) -> None: ...


@dataclass(frozen=True)
class Memory:
    launcher_id: str
    seq: int
    training_open: bool
    ended_jobs: tuple[str, ...] = ()
    ended_before: int = 0  # unix ms: no permit issued up to here opens training again
    used_permits: tuple[str, ...] = ()
    admin_list: dict[str, Any] | None = None
    engine_list: dict[str, Any] | None = None
    root_key: str = ""  # the root key both lists were checked against
    wipe_failed: dict[str, Any] | None = None  # job_id, scratch_files (-1: not known)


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
                    ENDED_JOBS_LABEL: json.dumps(memory.ended_jobs),
                    ENDED_BEFORE_LABEL: str(memory.ended_before),
                    USED_PERMITS_LABEL: json.dumps(memory.used_permits),
                    ADMIN_LIST_LABEL: json.dumps(memory.admin_list),
                    ENGINE_LIST_LABEL: json.dumps(memory.engine_list),
                    ROOT_LABEL: memory.root_key,
                    WIPE_FAILED_LABEL: json.dumps(memory.wipe_failed),
                },
                "HostConfig": {"NetworkMode": "none"},
            },
        )
        for marker in old:
            self._docker.remove(marker["Id"])
        self.memory = memory
        return memory

    def remember(self, memory: Memory) -> None:
        """One write, so a crash never keeps an order's seq without the rest of what it changed."""
        self._write(memory)

    def trust_root(self, root_key: str) -> None:
        """Called at start with the root key the compose pins. Lists checked against another root
        go: what that key vouched for no longer counts."""
        if self.memory.root_key != root_key:
            self._write(replace(self.memory, root_key=root_key, admin_list=None, engine_list=None))

    def open_training(self) -> None:
        self._write(replace(self.memory, training_open=True))

    def wipe_started(self, unknown: dict[str, Any]) -> None:
        """Written before a wipe touches anything: one that never ends stays a failed one."""
        self._write(replace(self.memory, wipe_failed=unknown))

    def close_training(self, wipe_failed: dict[str, Any] | None) -> None:
        """One write, so training never reads closed without how its wipe went."""
        self._write(replace(self.memory, training_open=False, wipe_failed=wipe_failed))


def _memory(labels: dict[str, str]) -> Memory | None:
    try:
        return Memory(
            launcher_id=labels[ID_LABEL],
            seq=int(labels[SEQ_LABEL]),
            training_open=labels[TRAINING_LABEL] == "open",
            # A marker from before these labels has none of them.
            ended_jobs=tuple(json.loads(labels.get(ENDED_JOBS_LABEL, "[]"))),
            ended_before=int(labels.get(ENDED_BEFORE_LABEL, "0")),
            used_permits=tuple(json.loads(labels.get(USED_PERMITS_LABEL, "[]"))),
            admin_list=json.loads(labels.get(ADMIN_LIST_LABEL, "null")),
            engine_list=json.loads(labels.get(ENGINE_LIST_LABEL, "null")),
            root_key=labels.get(ROOT_LABEL, ""),
            wipe_failed=json.loads(labels.get(WIPE_FAILED_LABEL, "null")),
        )
    except (KeyError, TypeError, ValueError):
        return None
