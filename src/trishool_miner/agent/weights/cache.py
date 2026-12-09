"""The box's model cache: the folders under `data_dir/models` (one per model: a release id, or
`hf-<merkle root>`), their sizes, and making room for a new model.

Room is made by deleting the least recently used folders that are not protected (the running
model and the roll-back model named in the order). If deleting every unprotected folder would
still not be enough, nothing is deleted and the load fails `disk_full`: never a partial clean-up
that leaves the box worse off for nothing. "Used" is the folder's modification time, set when a
model starts serving.
"""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .errors import WeightsError

# Room kept free on top of the model itself: temp files and logs (design D3).
MARGIN_PCT = 5

DiskUsage = Callable[[Path], tuple[int, int]]  # (total bytes, free bytes)


def room_needed(total: int, have: int) -> int:
    """Free bytes a model of `total` bytes needs when `have` of them are already on disk."""
    return max(total - have, 0) + total * MARGIN_PCT // 100


def _disk_usage(path: Path) -> tuple[int, int]:
    usage = shutil.disk_usage(path)
    return usage.total, usage.free


@dataclass(frozen=True)
class CachedModel:
    name: str
    size: int
    last_used: float


class ModelCache:
    def __init__(self, data_dir: Path, usage: DiskUsage | None = None) -> None:
        self.models_dir = Path(data_dir) / "models"
        self._usage = usage or _disk_usage
        # Bumped on every change, so the heartbeat re-sends the list only when it moved.
        self.version = 0
        self._report: dict[str, int] | None = None

    def usage(self) -> tuple[int, int]:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        return self._usage(self.models_dir)

    def folder_bytes(self, name: str) -> int:
        folder = self.models_dir / name
        if not folder.is_dir():
            return 0
        return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())

    def models(self) -> list[CachedModel]:
        """Every model folder, least recently used first."""
        if not self.models_dir.is_dir():
            return []
        found = [
            CachedModel(p.name, self.folder_bytes(p.name), p.stat().st_mtime)
            for p in self.models_dir.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        ]
        return sorted(found, key=lambda m: (m.last_used, m.name))

    def mark_used(self, name: str, now: float | None = None) -> None:
        stamp = time.time() if now is None else now
        os.utime(self.models_dir / name, (stamp, stamp))
        self.version += 1

    def plan_room(self, need: int, protected: set[str], first: Sequence[str] = ()) -> list[str]:
        """The folders to delete so `need` bytes are free: `first` always, then others oldest
        first; [] when nothing is named and the room is already there. Raises disk_full when
        even every unprotected folder would not be enough."""
        free = self.usage()[1]
        victims = list(first)
        free += sum(self.folder_bytes(name) for name in victims)
        if free >= need:
            return victims
        for model in self.models():
            if model.name in protected or model.name in victims:
                continue
            victims.append(model.name)
            free += model.size
            if free >= need:
                return victims
        raise WeightsError("disk_full")

    def remove(self, names: Iterable[str]) -> None:
        for name in names:
            shutil.rmtree(self.models_dir / name)
            self.version += 1

    def report(self) -> dict[str, int]:
        """{folder: bytes} for the heartbeat, measured afresh each call: a download grows its
        folder without any other change. A different list bumps the version, so the heartbeat
        sends it only when it moved."""
        models = {m.name: m.size for m in self.models()}
        if self._report is not None and self._report != models:
            self.version += 1
        self._report = models
        return dict(models)
