"""The box's model cache: the folders under `data_dir/models` (one per model: a release id, or
`hf-<merkle root>`), their sizes, and making room for a new model.

Room is made by deleting the least recently used folders that are not protected (the running
model and the roll-back model named in the order). If deleting every unprotected folder would
still not be enough, nothing is deleted and the load fails `disk_full`: never a partial clean-up
that leaves the box worse off for nothing. "Used" is the folder's modification time, set when a
model starts serving.

Only this module deletes under `models`, and never outside it: no link is followed out of it.
"""

from __future__ import annotations

import logging
import os
import shutil
import stat
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from trishool_miner.agent.logs import log_event
from trishool_miner.protocol.messages import (
    MAX_DISK_MODELS,
    MAX_PARTIALS,
    is_model_folder,
    is_partial_name,
)

from .errors import WeightsError

log = logging.getLogger("trishool_miner.agent.weights.cache")

# Room kept free on top of the model itself: temp files and logs (design D3).
MARGIN_PCT = 5
# A download writes `<file>.partial` (and the wenc loader a `<file>.partial.json` sidecar).
PARTIAL_SUFFIXES = (".partial", ".partial.json")
# The start-up sweep leaves younger partials for the next load to resume (review R1).
SWEEP_AFTER_S = 24 * 3600

DiskUsage = Callable[[Path], tuple[int, int]]  # (total bytes, free bytes)


def room_needed(total: int, have: int) -> int:
    """Free bytes a model of `total` bytes needs when `have` of them are already on disk."""
    return max(total - have, 0) + total * MARGIN_PCT // 100


def _disk_usage(path: Path) -> tuple[int, int]:
    usage = shutil.disk_usage(path)
    return usage.total, usage.free


def _file_size(path: Path) -> int:
    """A file's size; 0 for a folder, or for a file a running download renamed or deleted after
    it was listed (a status report measures folders while files are being written)."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return 0
    return info.st_size if stat.S_ISREG(info.st_mode) else 0


@dataclass(frozen=True)
class Partial:
    name: str  # path under `models`, e.g. "rel-1/a.bin.partial"
    size: int
    modified: float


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
        self._left_out = 0

    def usage(self) -> tuple[int, int]:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        return self._usage(self.models_dir)

    def folder_bytes(self, name: str) -> int:
        folder = self.models_dir / name
        if not folder.is_dir():
            return 0
        return sum(_file_size(p) for p in folder.rglob("*"))

    def models(self) -> list[CachedModel]:
        """Every model folder, least recently used first."""
        found = [
            CachedModel(p.name, self.folder_bytes(p.name), p.stat().st_mtime)
            for p in self._real_folders()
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
        sends it only when it moved. Only what the wire can carry: a folder name the protocol
        refuses, or folders past its limit (least recently used first), are left out and
        counted in a log line, so one odd folder never fails every heartbeat and status."""
        found = self.models()
        fits = [m for m in found if is_model_folder(m.name)][-MAX_DISK_MODELS:]
        if len(found) - len(fits) != self._left_out:
            self._left_out = len(found) - len(fits)
            log_event(log, "disk_models_left_out", logging.WARNING, count=self._left_out)
        models = {m.name: m.size for m in fits}
        if self._report is not None and self._report != models:
            self.version += 1
        self._report = models
        return dict(models)

    def partials(self) -> list[Partial]:
        """Every unfinished download under `models` (sidecars are not counted). Links are not
        followed, so nothing outside `models` is ever listed."""
        found: list[Partial] = []
        for folder in self._real_folders():
            for path in folder.rglob("*.partial"):
                inside = path.resolve().is_relative_to(self.models_dir.resolve())
                if inside and path.is_file() and not path.is_symlink():
                    stat = path.stat()
                    name = path.relative_to(self.models_dir).as_posix()
                    found.append(Partial(name, stat.st_size, stat.st_mtime))
        return sorted(found, key=lambda p: p.name)

    def reportable_partials(self) -> list[Partial]:
        """The partials a status `inventory` can carry: names the protocol accepts, at most
        its limit. The rest are still on disk and still swept; they just go unreported."""
        return [p for p in self.partials() if is_partial_name(p.name)][:MAX_PARTIALS]

    def sweep_partials(self, now: float | None = None) -> list[str]:
        """At start-up (no download runs yet): delete partial downloads (and their sidecars)
        last written more than SWEEP_AFTER_S ago. Folders and finished files are never touched.
        The names deleted."""
        cutoff = (time.time() if now is None else now) - SWEEP_AFTER_S
        swept: list[str] = []
        for partial in self.partials():
            if partial.modified > cutoff:
                continue
            path = self.models_dir / partial.name
            for suffix in ("", ".json"):
                path.with_name(path.name + suffix).unlink(missing_ok=True)
            swept.append(partial.name)
        for sidecar in self._orphan_sidecars():
            if sidecar.stat().st_mtime <= cutoff:
                sidecar.unlink(missing_ok=True)
                swept.append(sidecar.relative_to(self.models_dir).as_posix())
        if swept:
            self.version += 1
        return swept

    def _orphan_sidecars(self) -> list[Path]:
        """`.partial.json` files whose `.partial` is gone (never followed through a link)."""
        found: list[Path] = []
        root = self.models_dir.resolve()
        for folder in self._real_folders():
            for path in folder.rglob("*.partial.json"):
                partial = path.with_name(path.name.removesuffix(".json"))
                inside = path.resolve().is_relative_to(root)
                if inside and path.is_file() and not path.is_symlink() and not partial.exists():
                    found.append(path)
        return found

    def _real_folders(self) -> list[Path]:
        if not self.models_dir.is_dir():
            return []
        return [
            p
            for p in self.models_dir.iterdir()
            if p.is_dir() and not p.is_symlink() and not p.name.startswith(".")
        ]
