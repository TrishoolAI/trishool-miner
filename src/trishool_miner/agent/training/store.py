"""The open training job on the data disk (review B3): `<data>/.trishool/training.json`.

Written on every step, so an agent restart mid-job keeps the job open (model orders and claims
stay refused while the training container may still run). Removed only at the start after the
job's reboot, when the new box key is swapped in. Written atomically; unreadable = still open.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

FILE = Path(".trishool") / "training.json"


@dataclass(frozen=True)
class OpenJob:
    gen: int
    step: str


class JobStore:
    def __init__(self, data_dir: Path) -> None:
        self._path = Path(data_dir) / FILE

    def load(self) -> OpenJob | None:
        """The open job; a file that can't be read still means a job is open (fail closed)."""
        try:
            raw = json.loads(self._path.read_text())
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            return OpenJob(0, "wiping")
        gen, step = (raw.get("gen"), raw.get("step")) if isinstance(raw, dict) else (None, None)
        if not isinstance(gen, int) or not isinstance(step, str):
            return OpenJob(0, "wiping")
        return OpenJob(gen, step)

    def save(self, job: OpenJob) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        partial = self._path.with_name(self._path.name + ".partial")
        partial.write_text(json.dumps({"gen": job.gen, "step": job.step}))
        with open(partial, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(partial, self._path)

    def clear(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            self._path.unlink()
