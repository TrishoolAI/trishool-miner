"""Line-down watchdog: restart the agent after ~5 min down, reboot the box after ~15 min.

The 'down since' time is persisted (atomic write) together with the kernel boot id, so it
survives an agent restart but not a reboot (no reboot loops).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import shlex
import subprocess
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from trishool_miner.agent.logs import log_event

log = logging.getLogger("trishool_miner.agent.watchdog")

EXIT_RESTART = 75
EXIT_REBOOT_FAILED = 76
_BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"
_PROCESS_BOOT_ID = secrets.token_hex(16)


def read_boot_id(path: Path | str | None = None) -> str:
    try:
        text = Path(path or _BOOT_ID_PATH).read_text().strip()
    except OSError:
        return _PROCESS_BOOT_ID
    return text or _PROCESS_BOOT_ID


def _request_host_reboot(data_dir: Path) -> bool:
    """Drop a request file on the data volume; the host-side helper (pre_launch_script) reboots."""
    path = data_dir / ".trishool" / "reboot-request"
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("w") as fh:
            fh.write(json.dumps({"ts": time.time(), "boot_id": read_boot_id()}))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink()
        return False
    return True


def make_reboot_fn(command: str = "", data_dir: Path | None = None) -> Callable[[], bool]:
    """Reboot hook: TRISHOOL_REBOOT_COMMAND, else host request file, sysrq 'b', `reboot -f`."""

    def reboot() -> bool:
        if command.strip():
            try:
                return subprocess.run(shlex.split(command), check=False, timeout=60).returncode == 0  # noqa: S603
            except (OSError, subprocess.SubprocessError, ValueError):
                return False
        if data_dir is not None and _request_host_reboot(data_dir):
            return True
        try:
            with open("/proc/sysrq-trigger", "w") as fh:
                fh.write("b")
            return True
        except OSError:
            pass
        try:
            return subprocess.run(["reboot", "-f"], check=False, timeout=60).returncode == 0  # noqa: S607
        except (OSError, subprocess.SubprocessError):
            return False

    return reboot


def _default_exit(code: int) -> None:
    os._exit(code)


class Watchdog:
    def __init__(
        self,
        state_file: Path,
        restart_after: float = 300.0,
        reboot_after: float = 900.0,
        *,
        exit_fn: Callable[[int], None] = _default_exit,
        reboot_fn: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        boot_id: str | None = None,
    ) -> None:
        self.state_file = Path(state_file)
        self.restart_after = restart_after
        self.reboot_after = reboot_after
        self._exit = exit_fn
        self._reboot = reboot_fn or make_reboot_fn()
        self._clock = clock
        self._wall = wall
        self.boot_id = boot_id or read_boot_id()
        self._down_mono: float | None = None
        self._down_wall: float | None = None
        self._restarted = False
        self._reboot_tried = False
        self._load()

    # ---- persistence ------------------------------------------------------------------------

    def _load(self) -> None:
        try:
            state: Any = json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            return
        if not isinstance(state, dict) or state.get("boot_id") != self.boot_id:
            return
        down = state.get("down_since_wall")
        if not isinstance(down, int | float):
            return
        self._down_wall = float(down)
        self._down_mono = self._clock() - max(0.0, self._wall() - self._down_wall)
        self._restarted = bool(state.get("restarted", False))

    def _persist(self) -> None:
        state: dict[str, Any] = {"boot_id": self.boot_id}
        if self._down_wall is not None:
            state["down_since_wall"] = self._down_wall
            state["restarted"] = self._restarted
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_file.with_name(f"{self.state_file.name}.{uuid.uuid4().hex}.tmp")
            with tmp.open("w") as fh:
                fh.write(json.dumps(state))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.state_file)
        except OSError:
            log_event(log, "watchdog_state_write_failed", level=logging.WARNING)

    # ---- transitions ------------------------------------------------------------------------

    @property
    def is_down(self) -> bool:
        return self._down_mono is not None

    @property
    def down_for(self) -> float:
        return 0.0 if self._down_mono is None else self._clock() - self._down_mono

    @property
    def restarted(self) -> bool:
        return self._restarted

    def mark_down(self) -> None:
        if self._down_mono is not None:
            return
        self._down_mono = self._clock()
        self._down_wall = self._wall()
        self._restarted = False
        self._reboot_tried = False
        self._persist()
        log_event(log, "line_down")

    def mark_up(self) -> None:
        was_down = self._down_mono is not None or self._down_wall is not None
        self._down_mono = None
        self._down_wall = None
        self._restarted = False
        self._reboot_tried = False
        if was_down:
            self._persist()
            log_event(log, "line_up")

    def check(self) -> None:
        if self._down_mono is None:
            return
        elapsed = self._clock() - self._down_mono
        if elapsed >= self.reboot_after:
            if self._reboot_tried:
                return
            self._reboot_tried = True
            log_event(log, "reboot", level=logging.WARNING)
            ok = False
            with contextlib.suppress(Exception):
                ok = self._reboot()
            if not ok:
                log_event(log, "reboot_failed", level=logging.ERROR)
                self._exit(EXIT_REBOOT_FAILED)
            return
        if elapsed >= self.restart_after and not self._restarted:
            self._restarted = True
            self._persist()
            log_event(log, "watchdog_restart", level=logging.WARNING)
            self._exit(EXIT_RESTART)

    async def run(self, interval: float = 5.0) -> None:
        while True:
            self.check()
            await asyncio.sleep(interval)
