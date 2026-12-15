"""Watchdog: restart the process after 5 minutes offline; reboot only for a local fault.

A hub outage, a refusal, a network cut, or dstack-kms being unreachable is not a fault. Those
still restart the process (exit 75). The down-since time and boot id are persisted, so a
process restart does not clear the outage and a new boot does not reboot-loop on it.

A reboot is a confirmed local fault (GPUs gone or broken over GPU_FAULT_SAMPLES samples in a
row, a latched design §12a hardware XID counting as broken (`set_hardware_fault`); the event
loop frozen twice in an hour; the agent crashing three times in an hour) or the 4-hour offline
safety net. At most one fault reboot in a wall-clock hour; the safety net does
not use that quota. An engine that exits is never a reboot: the agent reports it and stays up,
so a bad model or bad settings can't take the box down. While a model or engine load is in
progress (busy_probe) nothing reboots or restarts except the safety net.

A box stood down for a permanent refusal holds the watchdog (`hold`): it re-checks on its own
after 1, 2 and 5 minutes then every 15, so neither the restart nor the safety net runs while it
waits (a restart would only redial at once, a reboot changes nothing the platform refused). Local
faults still reboot. The hold is kept across a process restart on the same boot, and ends when
the line comes up or a re-check ends any other way (`release`, which restarts the outage
clock).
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
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from trishool_miner.agent.logs import log_event

log = logging.getLogger("trishool_miner.agent.watchdog")

EXIT_RESTART = 75
EXIT_REBOOT_FAILED = 76
CRASH_LIMIT = 3
GPU_FAULT_SAMPLES = 3
GPU_PROBE_TIMEOUT_S = 30.0
HOUR_S = 3600.0
FREEZE_AFTER_S = 120.0
FREEZE_LIMIT = 2
SAFETY_AFTER_S = 4 * HOUR_S
SAFETY_SPAN_S = HOUR_S
_BOOT_ID_PATH = "/proc/sys/kernel/random/boot_id"
_PROCESS_BOOT_ID = secrets.token_hex(16)

FAULT_GPU_BROKEN = "gpu_broken"
FAULT_GPU_GONE = "gpu_gone"
FAULT_CRASH_LOOP = "crash_loop"
FAULT_LOOP_FROZEN = "loop_frozen"
FAULT_REBOOT_LIMITED = "reboot_limited"
_FAULTS = frozenset(
    {
        FAULT_GPU_BROKEN,
        FAULT_GPU_GONE,
        FAULT_CRASH_LOOP,
        FAULT_LOOP_FROZEN,
    }
)

ReportFn = Callable[[str], None]
BusyProbe = Callable[[], bool]
GpuProbe = Callable[[], Awaitable[list[dict[str, Any]] | None]]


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


def _default_safety_offset_s() -> int:
    """Seconds after the 4-hour mark, chosen once per outage. 0 .. 3599."""
    return secrets.randbelow(int(SAFETY_SPAN_S))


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
        expect_gpus: bool = False,
        report_fn: ReportFn | None = None,
        busy_probe: BusyProbe | None = None,
        gpu_probe: GpuProbe | None = None,
        safety_offset_s: Callable[[], int] | None = None,
        freeze_poll_s: float = 1.0,
    ) -> None:
        # reboot_after used to reboot any outage. It no longer does. Callers still pass
        # TRISHOOL_REBOOT_AFTER_S so an old compose keeps loading.
        del reboot_after
        self.state_file = Path(state_file)
        self.restart_after = restart_after
        self._exit = exit_fn
        self._reboot = reboot_fn or make_reboot_fn()
        self._clock = clock
        self._wall = wall
        self.boot_id = boot_id or read_boot_id()
        self.expect_gpus = expect_gpus
        self._report = report_fn
        self._busy_probe = busy_probe
        self._gpu_probe = gpu_probe
        # A latched §12a hardware XID (the agent's per-boot latch): a confirmed GPU fault even
        # when nvidia-smi still answers and the ECC count is 0 (XID 94, 63, 74, 119…).
        self._hardware_fault: Callable[[], bool] | None = None
        self._safety_offset_s = safety_offset_s or _default_safety_offset_s
        self._freeze_poll_s = freeze_poll_s
        self._lock = threading.Lock()
        self._down_mono: float | None = None
        self._down_wall: float | None = None
        self._restarted = False
        self._safety_at: float | None = None
        self._safety_used = False
        self._held: str | None = None
        self._crashes: list[float] = []
        self._last_fault_reboot_wall: float | None = None
        self._proc_open = False
        self._exit_kind = ""
        self._gpu_bad: str | None = None
        self._gpu_bad_samples = 0
        self._reported: str | None = None
        self._loop_beat: float | None = None
        self._freeze_open = False
        self._freeze_at: list[float] = []
        self._freeze_stop = threading.Event()
        self._freeze_thread: threading.Thread | None = None
        self.pending_report: str | None = None
        self._load()

    def set_report(self, report_fn: ReportFn) -> None:
        self._report = report_fn

    # ---- persistence ------------------------------------------------------------------------

    def _load(self) -> None:
        try:
            state: Any = json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            return
        if not isinstance(state, dict):
            return
        crashes = state.get("crashes")
        if isinstance(crashes, list):
            self._crashes = [float(t) for t in crashes if isinstance(t, int | float)]
        last = state.get("last_fault_reboot_wall")
        if isinstance(last, int | float):
            self._last_fault_reboot_wall = float(last)
        self._proc_open = bool(state.get("proc_open", False))
        kind = state.get("exit_kind")
        self._exit_kind = kind if isinstance(kind, str) else ""
        if state.get("boot_id") != self.boot_id:
            return
        down = state.get("down_since_wall")
        if isinstance(down, int | float):
            self._down_wall = float(down)
            self._down_mono = self._clock() - max(0.0, self._wall() - self._down_wall)
            self._restarted = bool(state.get("restarted", False))
            held = state.get("held")
            self._held = held if isinstance(held, str) and held else None
        safety = state.get("safety_at_wall")
        if isinstance(safety, int | float):
            self._safety_at = float(safety)
        self._safety_used = bool(state.get("safety_used", False))

    def _snapshot(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "boot_id": self.boot_id,
            "crashes": self._crashes,
            "proc_open": self._proc_open,
            "exit_kind": self._exit_kind,
        }
        if self._last_fault_reboot_wall is not None:
            state["last_fault_reboot_wall"] = self._last_fault_reboot_wall
        if self._down_wall is not None:
            state["down_since_wall"] = self._down_wall
            state["restarted"] = self._restarted
            if self._held is not None:
                state["held"] = self._held
        if self._safety_at is not None:
            state["safety_at_wall"] = self._safety_at
            state["safety_used"] = self._safety_used
        return state

    def _persist(self) -> None:
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_file.with_name(f"{self.state_file.name}.{uuid.uuid4().hex}.tmp")
            with tmp.open("w") as fh:
                fh.write(json.dumps(self._snapshot()))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.state_file)
        except OSError:
            log_event(log, "watchdog_state_write_failed", level=logging.WARNING)

    def _prune(self, stamps: list[float], now: float) -> list[float]:
        return [t for t in stamps if now - t < HOUR_S]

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

    @property
    def held(self) -> str | None:
        """The permanent refusal the box is stood down for, while it re-checks on its own."""
        return self._held

    @property
    def exit_kind(self) -> str:
        return self._exit_kind

    @property
    def safety_at(self) -> float | None:
        return self._safety_at

    def mark_down(self) -> None:
        with self._lock:
            if self._down_mono is not None:
                return
            self._down_mono = self._clock()
            self._down_wall = self._wall()
            self._restarted = False
            self._safety_used = False
            self._held = None
            offset = min(max(int(self._safety_offset_s()), 0), int(SAFETY_SPAN_S) - 1)
            self._safety_at = self._down_wall + SAFETY_AFTER_S + offset
            self._persist()
        log_event(log, "line_down")

    def mark_up(self) -> None:
        with self._lock:
            was_down = self._down_mono is not None or self._down_wall is not None
            self._down_mono = None
            self._down_wall = None
            self._restarted = False
            self._safety_at = None
            self._safety_used = False
            self._held = None
            if was_down:
                self._persist()
        if was_down:
            log_event(log, "line_up")

    def hold(self, reason: str) -> None:
        """Stood down for a permanent refusal: no restart and no safety net while the box
        re-checks on its own schedule. Local faults still reboot."""
        with self._lock:
            if self._held == reason:
                return
            self._held = reason
            self._persist()
        log_event(log, "watchdog_held", reason=reason)

    def release(self) -> None:
        """A re-check ended some other way: the outage is the normal watchdog's again, timed
        from now, so hours stood down never become an instant restart or safety-net reboot."""
        with self._lock:
            if self._held is None:
                return
            self._held = None
            if self._down_mono is not None:
                self._down_mono = self._clock()
                self._down_wall = self._wall()
                self._restarted = False
                self._safety_used = False
                offset = min(max(int(self._safety_offset_s()), 0), int(SAFETY_SPAN_S) - 1)
                self._safety_at = self._down_wall + SAFETY_AFTER_S + offset
            self._persist()
        log_event(log, "watchdog_released")

    def mark_clean_shutdown(self) -> None:
        """A clean stop. The next start does not count it as a crash."""
        with self._lock:
            self._proc_open = False
            self._exit_kind = "clean"
            self._persist()

    def note_process_start(self) -> None:
        """Count an unexpected death of the previous process, then reboot on the third in an hour.

        Exit 75 and a clean shutdown are not deaths. The count survives a new boot id.
        """
        fault = False
        with self._lock:
            now = self._wall()
            if self._proc_open and self._exit_kind == "running":
                self._crashes.append(now)
            self._crashes = self._prune(self._crashes, now)
            self._proc_open = True
            self._exit_kind = "running"
            self._persist()
            fault = len(self._crashes) >= CRASH_LIMIT
        if fault:
            self._fault(FAULT_CRASH_LOOP)

    def set_hardware_fault(self, probe: Callable[[], bool]) -> None:
        self._hardware_fault = probe

    def _latched(self) -> bool:
        probe = self._hardware_fault
        if probe is None:
            return False
        try:
            return bool(probe())
        except Exception:
            log.debug("hardware_fault_probe_failed", exc_info=True)
            return False

    def note_gpus(self, health: list[dict[str, Any]] | None) -> None:
        """One gpu_health sample. None or an empty list means the probe failed or saw none.
        A fault needs GPU_FAULT_SAMPLES bad samples in a row, none of them during a load."""
        bad = _gpu_fault(health) if self.expect_gpus else None
        if bad is None and self.expect_gpus and self._latched():
            bad = FAULT_GPU_BROKEN
        busy = self._is_busy()
        with self._lock:
            if bad is None or busy:
                self._gpu_bad, self._gpu_bad_samples = None, 0
                return
            self._gpu_bad_samples = self._gpu_bad_samples + 1 if self._gpu_bad == bad else 1
            self._gpu_bad = bad

    def _is_busy(self) -> bool:
        probe = self._busy_probe
        if probe is None:
            return False
        try:
            return bool(probe())
        except Exception:
            log.debug("busy_probe_failed", exc_info=True)
            return False

    def beat(self) -> None:
        """The asyncio loop is moving. The freeze thread reads this stamp."""
        with self._lock:
            self._loop_beat = self._clock()
            self._freeze_open = False

    def check_freeze(self) -> None:
        """One continuous stall is one episode. The loop must move before another counts.
        A stall during a load is not counted."""
        fault = False
        busy = self._is_busy()
        with self._lock:
            if self._loop_beat is None:
                return
            stalled = self._clock() - self._loop_beat >= FREEZE_AFTER_S
            if not stalled:
                self._freeze_open = False
                return
            if self._freeze_open or busy:
                return
            self._freeze_open = True
            now = self._wall()
            self._freeze_at.append(now)
            self._freeze_at = self._prune(self._freeze_at, now)
            fault = len(self._freeze_at) >= FREEZE_LIMIT
        if fault:
            self._fault(FAULT_LOOP_FROZEN)

    def check(self) -> None:
        fault: str | None = None
        restart = False
        safety = False
        busy = self._is_busy()
        with self._lock:
            fault = self._gpu_fault_locked()
            if fault is None:
                self._reported = None
            if fault is None and self._down_mono is not None and self._held is None:
                elapsed = self._clock() - self._down_mono
                # A load keeps the process: exiting would lose it. Restart once it ends.
                if elapsed >= self.restart_after and not self._restarted and not busy:
                    self._restarted = True
                    self._proc_open = False
                    self._exit_kind = "restart"
                    self._persist()
                    restart = True
                elif (
                    not self._safety_used
                    and self._safety_at is not None
                    and self._wall() >= self._safety_at
                ):
                    self._safety_used = True
                    self._proc_open = False
                    self._exit_kind = "reboot"
                    self._persist()
                    safety = True
        if fault is not None:
            self._fault(fault)
            return
        if restart:
            log_event(log, "watchdog_restart", level=logging.WARNING)
            self._exit(EXIT_RESTART)
            return
        if safety:
            self._reboot_now("safety_net")

    def _gpu_fault_locked(self) -> str | None:
        if self._gpu_bad is not None and self._gpu_bad_samples >= GPU_FAULT_SAMPLES:
            return self._gpu_bad
        return None

    def _fault(self, code: str) -> None:
        if code not in _FAULTS:
            return
        report: str | None = None
        reboot = False
        with self._lock:
            now = self._wall()
            limited = (
                self._last_fault_reboot_wall is not None
                and now - self._last_fault_reboot_wall < HOUR_S
            )
            if limited:
                if self._reported == code:
                    return
                self._reported = code
                self.pending_report = FAULT_REBOOT_LIMITED
                report = FAULT_REBOOT_LIMITED
                log_event(log, "fault_kept", level=logging.WARNING, code=code)
            else:
                self._last_fault_reboot_wall = now
                self._proc_open = False
                self._exit_kind = "reboot"
                self._persist()
                reboot = True
        if report is not None:
            self._emit(report)
            return
        if reboot:
            self._reboot_now(code)

    def _emit(self, code: str) -> None:
        fn = self._report
        if fn is not None:
            with contextlib.suppress(Exception):
                fn(code)

    def _reboot_now(self, code: str) -> None:
        log_event(log, "reboot", level=logging.WARNING, code=code)
        ok = False
        with contextlib.suppress(Exception):
            ok = self._reboot()
        if not ok:
            log_event(log, "reboot_failed", level=logging.ERROR, code=code)
            self._exit(EXIT_REBOOT_FAILED)

    # ---- loop -------------------------------------------------------------------------------

    def start_freeze_thread(self) -> None:
        """A thread, not an asyncio task: a frozen loop cannot notice itself."""
        with self._lock:
            if self._freeze_thread is not None and self._freeze_thread.is_alive():
                return
            self._freeze_stop.clear()
            self._freeze_thread = threading.Thread(
                target=self._freeze_loop, name="watchdog-freeze", daemon=True
            )
            self._freeze_thread.start()

    def stop_freeze_thread(self) -> None:
        self._freeze_stop.set()
        thread = self._freeze_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)

    def _freeze_loop(self) -> None:
        while not self._freeze_stop.wait(self._freeze_poll_s):
            self.check_freeze()

    async def run(self, interval: float = 5.0) -> None:
        self.start_freeze_thread()
        try:
            while True:
                self.beat()
                await self._sample()
                self.check()
                self.beat()
                await asyncio.sleep(interval)
        finally:
            self.stop_freeze_thread()

    async def _sample(self) -> None:
        if self.expect_gpus and self._gpu_probe is not None:
            # Bounded, so a hung nvidia-smi is a failed sample, never a frozen-loop reboot.
            try:
                health = await asyncio.wait_for(self._gpu_probe(), GPU_PROBE_TIMEOUT_S)
            except Exception:
                log.debug("gpu_probe_failed", exc_info=True)
                health = None
            self.note_gpus(health)


def _gpu_fault(health: list[dict[str, Any]] | None) -> str | None:
    """What one sample shows: no GPUs (the probe failed or saw none) or an uncorrected ECC
    error. Temperature, throttling and XIDs are reported, never a reboot."""
    if not health:
        return FAULT_GPU_GONE
    for item in health:
        ecc = item.get("ecc_errors") or 0
        if isinstance(ecc, bool) or not isinstance(ecc, int | float):
            continue
        if ecc > 0:
            return FAULT_GPU_BROKEN
    return None
