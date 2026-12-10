"""GPU XID errors for the heartbeat: `gpu_xid_errors` (how many since the agent started watching)
and `gpu_xid_last` (the most severe GPU's most recent XID code; 0 = none yet).

Source, in order: NVML XID events (nvmlDeviceRegisterEvents with XidCriticalError, waited on in
a guarded background thread), else `NVRM: Xid` lines in the kernel log, read here (/dev/kmsg,
from boot) or, where this non-root agent may not read it (dstack's kernel restricts it to
CAP_SYSLOG), relayed by the engine supervisor in `xid.json`; else nothing: the fields are then
left out, never sent as zero. Which source works is logged
once and reported as `gpu_xid_source` (nvml | kmsg | none). Only the XID code and which GPU are
kept; the rest of a kernel line (process names, addresses) is never stored or logged.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trishool_miner.agent.engine import controlfile as cf
from trishool_miner.agent.logs import log_event

log = logging.getLogger("trishool_miner.agent.xid")

KMSG_PATH = "/dev/kmsg"
EVENT_WAIT_MS = 1000
ENGINE_POLL_S = 2.0
# An engine image without the XID follower never writes xid.json: say "none" after this long
# (and keep looking, so a later report still counts).
ENGINE_WAIT_S = 30.0
NVML, KMSG, NONE = "nvml", "kmsg", "none"

# Severity (NVIDIA's XID catalogue): the box reports the worst GPU's last XID. 3 = the GPU or its
# memory is lost or corrupt (a drain); 2 = a hardware fault the driver contained; 1 = usually the
# application (a bad kernel, a page fault); anything not listed counts as 1.
_SEVERITY: dict[int, int] = {
    **dict.fromkeys((48, 61, 62, 64, 74, 79, 92, 95, 119, 120, 123, 140), 3),
    **dict.fromkeys((63, 94, 121, 154), 2),
}


# Design §12a's hardware faults: never self-healed, back only through a fresh join. The platform
# owns this list; it is not the severity table above (which only picks the XID to report).
HARDWARE_FAULT_XIDS = cf.HARDWARE_FAULT_XIDS


def severity(code: int) -> int:
    return _SEVERITY.get(code, 1)


def latch_fault(latched: int, code: int) -> int:
    """The latched fault after `code` (vectors rev 12.1): the first §12a XID stays; nothing
    later replaces or hides it."""
    if latched or code not in HARDWARE_FAULT_XIDS:
        return latched
    return code


def first_fault_since_boot(control_dir: Path) -> int | None:
    """The engine's since-boot kernel-log report reduced to the first §12a XID (by arrival), 0
    = none; None when there is no readable since-boot report. Used only at join, before this
    agent's own watcher has started. An older engine keeps no latch, only each GPU's last code:
    then it is a floor."""
    doc = cf.read_xid(control_dir)
    if doc is None or doc["source"] != KMSG:
        return None
    faults = sorted(_engine_fault(entry) for entry in doc["gpus"].values())
    found = [(seq, fault) for seq, fault in faults if fault]
    return found[0][1] if found else 0


def _engine_fault(entry: dict[str, int]) -> tuple[int, int]:
    """(when, which) of one GPU's first fault in the engine's report; fault 0 = none."""
    if entry.get("fault"):
        return entry.get("fault_seq", entry["seq"]), entry["fault"]
    return entry["seq"], latch_fault(0, entry["last"])


@dataclass
class _Gpu:
    count: int = 0
    last: int = 0
    seq: int = 0  # when `last` arrived, for ties between GPUs of the same severity
    fault: int = 0  # the first hardware-fault XID this GPU reported (latched; 0 = none)
    fault_seq: int = 0  # when it arrived: across GPUs the earliest fault is the box's first


class XidWatcher:
    """Collects XIDs per GPU and reduces them to the box. Thread-safe; `snapshot()` never blocks
    on the driver."""

    def __init__(
        self,
        nvml: Any = None,
        open_kmsg: Callable[[], Iterable[str]] | None = None,
        *,
        control_dir: Path | None = None,
        engine_poll_s: float = ENGINE_POLL_S,
        engine_wait_s: float = ENGINE_WAIT_S,
    ) -> None:
        self._nvml = nvml
        self._open_kmsg = open_kmsg or _open_kmsg
        self._control_dir = control_dir
        self._engine_poll_s = engine_poll_s
        self._engine_wait_s = engine_wait_s
        self._lock = threading.Lock()
        self._gpus: dict[str, _Gpu] = {}
        self._seq = 0
        self.source: str | None = None  # None while deciding, then NVML | KMSG | NONE
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---- collecting ---------------------------------------------------------------------------

    def record(self, gpu: str, code: int) -> None:
        with self._lock:
            self._seq += 1
            state = self._gpus.setdefault(gpu, _Gpu())
            state.count += 1
            state.last, state.seq = code, self._seq
            if not state.fault and code in HARDWARE_FAULT_XIDS:
                state.fault_seq = self._seq
            state.fault = latch_fault(state.fault, code)

    def _decide(self, source: str) -> None:
        with self._lock:
            if self.source == source:
                return
            self.source = source
        log_event(log, "xid_source", source=source)

    def snapshot(self) -> dict[str, int]:
        """The heartbeat fields; {} while no source works (unknown is not zero)."""
        with self._lock:
            if self.source not in (NVML, KMSG):
                return {}
            worst = max(self._gpus.values(), key=lambda g: (severity(g.last), g.seq), default=None)
            return {
                "gpu_xid_errors": sum(g.count for g in self._gpus.values()),
                "gpu_xid_last": worst.last if worst is not None else 0,
            }

    def hardware_fault(self) -> int:
        """The first GPU hardware fault XID seen since the agent started (latched), else 0. Then
        nothing on the box retries: a restart or reload can't fix a GPU (design §12a)."""
        with self._lock:
            latched = [(gpu.fault_seq, gpu.fault) for gpu in self._gpus.values() if gpu.fault]
            return min(latched)[1] if latched else 0

    def knows_since_boot(self) -> bool:
        """Its XIDs cover the whole boot: the kernel log is read from boot (here or by the
        engine). NVML events count only from when this agent started."""
        with self._lock:
            return self.source == KMSG

    def _relayed(self, gpu: str, entry: dict[str, int]) -> _Gpu:
        """One GPU from the engine's report. A fault seen on an earlier poll stays latched; else
        the engine's own latch, which saw every line; else its last code (an older engine)
        (called with the lock held)."""
        earlier = self._gpus.get(gpu)
        if earlier is not None and earlier.fault:
            fault_seq, fault = earlier.fault_seq, earlier.fault
        else:
            fault_seq, fault = _engine_fault(entry)
        return _Gpu(entry["count"], entry["last"], entry["seq"], fault, fault_seq)

    # ---- the background thread ----------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._guarded, name="xid-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _guarded(self) -> None:
        """The thread body: a failure ends the watching (fields left out), never the agent."""
        try:
            self.run()
        except Exception:
            log.warning("xid_watch_stopped", exc_info=True)
            self._decide(NONE)

    def run(self) -> None:
        try:
            event_set = self._register_events()
        except Exception:
            log.info("xid_events_unavailable", exc_info=True)  # e.g. not supported in the CVM
        else:
            self._wait_events(event_set)
            return
        if self._follow_kmsg():
            return
        if self._control_dir is not None:
            self._follow_engine(self._control_dir)
            return
        self._decide(NONE)

    # ---- NVML events --------------------------------------------------------------------------

    def _lib(self) -> Any:
        if self._nvml is None:
            import pynvml  # nvidia-ml-py: ctypes over the driver's libnvidia-ml

            self._nvml = pynvml
        return self._nvml

    def _register_events(self) -> Any:
        nv = self._lib()
        nv.nvmlInit()
        count = nv.nvmlDeviceGetCount()
        if count == 0:
            raise RuntimeError("no GPUs")
        event_set = nv.nvmlEventSetCreate()
        for index in range(count):
            nv.nvmlDeviceRegisterEvents(
                nv.nvmlDeviceGetHandleByIndex(index), nv.nvmlEventTypeXidCriticalError, event_set
            )
        self._decide(NVML)
        return event_set

    def _wait_events(self, event_set: Any) -> None:
        nv = self._lib()
        wait = getattr(nv, "nvmlEventSetWait_v2", None) or nv.nvmlEventSetWait
        try:
            while not self._stop.is_set():
                try:
                    data = wait(event_set, EVENT_WAIT_MS)
                except nv.NVMLError as exc:
                    if getattr(exc, "value", None) == nv.NVML_ERROR_TIMEOUT:
                        continue  # a quiet second: look at the stop flag, wait again
                    raise
                if data.eventType & nv.nvmlEventTypeXidCriticalError:
                    self.record(str(nv.nvmlDeviceGetIndex(data.device)), int(data.eventData))
        finally:
            nv.nvmlEventSetFree(event_set)

    # ---- kernel log fallback ------------------------------------------------------------------

    def _follow_kmsg(self) -> bool:
        """False when this process may not read the kernel log."""
        try:
            lines = self._open_kmsg()
        except OSError:
            log.info("xid_kmsg_unavailable", exc_info=True)
            return False
        self._decide(KMSG)
        for line in lines:
            if self._stop.is_set() or not line:
                return True  # stopped, or the end of a log that is not a live kmsg
            found = cf.parse_xid(line)
            if found is not None:
                self.record(*found)
        return True

    # ---- the engine supervisor's relay --------------------------------------------------------

    def _follow_engine(self, control_dir: Path) -> None:
        waited = 0.0
        while not self._stop.is_set():
            doc = cf.read_xid(control_dir)
            if doc is not None and doc["source"] == KMSG:
                with self._lock:
                    self._gpus = {gpu: self._relayed(gpu, e) for gpu, e in doc["gpus"].items()}
                self._decide(KMSG)
            elif doc is not None or waited >= self._engine_wait_s:
                self._decide(NONE)
            self._stop.wait(self._engine_poll_s)
            waited += self._engine_poll_s


def _open_kmsg() -> Iterable[str]:
    """Kernel log records from boot, then new ones as they arrive (reads block until then)."""
    handle = open(KMSG_PATH, encoding="utf-8", errors="replace")  # noqa: SIM115 (a generator owns it)

    def lines() -> Iterable[str]:
        with handle:
            while True:
                try:
                    yield handle.readline()
                except OSError:  # EPIPE: records overwritten while reading; carry on
                    continue

    return lines()
