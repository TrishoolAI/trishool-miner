"""Whole-box health for the heartbeat (night7, 7 Dec): GPU through NVML, the machine's CPU, RAM
and free disk. Whole numbers only, never request or customer data.

NVML is read in a worker thread with a short deadline: the calls take microseconds, but the
first nvmlInit can stall on a GPU busy serving (GpuTools notes 20 s for nvidia-smi). A read
that misses its deadline is skipped and the next one waits until it ends, so the heartbeat
never blocks and two reads never pile up. Any NVML failure only drops the GPU fields.
Handles are opened once and kept. Never runs nvidia-smi.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import threading
from collections.abc import Callable
from typing import Any

log = logging.getLogger("trishool_miner.agent.health")
NVML_DEADLINE_S = 2.0
# Throttle reasons (NVML clocksEventReasons bits): thermal and power, as yes/no.
_THERMAL_BITS = 0x20 | 0x40  # sw_thermal_slowdown, hw_thermal_slowdown
_POWER_BITS = 0x4 | 0x80  # sw_power_cap, hw_power_brake_slowdown


class NvmlReader:
    """Whole-box GPU figures: use (mean), memory used/total (sum), temperature (max), power
    (sum), throttle flags (any GPU), uncorrected ECC errors (sum). {} when NVML can't be read."""

    def __init__(self, nvml: Any = None) -> None:
        self._nvml = nvml
        self._handles: list[Any] | None = None
        self._busy = threading.Lock()
        self._broken = False

    def _lib(self) -> Any:
        if self._nvml is None:
            import pynvml  # nvidia-ml-py: ctypes over the driver's libnvidia-ml

            self._nvml = pynvml
        return self._nvml

    def _read(self) -> dict[str, int]:
        if not self._busy.acquire(blocking=False):
            return {}  # an earlier read is still stuck in the driver: skip this one
        try:
            nv = self._lib()
            if self._handles is None:
                nv.nvmlInit()
                self._handles = [
                    nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())
                ]
            if not self._handles:
                return {}
            util, used, total, temp, power, thermal, powercap, ecc = [], 0, 0, [], 0, 0, 0, 0
            for h in self._handles:
                util.append(nv.nvmlDeviceGetUtilizationRates(h).gpu)
                mem = nv.nvmlDeviceGetMemoryInfo(h)
                used += mem.used
                total += mem.total
                temp.append(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
                power += nv.nvmlDeviceGetPowerUsage(h)  # milliwatts
                reasons_fn = (
                    getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None)
                    or nv.nvmlDeviceGetCurrentClocksThrottleReasons
                )
                reasons = reasons_fn(h)
                thermal |= int(bool(reasons & _THERMAL_BITS))
                powercap |= int(bool(reasons & _POWER_BITS))
                with contextlib.suppress(Exception):  # ECC off or not supported: no count
                    ecc += nv.nvmlDeviceGetTotalEccErrors(
                        h, nv.NVML_MEMORY_ERROR_TYPE_UNCORRECTED, nv.NVML_VOLATILE_ECC
                    )
            return {
                "gpu_util_pct": min(100, max(0, round(sum(util) / len(util)))),
                "gpu_mem_used_mib": used // (1024 * 1024),
                "gpu_mem_total_mib": total // (1024 * 1024),
                "gpu_temp_c": max(0, max(temp)),
                "gpu_power_w": power // 1000,
                "gpu_throttle_thermal": thermal,
                "gpu_throttle_power": powercap,
                "gpu_ecc_errors": max(0, ecc),
            }
        except Exception:
            log.debug("nvml_read_failed", exc_info=True)
            self._handles = None  # init again next time
            return {}
        finally:
            self._busy.release()

    async def read(self) -> dict[str, int]:
        if self._broken:
            return {}
        try:
            return await asyncio.wait_for(asyncio.to_thread(self._read), NVML_DEADLINE_S)
        except TimeoutError:
            return {}
        except Exception:
            log.debug("nvml_unavailable", exc_info=True)
            return {}


class MachineReader:
    """Box CPU % (since the last read), RAM used, free and total disk and boot time
    (`box_booted_at`, unix seconds, /proc/stat btime: a fixed time, not a ticking uptime), from
    /proc and statvfs."""

    def __init__(self, disk_path: str = "/", read_file: Callable[[str], str] | None = None) -> None:
        self._disk = disk_path
        self._read_file = read_file or _read_text
        self._last: tuple[int, int] | None = None

    def read(self) -> dict[str, int]:
        out: dict[str, int] = {}
        stat = ""
        with contextlib.suppress(Exception):
            stat = self._read_file("/proc/stat")
        with contextlib.suppress(Exception):
            for line in stat.splitlines():
                if line.startswith("btime "):
                    out["box_booted_at"] = int(line.split()[1])
        with contextlib.suppress(Exception):
            cpu = [int(x) for x in stat.splitlines()[0].split()[1:]]
            idle, total = cpu[3] + (cpu[4] if len(cpu) > 4 else 0), sum(cpu)
            if self._last is not None and total > self._last[1]:
                busy = 1 - (idle - self._last[0]) / (total - self._last[1])
                out["box_cpu_pct"] = min(100, max(0, round(busy * 100)))
            self._last = (idle, total)
        with contextlib.suppress(Exception):
            info = {}
            for line in self._read_file("/proc/meminfo").splitlines():
                name, _, rest = line.partition(":")
                info[name] = int(rest.split()[0])
            out["box_ram_used_mib"] = max(0, (info["MemTotal"] - info["MemAvailable"]) // 1024)
        with contextlib.suppress(Exception):
            disk = shutil.disk_usage(self._disk)
            out["box_disk_free_gib"] = disk.free // (1024**3)
            out["box_disk_total_gib"] = disk.total // (1024**3)
        return out


def _read_text(path: str) -> str:
    with open(path) as f:
        return f.read()
