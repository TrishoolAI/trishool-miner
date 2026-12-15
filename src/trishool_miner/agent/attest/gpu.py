"""GPU inventory and health from nvidia-smi. Every run is bounded by a timeout, and GpuTools
is the box's one owner of it: one run at a time, results kept, so a GPU busy serving never
makes a proof or a heartbeat wait on the driver."""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

Runner = Callable[[list[str]], Awaitable[tuple[int, str]]]

INVENTORY_QUERY = "index,name,uuid,memory.total"
HEALTH_QUERY = (
    "index,temperature.gpu,power.draw,memory.used,"
    "ecc.errors.uncorrected.volatile.total,clocks_throttle_reasons.active"
)

# Throttle bits reported as reasons; bit 0x1 (gpu_idle) is benign and omitted.
_THROTTLE_BITS = (
    (0x2, "applications_clocks_setting"),
    (0x4, "sw_power_cap"),
    (0x8, "hw_slowdown"),
    (0x10, "sync_boost"),
    (0x20, "sw_thermal_slowdown"),
    (0x40, "hw_thermal_slowdown"),
    (0x80, "hw_power_brake_slowdown"),
    (0x100, "display_clocks_setting"),
)


NVIDIA_SMI_TIMEOUT_S = 15.0
EXIT_TIMED_OUT = 124
# GpuTools: each run is killed after 20 s (NVML init can stall for that long on a busy GPU);
# a health sample younger than 10 s is reused. Inventory and CC mode are fixed for the VM's
# life (GPUs are assigned when it starts), so one good answer is kept for good.
GPU_TOOL_TIMEOUT_S = 20.0
HEALTH_FRESH_S = 10.0


async def default_runner(
    argv: list[str], timeout_s: float = NVIDIA_SMI_TIMEOUT_S
) -> tuple[int, str]:
    """Run nvidia-smi. A run past timeout_s is killed and fails (124): a wedged GPU driver can
    hang it for minutes, and the heartbeat and watchdog both wait on it."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
    except OSError:
        return 127, ""
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout_s)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), 5.0)
        return EXIT_TIMED_OUT, ""
    return proc.returncode or 0, out.decode(errors="replace")


class GpuTools:
    """A Runner that owns nvidia-smi for the whole box: at most one run in flight, each killed
    after GPU_TOOL_TIMEOUT_S. A good answer is kept: inventory and CC mode for good, anything
    else for HEALTH_FRESH_S. While a run is in flight, a caller that has an older answer gets
    it at once instead of queueing; only a caller with nothing yet waits. A failed run is
    returned as it is (never hidden behind an older good answer), so the watchdog still sees a
    GPU that stopped answering."""

    def __init__(
        self,
        runner: Runner | None = None,
        *,
        timeout_s: float = GPU_TOOL_TIMEOUT_S,
        fresh_s: float = HEALTH_FRESH_S,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._run = runner or (lambda argv: default_runner(argv, timeout_s))
        self._fresh_s = fresh_s
        self._monotonic = monotonic
        self._lock = asyncio.Lock()
        self._kept: dict[tuple[str, ...], tuple[float, tuple[int, str]]] = {}

    async def __call__(self, argv: list[str]) -> tuple[int, str]:
        key = tuple(argv)
        kept = self._kept.get(key)
        if kept is not None and (self._fresh(key, kept[0]) or self._lock.locked()):
            return kept[1]
        async with self._lock:
            kept = self._kept.get(key)
            if kept is not None and self._fresh(key, kept[0]):
                return kept[1]
            result = await self._run(argv)
            # Only nvidia-smi answers are kept: anything else (nvattest) is bound to one
            # challenge's nonce, so keeping it would grow without end and replay a one-shot proof.
            if result[0] == 0 and key[:1] == ("nvidia-smi",):
                self._kept[key] = (self._monotonic(), result)
            return result

    def _fresh(self, key: tuple[str, ...], at: float) -> bool:
        return _is_fixed(key) or self._monotonic() - at < self._fresh_s


def _is_fixed(argv: tuple[str, ...]) -> bool:
    return f"--query-gpu={INVENTORY_QUERY}" in argv or "conf-compute" in argv


def _na(value: str) -> bool:
    v = value.strip()
    return v == "" or v.startswith("[") or v.lower() in {"n/a", "not supported"}


def _float(value: str) -> float | None:
    if _na(value):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _int(value: str) -> int | None:
    f = _float(value)
    return None if f is None else int(f)


def parse_cc_mode(output: str) -> str | None:
    m = re.search(r"CC\s+status\s*:\s*(\w+)", output, re.IGNORECASE)
    if m:
        return m.group(1).lower()
    m = re.search(r"CC\s+(?:mode|state)\s*:\s*(\w+)", output, re.IGNORECASE)
    return m.group(1).lower() if m else None


MULTI_GPU_MODE_LIMIT = 64


def parse_multi_gpu_mode(output: str) -> str | None:
    """`nvidia-smi conf-compute -q`'s "Multi-GPU Mode" line (e.g. "Protected PCIe"), as printed.
    NVIDIA documents only some of its values, so the text is kept, cut to a bounded length."""
    m = re.search(r"Multi-GPU\s+Mode\s*:[ \t]*([^\n]*)", output, re.IGNORECASE)
    if m is None or _na(m.group(1)):
        return None
    return m.group(1).strip()[:MULTI_GPU_MODE_LIMIT]


async def gpu_inventory(runner: Runner | None = None) -> list[dict[str, Any]]:
    run = runner or default_runner
    code, out = await run(
        ["nvidia-smi", f"--query-gpu={INVENTORY_QUERY}", "--format=csv,noheader,nounits"]
    )
    if code != 0:
        return []
    cc_code, cc_out = await run(["nvidia-smi", "conf-compute", "-f"])
    cc_mode = parse_cc_mode(cc_out) if cc_code == 0 else None
    # Multi-GPU mode (Hopper PPCIe, Blackwell multi-GPU) is only in -q (nvidia-smi 570 on).
    query_code, query_out = await run(["nvidia-smi", "conf-compute", "-q"])
    multi_gpu_mode = parse_multi_gpu_mode(query_out) if query_code == 0 else None
    items: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        index, mem = _int(parts[0]), _int(parts[-1])
        if index is None:
            continue
        items.append(
            {
                "index": index,
                "name": ",".join(parts[1:-2]),
                "uuid": parts[-2],
                "memory_mib": mem or 0,
                "cc_mode": cc_mode,
                "multi_gpu_mode": multi_gpu_mode,
            }
        )
    return items


def decode_throttle(value: str) -> list[str]:
    if _na(value):
        return []
    try:
        mask = int(value.strip(), 0)
    except ValueError:
        return []
    return [name for bit, name in _THROTTLE_BITS if mask & bit]


async def gpu_health(runner: Runner | None = None) -> list[dict[str, Any]]:
    """Heartbeat gpu_health entries. xid_errors is always 0: XIDs need dmesg, which the
    container cannot read."""
    run = runner or default_runner
    code, out = await run(
        ["nvidia-smi", f"--query-gpu={HEALTH_QUERY}", "--format=csv,noheader,nounits"]
    )
    if code != 0:
        return []
    result: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        index = _int(parts[0])
        if index is None:
            continue
        result.append(
            {
                "index": index,
                "xid_errors": 0,
                "ecc_errors": _int(parts[4]) or 0,
                "throttle_reasons": decode_throttle(parts[5]),
                "temp_c": _int(parts[1]),
                "power_w": _int(parts[2]),
                "mem_used_mib": _int(parts[3]),
            }
        )
    return result
