"""GPU inventory and health from nvidia-smi. Every run is bounded by a timeout."""

from __future__ import annotations

import asyncio
import contextlib
import re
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


async def gpu_inventory(runner: Runner | None = None) -> list[dict[str, Any]]:
    run = runner or default_runner
    code, out = await run(
        ["nvidia-smi", f"--query-gpu={INVENTORY_QUERY}", "--format=csv,noheader,nounits"]
    )
    if code != 0:
        return []
    cc_code, cc_out = await run(["nvidia-smi", "conf-compute", "-f"])
    cc_mode = parse_cc_mode(cc_out) if cc_code == 0 else None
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
