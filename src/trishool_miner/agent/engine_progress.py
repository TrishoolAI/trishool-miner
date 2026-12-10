"""What the box says while its engine starts (out-of-step N2, N3, N5): GPU memory loaded since the
start began, the engine's phase from a fixed list, and how long no sign of life has moved.

Signs of life, any one enough: GPU memory used, GPU use or GPU power changes; the engine's CPU
time rises; the phase or its counter changes. With no reading at all nothing is said about idle
(an absent signal is no information, never "stuck"). Never fails a start: `would_give_up` only
reports (N5 ships log-only).
"""

from __future__ import annotations

from typing import Any

from trishool_miner.protocol.messages import ENGINE_PHASES

MIB = 1024 * 1024
NO_PROGRESS_WINDOW_S = 600.0
_GPU_SIGNS = ("gpu_mem_used_mib", "gpu_util_pct", "gpu_power_w")


class EngineStartWatch:
    def __init__(self, now: float, window_s: float = NO_PROGRESS_WINDOW_S) -> None:
        self._window_s = window_s
        self._baseline_mib: int | None = None
        self._signs: tuple[Any, ...] | None = None
        self._moved_at = now
        self._fresh = False

    def observe(self, gpu: dict[str, int], engine: dict[str, Any], now: float) -> dict[str, Any]:
        """`gpu`: the NVML reader's whole-box fields ({} when unread). `engine`: the
        supervisor's start progress ({} when it has none)."""
        fields: dict[str, Any] = {}
        used, total = gpu.get("gpu_mem_used_mib"), gpu.get("gpu_mem_total_mib")
        if isinstance(used, int) and isinstance(total, int):
            if self._baseline_mib is None:
                self._baseline_mib = used
            fields["gpu_mem_loaded_bytes"] = max(0, used - self._baseline_mib) * MIB
            fields["gpu_mem_total_bytes"] = total * MIB
        phase = engine.get("phase")
        if phase in ENGINE_PHASES:
            fields["engine_phase"] = phase
            if _count(engine.get("done")) and _count(engine.get("total")):
                fields["engine_phase_done"] = engine["done"]
                fields["engine_phase_total"] = engine["total"]
        signs = (
            *(gpu.get(name) for name in _GPU_SIGNS),
            engine.get("cpu_ticks"),
            fields.get("engine_phase"),
            fields.get("engine_phase_done"),
        )
        # A reading with no sign at all (every read missed) says nothing: no idle_s, and no
        # give-up while it lasts. A sign missing from one read alone carries its last value.
        self._fresh = any(sign is not None for sign in signs)
        if not self._fresh:
            return fields
        if self._signs is not None:
            signs = tuple(
                earlier if sign is None else sign
                for sign, earlier in zip(signs, self._signs, strict=True)
            )
        if all(sign is None for sign in signs):
            return fields
        if signs != self._signs:
            if self._signs is not None:
                self._moved_at = now
            self._signs = signs
        fields["idle_s"] = max(0, int(now - self._moved_at))
        return fields

    def would_give_up(self, now: float) -> bool:
        return self._fresh and now - self._moved_at >= self._window_s


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
