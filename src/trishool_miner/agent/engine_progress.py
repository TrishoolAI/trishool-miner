"""What the box says while its engine starts (out-of-step N2, N3, N5): GPU memory loaded since the
start began, the engine's phase from a fixed list, and how long no sign of life has moved.

Signs of life, any one enough (slow vs stuck U1): GPU memory used changes; GPU use moves by
GPU_UTIL_STEP_PCT or power by GPU_POWER_STEP_W (smaller moves are sensor noise); the engine's CPU
time rises by at least MIN_CPU_TICKS_PER_S on average (an idle process's background ticks are
not work; a cold CPU start burns whole cores, so it is never idle); the phase or its counter
changes. With no reading at all nothing is said about idle (an absent signal is no information,
never "stuck"). `would_give_up` says the window passed; the runtime acts on it.
"""

from __future__ import annotations

from typing import Any

from trishool_miner.protocol.messages import ENGINE_PHASES

MIB = 1024 * 1024
NO_PROGRESS_WINDOW_S = 600.0
GPU_UTIL_STEP_PCT = 5
GPU_POWER_STEP_W = 10
# Clock ticks are 1/100 s: one tick a second is 1 % of one core.
MIN_CPU_TICKS_PER_S = 1.0
# The smallest change of each sign that counts as life.
_STEPS: dict[str, int] = {
    "gpu_mem_used_mib": 1,
    "gpu_util_pct": GPU_UTIL_STEP_PCT,
    "gpu_power_w": GPU_POWER_STEP_W,
}


class EngineStartWatch:
    def __init__(self, now: float, window_s: float = NO_PROGRESS_WINDOW_S) -> None:
        self._window_s = window_s
        self._baseline_mib: int | None = None
        # The last value of each sign that counted, and the CPU ticks last counted with when.
        self._marks: dict[str, Any] = {}
        self._cpu_mark: tuple[int, float] | None = None
        self._seen = False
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
        signs = {name: gpu.get(name) for name in _STEPS}
        signs["engine_phase"] = fields.get("engine_phase")
        signs["engine_phase_done"] = fields.get("engine_phase_done")
        cpu = engine.get("cpu_ticks")
        cpu = cpu if _count(cpu) else None
        # A reading with no sign at all (every read missed) says nothing: no idle_s, and no
        # give-up while it lasts. A sign missing from one read alone keeps its last value.
        self._fresh = cpu is not None or any(sign is not None for sign in signs.values())
        if not self._fresh:
            return fields
        moved = self._signs_moved(signs)
        moved = self._cpu_moved(cpu, now) or moved
        if moved and self._seen:
            self._moved_at = now
        self._seen = True
        fields["idle_s"] = max(0, int(now - self._moved_at))
        return fields

    def would_give_up(self, now: float) -> bool:
        return self._fresh and now - self._moved_at >= self._window_s

    def restarted(self, now: float) -> None:
        """The engine was restarted: its window starts again (U1 gives it one more)."""
        self._moved_at = now

    def _signs_moved(self, signs: dict[str, Any]) -> bool:
        moved = False
        for name, value in signs.items():
            if value is None:
                continue
            mark = self._marks.get(name)
            if mark is None or _changed(name, mark, value):
                self._marks[name] = value
                moved = True
        return moved

    def _cpu_moved(self, cpu: int | None, now: float) -> bool:
        if cpu is None:
            return False
        if self._cpu_mark is None:
            self._cpu_mark = (cpu, now)
            return True
        ticks, at = self._cpu_mark
        if cpu > ticks and cpu - ticks >= MIN_CPU_TICKS_PER_S * (now - at):
            self._cpu_mark = (cpu, now)
            return True
        return False


def _changed(name: str, mark: Any, value: Any) -> bool:
    step = _STEPS.get(name)
    if step is None:
        return bool(value != mark)
    return abs(value - mark) >= step


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
