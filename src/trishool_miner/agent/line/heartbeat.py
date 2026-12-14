"""Heartbeat task. One heartbeat every `heartbeat_s`, and sooner when cache use moves 10 points.

An early heartbeat is still at most one a second. `kv_cache_pct` is 100 when the engine's
metrics cannot be read. The other fields are sent only when a reading exists.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlparse

import httpx

from trishool_miner.agent.attest.gpu import gpu_health
from trishool_miner.agent.engine.metrics import parse_metrics
from trishool_miner.agent.health import MachineReader, NvmlReader
from trishool_miner.agent.interfaces import LineDownError, SendFn
from trishool_miner.agent.logs import event_extra, log_event

log = logging.getLogger("trishool_miner.agent.heartbeat")

GpuHealthFn = Callable[[], Awaitable[list[dict[str, Any]]]]
ReportFn = Callable[[dict[str, Any]], Awaitable[None]]
MetricsFn = Callable[[], Awaitable[str | None]]
POWER_OR_HEAT = frozenset(
    {
        "sw_power_cap",
        "hw_slowdown",
        "sw_thermal_slowdown",
        "hw_thermal_slowdown",
        "hw_power_brake_slowdown",
    }
)


def due(elapsed_s: float, interval_s: float, previous: int | None, current: int | None) -> bool:
    """True on the regular beat, or at least 1 s later when cache use has moved 10 points."""
    if elapsed_s >= interval_s:
        return True
    if previous is None or current is None or elapsed_s < 1:
        return False
    return abs(current - previous) >= 10


def log_task_end(task: asyncio.Task[None]) -> None:
    """Done callback for the line's heartbeat task: an error that ended it is logged at once
    (a cancel or a line drop ends it quietly; `run` already says `heartbeat_stopped`)."""
    if task.cancelled() or task.exception() is None:
        return
    error = task.exception()
    log.error(
        "heartbeat_task_died",
        exc_info=(type(error), error, error.__traceback__),
        extra=event_extra("heartbeat_task_died"),
    )


class HeartbeatSender:
    def __init__(
        self,
        send: SendFn,
        in_flight: Callable[[], int],
        interval_s: float,
        gpu_every: int = 4,
        gpu_health_fn: GpuHealthFn | None = None,
        report: ReportFn | None = None,
        metrics_fn: MetricsFn | None = None,
        *,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        nvml: NvmlReader | None = None,
        machine: MachineReader | None = None,
        weights_root: Callable[[], str | None] | None = None,
        xid: Any = None,
        engine_started_at: Callable[[], int | None] | None = None,
        frames_dropped: Callable[[], int] | None = None,
        settings_digest: Callable[[], str | None] | None = None,
        feature_counts: Callable[[], dict[str, int]] | None = None,
        disk_models: Callable[[], tuple[int, dict[str, int]]] | None = None,
        step_report: Callable[[], dict[str, Any]] | None = None,
        gpu_fault_xid: Callable[[], int | None] | None = None,
    ) -> None:
        self._send = send
        self._in_flight = in_flight
        self.interval_s = interval_s
        self.gpu_every = gpu_every
        self._gpu_health = gpu_health_fn or gpu_health
        self._report = report
        self._metrics = metrics_fn
        self._clock = clock or time.monotonic
        self._sleep = sleep or asyncio.sleep
        self.beat = 0
        self._last_total: int | None = None
        self._last_gpu_at: float | None = None
        self._pending_errors = 0
        self._pending_slowdown: dict[int, int] = {}
        self._saw_gpu = False
        # Whole-box health (night7): NVML for the GPU, /proc for the machine; the engine's
        # generated-token counter becomes tokens/s between two heartbeats.
        # None (tests, tools): no health fields. The agent passes real readers (line client).
        self._nvml = nvml
        self._machine = machine
        self._last_gen: tuple[float, int] | None = None
        self._weights_root = weights_root
        self._xid = xid  # XidWatcher: gpu_xid_errors / gpu_xid_last once it has a source
        self._xid_source_sent = False  # gpu_xid_source goes once per line, once decided
        self._engine_started_at = engine_started_at
        self._frames_dropped = frames_dropped  # this line's refused platform frames
        # The settings the engine started with (echoed for display,
        # the signed manifest is the lock) and counts for the features in use.
        self._settings_digest = settings_digest
        self._feature_counts = feature_counts
        # (version, {model folder: bytes}): sent on the line's first beat, then on a new version.
        self._disk_models = disk_models
        self._disk_version_sent: int | None = None
        # {step, bytes_done?, bytes_total?} while Draining or Updating, {} otherwise.
        self._step_report = step_report
        self._gpu_fault_xid = gpu_fault_xid  # §12a latch, every beat (0 = none, None = unknown)

    async def run(self) -> None:
        """Beat until the line drops. Any other error in one beat is logged with its type and
        stack and the next beat still goes, a full interval later: a dead heartbeat on a live
        line gets the box dropped every 120 s with nothing in the log saying why."""
        last_sent: float | None = None
        last_pct: int | None = None
        try:
            while True:
                try:
                    last_sent, last_pct = await self._tick(last_sent, last_pct)
                except LineDownError:
                    raise
                except Exception:
                    log.warning(
                        "heartbeat_failed",
                        exc_info=True,
                        extra=event_extra("heartbeat_failed", beat=self.beat),
                    )
                    last_sent = self._clock()
                remaining = (
                    1.0 if last_sent is None else self.interval_s - (self._clock() - last_sent)
                )
                await self._sleep(min(1.0, max(remaining, 0.0)) or 1.0)
        except LineDownError:
            log_event(log, "heartbeat_stopped")

    async def _tick(
        self, last_sent: float | None, last_pct: int | None
    ) -> tuple[float | None, int | None]:
        """Send a beat if one is due; the (sent at, cache %) the next tick compares against."""
        fields = await self._sample()
        now = self._clock()
        elapsed = self.interval_s if last_sent is None else now - last_sent
        pct = fields.get("kv_cache_pct")
        current = pct if isinstance(pct, int) else None
        if not due(elapsed, self.interval_s, last_pct, current):
            return last_sent, last_pct
        if self._saw_gpu:
            fields["gpu_errors"] = self._pending_errors
            fields["gpu_slowdown_ms"] = max(self._pending_slowdown.values(), default=0)
            self._pending_errors = 0
            self._pending_slowdown = {}
        root = self._weights_root() if self._weights_root is not None else None
        if root:
            fields["weights_root"] = root
        digest = self._settings_digest() if self._settings_digest else None
        if digest:
            fields["settings_digest"] = digest
        if self._feature_counts is not None:
            fields.update(self._feature_counts())
        disk_version = self._add_disk_models(fields)
        if self._step_report is not None:
            fields.update(self._step_report())
        fault = self._gpu_fault_xid() if self._gpu_fault_xid is not None else None
        if fault is not None:  # None: the box can't tell; the field is left out
            fields["gpu_fault_xid"] = fault
        await self._send("heartbeat", {"in_flight": self._in_flight(), **fields})
        self._disk_version_sent = disk_version
        self.beat += 1
        await self._gpu_status()
        return now, current

    def _add_disk_models(self, fields: dict[str, Any]) -> int | None:
        """The models on disk when they changed since the last beat sent; the version sent."""
        if self._disk_models is None:
            return None
        try:
            version, models = self._disk_models()
        except OSError:
            log.debug("disk_models_failed", exc_info=True)
            return self._disk_version_sent
        if version != self._disk_version_sent:
            fields["disk_models"] = models
        return version

    async def _sample(self) -> dict[str, Any]:
        text = None
        if self._metrics is not None:
            try:
                text = await self._metrics()
            except Exception:
                log.debug("engine_metrics_failed", exc_info=True)
                text = None
        parsed = parse_metrics(text) if text else None
        fields: dict[str, Any] = {
            "kv_cache_pct": 100 if parsed is None or parsed.cache_pct is None else parsed.cache_pct
        }
        if parsed is not None and parsed.queued is not None:
            fields["queued"] = parsed.queued
        await self._note_gpu()
        fields.update(await self._health(parsed))
        if self._xid is not None and not self._xid_source_sent:
            source = getattr(self._xid, "source", None)
            if source is not None:
                fields["gpu_xid_source"] = source
                self._xid_source_sent = True
        return fields

    async def _health(self, parsed: Any) -> dict[str, int]:
        """Whole-box health fields; each one only when it was read (never blocks the beat)."""
        out: dict[str, int] = {}
        if self._nvml is not None:
            with contextlib.suppress(Exception):
                out.update(await self._nvml.read())
        if self._machine is not None:
            with contextlib.suppress(Exception):
                out.update(self._machine.read())
        if self._xid is not None:
            with contextlib.suppress(Exception):
                out.update(self._xid.snapshot())
        dropped = self._frames_dropped() if self._frames_dropped is not None else 0
        if dropped:
            out["frames_dropped"] = dropped
        started = getattr(parsed, "started_at", None) if parsed is not None else None
        if started is None and self._engine_started_at is not None:
            started = self._engine_started_at()
        if started is not None:
            out["engine_started_at"] = started
        if parsed is not None:
            if getattr(parsed, "running", None) is not None:
                out["engine_running"] = parsed.running
            for name in ("spec_drafted_tokens", "spec_accepted_tokens"):
                if getattr(parsed, name, None) is not None:
                    out[name] = getattr(parsed, name)
            if getattr(parsed, "preemptions_total", None) is not None:
                out["engine_preemptions"] = parsed.preemptions_total
            tokens = getattr(parsed, "generation_tokens_total", None)
            if tokens is not None:
                now = self._clock()
                if (
                    self._last_gen is not None
                    and now > self._last_gen[0]
                    and tokens >= self._last_gen[1]
                ):
                    out["engine_gen_tps"] = round(
                        (tokens - self._last_gen[1]) / (now - self._last_gen[0])
                    )
                self._last_gen = (now, tokens)
        return {k: v for k, v in out.items() if isinstance(v, int) and v >= 0}

    async def _note_gpu(self) -> None:
        try:
            health = await self._gpu_health()
        except Exception:
            log.debug("gpu_health_failed", exc_info=True)
            health = []
        if not health:
            return
        now = self._clock()
        self._saw_gpu = True
        total = sum(
            int(item.get("ecc_errors") or 0) + int(item.get("xid_errors") or 0) for item in health
        )
        if self._last_total is not None:
            delta = total - self._last_total
            self._pending_errors += total if delta < 0 else delta
        self._last_total = total
        if self._last_gpu_at is not None:
            elapsed_ms = max(int((now - self._last_gpu_at) * 1000), 0)
            for item in health:
                if not POWER_OR_HEAT.intersection(item.get("throttle_reasons") or []):
                    continue
                index = item.get("index")
                if isinstance(index, int) and not isinstance(index, bool):
                    self._pending_slowdown[index] = (
                        self._pending_slowdown.get(index, 0) + elapsed_ms
                    )
        self._last_gpu_at = now

    async def _gpu_status(self) -> None:
        if self._report is None or self.gpu_every <= 0 or self.beat % self.gpu_every != 0:
            return
        try:
            health = await self._gpu_health()
        except Exception:
            log.debug("gpu_health_failed", exc_info=True)
            health = []
        await self._report({"gpu_health": health})


class MetricReader:
    """GET `/metrics`. A miss is remembered so a down engine is not polled every second."""

    def __init__(self, base_url: str) -> None:
        self._url = base_url.rstrip("/") + "/metrics"
        self._host = urlparse(base_url).hostname or ""
        self._down_until = 0.0

    async def __call__(self) -> str | None:
        now = time.monotonic()
        if not self._host or now < self._down_until:
            return None
        try:
            loop = asyncio.get_running_loop()
            await asyncio.wait_for(loop.getaddrinfo(self._host, None), 0.2)
            async with httpx.AsyncClient(timeout=0.2) as client:
                response = await client.get(self._url)
        except (TimeoutError, OSError, httpx.HTTPError):
            self._down_until = time.monotonic() + 30
            return None
        if response.status_code != 200:
            self._down_until = time.monotonic() + 30
            return None
        return response.text
