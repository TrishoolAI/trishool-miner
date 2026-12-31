"""Admission: the box decides whether a request fits right now.

One ordered table of named checks, cheapest first. Each check answers fine or refuse with its
numbers. A check is `off`, `shadow` (it runs and counts "would refuse", the request goes
through) or `enforce` (it refuses with `overloaded`). The modes and numbers come from the
release's `engine_settings.admission` and change without an engine restart.

| check          | looks at                                                          |
|----------------|-------------------------------------------------------------------|
| `state`        | the box is active and accepting (always enforced)                 |
| `in_flight`    | requests running < max_in_flight (always enforced)                |
| `engine_queue` | the engine's waiting requests <= limit (C)                        |
| `kv_fit`       | uncached prompt tokens + answer reserve <= free KV x (1-headroom) (B) |

Free KV for `kv_fit` is the unused card less the admitted wave: every admitted request holds
its uncached prompt until its first token and the rest of its answer reserve until it ends,
because the engine's own number shows neither. `protect_idle_pct` also counts idle cached
prefixes as used, up to that share of the card, so new prompts stop evicting warm sessions.

Plain and sealed requests go through the same table; a sealed one is counted after it is
opened. Logs and counts carry numbers only, never prompt or answer text. Unreadable engine
numbers never refuse: a check that cannot read what it needs lets the request through.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from statistics import median
from typing import Any

from trishool_miner.agent.logs import log_event

log = logging.getLogger("trishool_miner.agent.admission")

OFF, SHADOW, ENFORCE = "off", "shadow", "enforce"
MODES = (OFF, SHADOW, ENFORCE)
# Cheapest first. state and in_flight protect the box itself and are always enforced.
CHECKS = ("state", "in_flight", "engine_queue", "kv_fit")
ALWAYS_ENFORCED = frozenset({"state", "in_flight"})
SETTINGS_KEY = "admission"
_TOP_KEYS = frozenset({*CHECKS, "retry_hint_ms", "detail"})
_CHECK_KEYS: dict[str, frozenset[str]] = {
    "state": frozenset({"mode"}),
    "in_flight": frozenset({"mode"}),
    "engine_queue": frozenset({"mode", "limit"}),
    "kv_fit": frozenset(
        {
            "mode",
            "headroom_pct",
            "answer_reserve_default",
            "answer_reserve_max",
            "protect_idle_pct",
        }
    ),
}
MAX_TOKENS_SETTING = 10_000_000


class AdmissionSettingsError(ValueError):
    """`engine_settings.admission` has an unknown key or a value out of range."""


@dataclass(frozen=True)
class AdmissionSettings:
    """D13 defaults: the new checks start in shadow; refusal details stay off until the hub
    accepts them (`detail`)."""

    engine_queue_mode: str = SHADOW
    engine_queue_limit: int = 0
    kv_fit_mode: str = SHADOW
    headroom_pct: int = 10
    answer_reserve_default: int = 4096
    answer_reserve_max: int = 16384
    protect_idle_pct: int = 0
    retry_hint_ms: int = 1000
    detail: bool = False

    def mode(self, check: str) -> str:
        if check in ALWAYS_ENFORCED:
            return ENFORCE
        return self.engine_queue_mode if check == "engine_queue" else self.kv_fit_mode


def _int(value: Any, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise AdmissionSettingsError
    return value


def parse_admission(raw: Any) -> AdmissionSettings:
    """The release's `admission` object, checked. None or absent gives the defaults."""
    if raw is None:
        return AdmissionSettings()
    if not isinstance(raw, dict) or not set(raw) <= _TOP_KEYS:
        raise AdmissionSettingsError
    out: dict[str, Any] = {}
    for check in CHECKS:
        part = raw.get(check)
        if part is None:
            continue
        if not isinstance(part, dict) or not set(part) <= _CHECK_KEYS[check]:
            raise AdmissionSettingsError
        mode = part.get("mode")
        if mode is not None:
            allowed = (ENFORCE,) if check in ALWAYS_ENFORCED else MODES
            if mode not in allowed:
                raise AdmissionSettingsError
        if check == "engine_queue":
            if mode is not None:
                out["engine_queue_mode"] = mode
            if "limit" in part:
                out["engine_queue_limit"] = _int(part["limit"], 0, 100_000)
        elif check == "kv_fit":
            if mode is not None:
                out["kv_fit_mode"] = mode
            for key in ("headroom_pct", "protect_idle_pct"):
                if key in part:
                    out[key] = _int(part[key], 0, 90)
            for key in ("answer_reserve_default", "answer_reserve_max"):
                if key in part:
                    out[key] = _int(part[key], 0, MAX_TOKENS_SETTING)
    if "retry_hint_ms" in raw:
        out["retry_hint_ms"] = _int(raw["retry_hint_ms"], 0, 600_000)
    if "detail" in raw:
        if not isinstance(raw["detail"], bool):
            raise AdmissionSettingsError
        out["detail"] = raw["detail"]
    return AdmissionSettings(**out)


def settings_of(engine_settings: Mapping[str, Any] | None) -> AdmissionSettings:
    """Never raises: a manifest is checked when it loads; anything odd here means defaults."""
    try:
        return parse_admission((engine_settings or {}).get(SETTINGS_KEY))
    except AdmissionSettingsError:
        return AdmissionSettings()


@dataclass(frozen=True)
class EngineNow:
    """The engine numbers a decision reads. None: not readable."""

    queued: int | None = None
    used_fraction: float | None = None  # KV cache in use, 0..1
    capacity_tokens: int | None = None


@dataclass(frozen=True)
class Refusal:
    check: str
    retry_hint_ms: int
    prompt_tokens: int | None = None
    cached_tokens: int | None = None

    def fields(self, detail: bool) -> dict[str, Any]:
        """Extra `failed` fields beside `code: overloaded`, only when the release says so."""
        if not detail:
            return {}
        out: dict[str, Any] = {"reason": self.check, "retry_hint_ms": self.retry_hint_ms}
        if self.prompt_tokens is not None:
            out["prompt_tokens"] = self.prompt_tokens
        if self.cached_tokens is not None:
            out["cached_tokens"] = self.cached_tokens
        return out


def answer_reserve(params: Mapping[str, Any], settings: AdmissionSettings) -> int:
    """The request's own answer limit, or the release default, never above the release cap."""
    asked = params.get("max_completion_tokens", params.get("max_tokens"))
    if isinstance(asked, bool) or not isinstance(asked, int) or asked < 1:
        asked = settings.answer_reserve_default
    return min(asked, settings.answer_reserve_max)


def kv_need(prompt_tokens: int, cached_tokens: int, reserve: int) -> int:
    return max(prompt_tokens - cached_tokens, 0) + reserve


def kv_free(now: EngineNow, booked: int, protected: int = 0) -> int | None:
    """Free card tokens less what admitted requests have not yet put on the card, less the idle
    cache that is protected."""
    if now.used_fraction is None or now.capacity_tokens is None or now.capacity_tokens <= 0:
        return None
    free = now.capacity_tokens * (1.0 - min(max(now.used_fraction, 0.0), 1.0))
    return int(free) - booked - protected


def idle_protected(now: EngineNow, cached_on_card: int | None, protect_idle_pct: int) -> int:
    """Idle cached tokens counted as used: what the cache index holds beyond the blocks running
    requests use, at most `protect_idle_pct` of the card. 0 when either number is unknown."""
    if (
        protect_idle_pct <= 0
        or cached_on_card is None
        or now.used_fraction is None
        or now.capacity_tokens is None
        or now.capacity_tokens <= 0
    ):
        return 0
    used = int(now.capacity_tokens * min(max(now.used_fraction, 0.0), 1.0))
    idle = max(cached_on_card - used, 0)
    return min(idle, now.capacity_tokens * protect_idle_pct // 100)


@dataclass
class _Booking:
    prompt: int
    reserve: int
    generated: int = 0

    def tokens(self) -> int:
        return self.prompt + max(self.reserve - self.generated, 0)


@dataclass
class _Counts:
    would_refuse: int = 0
    refused: int = 0


@dataclass
class Admission:
    """Decisions and their counts for one box. A booking holds an admitted request's uncached
    prompt until its first token (then the engine's own KV number includes it) and the rest of
    its answer reserve until it ends, so neither a burst nor a wave of growing answers can be
    let in against the same free space."""

    settings: Callable[[], Mapping[str, Any] | None]
    clock: Callable[[], float] = time.monotonic
    counts: dict[str, _Counts] = field(default_factory=dict)
    _booked: dict[str, _Booking] = field(default_factory=dict)
    _costs_ms: list[int] = field(default_factory=list)

    def current(self) -> AdmissionSettings:
        return settings_of(self.settings())

    # ---- the checks -------------------------------------------------------------------------

    def refuse_state(self, request_id: str) -> Refusal:
        """The box is not active or not accepting: always a refusal."""
        return self._refuse("state", request_id, {})

    def refuse_in_flight(self, request_id: str, in_flight: int, limit: int) -> Refusal:
        return self._refuse(
            "in_flight", request_id, {"in_flight": in_flight, "max_in_flight": limit}
        )

    def engine_queue(self, request_id: str, now: EngineNow) -> Refusal | None:
        s = self.current()
        if s.engine_queue_mode == OFF or now.queued is None:
            return None
        failed = now.queued > s.engine_queue_limit
        return self._decide(
            "engine_queue",
            failed,
            request_id,
            {"queued": now.queued, "limit": s.engine_queue_limit},
        )

    def wants_tokens(self) -> bool:
        """Whether kv_fit runs at all (it is the only check that needs the prompt tokenized)."""
        return self.current().kv_fit_mode != OFF

    def kv_fit(
        self,
        request_id: str,
        now: EngineNow,
        *,
        prompt_tokens: int | None,
        cached_tokens: int,
        params: Mapping[str, Any],
        others_running: int,
        cached_on_card: int | None = None,
    ) -> Refusal | None:
        """B. An idle box (nothing else running or booked) always admits: there is nothing to
        wait for, and a prompt bigger than the card is the engine's to refuse."""
        s = self.current()
        if s.kv_fit_mode == OFF or prompt_tokens is None:
            return None
        booked = self.booked()
        protected = idle_protected(now, cached_on_card, s.protect_idle_pct)
        free = kv_free(now, booked, protected)
        if free is None:
            return None
        reserve = answer_reserve(params, s)
        need = kv_need(prompt_tokens, cached_tokens, reserve)
        allowed = int(free * (1 - s.headroom_pct / 100)) if free > 0 else free
        idle = others_running == 0 and booked == 0
        failed = need > allowed and not idle
        return self._decide(
            "kv_fit",
            failed,
            request_id,
            {
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "reserve": reserve,
                "need": need,
                "free": free,
                "booked": booked,
                "idle_protected": protected,
                "headroom_pct": s.headroom_pct,
            },
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
        )

    # ---- bookings ---------------------------------------------------------------------------

    def book(self, request_id: str, prompt_tokens: int, reserve: int) -> None:
        if prompt_tokens > 0 or reserve > 0:
            self._booked[request_id] = _Booking(max(prompt_tokens, 0), max(reserve, 0))

    def first_token(self, request_id: str) -> None:
        """The prompt is on the card now; the answer reserve stays booked."""
        booking = self._booked.get(request_id)
        if booking is not None:
            booking.prompt = 0

    def generated(self, request_id: str, tokens: int) -> None:
        booking = self._booked.get(request_id)
        if booking is not None:
            booking.generated = tokens

    def unbook(self, request_id: str) -> None:
        self._booked.pop(request_id, None)

    def booked(self) -> int:
        return sum(booking.tokens() for booking in self._booked.values())

    # ---- cost and counts --------------------------------------------------------------------

    def note_cost(self, ms: int) -> None:
        """How long one admission took (tokenize included); the heartbeat sends the median."""
        self._costs_ms.append(max(ms, 0))
        if len(self._costs_ms) > 10_000:
            del self._costs_ms[:5_000]

    def heartbeat_fields(self) -> dict[str, Any]:
        """`admission` (counts since the agent started, checks above 0 only) and `admission_ms`
        (median cost since the previous beat)."""
        out: dict[str, Any] = {}
        shown = {
            name: {"would_refuse": c.would_refuse, "refused": c.refused}
            for name, c in self.counts.items()
            if c.would_refuse or c.refused
        }
        if shown:
            out["admission"] = shown
        if self._costs_ms:
            out["admission_ms"] = int(median(self._costs_ms))
            self._costs_ms.clear()
        return out

    def _decide(
        self,
        check: str,
        failed: bool,
        request_id: str,
        numbers: dict[str, Any],
        *,
        prompt_tokens: int | None = None,
        cached_tokens: int | None = None,
    ) -> Refusal | None:
        if not failed:
            return None
        if self.current().mode(check) == SHADOW:
            self.counts.setdefault(check, _Counts()).would_refuse += 1
            log_event(log, "admission_would_refuse", request_id=request_id, check=check, **numbers)
            return None
        return self._refuse(check, request_id, numbers, prompt_tokens, cached_tokens)

    def _refuse(
        self,
        check: str,
        request_id: str,
        numbers: dict[str, Any],
        prompt_tokens: int | None = None,
        cached_tokens: int | None = None,
    ) -> Refusal:
        self.counts.setdefault(check, _Counts()).refused += 1
        log_event(log, "admission_refused", request_id=request_id, check=check, **numbers)
        return Refusal(check, self.current().retry_hint_ms, prompt_tokens, cached_tokens)
