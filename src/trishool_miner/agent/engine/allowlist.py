"""Engine settings allow-list (guard rail 2) and the vLLM argv builder.

Settings come from the signed manifest (`engine_settings`). Anything not listed here is refused.
`trust_remote_code` is never allowed, whatever its value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import engine_cmd
from .errors import EngineError

NOT_ALLOWED = "engine_setting_not_allowed"

TIERS = ("blue", "red")
AGENT_KEYS = frozenset({"ready_timeout_s", "allowed_tiers", "system_policy", "cache_events"})
ALLOWED_KEYS = engine_cmd.VLLM_KEYS | AGENT_KEYS


def _bad() -> EngineError:
    return EngineError(NOT_ALLOWED)


def _int(v: Any, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise _bad()
    return v


@dataclass(frozen=True)
class EngineSettings:
    engine_settings: dict[str, Any] = field(default_factory=dict)  # checked; goes to the engine
    served_model_name: str = ""
    ready_timeout_s: int | None = None
    allowed_tiers: list[str] = field(default_factory=lambda: list(TIERS))
    system_policy: dict[str, str] = field(default_factory=dict)
    cache_events: bool = False


def parse_settings(
    settings: dict[str, Any], model_dir: Path, model_release_id: str
) -> EngineSettings:
    """Validate against the allow-list. Raises EngineError('engine_setting_not_allowed')."""
    if not isinstance(settings, dict):
        raise _bad()
    for key in settings:
        if key not in ALLOWED_KEYS:  # includes trust_remote_code in every spelling
            raise _bad()

    engine_settings = {k: v for k, v in settings.items() if k in engine_cmd.VLLM_KEYS}
    engine_settings.setdefault("served_model_name", model_release_id)
    try:
        engine_cmd.build_argv(model_dir, engine_settings)
    except engine_cmd.SettingsError:
        raise _bad() from None

    ready: int | None = None
    if "ready_timeout_s" in settings:
        ready = _int(settings["ready_timeout_s"], 1, 24 * 3600)

    tiers = list(TIERS)
    if "allowed_tiers" in settings:
        t = settings["allowed_tiers"]
        if not isinstance(t, list) or any(x not in TIERS for x in t):
            raise _bad()
        tiers = list(dict.fromkeys(t))

    cache_events = False
    if "cache_events" in settings:
        if not isinstance(settings["cache_events"], bool):
            raise _bad()
        cache_events = settings["cache_events"]

    policy: dict[str, str] = {}
    if "system_policy" in settings:
        p = settings["system_policy"]
        if not isinstance(p, dict):
            raise _bad()
        for tier, text in p.items():
            if tier not in TIERS or not isinstance(text, str) or len(text) > 32_768:
                raise _bad()
        policy = dict(p)

    return EngineSettings(
        engine_settings,
        engine_settings["served_model_name"],
        ready,
        tiers,
        policy,
        cache_events,
    )


def build_argv(model_dir: Path, parsed: EngineSettings) -> list[str]:
    try:
        return engine_cmd.build_argv(
            model_dir, parsed.engine_settings, cache_events=parsed.cache_events
        )
    except engine_cmd.SettingsError:
        raise _bad() from None
