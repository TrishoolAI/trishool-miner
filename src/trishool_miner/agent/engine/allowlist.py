"""Engine settings allow-list (guard rail 2) and the engine argv builder.

Settings come from the signed manifest (`engine_settings`). Anything not listed here is refused.
`trust_remote_code` is never allowed, whatever its value. `engine` (vllm, the default, or
sglang) picks which engine's keys are allowed; it is signed like every other setting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import engine_cmd
from .errors import EngineError

NOT_ALLOWED = "engine_setting_not_allowed"

AGENT_KEYS = frozenset({"ready_timeout_s", "cache_events", "engine"})
ENGINE_KEYS = {engine_cmd.VLLM: engine_cmd.VLLM_KEYS, engine_cmd.SGLANG: engine_cmd.SGLANG_KEYS}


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
    cache_events: bool = False
    engine: str = engine_cmd.VLLM


def parse_settings(
    settings: dict[str, Any], model_dir: Path, model_release_id: str
) -> EngineSettings:
    """Validate against the allow-list. Raises EngineError('engine_setting_not_allowed')."""
    if not isinstance(settings, dict):
        raise _bad()
    engine = settings.get("engine", engine_cmd.VLLM)
    if not isinstance(engine, str) or engine not in engine_cmd.ENGINES:
        raise _bad()
    engine_keys = ENGINE_KEYS[engine]
    for key in settings:
        if key not in engine_keys and key not in AGENT_KEYS:  # trust_remote_code in any spelling
            raise _bad()

    engine_settings = {k: v for k, v in settings.items() if k in engine_keys}
    engine_settings.setdefault("served_model_name", model_release_id)
    try:
        engine_cmd.build_argv(model_dir, engine_settings, engine=engine)
    except engine_cmd.SettingsError:
        raise _bad() from None

    ready: int | None = None
    if "ready_timeout_s" in settings:
        ready = _int(settings["ready_timeout_s"], 1, 24 * 3600)

    cache_events = False
    if "cache_events" in settings:
        if not isinstance(settings["cache_events"], bool):
            raise _bad()
        cache_events = settings["cache_events"]

    return EngineSettings(
        engine_settings,
        engine_settings["served_model_name"],
        ready,
        cache_events,
        engine,
    )


def build_argv(model_dir: Path, parsed: EngineSettings) -> list[str]:
    try:
        return engine_cmd.build_argv(
            model_dir,
            parsed.engine_settings,
            engine=parsed.engine,
            cache_events=parsed.cache_events,
        )
    except engine_cmd.SettingsError:
        raise _bad() from None
