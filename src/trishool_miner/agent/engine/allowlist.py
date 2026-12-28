"""Engine settings allow-list (guard rail 2) and the vLLM argv builder.

Settings come from the signed manifest (`engine_settings`). Anything not listed here is refused.
`trust_remote_code` is never allowed, whatever its value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trishool_miner.agent.serve.admission import (
    SETTINGS_KEY,
    AdmissionSettingsError,
    parse_admission,
)

from . import engine_cmd
from .errors import EngineError

NOT_ALLOWED = "engine_setting_not_allowed"

# Reasoning effort the box decides (28 Dec): the customer's level becomes the engine's own word,
# a request naming none gets the release's default, and "none" is refused where the model can't
# stop thinking. Read by serve/policy.py box_effort; never a vLLM flag.
EFFORT_KEYS = frozenset(
    {"reasoning_effort_map", "reasoning_effort_default", "can_disable_thinking"}
)
CUSTOMER_EFFORTS = ("low", "medium", "high")
ENGINE_EFFORTS = ("low", "medium", "high", "max")
AGENT_KEYS = frozenset({"ready_timeout_s", "cache_events", SETTINGS_KEY}) | EFFORT_KEYS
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

    cache_events = False
    if "cache_events" in settings:
        if not isinstance(settings["cache_events"], bool):
            raise _bad()
        cache_events = settings["cache_events"]

    _check_effort(settings)
    try:
        parse_admission(settings.get(SETTINGS_KEY))
    except AdmissionSettingsError:
        raise _bad() from None
    return EngineSettings(
        engine_settings,
        engine_settings["served_model_name"],
        ready,
        cache_events,
    )


def _check_effort(settings: dict[str, Any]) -> None:
    effort_map = settings.get("reasoning_effort_map")
    if effort_map is not None and (
        not isinstance(effort_map, dict)
        or not effort_map
        or any(key not in CUSTOMER_EFFORTS for key in effort_map)
        or any(value not in ENGINE_EFFORTS for value in effort_map.values())
    ):
        raise _bad()
    default = settings.get("reasoning_effort_default")
    if "reasoning_effort_default" in settings and default not in CUSTOMER_EFFORTS:
        raise _bad()
    if "can_disable_thinking" in settings and not isinstance(
        settings["can_disable_thinking"], bool
    ):
        raise _bad()


def build_argv(model_dir: Path, parsed: EngineSettings) -> list[str]:
    try:
        return engine_cmd.build_argv(
            model_dir, parsed.engine_settings, cache_events=parsed.cache_events
        )
    except engine_cmd.SettingsError:
        raise _bad() from None
