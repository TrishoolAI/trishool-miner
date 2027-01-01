"""The served-name layer: a renamed release's public name, switched with no engine restart.

The engine keeps the served_model_name it started with and is always asked under it. Only the
names the box shows change: the name a sealed body must give, answers' `model`, receipts, the
settings digest and the manifest hash. A manifest qualifies only when it equals the loaded one
except engine_settings.served_model_name."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from trishool_miner.protocol.messages import canonical_json

NAME_KEY = "served_model_name"
# Settings the agent reads per request, so a change applies with no engine restart: the served
# name, the admission table (agent/serve/admission.py) and the effort settings the box decides
# (serve/policy.py box_effort; never a vLLM flag).
EFFORT_KEYS = frozenset(
    {"reasoning_effort_map", "reasoning_effort_default", "can_disable_thinking"}
)
LIVE_KEYS = frozenset({NAME_KEY, "admission"}) | EFFORT_KEYS


def without_name(manifest: dict[str, Any]) -> bytes:
    """The manifest's canonical JSON with engine_settings.served_model_name left out."""
    settings = {k: v for k, v in manifest.get("engine_settings", {}).items() if k != NAME_KEY}
    return canonical_json({**manifest, "engine_settings": settings})


def without_live(manifest: dict[str, Any]) -> bytes:
    """The manifest's canonical JSON with the live settings (LIVE_KEYS) left out."""
    settings = {k: v for k, v in manifest.get("engine_settings", {}).items() if k not in LIVE_KEYS}
    return canonical_json({**manifest, "engine_settings": settings})


def differs_only_live(loaded: dict[str, Any], new: dict[str, Any]) -> bool:
    return without_live(loaded) == without_live(new)


def differs_only_in_name(loaded: dict[str, Any], new: dict[str, Any]) -> bool:
    return without_name(loaded) == without_name(new)


def served_name_of(manifest: dict[str, Any]) -> str:
    """The name a manifest serves under: its served_model_name, else the release id (the
    engine's own default)."""
    name = manifest.get("engine_settings", {}).get(NAME_KEY)
    return name if isinstance(name, str) and name else str(manifest["model_release_id"])


@dataclass(frozen=True)
class Aliases:
    """Other names a sealed body may give the release, signed with the last load or name
    update. `until` (unix ms) ends them; None: they last until the next order replaces them."""

    names: tuple[str, ...] = ()
    until: int | None = None

    def accepted(self, now_ms: int) -> tuple[str, ...]:
        if self.until is not None and now_ms >= self.until:
            return ()
        return self.names
