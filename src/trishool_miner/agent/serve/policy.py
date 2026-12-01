"""In-box policy: tier check, system-policy prepend, safe request parameters."""

from __future__ import annotations

from typing import Any

DEFAULT_TIERS = ("blue", "red")

# Caller params forwarded to the engine. Everything else (incl. `user`, `n`>1, `model`,
# `stream*`, logit_bias, vendor extras such as guided_*/chat_template*) is dropped.
SAFE_PARAMS = frozenset(
    {
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "seed",
        "tools",
        "tool_choice",
        "response_format",
        "presence_penalty",
        "frequency_penalty",
        "logprobs",
        "top_logprobs",
    }
)


def tier_allowed(settings: dict[str, Any], tier: str) -> bool:
    allowed = settings.get("allowed_tiers", DEFAULT_TIERS)
    return isinstance(allowed, (list, tuple)) and tier in allowed


def with_system_policy(
    settings: dict[str, Any], tier: str, messages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    policy = settings.get("system_policy")
    text = policy.get(tier) if isinstance(policy, dict) else None
    if isinstance(text, str) and text:
        return [{"role": "system", "content": text}, *messages]
    return list(messages)


def safe_params(params: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in params.items() if k in SAFE_PARAMS}
    out["n"] = 1
    return out
