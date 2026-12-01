"""In-box policy: the request payload, tier check, system-policy prepend, safe parameters."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from trishool_miner.agent.interfaces import ChatRequest
from trishool_miner.protocol.objects import Extension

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


class BadRequestError(ValueError):
    """The platform's payload is not a usable chat request."""


def parse_request(request_id: str, payload: str) -> ChatRequest:
    """Read a `request` payload: the customer's chat body plus the platform's `trishool` key,
    which never reaches the engine."""
    try:
        body = json.loads(payload)
        extension = Extension.model_validate(body.pop("trishool"))
    except (ValueError, KeyError, AttributeError, TypeError, ValidationError) as exc:
        raise BadRequestError("bad_payload") from exc
    messages = body.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise BadRequestError("bad_payload")
    return ChatRequest(
        request_id=request_id,
        params={key: value for key, value in body.items() if key != "messages"},
        messages=messages,
        tier=extension.tier,
        client_nonce=extension.client_nonce,
    )
