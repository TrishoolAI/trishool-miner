"""Request payload: the platform's `trishool` key, and which fields reach the engine."""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from trishool_miner.agent.interfaces import ChatRequest, PrefixCut
from trishool_miner.protocol.e2e import MAX_BODY_DEPTH, nests_within
from trishool_miner.protocol.objects import Extension

# Replaced by the box, so a customer value must not pass through.
_REPLACED = frozenset({"model", "stream", "n", "cache_salt", "stream_options", "messages"})
# Engine-internal fields. A neighbour such as chat_template_kwargs is forwarded.
DROPPED_PARAMS = frozenset(
    {
        "trishool",
        # Engy-style `provider.require_proof` is read by the box (TOPLOC), never sent on.
        "provider",
        "chat_template",
        "kv_transfer_params",
        "priority",
        "request_id",
        "mm_processor_kwargs",
    }
)


def safe_params(params: dict[str, Any]) -> dict[str, Any]:
    """Customer fields to copy onto the engine request.

    The caller sets `model`, `stream`, `n`, `cache_salt` and `stream_options` itself.
    """
    skip = DROPPED_PARAMS | _REPLACED
    return {key: value for key, value in params.items() if key not in skip}


def engine_stream_options(params: dict[str, Any]) -> dict[str, Any]:
    """The engine's `stream_options`: the customer's, with `include_usage` added when missing.

    A top-level `cache_salt` is not part of this. The platform's salt is `trishool.cache_salt`.
    """
    raw = params.get("stream_options")
    if raw is None:
        return {"include_usage": True}
    if not isinstance(raw, dict):
        raise BadRequestError("bad_payload")
    options = dict(raw)
    options.setdefault("include_usage", True)
    return options


class BadRequestError(ValueError):
    """The platform's payload is not a usable chat request."""


def parse_request(request_id: str, payload: str) -> ChatRequest:
    """Read a `request` payload: the customer's chat body plus the platform's `trishool` key,
    which never reaches the engine."""
    try:
        body = json.loads(payload)
        if not nests_within(body, MAX_BODY_DEPTH):
            raise BadRequestError("bad_payload")
        extension = Extension.model_validate(body.pop("trishool"))
    except (
        ValueError,
        RecursionError,
        KeyError,
        AttributeError,
        TypeError,
        ValidationError,
    ) as exc:
        raise BadRequestError("bad_payload") from exc
    messages = body.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise BadRequestError("bad_payload")
    params = {key: value for key, value in body.items() if key != "messages"}
    # Checked here so a bad stream_options never reaches the engine. The customer's own
    # cache_salt, if any, stays in params and is dropped by safe_params.
    engine_stream_options(params)
    prefix = tuple(PrefixCut(entry.fp, entry.msg, entry.end) for entry in (extension.prefix or []))
    return ChatRequest(
        request_id=request_id,
        params=params,
        messages=messages,
        cache_salt=extension.cache_salt,
        client_nonce=extension.client_nonce,
        prefix=prefix,
    )
