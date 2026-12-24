"""Request payload: the platform's `trishool` key, and which fields reach the engine.

Every request, plain or sealed, passes allow_list.py first: the engine gets only the fields and
values the gateway allows. A payload that isn't a chat request at all is the platform's fault
(`bad_payload`); a chat request outside the allow-list is the customer's (`invalid_input`).
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from trishool_miner.agent.interfaces import ChatRequest, PrefixCut
from trishool_miner.agent.serve import allow_list
from trishool_miner.protocol.e2e import MAX_BODY_DEPTH, nests_within
from trishool_miner.protocol.objects import Extension


def safe_params(params: dict[str, Any]) -> dict[str, Any]:
    """Customer fields to copy onto the engine request: the allow-list's engine fields only.

    The caller sets `model`, `stream`, `n`, `cache_salt` and `stream_options` itself.
    """
    fields = {name: params[name] for name in allow_list.ENGINE_FIELDS if name in params}
    kwargs = fields.pop("chat_template_kwargs", None)
    if isinstance(kwargs, dict):
        thinking = {key: kwargs[key] for key in allow_list.THINKING_KEYS if key in kwargs}
        if thinking:
            fields["chat_template_kwargs"] = thinking
    return fields


# The tool-call opener of the Qwen/Hermes family (Qwen3.x). With no tools on offer, Qwen3.8 at
# times writes an invented call after </think> anyway; vLLM's tool parser strips it, leaving an
# empty answer (B5, 13 Dec). Barring the marker makes the model answer in text. Models without it
# as one token are only barred from writing it literally, which they have no reason to do.
# SGLang has no `bad_words` (it accepts and ignores it, TEE test 24 Dec): there the marker's one
# token gets the lowest logit bias instead; a model where it is several tokens gets no guard.
TOOL_CALL_MARKER = "<tool_call>"
NEVER = -100.0


def offers_tools(params: dict[str, Any]) -> bool:
    return bool(params.get("tools")) and params.get("tool_choice") != "none"


def tool_markup_guard(params: dict[str, Any]) -> dict[str, Any]:
    """Engine fields (vLLM) that keep a request offering no tools from opening a tool call."""
    if offers_tools(params):
        return {}
    return {"bad_words": [TOOL_CALL_MARKER]}


def marker_bias_guard(params: dict[str, Any], marker_token: int | None) -> dict[str, Any]:
    """The same guard for SGLang: the customer's logit_bias plus the marker's token at the floor."""
    if offers_tools(params) or marker_token is None:
        return {}
    own = params.get("logit_bias")
    return {"logit_bias": {**(own if isinstance(own, dict) else {}), str(marker_token): NEVER}}


def engine_stream_options(params: dict[str, Any]) -> dict[str, Any]:
    """The engine's `stream_options`: the customer's, with `include_usage` always true. The
    box signs the engine's token counts, so it asks for them even when the customer turned
    them off (a sealed body reaches the box unrewritten); `wants_usage` says whether the
    customer sees them.

    A top-level `cache_salt` is not part of this. The platform's salt is `trishool.cache_salt`.
    """
    raw = params.get("stream_options")
    if raw is None:
        return {"include_usage": True}
    if not isinstance(raw, dict):
        raise BadRequestError("bad_payload")
    options = {key: raw[key] for key in allow_list.STREAM_OPTION_KEYS if key in raw}
    options["include_usage"] = True
    return options


def wants_usage(params: dict[str, Any]) -> bool:
    """Whether the customer wants the usage frame in their stream (OpenAI's default: yes)."""
    raw = params.get("stream_options")
    return not (isinstance(raw, dict) and raw.get("include_usage") is False)


class BadRequestError(ValueError):
    """The platform's payload is not a usable chat request."""

    @property
    def code(self) -> str:
        return str(self.args[0])


class CustomerInputError(BadRequestError):
    """The chat request breaks the allow-list: the customer's to fix, never the box's fault."""

    def __init__(self) -> None:
        super().__init__("invalid_input")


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
    try:
        messages = allow_list.read_messages(body.get("messages"))
        params = allow_list.read_params(body)
    except allow_list.RefusedError:
        raise CustomerInputError from None
    prefix = tuple(PrefixCut(entry.fp, entry.msg, entry.end) for entry in (extension.prefix or []))
    return ChatRequest(
        request_id=request_id,
        params=params,
        messages=messages,
        cache_salt=extension.cache_salt,
        client_nonce=extension.client_nonce,
        prefix=prefix,
    )
