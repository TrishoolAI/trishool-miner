"""The request allow-list: which customer fields the box reads, with the gateway's own bounds.

Plain and sealed requests pass the same rules, so a sealed body can't reach an engine option
the gateway would have dropped. A value the gateway refuses is refused here (`RefusedError`);
a field the gateway doesn't know is dropped, as the gateway drops it. Numbers and bools are
read the way the gateway reads them (pydantic's lax forms: "5", "yes") and kept as real JSON
types. Both sides are tested against tests/vectors/request_allow_list_v1.json: change them
together.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any

MAX_OUTPUT_TOKENS = 131_072
MAX_MESSAGES = 4_096
MAX_MODEL_CHARS = 200
MAX_USER_CHARS = 256
MAX_STOPS = 4
MAX_STOP_BYTES = 1_024
SAFE_INTEGER = 1 << 53
ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})
# max is known (30 Dec) but reaches no engine: a sealed request naming it is refused by policy's
# disabled_effort (reasoning_effort_disabled, or invalid_input with no list sent).
EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "max"})
RESPONSE_FORMATS = frozenset({"text", "json_object", "json_schema"})
THINKING_KEYS = ("enable_thinking", "thinking_budget", "max_thinking_tokens")
STREAM_OPTION_KEYS = ("include_usage", "continuous_usage_stats")
# The customer fields the engine gets. The box sets model, messages, stream, stream_options, n
# and cache_salt itself; provider, user and reasoning are read (or checked) and never sent on.
ENGINE_FIELDS = (
    "temperature",
    "top_p",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "response_format",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "max_tokens",
    "max_completion_tokens",
    "reasoning_effort",
    "chat_template_kwargs",
)
# Each content part type and the keys of it the engine is given; any other key is dropped.
PART_KEYS: dict[str, dict[str, tuple[str, ...]]] = {
    "text": {"text": ()},
    "refusal": {"refusal": ()},
    "image_url": {"image_url": ("url", "detail")},
    "input_audio": {"input_audio": ("data", "format")},
    "file": {"file": ("file_data", "file_id", "filename")},
}
_INTEGER = re.compile(r"[+-]?[0-9]+")
_DECIMAL = re.compile(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?")
_TRUE = frozenset({"1", "on", "t", "true", "y", "yes"})
_FALSE = frozenset({"0", "off", "f", "false", "n", "no"})


class RefusedError(ValueError):
    """The request breaks the allow-list: the customer's to fix."""


def read_float(value: Any) -> float:
    if isinstance(value, bool):
        raise RefusedError
    if isinstance(value, str):
        text = value.strip()
        if not _DECIMAL.fullmatch(text):
            raise RefusedError
        value = float(text)
    if not isinstance(value, int | float) or not math.isfinite(value):
        raise RefusedError
    return float(value)


def read_int(value: Any) -> int:
    if isinstance(value, bool):
        raise RefusedError
    if isinstance(value, str) and _INTEGER.fullmatch(value.strip()):
        value = int(value.strip())
    if isinstance(value, int) and -(1 << 63) <= value < 1 << 63:
        return value
    whole = read_float(value)
    if whole != math.trunc(whole) or abs(whole) > SAFE_INTEGER:
        raise RefusedError
    return int(whole)


def read_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return value == 1
    if isinstance(value, str) and value.strip().lower() in _TRUE | _FALSE:
        return value.strip().lower() in _TRUE
    raise RefusedError


def bounded_float(least: float, most: float) -> Callable[[Any], float]:
    def read(value: Any) -> float:
        number = read_float(value)
        if not least <= number <= most:
            raise RefusedError
        return number

    return read


def bounded_int(least: int, most: int) -> Callable[[Any], int]:
    def read(value: Any) -> int:
        number = read_int(value)
        if not least <= number <= most:
            raise RefusedError
        return number

    return read


def an_object(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RefusedError
    return value


def read_stop(value: Any) -> str | list[str]:
    stops = [value] if isinstance(value, str) else value
    if not isinstance(stops, list) or len(stops) > MAX_STOPS:
        raise RefusedError
    for stop in stops:
        if not isinstance(stop, str) or len(stop.encode()) > MAX_STOP_BYTES:
            raise RefusedError
    return value


def read_tool_choice(value: Any) -> str | dict[str, Any]:
    if not isinstance(value, str | dict):
        raise RefusedError
    return value


def read_tools(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(tool, dict) for tool in value):
        raise RefusedError
    return value


def read_response_format(value: Any) -> dict[str, Any]:
    if an_object(value).get("type") not in RESPONSE_FORMATS:
        raise RefusedError
    return value


def read_logit_bias(value: Any) -> dict[str, float]:
    return {key: read_float(bias) for key, bias in an_object(value).items()}


def read_effort(value: Any) -> str:
    if value not in EFFORTS:
        raise RefusedError
    return value


def read_n(value: Any) -> int:
    is_one = (isinstance(value, int) and not isinstance(value, bool) and value == 1) or (
        isinstance(value, str) and value.strip() == "1"
    )
    if not is_one:
        raise RefusedError
    return 1


def read_text(most: int) -> Callable[[Any], str]:
    def read(value: Any) -> str:
        if not isinstance(value, str) or len(value) > most:
            raise RefusedError
        return value

    return read


def read_model(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > MAX_MODEL_CHARS:
        raise RefusedError
    return value


def read_reasoning(value: Any) -> dict[str, Any]:
    effort = an_object(value).get("effort")
    return {} if effort is None else {"effort": read_effort(effort)}


_THINKING: dict[str, Callable[[Any], Any]] = {
    "enable_thinking": read_bool,
    "thinking_budget": bounded_int(1, MAX_OUTPUT_TOKENS),
    "max_thinking_tokens": bounded_int(1, MAX_OUTPUT_TOKENS),
}


def read_template_kwargs(value: Any) -> dict[str, Any]:
    kwargs = an_object(value)
    return {
        key: _THINKING[key](kwargs[key]) for key in THINKING_KEYS if kwargs.get(key) is not None
    }


def read_stream_options(value: Any) -> dict[str, bool]:
    options = an_object(value)
    return {
        key: read_bool(options[key]) for key in STREAM_OPTION_KEYS if options.get(key) is not None
    }


READERS: dict[str, Callable[[Any], Any]] = {
    "model": read_model,
    "stream": read_bool,
    "stream_options": read_stream_options,
    "n": read_n,
    "max_tokens": bounded_int(1, MAX_OUTPUT_TOKENS),
    "max_completion_tokens": bounded_int(1, MAX_OUTPUT_TOKENS),
    "temperature": bounded_float(0, 2),
    "top_p": bounded_float(0, 1),
    "presence_penalty": bounded_float(-2, 2),
    "frequency_penalty": bounded_float(-2, 2),
    "seed": bounded_int(-SAFE_INTEGER, SAFE_INTEGER),
    "top_logprobs": bounded_int(0, 20),
    "logprobs": read_bool,
    "parallel_tool_calls": read_bool,
    "stop": read_stop,
    "tool_choice": read_tool_choice,
    "tools": read_tools,
    "response_format": read_response_format,
    "logit_bias": read_logit_bias,
    "user": read_text(MAX_USER_CHARS),
    "reasoning_effort": read_effort,
    "reasoning": read_reasoning,
    "chat_template_kwargs": read_template_kwargs,
    "provider": an_object,
    # Read and checked always; reach the engine only on a request the platform marked resume.
    "continue_final_message": read_bool,
    "add_generation_prompt": read_bool,
}


def read_params(body: dict[str, Any]) -> dict[str, Any]:
    """The known fields of a chat body (not messages), checked and in real JSON types.

    A null known field counts as unset, as at the gateway; a null model is refused.
    """
    if body.get("model") is None and "model" in body:
        raise RefusedError
    return {name: read(body[name]) for name, read in READERS.items() if body.get(name) is not None}


def read_messages(value: Any) -> list[dict[str, Any]]:
    """The messages, 1 to 4,096 with known roles; each content part rebuilt from known keys."""
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_MESSAGES:
        raise RefusedError
    return [read_message(message) for message in value]


def read_message(message: Any) -> dict[str, Any]:
    if not isinstance(message, dict) or message.get("role") not in ROLES:
        raise RefusedError
    content = message.get("content")
    if content is None or isinstance(content, str):
        return message
    if not isinstance(content, list):
        raise RefusedError
    return message | {"content": [read_part(part) for part in content]}


def read_part(part: Any) -> dict[str, Any]:
    if not isinstance(part, dict):
        raise RefusedError
    if any(key == "uuid" or key.endswith("_embeds") for key in part):
        raise RefusedError
    kind = part.get("type")
    if not isinstance(kind, str) or kind not in PART_KEYS:
        raise RefusedError
    rebuilt: dict[str, Any] = {"type": kind}
    for key, inner in PART_KEYS[kind].items():
        rebuilt[key] = read_part_value(part.get(key), inner)
    if kind == "image_url" and not str(rebuilt["image_url"].get("url", "")).startswith("data:"):
        raise RefusedError
    return rebuilt


def read_part_value(value: Any, inner: tuple[str, ...]) -> Any:
    if not inner:
        if not isinstance(value, str):
            raise RefusedError
        return value
    if not isinstance(value, dict):
        raise RefusedError
    return {key: value[key] for key in inner if key in value}
