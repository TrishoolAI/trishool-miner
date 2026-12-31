"""The request allow-list: which customer fields the box reads, with the gateway's own bounds.

Plain and sealed requests pass the same rules, so a sealed body can't reach an engine option
the gateway would have dropped. A value the gateway refuses is refused here, naming every
failing field by its JSON path as the gateway does (`FieldsRefusedError`), or the first content
part the engine can't take when no field fails (`PartRefusedError`); a field the gateway doesn't
know is dropped, as the gateway drops it. Numbers and bools are
read the way the gateway reads them (pydantic's lax forms: "5", "yes") and kept as real JSON
types. Both sides are tested against tests/vectors/request_allow_list_v1.json: change them
together.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

MAX_OUTPUT_TOKENS = 131_072
MAX_MESSAGES = 4_096
MAX_MODEL_CHARS = 200
MAX_STOPS = 4
MAX_STOP_BYTES = 1_024
SAFE_INTEGER = 1 << 53
ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})
# xhigh is read too: the gateway serves it as high where the model has a high (box_effort).
EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh"})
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


@dataclass(frozen=True)
class Problem:
    """One failing field: its JSON path (relative while a reader raises it), the integer sent
    where the gateway's words show it, and whether it was required and missing or null."""

    param: str = ""
    got: int | None = None
    is_required: bool = False


class RefusedError(ValueError):
    """The request breaks the allow-list: the customer's to fix. A reader raises it with paths
    relative to the value it read; read_request gives the whole body's refusal."""

    def __init__(self, *problems: Problem) -> None:
        super().__init__("invalid_input")
        self.problems = problems or (Problem(),)


class FieldsRefusedError(RefusedError):
    """Every failing field of the body, by full path, sorted and each path once (the gateway's
    order)."""


class PartRefusedError(RefusedError):
    """No field fails, but a content part does: `content_part` (a part the engine can't take) or
    `image_not_data` (an image sent as a link). The first such part in message order decides."""

    def __init__(self, rule: str) -> None:
        super().__init__()
        self.rule = rule


def _joined(field: str, sub: str) -> str:
    if not sub:
        return field
    return field + sub if sub.startswith("[") else f"{field}.{sub}"


def _under(field: str, problems: tuple[Problem, ...]) -> list[Problem]:
    return [Problem(_joined(field, p.param), p.got, p.is_required) for p in problems]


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
            raise RefusedError(Problem(got=number))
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
    if not isinstance(value, list):
        raise RefusedError
    wrong = [
        Problem(f"[{index}]") for index, tool in enumerate(value) if not isinstance(tool, dict)
    ]
    if wrong:
        raise RefusedError(*wrong)
    return value


def read_response_format(value: Any) -> dict[str, Any]:
    kind = an_object(value).get("type")
    if not isinstance(kind, str) or kind not in RESPONSE_FORMATS:
        raise RefusedError(Problem("type"))
    return value


def read_logit_bias(value: Any) -> dict[str, float]:
    return {key: read_float(bias) for key, bias in an_object(value).items()}


def read_effort(value: Any) -> str:
    if not isinstance(value, str) or value not in EFFORTS:
        raise RefusedError
    return value


def read_n(value: Any) -> int:
    number = read_int(value)
    if number != 1:
        raise RefusedError(Problem(got=number))
    return 1


def read_model(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > MAX_MODEL_CHARS:
        raise RefusedError
    return value


def read_reasoning(value: Any) -> dict[str, Any]:
    effort = an_object(value).get("effort")
    return {} if effort is None else _read_keys({"effort": effort}, {"effort": read_effort})


# Budgets past the output cap are read, as the gateway reads them; thinking stays below max_tokens.
_THINKING: dict[str, Callable[[Any], Any]] = {
    "enable_thinking": read_bool,
    "thinking_budget": bounded_int(1, SAFE_INTEGER),
    "max_thinking_tokens": bounded_int(1, SAFE_INTEGER),
}


def _read_keys(values: dict[str, Any], readers: dict[str, Callable[[Any], Any]]) -> dict[str, Any]:
    """Each set key read by its reader; every failing key named, as the gateway names them."""
    read: dict[str, Any] = {}
    wrong: list[Problem] = []
    for key, reader in readers.items():
        if values.get(key) is None:
            continue
        try:
            read[key] = reader(values[key])
        except RefusedError as refused:
            wrong.extend(_under(key, refused.problems))
    if wrong:
        raise RefusedError(*wrong)
    return read


def read_template_kwargs(value: Any) -> dict[str, Any]:
    return _read_keys(an_object(value), {key: _THINKING[key] for key in THINKING_KEYS})


def read_stream_options(value: Any) -> dict[str, bool]:
    return _read_keys(an_object(value), dict.fromkeys(STREAM_OPTION_KEYS, read_bool))


READERS: dict[str, Callable[[Any], Any]] = {
    "model": read_model,
    "stream": read_bool,
    "stream_options": read_stream_options,
    "n": read_n,
    # Read past the cap: the request gate lowers it, as the gateway does for a plain request.
    "max_tokens": bounded_int(1, SAFE_INTEGER),
    "max_completion_tokens": bounded_int(1, SAFE_INTEGER),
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
    "reasoning_effort": read_effort,
    "reasoning": read_reasoning,
    "chat_template_kwargs": read_template_kwargs,
    "provider": an_object,
    # Read and checked always; reach the engine only on a request the platform marked resume.
    "continue_final_message": read_bool,
    "add_generation_prompt": read_bool,
}


def read_request(body: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The messages and the known fields of a chat body, checked and in real JSON types, or the
    body's refusal: every failing field (FieldsRefusedError), else the first content part the
    engine can't take (PartRefusedError), the gateway's order.
    """
    problems: list[Problem] = []
    params = _read_params(body, problems)
    messages, part_rule = _read_messages(body, problems)
    if problems:
        firsts = {problem.param: problem for problem in reversed(problems)}
        raise FieldsRefusedError(*(firsts[param] for param in sorted(firsts)))
    if part_rule is not None:
        raise PartRefusedError(part_rule)
    return messages, params


def _read_params(body: dict[str, Any], problems: list[Problem]) -> dict[str, Any]:
    """The known fields (not messages). A null known field counts as unset, as at the gateway; a
    null model is required."""
    if body.get("model") is None and "model" in body:
        problems.append(Problem("model", is_required=True))
    params: dict[str, Any] = {}
    for name, read in READERS.items():
        if body.get(name) is None:
            continue
        try:
            params[name] = read(body[name])
        except RefusedError as refused:
            problems.extend(_under(name, refused.problems))
    return params


def _read_messages(
    body: dict[str, Any], problems: list[Problem]
) -> tuple[list[dict[str, Any]], str | None]:
    """The messages, 1 to 4,096 with known roles, each content part rebuilt from known keys;
    and the rule of the first part the engine can't take, if any."""
    value = body.get("messages")
    if value is None:
        problems.append(Problem("messages", is_required=True))
        return [], None
    if not isinstance(value, list):
        problems.append(Problem("messages"))
        return [], None
    if not 1 <= len(value) <= MAX_MESSAGES:
        problems.append(Problem("messages", got=len(value)))
    messages: list[dict[str, Any]] = []
    part_rule: str | None = None
    for index, message in enumerate(value):
        read, rule = _read_message(f"messages[{index}]", message, problems)
        messages.append(read)
        part_rule = part_rule or rule
    return messages, part_rule


def _read_message(
    path: str, message: Any, problems: list[Problem]
) -> tuple[dict[str, Any], str | None]:
    if not isinstance(message, dict):
        problems.append(Problem(path))
        return {}, None
    role = message.get("role")
    if not isinstance(role, str) or role not in ROLES:
        problems.append(Problem(f"{path}.role"))
    content = message.get("content")
    if content is None or isinstance(content, str):
        return message, None
    if not isinstance(content, list):
        problems.append(Problem(f"{path}.content"))
        return message, None
    parts: list[dict[str, Any]] = []
    part_rule: str | None = None
    for index, part in enumerate(content):
        if not isinstance(part, dict):
            problems.append(Problem(f"{path}.content[{index}]"))
            continue
        try:
            parts.append(read_part(part))
        except PartRefusedError as refused:
            part_rule = part_rule or refused.rule
    return message | {"content": parts}, part_rule


def read_part(part: dict[str, Any]) -> dict[str, Any]:
    """One content part rebuilt from its type's known keys, or PartRefusedError."""
    if any(key == "uuid" or key.endswith("_embeds") for key in part):
        raise PartRefusedError("content_part")
    kind = part.get("type")
    if not isinstance(kind, str) or kind not in PART_KEYS:
        raise PartRefusedError("content_part")
    rebuilt: dict[str, Any] = {"type": kind}
    try:
        for key, inner in PART_KEYS[kind].items():
            rebuilt[key] = read_part_value(part.get(key), inner)
    except RefusedError:
        raise PartRefusedError("content_part") from None
    if kind == "image_url":
        url = rebuilt["image_url"].get("url")
        if not isinstance(url, str) or not url:
            raise PartRefusedError("content_part")
        if not url.startswith("data:"):
            raise PartRefusedError("image_not_data")
    return rebuilt


def read_part_value(value: Any, inner: tuple[str, ...]) -> Any:
    if not inner:
        if not isinstance(value, str):
            raise RefusedError
        return value
    if not isinstance(value, dict):
        raise RefusedError
    return {key: value[key] for key in inner if key in value}
