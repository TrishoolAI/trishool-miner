"""The request gate's wire shapes (box_protocol_v1.md "Request gate"): the `rules` object the
platform adds to `request` and `e2e_request`, and the fields a `failed` request_refused may carry.
Rules hold no secret and ride the request's own line; a shape this box can't read is a protocol
fault, never the customer's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

RULES = frozenset({"images_disabled", "too_many_images", "thinking_always_on", "effort_disabled"})
EFFORT_LEVELS = frozenset({"none", "minimal", "low", "medium", "high", "max"})
OFF_LEVELS = frozenset({"none", "minimal"})
VERSION = 1


class BadRulesError(ValueError):
    """The platform sent rules this box can't read: the platform's fault, never the customer's."""


@dataclass(frozen=True)
class Rules:
    """One request's rules. None on a field: the platform set no rule for it."""

    takes_images: bool | None = None
    max_images: int | None = None
    max_output: int | None = None
    efforts: tuple[str, ...] | None = None
    can_disable_thinking: bool | None = None


def _count(value: Any, least: int) -> int:
    if type(value) is not int or value < least:
        raise BadRulesError
    return value


def _flag(value: Any) -> bool:
    if type(value) is not bool:
        raise BadRulesError
    return value


def read_rules(raw: Any) -> Rules | None:
    """The `rules` object of a request, or None when none was sent. Keys this box doesn't know
    are left for a later box: the platform only adds keys under a new name."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or raw.get("v") != VERSION:
        raise BadRulesError
    images = raw.get("images")
    takes_images = max_images = None
    if images is not None:
        if not isinstance(images, dict):
            raise BadRulesError
        takes_images = _flag(images.get("allowed"))
        max_images = _count(images.get("max_count"), 0)
    max_output = _count(raw["max_output"], 1) if "max_output" in raw else None
    efforts = None
    if "efforts" in raw:
        levels = raw["efforts"]
        if not isinstance(levels, list) or not set(levels) <= EFFORT_LEVELS:
            raise BadRulesError
        if len(set(levels)) != len(levels):
            raise BadRulesError
        efforts = tuple(levels)
    can_disable = raw.get("can_disable_thinking")
    return Rules(
        takes_images=takes_images,
        max_images=max_images,
        max_output=max_output,
        efforts=efforts,
        can_disable_thinking=None if can_disable is None else _flag(can_disable),
    )


REFUSED = "request_refused"
REFUSAL_FIELDS = {"rule": str, "param": str, "limit": int, "got": int, "value": str}
PARAMS = frozenset(
    {"messages", "reasoning_effort", "reasoning.effort", "chat_template_kwargs.enable_thinking"}
)


def refusal_detail_ok(body: dict[str, Any]) -> str | None:
    """The first bad field of a `failed`'s gate detail, or None. The detail appears only beside
    request_refused, which always names a known rule; counts are >= 0, names from closed lists."""
    named = [name for name in REFUSAL_FIELDS if name in body]
    if body["code"] != REFUSED:
        return named[0] if named else None
    if body.get("rule") not in RULES:
        return "rule"
    if "param" in body and body["param"] not in PARAMS:
        return "param"
    if "value" in body and body["value"] not in EFFORT_LEVELS:
        return "value"
    for name in ("limit", "got"):
        if name in body and (type(body[name]) is not int or body[name] < 0):
            return name
    return None
