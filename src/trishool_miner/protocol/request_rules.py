"""The request gate's wire shapes (box_protocol_v1.md "Request gate"): the `rules` object the
platform adds to `request` and `e2e_request`, and the fields a `failed` request_refused may carry.
Rules hold no secret and ride the request's own line; a shape this box can't read is a protocol
fault, never the customer's.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# The model's rules, in the order the box checks them, then the allow-list's own refusals of the
# body: invalid_param (every failing field), content_part and image_not_data (the first bad part).
MODEL_RULES = (
    "images_disabled",
    "too_many_images",
    "image_too_large",
    "thinking_always_on",
    "effort_disabled",
)
FIELD_RULES = ("invalid_param", "content_part", "image_not_data")
RULES = frozenset(MODEL_RULES + FIELD_RULES)
EFFORT_LEVELS = frozenset({"none", "minimal", "low", "medium", "high", "max"})
OFF_LEVELS = frozenset({"none", "minimal"})
# The levels a customer may name on a plain request, as `customer_effort` carries them.
CUSTOMER_LEVELS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh"})
VERSION = 1


class BadRulesError(ValueError):
    """The platform sent rules this box can't read: the platform's fault, never the customer's."""


@dataclass(frozen=True)
class Rules:
    """One request's rules. None on a field: the platform set no rule for it."""

    takes_images: bool | None = None
    max_images: int | None = None
    # The model's per-image size in decoded bytes, checked after the image count.
    max_image_bytes: int | None = None
    max_output: int | None = None
    efforts: tuple[str, ...] | None = None
    can_disable_thinking: bool | None = None
    # A plain request's own level (None: it named none), sent so the box maps it by the release's
    # map as it maps a sealed one. carries_effort False: the gateway's word stands.
    customer_effort: str | None = None
    carries_effort: bool = False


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
    max_image_bytes = _count(raw["max_image_bytes"], 1) if "max_image_bytes" in raw else None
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
    customer_effort = raw.get("customer_effort")
    if customer_effort is not None and (
        not isinstance(customer_effort, str) or customer_effort not in CUSTOMER_LEVELS
    ):
        raise BadRulesError
    return Rules(
        takes_images=takes_images,
        max_images=max_images,
        max_image_bytes=max_image_bytes,
        max_output=max_output,
        efforts=efforts,
        can_disable_thinking=None if can_disable is None else _flag(can_disable),
        customer_effort=customer_effort,
        carries_effort="customer_effort" in raw,
    )


REFUSED = "request_refused"
REFUSAL_FIELDS = {
    "rule": str,
    "param": str,
    "limit": int,
    "got": int,
    "value": str,
    "problems": list,
}
# An invalid_param refusal names at most this many fields, each by its JSON path.
MAX_PROBLEMS = 64
PATH = re.compile(r"[a-z_]{1,64}(\.[a-z_]{1,64}|\[[0-9]{1,5}\])*")
MAX_PATH_CHARS = 128
PROBLEM_FIELDS = frozenset({"param", "got", "required"})
PARAMS = frozenset(
    {"messages", "reasoning_effort", "reasoning.effort", "chat_template_kwargs.enable_thinking"}
)


def refusal_detail_ok(body: dict[str, Any]) -> str | None:
    """The first bad field of a `failed`'s gate detail, or None. The detail appears only beside
    request_refused, which always names a known rule; counts are >= 0, names from closed lists."""
    named = [name for name in REFUSAL_FIELDS if name in body]
    if body["code"] != REFUSED:
        return named[0] if named else None
    rule = body.get("rule")
    if rule not in RULES:
        return "rule"
    if ("problems" in body) != (rule == "invalid_param"):
        return "problems"
    if "problems" in body and not _problems_ok(body["problems"]):
        return "problems"
    if rule == "invalid_param" and "param" in body:
        return "param"
    if rule in ("content_part", "image_not_data") and body.get("param") != "messages":
        return "param"
    if "param" in body and body["param"] not in PARAMS:
        return "param"
    if "value" in body and body["value"] not in EFFORT_LEVELS:
        return "value"
    for name in ("limit", "got"):
        if name in body and (type(body[name]) is not int or body[name] < 0):
            return name
    return None


def _problems_ok(problems: Any) -> bool:
    """1 to 64 failing fields: each a JSON path, an integer `got`, `required` only as true."""
    if not isinstance(problems, list) or not 1 <= len(problems) <= MAX_PROBLEMS:
        return False
    return all(_problem_ok(problem) for problem in problems)


def _problem_ok(problem: Any) -> bool:
    if not isinstance(problem, dict) or not set(problem) <= PROBLEM_FIELDS:
        return False
    param = problem.get("param")
    if not isinstance(param, str) or len(param) > MAX_PATH_CHARS or not PATH.fullmatch(param):
        return False
    got = problem.get("got", 0)
    if type(got) is not int:
        return False
    return problem.get("required", True) is True
