"""The request gate (box_protocol_v1.md "Request gate"): the model's request rules, sent by the
platform with every request, checked the same way on plain and sealed bodies before the engine
sees them. It reads and writes only the OpenAI chat body, never engine options, so it stays the
same whatever engine serves. A refusal carries the rule's name and numbers, never content; the
platform words it as it words a plain request's. Tested against tests/vectors/request_gate_v1.json.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from trishool_miner.protocol.request_rules import (
    MAX_PROBLEMS,
    OFF_LEVELS,
    PATH,
    RULES,
    BadRulesError,
    Rules,
    read_rules,
)

from .allow_list import MAX_OUTPUT_TOKENS, Problem

__all__ = ["RULES", "BadRulesError", "GateRefusedError", "Rules", "check", "read_rules"]

OUTPUT_FIELDS = ("max_tokens", "max_completion_tokens")


class GateRefusedError(Exception):
    """A request one of the rules refuses: `failed` request_refused with these fields."""

    def __init__(
        self,
        rule: str,
        param: str | None = None,
        limit: int | None = None,
        got: int | None = None,
        value: str | None = None,
    ) -> None:
        super().__init__(rule)
        self.rule = rule
        self.detail = {"param": param, "limit": limit, "got": got, "value": value}
        self.problems: list[dict[str, Any]] = []

    @classmethod
    def fields_refused(cls, problems: Iterable[Problem]) -> GateRefusedError:
        """invalid_param: every failing field, by path, with the integer sent where shown. An entry
        past number 99,999 has no path in the protocol: the list it is in is named instead, once."""
        refused = cls("invalid_param")
        by_path: dict[str, dict[str, Any]] = {}
        for problem in list(problems)[:MAX_PROBLEMS]:
            path = PATH.match(problem.param)
            if path is not None and path.group() != problem.param:
                by_path.setdefault(path.group(), {"param": path.group()})
                continue
            named: dict[str, Any] = {"param": problem.param}
            if problem.got is not None:
                named["got"] = problem.got
            if problem.is_required:
                named["required"] = True
            by_path[problem.param] = named
        refused.problems = [by_path[param] for param in sorted(by_path)]
        return refused

    def fields(self) -> dict[str, Any]:
        named = {name: value for name, value in self.detail.items() if value is not None}
        if self.problems:
            named["problems"] = self.problems
        return {"rule": self.rule, **named}


def count_images(messages: list[dict[str, Any]]) -> int:
    """image_url parts across every message, as the gateway counts them."""
    total = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            total += sum(1 for part in content if part.get("type") == "image_url")
    return total


def engine_image_limit(settings: dict[str, Any]) -> int | None:
    """The engine's own images-per-request limit (release setting limit_mm_per_prompt), or None."""
    limit = settings.get("limit_mm_per_prompt")
    return limit if type(limit) is int and limit >= 1 else None


def _check_images(
    messages: list[dict[str, Any]], rules: Rules, engine_limit: int | None = None
) -> None:
    if rules.takes_images is None:
        return
    images = count_images(messages)
    if images == 0:
        return
    if not rules.takes_images:
        raise GateRefusedError("images_disabled")
    # The lower of the rules' cap and the engine's own limit: past the engine's, the engine would
    # refuse in its own words, so the customer gets the gate's at that number instead.
    limits = [limit for limit in (rules.max_images, engine_limit) if limit is not None]
    if limits and images > min(limits):
        raise GateRefusedError("too_many_images", "messages", min(limits), images)


def decoded_size(url: str) -> int:
    """The decoded size of a data URL's base64 text, worked out from its length as the gateway
    does (three bytes per four characters, less the padding); nothing is decoded."""
    _, comma, text = url.partition(",")
    if not (url.startswith("data:") and comma):
        text = url
    size = len(text) // 4 * 3
    if text.endswith("=="):
        size -= 2
    elif text.endswith("="):
        size -= 1
    return max(size, 0)


def largest_image(messages: list[dict[str, Any]]) -> int:
    """The decoded size of the largest image_url part across every message (0: none)."""
    largest = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") == "image_url":
                url = (part.get("image_url") or {}).get("url") or ""
                largest = max(largest, decoded_size(url))
    return largest


def _check_image_size(messages: list[dict[str, Any]], rules: Rules) -> None:
    if rules.max_image_bytes is None:
        return
    largest = largest_image(messages)
    if largest > rules.max_image_bytes:
        raise GateRefusedError("image_too_large", "messages", rules.max_image_bytes, largest)


def deciding_level(params: dict[str, Any]) -> tuple[str | None, str]:
    """The level that decides and its field: reasoning_effort, else reasoning.effort."""
    level = params.get("reasoning_effort")
    if level is not None:
        return level, "reasoning_effort"
    reasoning = params.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort") is not None:
        return reasoning["effort"], "reasoning.effort"
    return None, "reasoning_effort"


def _check_thinking(params: dict[str, Any], rules: Rules) -> None:
    """The gateway's order: a level wins over enable_thinking; off on a model that always
    thinks is refused before the level list is looked at."""
    level, param = deciding_level(params)
    if level == "xhigh":
        level = "high"  # served as high, as the gateway serves it
    is_off = level in OFF_LEVELS
    if level is None:
        kwargs = params.get("chat_template_kwargs")
        if isinstance(kwargs, dict) and kwargs.get("enable_thinking") is False:
            is_off, param = True, "chat_template_kwargs.enable_thinking"
    if is_off and rules.can_disable_thinking is False:
        raise GateRefusedError("thinking_always_on", param)
    if level is not None and rules.efforts is not None and level not in rules.efforts:
        raise GateRefusedError("effort_disabled", param, value=level)


def _lowered_output(params: dict[str, Any], rules: Rules | None) -> dict[str, int]:
    cap = MAX_OUTPUT_TOKENS
    if rules is not None and rules.max_output is not None:
        cap = rules.max_output
    return {
        name: cap
        for name in OUTPUT_FIELDS
        if isinstance(params.get(name), int) and params[name] > cap
    }


def check(
    params: dict[str, Any],
    messages: list[dict[str, Any]],
    rules: Rules | None,
    engine_limit: int | None = None,
) -> dict[str, Any]:
    """The fields to rewrite (empty: none), or GateRefusedError. With no rules sent only the output
    cap applies, at the gateway's own 131,072. engine_limit is the engine's images-per-request."""
    if rules is not None:
        _check_images(messages, rules, engine_limit)
        _check_image_size(messages, rules)
        _check_thinking(params, rules)
    return _lowered_output(params, rules)
