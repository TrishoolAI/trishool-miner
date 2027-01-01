"""GLM tool calls the engine's parser loses, put right before the answer leaves the box.

GLM writes calls as `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`,
and the model writes the same tags when an argument (a file's content) holds them. The engine's
parser takes the first `</tool_call>` as the end: an unclosed value makes it give up and send the
rest as plain text; `</arg_value></tool_call>` in a value makes it send the call cut short and
drop the rest. Its reasoning parser also keeps a call the model opens before `</think>` inside the
reasoning. This guard never invents a call: it only reads GLM call markup the engine left as text
or reasoning, and raises `UnclearCallsError` (the answer ends interrupted) when the framing can't be
read one way. It runs before sealing, so plain and sealed answers get the same answer.
An answer the output limit cut (finish `length`) is not unclear: its whole calls are sent, a
call left as half-written text stays the text the engine sent, and the finish stays `length`.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any
from uuid import uuid4

OPEN, CLOSE = "<tool_call>", "</tool_call>"
KEY_OPEN, KEY_CLOSE = "<arg_key>", "</arg_key>"
VALUE_OPEN, VALUE_CLOSE = "<arg_value>", "</arg_value>"
REASONING_KEYS = ("reasoning_content", "reasoning")
GLM_PARSERS = ("glm45", "glm47")
# Steps the engine dropped after a call's `</tool_call>`: one may be whitespace before the
# end; two or more mean the closer sat inside an argument and the call was cut short.
MOST_DROPPED_AFTER_CALL = 1
# The model ended its answer itself; any other finish (`length`) stopped it, maybe inside a call.
ENDED = ("stop", "tool_calls")

_NAME = re.compile(r"\s*([^\s<]+)\s*")
_CALL_START = re.compile(r"\s*([^\s<]+)\s*<arg_key>")
_CALL_START_SO_FAR = re.compile(r"\s*([^\s<]*)(\s*)(<[a-z_]*)?")


class UnclearCallsError(Exception):
    """The answer's tool-call framing reads more than one way: never send a guess."""


def wants_guard(params: dict[str, Any], settings: dict[str, Any]) -> bool:
    """A request offering tools to a release whose engine parses GLM calls."""
    offered = params.get("tools") and params.get("tool_choice") != "none"
    return bool(offered) and settings.get("tool_call_parser") in GLM_PARSERS


def _schemas(tools: Any) -> dict[str, dict[str, Any]]:
    schemas: dict[str, dict[str, Any]] = {}
    for tool in tools if isinstance(tools, list) else []:
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            parameters = function.get("parameters")
            properties = parameters.get("properties") if isinstance(parameters, dict) else None
            schemas[function["name"]] = properties if isinstance(properties, dict) else {}
    return schemas


def _convert(value: str, schema: Any) -> Any:
    """The engine's rule: a string-typed or unconstrained argument stays text; `null` is null for
    any other type; other types are read as JSON, or kept as text when they don't parse."""
    kind = schema.get("type") if isinstance(schema, dict) else None
    if kind is None or kind == "string":
        return value
    if value.strip() in ("null", "None"):
        return None
    try:
        return json.loads(value)
    except ValueError:
        return value


def _ends_calls(rest: str) -> bool:
    rest = rest.lstrip()
    return rest == "" or rest.startswith(OPEN)


def _take_value(rest: str) -> tuple[str, str] | None:
    """A value ends at the first `</arg_value>` followed by the next key or by a `</tool_call>`
    that ends the calls; an earlier one is the argument's own text."""
    start = 0
    while (end := rest.find(VALUE_CLOSE, start)) >= 0:
        after = rest[end + len(VALUE_CLOSE) :].lstrip()
        if after.startswith(KEY_OPEN) or (
            after.startswith(CLOSE) and _ends_calls(after[len(CLOSE) :])
        ):
            return rest[:end], after
        start = end + 1
    return None


def read_calls(text: str, schemas: dict[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Every call in `text`, which must hold calls and nothing else, naming offered tools only.
    Raises UnclearCallsError when it can't be read that way."""
    calls: list[tuple[str, dict[str, Any]]] = []
    rest = text.lstrip()
    while rest:
        if not rest.startswith(OPEN):
            raise UnclearCallsError
        name_match = _NAME.match(rest, len(OPEN))
        if name_match is None or name_match.group(1) not in schemas:
            raise UnclearCallsError
        name, rest = name_match.group(1), rest[name_match.end() :]
        arguments: dict[str, Any] = {}
        while rest.startswith(KEY_OPEN):
            key_end = rest.find(KEY_CLOSE)
            if key_end < 0:
                raise UnclearCallsError
            key = rest[len(KEY_OPEN) : key_end].strip()
            rest = rest[key_end + len(KEY_CLOSE) :].lstrip()
            if not rest.startswith(VALUE_OPEN):
                raise UnclearCallsError
            taken = _take_value(rest[len(VALUE_OPEN) :])
            if taken is None:
                raise UnclearCallsError
            value, rest = taken
            arguments[key] = _convert(value, schemas[name].get(key))
        if not rest.startswith(CLOSE):
            raise UnclearCallsError
        rest = rest[len(CLOSE) :].lstrip()
        calls.append((name, arguments))
    if not calls:
        raise UnclearCallsError
    return calls


class CallGuard:
    """One answer's stream, event by event: `feed` returns the events to send now."""

    def __init__(self, tools: Any) -> None:
        self.schemas = _schemas(tools)
        self.held_reasoning: str | None = None
        self.reasoning_key = "reasoning_content"
        self.held_content: str | None = None
        self.maybe_content = ""  # text that may still turn out to start a call
        self.held_calls: list[dict[str, Any]] = []
        self.dropped_after_call = 0
        self.recovered = 0  # calls read from text or reasoning (counted for the log)

    def _starts_call(self, text: str) -> bool:
        """The engine's plain-text fallback: the held call body, which starts with an offered
        tool's name and its first key (the parser already consumed `<tool_call>`)."""
        match = _CALL_START.match(text)
        return match is not None and match.group(1) in self.schemas

    def _may_start_call(self, text: str) -> bool:
        """Text too short to tell: a prefix of an offered name and its first key."""
        match = _CALL_START_SO_FAR.fullmatch(text)
        if match is None:
            return False
        name, space, tag = match.groups()
        if tag is None and not space:
            return any(offered.startswith(name) for offered in self.schemas)
        return name in self.schemas and KEY_OPEN.startswith(tag or "")

    def feed(self, event: dict[str, Any], step_tokens: int) -> list[dict[str, Any]]:
        choices = event.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            return [event]
        choice = choices[0]
        step = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        finish = choice.get("finish_reason")
        out: list[dict[str, Any]] = []
        kept = dict(step)

        if step.get("tool_calls"):
            out += self._flush_reasoning(event)
            if self.maybe_content:
                out.append(_with_delta(event, {"content": self.maybe_content}))
                self.maybe_content = ""
            self.held_calls.append(_with_delta(event, {"tool_calls": step["tool_calls"]}))
            self.dropped_after_call = 0
            kept.pop("tool_calls")
        elif not any(step.get(key) for key in (*REASONING_KEYS, "content")) and finish is None:
            if self.held_calls:
                self.dropped_after_call += step_tokens
            return [event]

        for key in REASONING_KEYS:
            text = kept.get(key)
            if not isinstance(text, str) or not text:
                continue
            if self.held_reasoning is not None:
                self.held_reasoning += text
                kept.pop(key)
            elif (at := text.find(OPEN)) >= 0:
                self.held_reasoning, self.reasoning_key = text[at:], key
                kept[key] = text[:at]

        content = kept.get("content")
        if isinstance(content, str) and content:
            if self.held_content is not None:
                self.held_content += content
                kept.pop("content")
            else:
                out += self._flush_reasoning(event)
                content, self.maybe_content = self.maybe_content + content, ""
                if self._starts_call(content):
                    self.held_content = content
                    kept.pop("content")
                elif self._may_start_call(content):
                    self.maybe_content = content
                    kept.pop("content")
                else:
                    kept["content"] = content

        kept = {key: value for key, value in kept.items() if value not in (None, "")}
        if finish is not None:
            out += self._finish(event, kept, finish)
        elif kept:
            out.append(_with_delta(event, kept))
        return out

    def _flush_reasoning(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        if self.held_reasoning is None:
            return []
        held, self.held_reasoning = self.held_reasoning, None
        return [_with_delta(event, {self.reasoning_key: held})]

    def _finish(
        self, event: dict[str, Any], kept: dict[str, Any], finish: str
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        found: list[tuple[str, dict[str, Any]]] = []
        was_cut = finish not in ENDED
        if self.maybe_content:
            kept = {"content": self.maybe_content, **kept}
        if self.held_content is not None:
            body = self.held_content.lstrip()
            try:
                found = read_calls(body if body.startswith(OPEN) else OPEN + body, self.schemas)
            except UnclearCallsError:
                if not was_cut:
                    raise
                kept = {**kept, "content": self.held_content}
        elif self.held_reasoning is not None:
            if not self.held_calls:
                try:
                    found = read_calls(self.held_reasoning, self.schemas)
                    self.held_reasoning = None
                except UnclearCallsError:
                    found = []
            out += self._flush_reasoning(event)
        if (
            self.held_calls
            and self.dropped_after_call > MOST_DROPPED_AFTER_CALL
            and not was_cut  # the steps of a next call the limit cut are dropped too
        ):
            raise UnclearCallsError
        out += self.held_calls
        first_index = len(self.held_calls)
        self.recovered = len(found)
        if found:
            calls = [
                {
                    "index": first_index + offset,
                    "id": f"call_{uuid4().hex[:24]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
                for offset, (name, arguments) in enumerate(found)
            ]
            out.append(_with_delta(event, {"tool_calls": calls}))
        ending = _with_delta(event, kept)
        has_calls = bool(found or self.held_calls)
        ending["choices"][0]["finish_reason"] = (
            "tool_calls" if has_calls and not was_cut else finish
        )
        out.append(ending)
        return out


def _with_delta(event: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    """A copy of `event` (its id, model, created) whose one choice carries `delta`, no finish."""
    made = {key: value for key, value in event.items() if key != "choices"}
    choice = {key: value for key, value in event["choices"][0].items() if key != "delta"}
    made["choices"] = [
        {**copy.deepcopy(choice), "delta": copy.deepcopy(delta), "finish_reason": None}
    ]
    return made
