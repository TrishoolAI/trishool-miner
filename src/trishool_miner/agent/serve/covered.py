"""Rebuild the part of a request that one cache fingerprint covers.

The platform chooses the cut. The box rebuilds the same bytes: every tool definition, every
message before `msg`, and the first `end` characters of message `msg`. Text parts are joined.
An image or file part is kept only when it sits before that cut.
"""

from __future__ import annotations

import json
from typing import Any


def tools_text(tools: list[Any] | None) -> str:
    """Tool definitions as JSON, in the order given, with no spaces."""
    if not tools:
        return ""
    return json.dumps(tools, separators=(",", ":"), ensure_ascii=False)


def message_text(content: Any) -> str:
    """The text a fingerprint counts. A list of parts contributes its text parts, joined."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if (
            isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        ):
            parts.append(part["text"])
    return "".join(parts)


def locate_cut(tools: list[Any] | None, messages: list[Any], chars: int) -> tuple[int, int] | None:
    """Where a prefix of `chars` characters ends.

    None when that cut falls inside the tool definitions or inside a role, or past the prompt.
    Otherwise `(msg, end)`: message index, and how many characters of that message's text are
    inside the prefix.
    """
    if chars < 0:
        return None
    pos = len(tools_text(tools))
    if chars < pos:
        return None
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            return None
        role = message.get("role")
        role_text = role if isinstance(role, str) else ""
        role_end = pos + len(role_text)
        if pos < chars < role_end:
            return None
        text = message_text(message.get("content"))
        text_end = role_end + len(text)
        if role_end <= chars <= text_end:
            return index, chars - role_end
        pos = text_end
    return None


def rebuild(
    messages: list[Any], tools: list[Any] | None, msg: int, end: int
) -> dict[str, Any] | None:
    """The covered part, ready to tokenize. None when `msg` does not point at a message."""
    if msg < 0 or end < 0 or msg >= len(messages):
        return None
    kept: list[Any] = []
    for message in messages[:msg]:
        if not isinstance(message, dict):
            return None
        kept.append(message)
    target = messages[msg]
    if not isinstance(target, dict):
        return None
    cut = dict(target)
    cut["content"] = _cut_content(target.get("content"), end)
    kept.append(cut)
    covered: dict[str, Any] = {"messages": kept}
    if tools:
        covered["tools"] = tools
    return covered


def _cut_content(content: Any, end: int) -> Any:
    if isinstance(content, str):
        return content[:end]
    if not isinstance(content, list):
        return ""
    remaining = end
    kept: list[Any] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") == "text" and isinstance(part.get("text"), str):
            take = part["text"][:remaining]
            remaining -= len(take)
            if take:
                kept.append({**part, "text": take})
            if len(take) < len(part["text"]):
                break
            continue
        if remaining <= 0:
            break
        kept.append(part)
    return kept
