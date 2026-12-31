"""Seal a request that has already been opened, and seal the engine's answer.

The customer's salt is mixed into the engine salt and then dropped. It is not logged.
The response shared secret is wiped when the answer finishes or fails.
"""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from pydantic import ValidationError

from trishool_miner.agent.interfaces import ChatRequest
from trishool_miner.agent.serve.policy import BadRequestError, parse_request, read_body
from trishool_miner.protocol.e2e import (
    DONE_TEXT,
    INFO_RESP,
    E2EError,
    Opened,
    canonical,
    delta_piece,
    seal_end,
    seal_piece,
    seal_whole,
    stream_end_key,
    stream_key,
    wipe,
)
from trishool_miner.protocol.objects import Extension

SendChunk = Callable[[int, str], Awaitable[None]]

PATH = "/v1/chat/completions"
_HEADER_KEYS = frozenset({"model", "max_tokens", "body_bytes", "stream", "path"})


def mix_salt(platform: str, customer: str | None) -> str:
    """Platform salt alone, or hex(SHA-256(platform || 0x00 || customer))."""
    if customer is None:
        return platform
    return hashlib.sha256(platform.encode() + b"\x00" + customer.encode()).hexdigest()


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def accept_e2e(
    request_id: str,
    opened: Opened,
    headers: Any,
    trishool: Any,
    served_model: str | None,
    aliases: Sequence[str] = (),
) -> ChatRequest:
    """Check the loaded model and the readable headers, then build a chat request.

    ``e2e_model_mismatch`` when no model is loaded or the body names neither its served name
    nor one of the served aliases its load_model gave (a renamed model's public id).
    The body's fields are read before they are compared with the headers, so a field the
    allow-list refuses is the customer's error (CustomerInputError), as on a plain request.
    ``e2e_header_mismatch`` when the headers disagree with the body, the path is not
    ``/v1/chat/completions``, or the body asks for more tokens than the header.
    """
    body_model = opened.body.get("model")
    if not isinstance(served_model, str) or not served_model:
        raise E2EError("e2e_model_mismatch")
    if body_model != served_model and body_model not in aliases:
        raise E2EError("e2e_model_mismatch")
    if not isinstance(headers, dict) or set(headers) != _HEADER_KEYS:
        raise E2EError("e2e_header_mismatch")
    if (
        headers["model"] != body_model
        or headers["path"] != PATH
        or not isinstance(headers["model"], str)
        or not isinstance(headers["path"], str)
        or not isinstance(headers["stream"], bool)
        or not _whole(headers["max_tokens"])
        or not _whole(headers["body_bytes"])
        or headers["body_bytes"] != opened.plain_len
    ):
        raise E2EError("e2e_header_mismatch")
    # The body's own fields first, so a bad stream or max_tokens is refused as on a plain request.
    read_body(opened.body)
    stream = opened.body.get("stream", False)
    if not isinstance(stream, bool) or headers["stream"] is not stream:
        raise E2EError("e2e_header_mismatch")
    present = [key for key in ("max_tokens", "max_completion_tokens") if key in opened.body]
    if not present:
        opened.body["max_tokens"] = headers["max_tokens"]
    else:
        for key in present:
            value = opened.body[key]
            if not _whole(value) or value > headers["max_tokens"]:
                raise E2EError("e2e_header_mismatch")
    opened.stream = stream
    try:
        extension = Extension.model_validate(trishool)
    except ValidationError:
        raise BadRequestError("bad_payload") from None
    salt = mix_salt(extension.cache_salt, opened.customer_salt)
    scope = "account" if opened.customer_salt is None else "account_and_customer"
    opened.customer_salt = None
    block: dict[str, Any] = {"client_nonce": extension.client_nonce, "cache_salt": salt}
    if extension.prefix:
        block["prefix"] = [item.model_dump() for item in extension.prefix]
    # The customer's routing-hint key (a keyed X-Trishool-Prefix) never reaches the engine.
    opened.body.pop("trishool_prefix_key", None)
    opened.body["trishool"] = block
    request = parse_request(request_id, json.dumps(opened.body))
    request.e2e_response_pk = opened.response_pk
    request.e2e_stream = opened.stream
    request.e2e_delta = opened.delta
    request.received_sha256 = opened.plain_sha256
    request.e2ee_proof = opened.proof
    request.cache_scope = scope
    request.claim = opened.claim
    return request


def _loads_event(event: str) -> dict[str, Any]:
    line = event.strip()
    if line.startswith("data:"):
        line = line[5:].strip()
    obj = json.loads(line)
    if not isinstance(obj, dict):
        raise ValueError("event")
    return obj


def _token_text(obj: dict[str, Any]) -> str | None:
    choices = obj.get("choices")
    if not isinstance(choices, list):
        return None
    parts: list[str] = []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        text = delta.get("content")
        if isinstance(text, str) and text:
            parts.append(text)
    if not parts:
        return None
    return "".join(parts)


# The answer fields a v1.2 delta piece carries, under the engine's own names (as a plain answer).
DELTA_KEYS = ("content", "reasoning_content", "reasoning", "tool_calls")
REASONING_KEYS = ("reasoning_content", "reasoning")


def _delta_piece(obj: dict[str, Any]) -> str | bytes | None:
    """A v1.2 stream's piece for one engine event: plain token text when choice 0 carries only
    text, else a delta piece with its text, reasoning, tool calls and finish reason. None when
    it carries none of them (the role-only first event, a usage event)."""
    choices = obj.get("choices")
    delta: dict[str, Any] = {}
    finish: str | None = None
    for choice in choices if isinstance(choices, list) else []:
        if not isinstance(choice, dict) or choice.get("index", 0) != 0:
            continue
        step = choice.get("delta")
        if isinstance(step, dict):
            for key in DELTA_KEYS:
                value = step.get(key)
                if key == "tool_calls" and isinstance(value, list) and value:
                    delta.setdefault(key, []).extend(value)
                elif key != "tool_calls" and isinstance(value, str) and value:
                    delta[key] = delta.get(key, "") + value
        if isinstance(choice.get("finish_reason"), str):
            finish = choice["finish_reason"]
    if finish is None and set(delta) == {"content"}:
        return delta["content"]
    if finish is None and not delta:
        return None
    piece: dict[str, Any] = {"delta": delta}
    if finish is not None:
        piece["finish_reason"] = finish
    return delta_piece(piece)


def _merge_tools(dst: dict[int, dict[str, Any]], calls: Any) -> None:
    if not isinstance(calls, list):
        return
    for call in calls:
        if not isinstance(call, dict):
            continue
        index = call.get("index", 0)
        if not _whole(index):
            continue
        slot = dst.setdefault(
            index, {"index": index, "type": "function", "function": {"name": "", "arguments": ""}}
        )
        if isinstance(call.get("id"), str):
            slot["id"] = call["id"]
        function = call.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if isinstance(name, str) and name:
            slot["function"]["name"] = name
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            slot["function"]["arguments"] += arguments


def assemble(events: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build one chat.completion from the engine's stream, plus the usage object."""
    content: dict[int, list[str]] = {}
    role: dict[int, str] = {}
    thought: dict[int, dict[str, list[str]]] = {}
    finish: dict[int, str | None] = {}
    tools: dict[int, dict[int, dict[str, Any]]] = {}
    usage: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    proof: dict[str, Any] | None = None
    for event in events:
        if isinstance(event.get("proof"), dict):
            proof = event["proof"]
        for key in ("id", "created", "model"):
            if key in event and key not in meta:
                meta[key] = event[key]
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        choices = event.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            index = choice.get("index", 0)
            if not _whole(index):
                index = 0
            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
            if isinstance(delta.get("role"), str):
                role.setdefault(index, delta["role"])
            text = delta.get("content")
            if isinstance(text, str) and text:
                content.setdefault(index, []).append(text)
            for key in REASONING_KEYS:
                part = delta.get(key)
                if isinstance(part, str) and part:
                    thought.setdefault(index, {}).setdefault(key, []).append(part)
            _merge_tools(tools.setdefault(index, {}), delta.get("tool_calls"))
            if isinstance(choice.get("finish_reason"), str):
                finish[index] = choice["finish_reason"]
    indexes = sorted(set(content) | set(role) | set(finish) | set(tools) | set(thought)) or [0]
    built: list[dict[str, Any]] = []
    for index in indexes:
        message: dict[str, Any] = {
            "role": role.get(index, "assistant"),
            "content": "".join(content.get(index, [])),
        }
        # The reasoning under the engine's own field name, as a plain whole answer has it.
        for key, parts in (thought.get(index) or {}).items():
            message[key] = "".join(parts)
        merged = tools.get(index) or {}
        if merged:
            message["tool_calls"] = [merged[i] for i in sorted(merged)]
        built.append({"index": index, "message": message, "finish_reason": finish.get(index)})
    completion = {
        "id": meta.get("id", ""),
        "object": "chat.completion",
        "created": meta.get("created", 0),
        "model": meta.get("model", ""),
        "choices": built,
        "usage": usage,
    }
    if proof is not None:
        # TOPLOC (N24): the same `proof` member a plain answer carries, sealed with the answer.
        completion["proof"] = proof
    return completion, usage


def proof_commitment(proof: dict[str, Any]) -> str:
    """The receipt's toploc_commitment: sha256 of the `proof` member's canonical JSON."""
    return "sha256:" + hashlib.sha256(canonical(proof)).hexdigest()


def _finish_reason(obj: dict[str, Any]) -> str | None:
    choices = obj.get("choices")
    if not isinstance(choices, list):
        return None
    for choice in choices:
        if isinstance(choice, dict) and isinstance(choice.get("finish_reason"), str):
            return choice["finish_reason"]
    return None


def _dump(obj: dict[str, Any]) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class AnswerSeal:
    """Sealed chunk payloads. ``add``, ``close`` and ``discard`` match the bundler.

    A finished stream ends with one sealed end piece (v1.1) before the sealed ``[DONE]``: the
    finish reason, usage, and the whole answer's proof when one was made."""

    def __init__(
        self, response_pk: bytes, stream: bool, send_chunk: SendChunk, delta: bool = False
    ) -> None:
        self._pk = response_pk
        self._stream = stream
        self._delta = delta
        self._send = send_chunk
        self._events: list[dict[str, Any]] = []
        self._index = 0
        self._piece = 0
        self._key: bytearray | None = None
        self._end_key: bytearray | None = None
        self._finish: str | None = None
        self._usage: dict[str, Any] = {}
        self._proof: dict[str, Any] | None = None
        self._ss: bytearray | None = None
        self._init_sent = False
        self.seal_done = False
        self._closed = False

    async def add(self, event: str) -> None:
        obj = _loads_event(event)
        if not self._stream:
            self._events.append(obj)
            return
        await self._ensure_init()
        if isinstance(obj.get("proof"), dict):
            self._proof = obj["proof"]
        self._finish = _finish_reason(obj) or self._finish
        text = _delta_piece(obj) if self._delta else _token_text(obj)
        if text is not None:
            await self._send_piece(text)
        usage = obj.get("usage")
        if isinstance(usage, dict):
            self._usage = usage
            await self._emit({"usage": usage})

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self.seal_done:
            self._events.clear()
            return
        if self._stream:
            await self._ensure_init()
            await self._send_end()
            await self._send_piece(DONE_TEXT)
            return
        completion, usage = assemble(self._events)
        self._events.clear()
        raw = _dump(completion).encode()
        blob, ss = seal_whole(self._pk, raw, INFO_RESP)
        self._ss = ss
        try:
            await self._emit({"e2e": blob, "usage": usage})
        finally:
            self.wipe()

    def discard(self) -> None:
        self._closed = True
        self._events.clear()
        self.wipe()

    def wipe(self) -> None:
        """Zero the response key and the response shared secret."""
        wipe(self._key)
        wipe(self._end_key)
        wipe(self._ss)
        self._key = None
        self._end_key = None
        self._ss = None

    async def _ensure_init(self) -> None:
        if self._init_sent:
            return
        init, key, ss = stream_key(self._pk)
        self._key = key
        self._ss = ss
        self._end_key = stream_end_key(bytes(ss), base64.b64decode(init))
        self._init_sent = True
        await self._emit({"e2e_init": init})

    async def _send_end(self) -> None:
        """The usage stays readable beside the sealed end piece: a v1 reader skips any object
        with `usage` and no `e2e`, and the gateway bills from it as before."""
        if self._end_key is None:
            return
        end: dict[str, Any] = {"finish_reason": self._finish, "usage": self._usage}
        end["toploc_commitment"] = None
        if self._proof is not None:
            end["proof"] = self._proof
            end["toploc_commitment"] = proof_commitment(self._proof)
        await self._emit({"usage": self._usage, "e2e_end": seal_end(bytes(self._end_key), end)})

    async def _send_piece(self, text: str | bytes) -> None:
        if self._key is None:
            return
        payload = seal_piece(bytes(self._key), self._piece, text)
        self._piece += 1
        await self._emit({"e2e": payload})

    async def _emit(self, obj: dict[str, Any]) -> None:
        index = self._index
        self._index += 1
        await self._send(index, _dump(obj))
