from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from trishool_miner.agent.interfaces import ChatRequest, LineDownError, ReceiptContext
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.serve import RequestServer
from trishool_miner.protocol import messages

CTX = ReceiptContext(
    "srv-1", "wrk-1", "att-1", "box-1", None, "rel-1", "mh-1", served_tee="dstack-tdx"
)


def sse(*objs: Any, done: bool = True) -> list[bytes]:
    parts = [b"data: " + json.dumps(o).encode() + b"\n\n" for o in objs]
    if done:
        parts.append(b"data: [DONE]\n\n")
    return parts


def delta(text: str) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}


def finish(reason: str = "stop") -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


def usage(prompt: int = 7, completion: int = 2, cached: int = 3) -> dict[str, Any]:
    return {
        "choices": [],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
    }


ROLE = {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}


class FakeStream(httpx.AsyncByteStream):
    """Parts: bytes, a float (sleep seconds) or an Exception (raised)."""

    def __init__(self, parts: list[Any], state: Engine) -> None:
        self.parts, self.state = parts, state

    async def __aiter__(self) -> Any:
        for p in self.parts:
            if isinstance(p, Exception):
                raise p
            if isinstance(p, (int, float)):
                await asyncio.sleep(p)
                continue
            self.state.sent += 1
            yield p

    async def aclose(self) -> None:
        self.state.closed += 1


@dataclass
class Engine:
    parts: list[Any] = field(default_factory=lambda: [])
    status: int = 200
    error_body: str = "{}"
    seen: list[dict[str, Any]] = field(default_factory=list)
    closed: int = 0
    sent: int = 0  # stream parts handed to the box so far
    models_calls: int = 0
    connect_error: bool = False
    error: Exception | None = None
    # Admission reads: the /metrics page (None: 404) and how many tokens /tokenize answers.
    metrics: str | Callable[[], str] | None = None
    prompt_tokens: int = 10
    tokenize_calls: int = 0

    def handler(self, req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            self.models_calls += 1
            return httpx.Response(200, json={"data": [{"id": "served-m"}]})
        if req.url.path == "/metrics":
            if self.metrics is None:
                return httpx.Response(404)
            return httpx.Response(
                200, text=self.metrics() if callable(self.metrics) else self.metrics
            )
        if req.url.path == "/tokenize":
            self.tokenize_calls += 1
            return httpx.Response(200, json={"tokens": list(range(self.prompt_tokens))})
        assert req.url.path == "/v1/chat/completions"
        if self.connect_error:
            raise httpx.ConnectError("down")
        if self.error is not None:
            raise self.error
        self.seen.append(json.loads(req.content))
        if self.status >= 400:
            return httpx.Response(self.status, text=self.error_body)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=FakeStream(self.parts, self),
        )


class Sink:
    def __init__(self, fail_on_chunk: int | None = None) -> None:
        self.msgs: list[tuple[str, dict[str, Any]]] = []
        self.fail_on_chunk = fail_on_chunk

    async def __call__(self, type: str, body: dict[str, Any]) -> None:
        if (
            type == "chunk"
            and self.fail_on_chunk is not None
            and body["index"] >= self.fail_on_chunk
        ):
            raise LineDownError
        # The real line client refuses to send a frame the platform wouldn't accept
        # (client.send → messages.parse); the sink does the same, so a body the protocol
        # doesn't allow fails here and not first on a live box.
        messages.check_body(type, body)
        self.msgs.append((type, body))

    def of(self, type: str) -> list[dict[str, Any]]:
        return [b for t, b in self.msgs if t == type]

    @property
    def events(self) -> list[dict[str, Any]]:
        """Every engine event sent, in order, however the chunks bundled them."""
        return [
            json.loads(line.removeprefix("data: "))
            for chunk in self.of("chunk")
            for line in chunk["data"].split("\n\n")
            if line
        ]

    @property
    def types(self) -> list[str]:
        return [t for t, _ in self.msgs]


@dataclass
class Rig:
    server: RequestServer
    engine: Engine
    keys: BoxKeys
    settings: dict[str, Any]
    clock: list[int]


def make_req(
    request_id: str = "r1",
    messages: list[dict[str, Any]] | None = None,
    params: dict[str, Any] | None = None,
    cache_salt: str = "salt-1",
) -> ChatRequest:
    return ChatRequest(
        request_id=request_id,
        params=params if params is not None else {"temperature": 0.2},
        messages=messages or [{"role": "user", "content": "hi"}],
        cache_salt=cache_salt,
        client_nonce="nonce-1",
    )


@pytest.fixture
def rig() -> Callable[..., Rig]:
    def make(
        engine: Engine | None = None,
        settings: dict[str, Any] | None = None,
        ctx: ReceiptContext | None = CTX,
        clock_ms: Callable[[], int] | None = None,
        **kw: Any,
    ) -> Rig:
        eng = engine or Engine()
        keys = BoxKeys.generate()
        st = {"served_model_name": "served-m"} if settings is None else settings
        http = httpx.AsyncClient(transport=httpx.MockTransport(eng.handler))
        clock = [1_000_000]

        def tick() -> int:
            clock[0] += 10
            return clock[0]

        if clock_ms is None:
            clock_ms = tick

        server = RequestServer(
            "http://engine:8000",
            keys,
            lambda: ctx,
            lambda: st,
            http=http,
            clock_ms=clock_ms,
            **kw,
        )
        return Rig(server, eng, keys, st, clock)

    return make
