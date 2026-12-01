from __future__ import annotations

from collections.abc import AsyncIterator

from trishool_miner.agent.serve import iter_sse


async def lines(*items: str) -> AsyncIterator[str]:
    for i in items:
        yield i


async def collect(*items: str) -> list[str]:
    return [d async for d in iter_sse(lines(*items))]


async def test_basic_multiline_comment_and_done() -> None:
    out = await collect(
        ": keepalive",
        "event: message",
        'data: {"a": 1}',
        "",
        "data: line1",
        "data: line2",
        "",
        "data:nospace",
        "",
        "data: [DONE]",
        "",
        "data: after-done",
        "",
    )
    assert out == ['{"a": 1}', "line1\nline2", "nospace", "[DONE]"]


async def test_unterminated_final_event_and_crlf() -> None:
    assert await collect("data: x\r", "\r", "data: y") == ["x", "y"]
