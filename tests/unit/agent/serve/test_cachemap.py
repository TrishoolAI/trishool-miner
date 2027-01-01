import asyncio
import json

import httpx
import pytest

from trishool_miner.agent.engine.kv_events import decode_batch
from trishool_miner.agent.interfaces import ChatRequest, PrefixCut
from trishool_miner.agent.serve.cachemap import REPORT_INTERVAL_S, CacheReporter
from trishool_miner.agent.serve.covered import locate_cut, message_text, rebuild, tools_text

FP = "ab" * 16
BLOCK = 4


def _req(
    prefix: tuple[PrefixCut, ...], messages: list[dict], tools: list | None = None
) -> ChatRequest:
    params: dict = {"temperature": 0}
    if tools is not None:
        params["tools"] = tools
    return ChatRequest("r1", params, messages, "salt-1", prefix=prefix)


def _tokenize(full: list[int], covered_len: int):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        tokens = (
            full if body["messages"][0]["content"] == "hello world" else list(range(covered_len))
        )
        return httpx.Response(200, json={"tokens": tokens, "count": len(tokens)})

    return handler


def test_covered_part_examples_rebuild_exactly() -> None:
    tools = [{"type": "function", "function": {"name": "ping", "description": "hi"}}]
    plain = [{"role": "user", "content": "abcdefghij"}]
    tool_chars = len(tools_text(tools))
    cut = tool_chars + len("user") + 3
    assert (
        tools_text(tools) == '[{"type":"function","function":{"name":"ping","description":"hi"}}]'
    )
    assert locate_cut(tools, plain, cut) == (0, 3)
    assert rebuild(plain, tools, 0, 3) == {
        "tools": tools,
        "messages": [{"role": "user", "content": "abc"}],
    }

    image = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "see "},
                {"type": "image_url", "image_url": {"url": "file://a"}},
                {"type": "text", "text": "this"},
            ],
        }
    ]
    assert message_text(image[0]["content"]) == "see this"
    assert locate_cut(None, image, len("user") + 6) == (0, 6)
    assert rebuild(image, None, 0, 6) == {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "see "},
                    {"type": "image_url", "image_url": {"url": "file://a"}},
                    {"type": "text", "text": "th"},
                ],
            }
        ]
    }

    assert locate_cut(tools, plain, 10) is None


def test_block_events_round_trip_and_two_chains_are_both_remembered() -> None:
    stored = {
        "type": "BlockStored",
        "block_hashes": [b"\x01", b"\x02"],
        "parent_block_hash": None,
        "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
        "block_size": 4,
        "lora_id": None,
        "medium": None,
        "lora_name": None,
    }
    other = {
        "type": "BlockStored",
        "block_hashes": [b"\x0a", b"\x0b"],
        "parent_block_hash": None,
        "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
        "block_size": 4,
    }
    events = decode_batch([0, [stored, other]])
    reporter = _reporter()
    reporter.apply_batch([0, [stored, other]])
    assert len(events) == 2
    assert sorted(reporter.index.walk([1, 2, 3, 4, 5, 6, 7, 8], 4, 2)) == [b"\x02", b"\x0b"]


@pytest.mark.asyncio
async def test_a_fingerprint_is_held_after_the_first_chunk_and_dropped_when_block_n_goes() -> None:
    full = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    http = httpx.AsyncClient(transport=httpx.MockTransport(_tokenize(full, covered_len=8)))
    reporter = CacheReporter("http://engine:8000", http, now=lambda: 0, interval_s=0.01)
    reporter.enabled = True
    reporter.block_tokens = BLOCK
    reporter.index.add(None, ((b"\x01", (1, 2, 3, 4)),))
    messages = [{"role": "user", "content": "hello world"}]
    sent: list[dict] = []

    async def send(kind: str, body: dict) -> None:
        sent.append({"type": kind, **body})

    reporter.bind(send)
    await reporter.observe(_req((PrefixCut(FP, 0, 5),), messages), messages, "m")
    assert FP in reporter.held
    reporter._force = True
    first = reporter.pending()
    assert first == ([FP], [])
    reporter.apply_batch([0, [{"type": "BlockRemoved", "block_hashes": [b"\x01"], "medium": None}]])
    assert FP not in reporter.held
    assert reporter.pending() == ([], [FP])
    assert REPORT_INTERVAL_S == 1.0
    text = json.dumps(sent)
    assert "hello" not in text and "1, 2, 3" not in text
    await http.aclose()


@pytest.mark.asyncio
async def test_events_off_sends_nothing_and_a_miss_reports_nothing() -> None:
    http = httpx.AsyncClient(transport=httpx.MockTransport(_tokenize([1, 2, 3, 4], 8)))
    reporter = CacheReporter("http://engine:8000", http, now=lambda: 0)
    reporter.configure(block_tokens=BLOCK, enabled=False)
    messages = [{"role": "user", "content": "hello world"}]
    await reporter.observe(_req((PrefixCut(FP, 0, 5),), messages), messages, "m")
    reporter.joined()
    assert reporter.pending() is None
    assert FP not in reporter.held
    await http.aclose()


class Ticker:
    """Stands in for the report loop's sleep: each `tick()` lets exactly one wait end and
    returns once the loop has sent that tick's report and is waiting again."""

    def __init__(self) -> None:
        self._go = asyncio.Event()
        self._waiting = asyncio.Event()

    async def sleep(self, _seconds: float) -> None:
        self._waiting.set()
        await self._go.wait()
        self._go.clear()

    async def tick(self) -> None:
        await asyncio.wait_for(self._waiting.wait(), 30)  # only a guard against a hang
        self._waiting.clear()
        self._go.set()
        await asyncio.wait_for(self._waiting.wait(), 30)


@pytest.mark.asyncio
async def test_a_drop_is_reported_on_the_next_tick() -> None:
    http = httpx.AsyncClient(transport=httpx.MockTransport(_tokenize([1, 2, 3, 4], 8)))
    ticker = Ticker()
    reporter = CacheReporter("http://engine:8000", http, sleep=ticker.sleep)
    sent: list[dict] = []

    async def send(_kind: str, body: dict) -> None:
        sent.append(body)

    reporter.bind(send)
    reporter.configure(block_tokens=BLOCK, enabled=True)
    reporter.index.add(None, ((b"\x01", (1, 2, 3, 4)),))
    messages = [{"role": "user", "content": "hello world"}]
    await reporter.observe(_req((PrefixCut(FP, 0, 5),), messages), messages, "m")
    reporter.joined()
    await ticker.tick()
    reporter.apply_batch([0, [{"type": "BlockRemoved", "block_hashes": [b"\x01"]}]])
    await ticker.tick()

    assert sent == [{"held": [FP], "dropped": []}, {"held": [], "dropped": [FP]}]
    reporter.enabled = False
    reporter._stop_listener()
    await http.aclose()


def _reporter() -> CacheReporter:
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda _request: httpx.Response(200)))
    return CacheReporter("http://engine:8000", http)


def test_cached_on_card_counts_stored_blocks_less_removed_and_is_unknown_with_events_off() -> None:
    reporter = _reporter()
    stored = {
        "type": "BlockStored",
        "block_hashes": [b"\x01", b"\x02"],
        "parent_block_hash": None,
        "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
        "block_size": 4,
    }
    events_off = reporter.cached_on_card()
    reporter.enabled, reporter.block_tokens = True, 4  # as configure would, without a listener

    reporter.apply_batch([0, [stored, stored]])
    after_store = reporter.cached_on_card()
    reporter.apply_batch([0, [{"type": "BlockRemoved", "block_hashes": [b"\x01", b"\x09"]}]])
    after_remove = reporter.cached_on_card()
    reporter.apply_batch([0, [{"type": "AllBlocksCleared"}]])

    assert (events_off, after_store, after_remove, reporter.cached_on_card()) == (None, 8, 4, 0)
