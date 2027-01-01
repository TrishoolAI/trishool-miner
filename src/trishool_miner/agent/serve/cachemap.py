"""Which fingerprints this box still holds.

The engine's cache events stay here. What leaves the box is `cache_report`: fingerprints only,
at most once a second, and nothing at all when the release turned cache events off.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from trishool_miner.agent.engine.kv_events import Cleared, Removed, Stored, decode_batch
from trishool_miner.agent.interfaces import ChatRequest, LineDownError, PrefixCut, SendFn
from trishool_miner.agent.logs import log_event
from trishool_miner.agent.serve.covered import rebuild

log = logging.getLogger("trishool_miner.agent.cachemap")

REPORT_INTERVAL_S = 1.0
SEEN_TTL_S = 24 * 60 * 60
MAX_PER_LIST = 2000
_MARGIN = 4


class BlockIndex:
    """Cached blocks keyed by parent hash and token ids, so two salted chains both match."""

    def __init__(self) -> None:
        self._children: dict[tuple[bytes | None, tuple[int, ...]], list[bytes]] = {}
        self.blocks = 0

    def add(self, parent: bytes | None, blocks: tuple[tuple[bytes, tuple[int, ...]], ...]) -> None:
        current = parent
        for digest, tokens in blocks:
            found = self._children.setdefault((current, tokens), [])
            if digest not in found:
                found.append(digest)
                self.blocks += 1
            current = digest

    def remove(self, hashes: tuple[bytes, ...]) -> None:
        gone = set(hashes)
        for key, found in list(self._children.items()):
            kept = [digest for digest in found if digest not in gone]
            self.blocks -= len(found) - len(kept)
            if kept:
                self._children[key] = kept
            else:
                self._children.pop(key, None)

    def clear(self) -> None:
        self._children.clear()
        self.blocks = 0

    def depth(self, tokens: list[int], block: int) -> int:
        """How many leading full blocks of `tokens` some cached chain holds."""
        if block < 1:
            return 0
        parents: list[bytes | None] = [None]
        for index in range(len(tokens) // block):
            chunk = tuple(tokens[index * block : (index + 1) * block])
            nxt: list[bytes] = []
            for parent in parents:
                nxt.extend(self._children.get((parent, chunk), ()))
            if not nxt:
                return index
            parents = list(dict.fromkeys(nxt))
        return len(tokens) // block

    def walk(self, tokens: list[int], block: int, n: int) -> list[bytes]:
        """Hashes of block `n` for every chain that matches the prompt. Empty if none do."""
        if n < 1 or block < 1 or len(tokens) < n * block:
            return []
        parents: list[bytes | None] = [None]
        for index in range(n):
            chunk = tuple(tokens[index * block : (index + 1) * block])
            nxt: list[bytes] = []
            for parent in parents:
                nxt.extend(self._children.get((parent, chunk), ()))
            if not nxt:
                return []
            parents = nxt
        return [digest for digest in parents if digest is not None]


class CacheReporter:
    def __init__(
        self,
        base_url: str,
        http: httpx.AsyncClient,
        *,
        events_url: str = "tcp://engine:5557",
        now: Callable[[], float] | None = None,
        interval_s: float = REPORT_INTERVAL_S,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._http = http
        self._events_url = events_url
        self._now = now or time.time
        self.interval_s = interval_s
        self._sleep = sleep
        self.enabled = False
        self.block_tokens = 0
        self.index = BlockIndex()
        self.held: set[str] = set()
        self._remembered: dict[str, list[bytes]] = {}
        self._seen: dict[str, float] = {}
        self._reported: set[str] = set()
        self._force = False
        self._send: SendFn | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._loop_task: asyncio.Task[None] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def bind(self, send: SendFn) -> None:
        self._send = send

    def configure(self, *, block_tokens: int, enabled: bool) -> None:
        self.block_tokens = block_tokens
        self.enabled = enabled and block_tokens > 0
        if self.enabled:
            self._ensure_loop()
            self._ensure_listener()
        else:
            self._stop_listener()

    def joined(self) -> None:
        """The platform cleared its map for this box. The next report is a full snapshot."""
        if not self.enabled:
            return
        self._reported.clear()
        self._force = True
        self._ensure_loop()

    def reset(self) -> None:
        """The engine cleared its cache or restarted. Reported fingerprints go out as dropped."""
        self.index.clear()
        self.held.clear()
        self._remembered.clear()

    def spawn(self, req: ChatRequest, engine_messages: list[dict[str, Any]], model: str) -> None:
        if not self.enabled or not req.prefix:
            return
        task = asyncio.create_task(self.observe(req, engine_messages, model))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def observe(
        self, req: ChatRequest, engine_messages: list[dict[str, Any]], model: str
    ) -> None:
        """After the request's first chunk: mark each fingerprint the engine fully holds."""
        if not self.enabled or self.block_tokens < 1 or not model:
            return
        now = self._now()
        for entry in req.prefix:
            self._seen[entry.fp] = now
        tools = req.params.get("tools")
        tool_list = tools if isinstance(tools, list) else None
        full = await self.tokenize(model, engine_messages, tool_list)
        if not full:
            return
        for entry in req.prefix:
            await self._one(entry, req.messages, tool_list, model, full)
        log_event(log, "cache_observed", request_id=req.request_id, count=len(req.prefix))

    def apply_batch(self, batch: Any) -> None:
        for event in decode_batch(batch):
            if isinstance(event, Cleared):
                self.reset()
            elif isinstance(event, Removed):
                self.index.remove(event.hashes)
                gone = set(event.hashes)
                for fp, hashes in list(self._remembered.items()):
                    if any(digest in gone for digest in hashes):
                        self.held.discard(fp)
                        self._remembered.pop(fp, None)
            elif isinstance(event, Stored):
                self.index.add(event.parent, event.blocks)

    def pending(self) -> tuple[list[str], list[str]] | None:
        """The next report, or None when there is nothing new to say."""
        self._expire()
        if self._force:
            self._force = False
            held = sorted(self.held)[:MAX_PER_LIST]
            self._reported = set(held)
            return held, []
        hold = sorted(self.held - self._reported)[:MAX_PER_LIST]
        drop = sorted(self._reported - self.held)[:MAX_PER_LIST]
        if not hold and not drop:
            return None
        self._reported.update(hold)
        self._reported.difference_update(drop)
        return hold, drop

    async def _one(
        self,
        entry: PrefixCut,
        messages: list[dict[str, Any]],
        tools: list[Any] | None,
        model: str,
        full: list[int],
    ) -> None:
        covered = rebuild(messages, tools, entry.msg, entry.end)
        if covered is None:
            return
        part = await self.tokenize(model, covered["messages"], covered.get("tools"))
        if not part:
            return
        n = (len(part) - _MARGIN) // self.block_tokens
        if n < 1:
            return
        hashes = self.index.walk(full, self.block_tokens, n)
        if not hashes:
            return
        self._remembered[entry.fp] = hashes
        self.held.add(entry.fp)

    def cached_tokens(self, tokens: list[int]) -> int:
        """Leading prompt tokens on the card now, from the engine's cache events; 0 when events
        are off. Any matching chain counts (the index does not know the salt)."""
        if not self.enabled:
            return 0
        return self.index.depth(tokens, self.block_tokens) * self.block_tokens

    def cached_on_card(self) -> int | None:
        """Tokens the engine's cache holds, idle or in use; None when events are off."""
        if not self.enabled:
            return None
        return self.index.blocks * self.block_tokens

    async def tokenize(
        self, model: str, messages: list[Any], tools: list[Any] | None
    ) -> list[int] | None:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "add_generation_prompt": False,
            "continue_final_message": True,
        }
        if tools:
            body["tools"] = tools
        try:
            response = await self._http.post(f"{self._base}/tokenize", json=body, timeout=10)
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError, TypeError):
            return None
        tokens = payload.get("tokens") if isinstance(payload, dict) else None
        if isinstance(tokens, list) and all(_token(item) for item in tokens):
            return [int(item) for item in tokens]
        return None

    def _expire(self) -> None:
        deadline = self._now() - SEEN_TTL_S
        for fp, seen in list(self._seen.items()):
            if seen <= deadline:
                self._seen.pop(fp, None)
                self.held.discard(fp)
                self._remembered.pop(fp, None)

    def _ensure_loop(self) -> None:
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        try:
            while self.enabled:
                await self._send_pending()
                await self._sleep(self.interval_s)
        except asyncio.CancelledError:
            raise

    async def _send_pending(self) -> None:
        if not self.enabled or self._send is None:
            return
        report = self.pending()
        send = self._send
        if report is None:
            return
        held, dropped = report
        with contextlib.suppress(LineDownError):
            await send("cache_report", {"held": held, "dropped": dropped})

    def _ensure_listener(self) -> None:
        if self._thread is not None:
            return
        loop = asyncio.get_running_loop()
        self._stop = threading.Event()

        def on_batch(batch: Any) -> None:
            loop.call_soon_threadsafe(self.apply_batch, batch)

        self._thread = threading.Thread(
            target=_listen,
            args=(self._stop, self._events_url, on_batch),
            name="kv-events",
            daemon=True,
        )
        self._thread.start()

    def _stop_listener(self) -> None:
        self._stop.set()
        self._thread = None


def _token(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _listen(stop: threading.Event, url: str, on_batch: Callable[[Any], None]) -> None:
    """Subscribe to the engine's cache events. A failure here only means the map stays quiet."""
    try:
        import msgpack
        import zmq
    except ImportError:
        log_event(log, "cache_events_unavailable")
        return
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    try:
        socket.connect(url)
        socket.setsockopt_string(zmq.SUBSCRIBE, "kv-events")
        while not stop.is_set():
            if socket.poll(200) == 0:
                continue
            frames = socket.recv_multipart()
            try:
                on_batch(msgpack.unpackb(frames[-1], raw=False, strict_map_key=False))
            except (ValueError, msgpack.ExtraData, msgpack.UnpackException):
                continue
    except Exception:
        log.warning("cache_events_stopped", exc_info=True)
    finally:
        socket.close(linger=0)
        context.term()
