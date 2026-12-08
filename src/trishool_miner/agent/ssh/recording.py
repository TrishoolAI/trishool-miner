"""asciicast v2 recorder. Held in memory only; uploaded in parts through the line."""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import json
import logging
import time
from typing import Any

from trishool_miner.agent.ssh.config import SendFn
from trishool_miner.protocol.signing import to_text

log = logging.getLogger("trishool_miner.agent.ssh.recording")


class Recorder:
    def __init__(
        self,
        session_id: str,
        send: SendFn,
        meta: dict[str, Any],
        flush_bytes: int = 32768,
        flush_interval_s: float = 5.0,
    ) -> None:
        self.session_id = session_id
        self.meta = dict(meta)
        self.width = 80
        self.height = 24
        self._send = send
        self._flush_bytes = flush_bytes
        self._interval = flush_interval_s
        self._t0 = time.monotonic()
        self._wall0 = time.time()
        self._buf = bytearray()
        self._header_done = False
        self._part = 0
        self._finished = False
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._dec = {
            "o": codecs.getincrementaldecoder("utf-8")("replace"),
            "i": codecs.getincrementaldecoder("utf-8")("replace"),
        }

    # -- building -----------------------------------------------------------------------------

    def set_size(self, width: int, height: int) -> None:
        if not self._header_done:
            self.width, self.height = width or 80, height or 24

    def _write_header(self) -> None:
        if self._header_done:
            return
        self._header_done = True
        header = {
            "version": 2,
            "width": self.width,
            "height": self.height,
            "timestamp": int(self._wall0),
            "trishool": {"session_id": self.session_id, **self.meta},
        }
        self._buf += json.dumps(header, separators=(",", ":")).encode() + b"\n"

    def _event(self, kind: str, data: str) -> None:
        if self._finished:
            return
        self._write_header()
        t = round(time.monotonic() - self._t0, 6)
        self._buf += json.dumps([t, kind, data], separators=(",", ":")).encode() + b"\n"
        if len(self._buf) >= self._flush_bytes:
            asyncio.get_running_loop().create_task(self.flush())

    def output(self, data: bytes) -> None:
        text = self._dec["o"].decode(data)
        if text:
            self._event("o", text)

    def input(self, data: bytes) -> None:
        text = self._dec["i"].decode(data)
        if text:
            self._event("i", text)

    def resize(self, width: int, height: int) -> None:
        self._event("r", f"{width}x{height}")

    def marker(self, text: str) -> None:
        self._event("m", text)

    # -- upload -------------------------------------------------------------------------------

    def start(self) -> None:
        if self._task is None and self._interval > 0:
            self._task = asyncio.get_running_loop().create_task(self._periodic())

    async def _periodic(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            await self.flush()

    async def _emit_n(self, n: int, final: bool) -> bool:
        data = bytes(self._buf[:n])
        del self._buf[:n]
        part = self._part
        try:
            await self._send(
                "ssh_recording",
                {
                    "session_id": self.session_id,
                    "part": part,
                    "final": final,
                    "data": to_text(data),
                },
            )
        except Exception:
            log.warning(
                "recording upload failed session=%s part=%d", self.session_id, part, exc_info=True
            )
            self._buf[:0] = data
            return False
        self._part += 1
        return True

    async def _drain(self, final: bool) -> None:
        """Send full chunks. A single large write must not go out as one part."""
        limit = self._flush_bytes
        while limit > 0 and len(self._buf) >= limit and not self._finished:
            if not await self._emit_n(limit, False):
                return
        if final:
            await self._emit_n(len(self._buf), True)

    async def flush(self) -> None:
        async with self._lock:
            if not self._finished:
                await self._drain(False)

    async def finish(self) -> None:
        """Send the final part (always, even if empty). Idempotent."""
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
        async with self._lock:
            if self._finished:
                return
            for kind in ("o", "i"):
                tail = self._dec[kind].decode(b"", final=True)
                if tail:
                    self._event(kind, tail)
            self._write_header()
            await self._drain(True)
            self._finished = True
