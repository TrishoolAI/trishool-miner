"""Tiny HTTP/1.1 server on asyncio streams: GET/HEAD/POST, Range static files, streaming bodies.

Every response is `Connection: close` (dev tool). No dependency beyond the stdlib.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

MAX_HEAD = 64 * 1024
# A 27 MiB customer body must fit; this stays within the box's 64 MiB receive limit.
MAX_BODY = 64 * 1024 * 1024
REASONS = {
    200: "OK",
    206: "Partial Content",
    400: "Bad Request",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    409: "Conflict",
    413: "Payload Too Large",
    416: "Range Not Satisfiable",
    500: "Internal Server Error",
    503: "Service Unavailable",
}

log = logging.getLogger("devplatform")  # the same logger as logs.log


@dataclass
class HttpRequest:
    method: str
    path: str
    query: dict[str, list[str]]
    headers: dict[str, str]
    body: bytes
    peer: str
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter

    def json(self) -> Any:
        return json.loads(self.body or b"{}")


Handler = Callable[[HttpRequest], Awaitable[None]]


async def send_head(
    req: HttpRequest, status: int, headers: dict[str, str] | None = None, *, length: int | None
) -> None:
    lines = [f"HTTP/1.1 {status} {REASONS.get(status, 'Status')}"]
    hdrs = {"Connection": "close", **(headers or {})}
    if length is not None:
        hdrs["Content-Length"] = str(length)
    lines += [f"{k}: {v}" for k, v in hdrs.items()]
    req.writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
    await req.writer.drain()


async def respond(
    req: HttpRequest,
    status: int,
    body: bytes = b"",
    content_type: str = "application/octet-stream",
    headers: dict[str, str] | None = None,
) -> None:
    await send_head(
        req, status, {"Content-Type": content_type, **(headers or {})}, length=len(body)
    )
    if req.method != "HEAD":
        req.writer.write(body)
        await req.writer.drain()


async def respond_json(req: HttpRequest, status: int, obj: Any) -> None:
    await respond(req, status, json.dumps(obj).encode(), "application/json")


async def serve_file(req: HttpRequest, path: Path) -> None:
    """GET/HEAD with a single `Range: bytes=a-b` (what the box's weights loader sends)."""
    if not path.is_file():  # noqa: ASYNC240
        await respond(req, 404, b"not found")
        return
    size = path.stat().st_size  # noqa: ASYNC240
    start, end, status = 0, size - 1, 200
    rng = req.headers.get("range")
    headers = {"Accept-Ranges": "bytes", "Content-Type": "application/octet-stream"}
    if rng:
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
        if not m or (not m.group(1) and not m.group(2)):
            await respond(req, 416, headers={"Content-Range": f"bytes */{size}"})
            return
        if m.group(1):
            start = int(m.group(1))
            end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
        else:
            start = max(size - int(m.group(2)), 0)
        if start >= size or start > end:
            await respond(req, 416, headers={"Content-Range": f"bytes */{size}"})
            return
        status = 206
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    n = end - start + 1 if size else 0
    await send_head(req, status, headers, length=n)
    if req.method == "HEAD":
        return
    left = n
    with path.open("rb") as fh:
        fh.seek(start)
        while left > 0:
            buf = await asyncio.to_thread(fh.read, min(1 << 20, left))
            if not buf:
                break
            req.writer.write(buf)
            await req.writer.drain()
            left -= len(buf)


class HttpServer:
    def __init__(self, handler: Handler, host: str, port: int, name: str = "http") -> None:
        self._handler = handler
        self.host, self.port, self.name = host, port, name
        self._server: asyncio.Server | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._conn, self.host, self.port, limit=MAX_HEAD, reuse_address=True
        )
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
        for t in list(self._tasks):
            t.cancel()
        for t in list(self._tasks):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        if self._server is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server.wait_closed(), 5)
            self._server = None

    async def _conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._tasks.add(task)
        try:
            await self._serve_one(reader, writer)
        except (asyncio.CancelledError, ConnectionError, asyncio.IncompleteReadError):
            pass
        except Exception as exc:
            log.info(
                "http_error",
                exc_info=True,
                extra={"dp_event": "http_error", "dp_fields": {"error_type": type(exc).__name__}},
            )
        finally:
            self._tasks.discard(task)
            with contextlib.suppress(Exception):
                writer.close()

    async def _serve_one(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)
        except (asyncio.LimitOverrunError, TimeoutError):
            return
        lines = head.decode("latin-1").split("\r\n")
        try:
            method, target, _ = lines[0].split(" ", 2)
        except ValueError:
            return
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                k, _, v = line.partition(":")
                headers[k.strip().lower()] = v.strip()
        peer = (writer.get_extra_info("peername") or ("?",))[0]
        parts = urlsplit(target)
        body = b""
        n = int(headers.get("content-length") or 0)
        req = HttpRequest(
            method.upper(),
            unquote(parts.path),
            parse_qs(parts.query),
            headers,
            b"",
            str(peer),
            reader,
            writer,
        )
        if n > MAX_BODY:
            await respond(req, 413)
            return
        if n:
            body = await reader.readexactly(n)
        req.body = body
        await self._handler(req)
