"""Encrypted line: AES-256-GCM after admitted, and plaintext when the dev flag allows it."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey

from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.line.watchdog import Watchdog
from trishool_miner.agent.runtime import ACTIVE, AgentRuntime
from trishool_miner.protocol import linecrypt, messages, signing
from trishool_miner.protocol.linecrypt import FLAG_COMPRESSED, LineKeys

from ..conftest import make_config
from ..stubs import StubEngine, StubGateway, StubServer
from .fakeplat import FakePlatform

IMAGE = 16 * 1024 * 1024


def chat_payload(content: str) -> str:
    return json.dumps(
        {
            "model": "m",
            "messages": [{"role": "user", "content": content}],
            "trishool": {"cache_salt": "salt-1", "client_nonce": "n-1"},
        }
    )


def _start(
    plat: FakePlatform, tmp_path: Path, **kw: Any
) -> tuple[AgentRuntime, asyncio.Task[None]]:
    cfg = make_config(plat, tmp_path, **kw)
    engine, server, gw = StubEngine(), StubServer(), StubGateway()
    wd = Watchdog(
        cfg.state_file, cfg.restart_after_s, cfg.reboot_after_s, exit_fn=lambda _code: None
    )
    runtime = AgentRuntime(cfg, engine, server, ssh_gateway=gw, watchdog=wd)
    return runtime, asyncio.create_task(runtime.run())


@asynccontextmanager
async def session(
    tmp_path: Path, *, encrypted: bool = True, compress_answers: bool | None = None, **cfg: Any
) -> AsyncIterator[tuple[FakePlatform, AgentRuntime, Any]]:
    plat = FakePlatform(encrypted=encrypted, compress_answers=compress_answers)
    await plat.start()
    runtime, task = _start(plat, tmp_path, **cfg)
    try:
        conn = await plat.wait_admitted()
        await plat.wait_for(lambda: conn.of("status") != [])
        runtime.state = ACTIVE
        yield plat, runtime, conn
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await plat.stop()


async def _wait_closed(plat: FakePlatform, conn: Any) -> None:
    await plat.wait_for(lambda: conn.ws.close_code is not None, timeout=5)


async def test_sealed_request_fails_open_and_a_normal_request_still_completes(
    tmp_path: Path,
) -> None:
    async with session(tmp_path) as (plat, _runtime, conn):
        await plat.send(
            conn,
            "e2e_request",
            {
                "request_id": "e1",
                "blob": "aaaa",
                "headers": {
                    "model": "m",
                    "max_tokens": 8,
                    "body_bytes": 1,
                    "stream": False,
                    "path": "/v1/chat/completions",
                },
                "trishool": {"cache_salt": "salt-1", "client_nonce": "n-1"},
            },
        )
        await plat.wait_for(lambda: conn.of("failed") != [])
        assert conn.of("failed")[-1] == {"request_id": "e1", "code": "e2e_open_failed"}
        await plat.send(conn, "request", {"request_id": "r1", "payload": chat_payload("plain-hi")})
        await plat.wait_for(lambda: len(conn.of("done")) == 1)
        assert conn.of("done")[-1]["request_id"] == "r1"
        assert "plain-hi" not in json.dumps(conn.of("failed"))


async def test_dev_flag_accepts_plaintext_json(tmp_path: Path) -> None:
    async with session(tmp_path, encrypted=False) as (plat, _runtime, conn):
        await plat.send(conn, "request", {"request_id": "r1", "payload": chat_payload("hi")})
        await plat.wait_for(lambda: len(conn.of("done")) == 1)
        assert conn.of("chunk") and conn.outbound == [] and conn.wire_flags == []
        assert conn.encrypted is False


async def test_release_posture_closes_enc_none(tmp_path: Path) -> None:
    plat = FakePlatform()
    await plat.start()
    cfg_box = make_config(plat, tmp_path)
    cfg_box.allow_insecure = False
    engine, server, gw = StubEngine(), StubServer(), StubGateway()
    wd = Watchdog(cfg_box.state_file, 300, 900, exit_fn=lambda _code: None)
    runtime = AgentRuntime(cfg_box, engine, server, ssh_gateway=gw, watchdog=wd)
    task = asyncio.create_task(runtime.run())
    try:
        await plat.wait_for(lambda: runtime.client.connections >= 2, timeout=5)
        assert runtime.client.connected is False
        assert runtime.client.stood_down is None
        assert runtime.client.connections >= 2
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await plat.stop()


async def test_encrypted_request_round_trip(tmp_path: Path) -> None:
    async with session(tmp_path) as (plat, _runtime, conn):
        await plat.send(conn, "request", {"request_id": "r1", "payload": chat_payload("hi")})
        await plat.wait_for(lambda: len(conn.of("done")) == 1)
        await plat.wait_for(lambda: len(conn.of("heartbeat")) >= 1, timeout=5)
        flags = dict(conn.wire_flags)
        assert flags["chunk"] & FLAG_COMPRESSED
        assert flags["done"] == 0
        assert flags["heartbeat"] == 0
        opened, payload = linecrypt.open_payload(conn.line_keys.hub_to_box(), 1, conn.outbound[0])
        assert opened == 0
        assert json.loads(payload)["sig"] == ""
        assert conn.of("chunk")[0]["index"] == 0


async def test_compress_answers_false_leaves_chunks_uncompressed(tmp_path: Path) -> None:
    async with session(tmp_path, compress_answers=False) as (plat, _runtime, conn):
        await plat.send(conn, "request", {"request_id": "r1", "payload": chat_payload("hi")})
        await plat.wait_for(lambda: len(conn.of("done")) == 1)
        assert dict(conn.wire_flags)["chunk"] == 0


@pytest.mark.parametrize(
    "mutate",
    ["flip", "replay", "skip", "other_key", "truncated"],
)
async def test_a_bad_frame_closes_the_line(tmp_path: Path, mutate: str) -> None:
    async with session(tmp_path) as (plat, _runtime, conn):
        body = messages.encode(
            {
                "v": 1,
                "type": "cancel",
                "seq": conn.out_seq + 1,
                "body": {"request_id": "r"},
                "sig": "",
            }
        )
        key = conn.line_keys.hub_to_box()
        if mutate == "flip":
            frame = bytearray(linecrypt.seal(key, 1, body, compress=False))
            frame[-1] ^= 0x01
            await plat.send_bytes(conn, bytes(frame))
        elif mutate == "replay":
            await plat.send(conn, "cancel", {"request_id": "r"})
            await plat.send_bytes(conn, conn.outbound[-1])
        elif mutate == "skip":
            await plat.send_bytes(conn, linecrypt.seal(key, 2, body, compress=False))
        elif mutate == "other_key":
            await plat.send_bytes(
                conn, linecrypt.seal(conn.line_keys.box_to_hub(), 1, body, compress=False)
            )
        else:
            await plat.send_bytes(conn, b"\x01\x00\x00")
        await _wait_closed(plat, conn)


async def test_zero_shared_secret_closes_the_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def zeros(_self: BoxKeys, _peer: bytes) -> bytes:
        return bytes(32)

    monkeypatch.setattr(BoxKeys, "exchange", zeros)
    plat = FakePlatform(encrypted=True)
    await plat.start()
    _runtime, task = _start(plat, tmp_path)
    try:
        await plat.wait_admitted()
        await _wait_closed(plat, plat.current)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await plat.stop()


async def test_sixteen_mib_inflate_does_not_block_heartbeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = linecrypt.inflate_raw
    held = threading.Event()
    release = threading.Event()

    def slow(data: bytes) -> bytes:
        out = real(data)
        if len(out) >= IMAGE:
            held.set()
            assert release.wait(10)
        return out

    monkeypatch.setattr(linecrypt, "inflate_raw", slow)
    async with session(tmp_path) as (plat, runtime, conn):
        beats = len(conn.of("heartbeat"))
        content = "A" * IMAGE
        await plat.send(
            conn,
            "request",
            {"request_id": "img", "payload": chat_payload(content)},
            compress=True,
        )
        await asyncio.to_thread(held.wait, 10)
        assert held.is_set()
        await plat.wait_for(lambda: len(conn.of("heartbeat")) > beats, timeout=5)
        release.set()
        await plat.wait_for(lambda: len(conn.of("done")) == 1, timeout=10)
        assert runtime.client.connected
        assert len(conn.of("chunk")[0]["data"]) > 0


async def test_inflate_over_64_mib_closes_the_line(tmp_path: Path) -> None:
    async with session(tmp_path) as (plat, _runtime, conn):
        plain = b"\x00" * (messages.MAX_FRAME_BYTES + 1)
        frame = linecrypt.seal(conn.line_keys.hub_to_box(), 1, plain, compress=True)
        assert len(frame) < 1024 * 1024
        await plat.send_bytes(conn, frame)
        await _wait_closed(plat, conn)


async def test_line_keys_stay_out_of_logs_and_the_data_dir(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    caplog.set_level(logging.DEBUG)
    forgotten: list[bytes] = []
    real_forget = LineKeys.forget

    def spy(self: LineKeys) -> None:
        forgotten.append(bytes(self._hub_to_box))
        real_forget(self)
        assert bytes(self._hub_to_box) == bytes(32)
        assert bytes(self._box_to_hub) == bytes(32)

    monkeypatch.setattr(LineKeys, "forget", spy)
    async with session(tmp_path) as (plat, runtime, conn):
        await plat.send(conn, "request", {"request_id": "r1", "payload": chat_payload("hi")})
        await plat.wait_for(lambda: len(conn.of("done")) == 1)
        first = (conn.line_keys.hub_to_box(), conn.line_keys.box_to_hub())
        assert runtime.client._conn is not None and runtime.client._conn.line_keys is not None
        await plat.drop_connections()
        conn2 = await plat.wait_admitted(2)
        await plat.wait_for(lambda: conn2.of("status") != [])
        second = conn2.line_keys.hub_to_box()
        assert second != first[0]
        needles = [blob.hex() for blob in first] + [signing.to_text(blob) for blob in first]
        haystack = caplog.text + "\n".join(str(record.__dict__) for record in caplog.records)
        for needle in needles:
            assert needle not in haystack
            assert needle not in repr(conn.line_keys)
        for path in tmp_path.rglob("*"):  # noqa: ASYNC240
            if not path.is_file():
                continue
            data = path.read_bytes()
            for blob in first:
                assert blob not in data
            text = data.decode("utf-8", "ignore")
            for needle in needles:
                assert needle not in text
    assert first[0] in forgotten


def test_low_order_peer_does_not_become_a_line_key() -> None:
    private = X25519PrivateKey.generate()
    with pytest.raises(ValueError):
        private.exchange(X25519PublicKey.from_public_bytes(bytes(32)))


async def test_nothing_but_the_join_is_sent_before_admitted(tmp_path: Path) -> None:
    """A frame sent between `evidence` and `admitted` (a status report, say) went out as plain
    JSON; the hub reads it after it has turned the line's crypto on and closes the line 4400
    bad_header. Before `admitted` the box sends only `hello` and `evidence`."""
    plat = FakePlatform(encrypted=True)
    plat.admit_hold = asyncio.Event()
    await plat.start()
    runtime, task = _start(plat, tmp_path)
    try:
        await asyncio.wait_for(plat.admit_waiting.wait(), 10)

        sent = await runtime._status(observe=False)
        plat.admit_hold.set()
        conn = await plat.wait_admitted()
        await plat.wait_for(lambda: conn.of("status") != [] or conn.ws.close_code is not None)

        assert conn.rejected == []
        assert sent is False
        assert conn.ws.close_code is None
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await plat.stop()
