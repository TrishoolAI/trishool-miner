"""Guardrail G6 (test plan §5a): the box agent never dies on a bad frame or a failed tool. It
drops what it cannot read, logs and reports, and keeps its line: the same connection stays up,
heartbeats keep coming, and orders and requests are still answered."""

from __future__ import annotations

import json
import random
from typing import Any

import pytest

from trishool_miner.agent import health, xid

from .conftest import MakeBox, Release, active_box
from .hub import StrictHub
from .test_wire_requests import request

# Malformed messages a broken or hostile platform could send after the line crypto. A frame the
# crypto rejects closes the line on purpose (tamper evidence), so these are sealed correctly.
HANDMADE: list[bytes] = [
    b"",
    b"not json",
    b"[]",
    b"null",
    b"1e309",
    b'{"v": 1}',
    b'{"v": 2, "type": "request", "seq": 999, "body": {}, "sig": ""}',
    b'{"v": 1, "type": "no_such_type", "seq": 999, "body": {}, "sig": ""}',
    b'{"v": 1, "type": "request", "seq": -1, "body": {"request_id": 1}, "sig": ""}',
    b'{"v": 1, "type": "request", "seq": 99999999999999999999, "body": {}, "sig": ""}',
    b'{"v": 1, "type": "cancel", "seq": 5000, "body": {"request_id": 1.5}, "sig": ""}',
    b'{"v": 1, "type": "order", "seq": 5001, "body": {"order_id": "o"}, "sig": "AAAA"}',
    b'{"v": 1, "type": "weights_key", "seq": 5002, "body": [], "sig": ""}',
    b'{"v": 1, "type": "request", "seq": 5003, "body": {"request_id": "x", "payload": "{"}}',
    ("\udcff" * 10).encode("utf-8", "surrogatepass"),
    json.dumps({"v": 1, "type": "cancel", "seq": 5004, "body": {"a": [[[[[]]]]] * 50}}).encode(),
    b"\x00\xff\xfe" * 100,
]


def fuzzed(count: int, seed: int = 8) -> list[bytes]:
    """Random mutations of a valid frame: deterministic for a seed."""
    rng = random.Random(seed)  # noqa: S311 (a repeatable fuzz, not a secret)
    base = bytearray(
        json.dumps(
            {"v": 1, "type": "cancel", "seq": 7000, "body": {"request_id": "r"}, "sig": ""}
        ).encode()
    )
    out = []
    for _ in range(count):
        frame = bytearray(base)
        for _ in range(rng.randint(1, 8)):
            frame[rng.randrange(len(frame))] = rng.randrange(256)
        out.append(bytes(frame))
    return out


@pytest.mark.parametrize("hub", ["aes-256-gcm", "none"], indirect=True)
@pytest.mark.frames("order", "evidence", "order_result", "heartbeat")
@pytest.mark.orders("recheck")
async def test_the_agent_keeps_its_line_through_fuzzed_frames(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, release)
    beats = len(conn.of("heartbeat"))

    for raw in [*HANDMADE, *fuzzed(60)]:
        await hub.send_payload(conn, raw)
    ch = hub.issue(conn)
    result = await hub.order_wait(conn, "recheck", {"nonce": ch.nonce})
    await hub.wait_for(lambda: len(conn.of("heartbeat")) >= beats + 2)

    assert (result["ok"], result["code"]) == (True, "ok")
    assert len(hub.conns) == 1 and not box.task.done()
    assert box.runtime.state == "active"


def _raise(*_: Any, **__: Any) -> Any:
    raise RuntimeError("tool broke")


async def _raise_async(*_: Any, **__: Any) -> Any:
    raise RuntimeError("tool broke")


@pytest.mark.frames("request", "chunk", "done", "heartbeat", "status")
async def test_failing_tools_never_drop_the_line(
    hub: StrictHub,
    make_real_box: MakeBox,
    release: Release,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NVML, the XID watcher, nvidia-smi (GPU health), the engine's metrics and description, and
    the TOPLOC proof server all fail; the box still loads, serves, heartbeats and keeps one line."""
    monkeypatch.setattr(health.NvmlReader, "_read", _raise)
    monkeypatch.setattr(xid.XidWatcher, "run", _raise)
    monkeypatch.setattr(xid.XidWatcher, "snapshot", _raise)
    box, conn = await active_box(hub, make_real_box, release, gpu_health_fn=_raise_async)
    box.engine.describe = _raise_async  # type: ignore[attr-defined]
    box.llm.proof_status = 500
    beats = len(conn.of("heartbeat"))

    await hub.send(conn, "request", request("r1"))
    mtype, done = await hub.wait_ending(conn, "r1")
    await hub.wait_for(lambda: len(conn.of("heartbeat")) >= beats + 3)

    assert mtype == "done", done
    assert len(hub.conns) == 1 and not box.task.done()
    assert box.runtime.state == "active"
    latest = conn.of("heartbeat")[-1]
    assert latest["engine_started_at"] == box.runtime.engine_started_at
    assert "gpu_xid_last" not in latest  # no XID source: left out, not zero
    sources = [h["gpu_xid_source"] for h in conn.of("heartbeat") if "gpu_xid_source" in h]
    assert sources == ["none"]  # said once, so the first box tells us which source works
