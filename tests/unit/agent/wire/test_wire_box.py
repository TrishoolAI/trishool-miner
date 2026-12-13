"""The rest of the line, end to end: customer attestation, SSH over the line (the real
gateway), cache reports, the engine log, and a box that is stopping."""

from __future__ import annotations

import asyncio
import hashlib
import json

import asyncssh
import pytest

from trishool_miner.agent.engine.engine_log import SpoolWriter
from trishool_miner.protocol import signing

from .conftest import LLM, MakeBox, Release, active_box
from .hub import StrictHub
from .test_wire_requests import request

NONCE = "0123456789abcdef" * 4


@pytest.mark.frames("attest", "attest_result")
async def test_attest(hub: StrictHub, make_real_box: MakeBox, release: Release) -> None:
    box, conn = await active_box(hub, make_real_box, release)

    await hub.send(conn, "attest", {"nonce": NONCE})
    await hub.send(conn, "attest", {"nonce": "00" * 32})
    await hub.wait_for(lambda: len(conn.of("attest_result")) == 2)

    good = next(r for r in conn.of("attest_result") if "card" in r)
    assert good["keyset_digest"] == "sha256:" + hashlib.sha256(good["card"].encode()).hexdigest()
    card = json.loads(good["card"])
    assert card["e2e_key"] == conn.of("keys")[-1]["e2e_key"] == box.keys.e2e_key
    assert card["subject"]["model_release_id"] == "rel-1"
    assert {"error": "bad_nonce", "nonce": "00" * 32} in conn.of("attest_result")
    assert good["nonce"] == NONCE  # each answer names its request, so the hub needs no order


@pytest.mark.frames("ssh_open", "ssh_data", "ssh_close", "ssh_recording")
async def test_ssh_over_the_line(hub: StrictHub, make_real_box: MakeBox) -> None:
    ca = asyncssh.generate_private_key("ssh-ed25519")
    ca_pub = ca.export_public_key("openssh").decode().strip()
    make_real_box(hub, real_ssh=True, ssh_ca_pubkeys=[ca_pub])
    conn = await hub.wait_admitted()
    assert conn.declared["host_key"].startswith("ssh-ed25519 ")

    def from_box(mtype: str, sid: str) -> list[dict]:
        return [b for b in conn.of(mtype) if b["session_id"] == sid]

    await hub.send(conn, "ssh_open", {"session_id": "s1"})
    await hub.wait_for(lambda: bool(from_box("ssh_data", "s1")))  # the box's SSH banner
    banner = b"".join(signing.from_text(b["data"]) for b in from_box("ssh_data", "s1"))
    assert banner.startswith(b"SSH-2.0-")
    await hub.send(
        conn, "ssh_data", {"session_id": "s1", "data": signing.to_text(b"SSH-2.0-hub\r\n")}
    )
    await hub.send(conn, "ssh_open", {"session_id": "s2"})
    await hub.send(conn, "ssh_open", {"session_id": "s3"})  # a third at once is refused
    await hub.wait_for(lambda: bool(from_box("ssh_close", "s3")))
    await hub.send(conn, "ssh_close", {"session_id": "s1", "reason": ""})
    await hub.send(conn, "ssh_close", {"session_id": "s2", "reason": ""})
    await hub.wait_for(
        lambda: all(any(p["final"] for p in from_box("ssh_recording", s)) for s in ("s1", "s2"))
    )

    assert from_box("ssh_close", "s3") == [{"session_id": "s3", "reason": "too_many_sessions"}]
    parts = from_box("ssh_recording", "s1")
    assert [p["part"] for p in parts] == list(range(len(parts))) and parts[-1]["final"]


@pytest.mark.frames("ssh_open", "ssh_close")
async def test_ssh_open_on_a_confidential_box(hub: StrictHub, make_real_box: MakeBox) -> None:
    make_real_box(hub, confidential=True)
    conn = await hub.wait_admitted()
    assert "host_key" not in conn.declared
    await hub.send(conn, "ssh_open", {"session_id": "s1"})
    await hub.wait_for(lambda: bool(conn.of("ssh_close")))
    assert conn.of("ssh_close") == [{"session_id": "s1", "reason": "ssh_disabled"}]


@pytest.mark.frames("cache_report")
async def test_cache_report(hub: StrictHub, make_real_box: MakeBox, release: Release) -> None:
    """The reporter's own send path; which fingerprints are held is test_cachemap's job (it needs
    the engine's ZMQ events and /tokenize)."""
    box, conn = await active_box(hub, make_real_box, release)
    cache = box.server.cache
    fp = "ab" * 16
    cache.interval_s = 0.01
    cache.block_tokens, cache.enabled = 16, True
    cache.held = {fp}
    cache.joined()  # the first report after admitted is a snapshot
    await hub.wait_for(lambda: bool(conn.of("cache_report")))
    cache.held.clear()
    await hub.wait_for(lambda: len(conn.of("cache_report")) >= 2)
    cache.enabled = False

    assert conn.of("cache_report")[:2] == [
        {"held": [fp], "dropped": []},
        {"held": [], "dropped": [fp]},
    ]


@pytest.mark.frames("request", "status", "chunk", "done")
async def test_a_stopping_box_drains_then_closes_with_shutdown(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    """e48b133: status draining, the running answer finishes, then close 1001 'shutdown'."""
    gate = asyncio.Event()
    llm = LLM(gate=gate, gate_after=2)
    box, conn = await active_box(hub, make_real_box, release, llm=llm)
    await hub.send(conn, "request", request("r1"))
    await llm.paused.wait()

    box.runtime.request_stop()
    await hub.wait_for(lambda: conn.of("status")[-1]["state"] == "draining")
    gate.set()
    mtype, done = await hub.wait_ending(conn, "r1")
    await asyncio.wait_for(box.task, 10)
    await asyncio.wait_for(conn.ws.wait_closed(), 10)

    assert mtype == "done" and done["receipt"]["outcome"] == "completed"
    assert (conn.ws.close_code, conn.ws.close_reason) == (1001, "shutdown")
    assert len(hub.conns) == 1  # it does not redial


@pytest.mark.frames("engine_log")
async def test_engine_log(hub: StrictHub, make_real_box: MakeBox, release: Release) -> None:
    """The guarded engine log the supervisor spooled reaches the hub as `engine_log`, with each
    line's time (Brewhall #97); what is guarded is test_engine_log's job."""
    box, conn = await active_box(hub, make_real_box, release)
    writer = SpoolWriter(box.runtime.config.data_dir / "engine" / "control", "0a1b2c3d")
    writer.write(1734000000123, "INFO 12-13 10:00:00 [loggers.py:1] Engine 000: Avg prompt")

    await box.runtime.engine_log.ship_once()
    await hub.wait_for(lambda: bool(conn.of("engine_log")))

    assert conn.of("engine_log")[-1] == {
        "run": "0a1b2c3d",
        "seq": 1,
        "lines": ["1734000000123 INFO 12-13 10:00:00 [loggers.py:1] Engine 000: Avg prompt"],
    }
