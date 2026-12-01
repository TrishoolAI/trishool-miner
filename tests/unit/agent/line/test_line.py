from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.protocol.keys import b64url_decode

from ..conftest import MINER_KEY, Box
from .fakeplat import FakePlatform, IssuedChallenge, check_evidence

MakeBox = Callable[..., Box]


def dropped_reasons(caplog: pytest.LogCaptureFixture) -> list[str]:
    out = []
    for r in caplog.records:
        if getattr(r, "trishool_event", None) == "frame_dropped":
            out.append(r.trishool_fields.get("reason"))  # type: ignore[attr-defined]
    return out


async def test_handshake_and_heartbeats(plat: FakePlatform, make_box: MakeBox) -> None:
    async def gpu() -> list[dict[str, Any]]:
        return [{"index": 0, "ecc_errors": 0}]

    box = make_box(plat, gpu_health_fn=gpu)
    conn = await plat.wait_admitted()
    hello = conn.hello
    assert hello.miner_key == MINER_KEY
    assert hello.box_release_id == "box-1"
    assert hello.declared_profile == "dev-h100x1"
    assert hello.host_key == "ssh-ed25519 AAAAFAKE"
    assert len(b64url_decode(hello.conn_id)) == 16
    assert b64url_decode(hello.session_pubkey) == box.runtime.keys.session_pubkey
    assert not conn.rejected and plat.refusals == []

    await plat.wait_for(lambda: len(conn.of("heartbeat")) >= 9)
    beats = conn.of("heartbeat")
    assert [b["beat"] for b in beats[:9]] == list(range(1, 10))
    for b in beats[:9]:
        if b["beat"] % 4 == 0:
            assert b["gpu_health"] == [{"index": 0, **b["gpu_health"][0]}]
        else:
            assert b["gpu_health"] is None
    assert beats[0]["state"] == "hardware_verified"
    assert beats[0]["engine"] == {"ready": False, "model_release_id": None}
    assert beats[0]["load"] == {"in_flight": 0, "queue": 0}
    assert box.runtime.client.server_id == "srv-1"
    assert not box.runtime.watchdog.is_down


async def admitted(plat: FakePlatform, make_box: MakeBox, **kw: Any) -> tuple[Box, Any]:
    box = make_box(plat, **kw)
    conn = await plat.wait_admitted()
    return box, conn


async def test_forged_and_replayed_frames_are_dropped(
    plat: FakePlatform, make_box: MakeBox, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    box, conn = await admitted(plat, make_box)
    drain = {"reason": "x", "deadline_s": 5}

    good = plat.make_env(conn, "ssh_close", {"session_id": "s0", "reason": None})
    await plat.send_env(conn, good)
    await plat.wait_for(lambda: len(box.gateway.calls) >= 1)
    n_ok = len(box.gateway.calls)

    tampered = plat.make_env(conn, "drain", drain)
    tampered["sig"] = tampered["sig"][:-2] + ("AA" if not tampered["sig"].endswith("AA") else "BB")
    forged = [
        tampered,  # bad signature
        plat.make_env(conn, "drain", drain, sign=False),  # unsigned
        good,  # replayed seq
        plat.make_env(conn, "drain", drain, seq=1),  # lower seq
        plat.make_env(conn, "drain", drain, conn_id="other-conn"),  # wrong conn id
        plat.make_env(conn, "drain", drain, key=Ed25519PrivateKey.generate()),  # wrong key
        plat.make_env(conn, "heartbeat", {"x": 1}),  # box-only type
        plat.make_env(conn, "bogus", {}),  # unknown type
    ]
    for env in forged:
        await plat.send_env(conn, env)
    await conn.ws.send("not json")
    # a valid frame after the junk proves the loop is alive and ordering has been processed
    await plat.send(conn, "ssh_close", {"session_id": "s1", "reason": None})
    await plat.wait_for(lambda: len(box.gateway.calls) > n_ok)
    await asyncio.sleep(0.1)

    assert box.server.drains == []
    assert box.runtime.state == "hardware_verified"
    assert len(box.gateway.calls) == n_ok + 1
    reasons = dropped_reasons(caplog)
    for r in (
        "bad_signature",
        "unsigned",
        "stale_seq",
        "wrong_conn",
        "type_not_allowed",
        "malformed",
    ):
        assert r in reasons, (r, reasons)
    assert reasons.count("bad_signature") >= 2  # tampered + wrong key


async def test_valid_but_invalid_body_dropped(plat: FakePlatform, make_box: MakeBox) -> None:
    box, conn = await admitted(plat, make_box)
    await plat.send(conn, "drain", {"reason": "x", "deadline_s": "soon"})
    await plat.send(conn, "challenge", plat.body(plat.issue()))  # only valid during handshake
    await plat.send(conn, "ssh_close", {"session_id": "s1", "reason": None})
    await plat.wait_for(lambda: len(box.gateway.calls) >= 1)
    assert box.server.drains == []
    assert len(conn.of("evidence")) == 1  # no second proof for the stray challenge


async def test_recheck_ok_then_reused_challenge(plat: FakePlatform, make_box: MakeBox) -> None:
    _box, conn = await admitted(plat, make_box)
    ch = await plat.send_challenge(conn, "recheck")
    await plat.wait_for(lambda: len(conn.of("evidence")) == 2)
    assert plat.refusals == [] and ch.used
    assert conn.of("error") == []

    await plat.send(conn, "recheck", plat.body(ch))  # same challenge again
    await plat.wait_for(lambda: len(conn.of("error")) == 1)
    err = conn.of("error")[0]
    assert err == {"request_id": None, "code": "challenge_reused", "message": ""}
    assert len(conn.of("evidence")) == 2

    # a fresh challenge with the same raw bytes is also refused
    ch2 = plat.issue("recheck")
    ch2.raw = ch.raw
    await plat.send(conn, "recheck", plat.body(ch2))
    await plat.wait_for(lambda: len(conn.of("error")) == 2)
    assert conn.of("error")[1]["code"] == "challenge_reused"


async def test_expired_challenge_box_side(plat: FakePlatform, make_box: MakeBox) -> None:
    _box, conn = await admitted(plat, make_box)
    await plat.send_challenge(conn, "recheck", ttl_ms=-5_000)
    await plat.wait_for(lambda: len(conn.of("error")) == 1)
    assert conn.of("error")[0]["code"] == "challenge_expired"
    assert len(conn.of("evidence")) == 1


async def test_expired_challenge_platform_refuses(plat: FakePlatform, make_box: MakeBox) -> None:
    plat.auto_admit = False
    make_box(plat)
    await plat.wait_for(lambda: len(plat.conns) >= 1)
    conn = plat.conns[0]
    await plat.send_challenge(conn)
    plat.clock = lambda: int(time.time() * 1000) + 120_000  # the 60 s window has passed
    await plat.wait_for(lambda: plat.refusals == ["challenge_expired"])
    assert not conn.admitted


async def test_refused_box_redials(plat: FakePlatform, make_box: MakeBox) -> None:
    plat.auto_admit = False
    make_box(plat)
    await plat.wait_for(lambda: len(plat.conns) >= 1)
    first = plat.conns[0]
    await plat.send_challenge(first)
    plat.clock = lambda: int(time.time() * 1000) + 120_000
    await plat.wait_for(lambda: len(plat.conns) >= 2)  # refused -> backoff -> redial
    assert first.conn_id != plat.conns[1].conn_id


async def test_handshake_timeout_redials(plat: FakePlatform, make_box: MakeBox) -> None:
    plat.auto_admit = False  # platform never sends a challenge
    make_box(plat, handshake_timeout_s=0.2)
    await plat.wait_for(lambda: len(plat.conns) >= 2)
    assert not any(c.admitted for c in plat.conns)


def test_check_evidence_single_use_and_unknown() -> None:
    ch = IssuedChallenge("c", b"\x00" * 32, 10**15, "admission", used=True)
    kw: dict[str, Any] = {
        "miner_key_id": "m",
        "hotkey": "h",
        "server_id": None,
        "now": 1,
    }
    assert check_evidence(None, None, b"", **kw) == "challenge_unknown"  # type: ignore[arg-type]
    assert check_evidence(None, ch, b"", **kw) == "challenge_reused"  # type: ignore[arg-type]


async def test_network_cut_redial_same_session_new_conn(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    box, conn1 = await admitted(plat, make_box)
    await plat.wait_for(lambda: len(conn1.of("heartbeat")) >= 2)
    pub = conn1.hello.session_pubkey
    last_seq = conn1.verifier.last_seq

    await plat.stop()
    await plat.wait_for(lambda: ("close_all", ("line_down",)) in box.gateway.calls)
    assert box.runtime.watchdog.is_down
    await asyncio.sleep(0.3)  # failed dials with backoff
    await plat.start()

    conn2 = await plat.wait_admitted(2)
    assert conn2 is not conn1
    assert conn2.hello.session_pubkey == pub
    assert conn2.conn_id != conn1.conn_id
    assert conn2.verifier.last_seq > 0
    await plat.wait_for(lambda: len(conn2.of("heartbeat")) >= 2)
    assert not box.runtime.watchdog.is_down
    assert box.runtime.client.current_conn_id == conn2.conn_id
    assert last_seq >= 3  # hello, evidence, heartbeats on connection 1
    assert box.runtime.keys.session_pubkey == b64url_decode(pub)
    assert box.engine.started == []  # engine untouched by the blip


async def test_box_seq_keeps_increasing_across_connections(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    _box, conn1 = await admitted(plat, make_box)
    await plat.wait_for(lambda: len(conn1.of("heartbeat")) >= 2)
    await plat.drop_connections()
    conn2 = await plat.wait_admitted(2)
    # process-wide counter: the new connection's hello continues after the old connection's seqs
    assert conn2.verifier.last_seq > conn1.verifier.last_seq


async def test_backup_url_after_three_failures(make_box: MakeBox) -> None:
    main = FakePlatform()
    await main.start()
    main_url = main.url
    await main.stop()  # nothing listens on the main URL any more
    backup = FakePlatform(control_key=main.control_key)
    await backup.start()
    try:
        cfg = {"line_backup_url": backup.url, "line_url": main_url}
        box = make_box(main, **cfg)
        await backup.wait_admitted(timeout=10)
        assert box.runtime.client.backoff.on_backup
        assert main.conns == []
    finally:
        await backup.stop()
