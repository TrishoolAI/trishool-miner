from __future__ import annotations

import io
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.logs import configure_logging
from trishool_miner.agent.weights import sign_manifest
from trishool_miner.agent.weights.cli import encrypt_dir
from trishool_miner.protocol.keys import b64url_encode

from .conftest import MINER_KEY, Box
from .line.fakeplat import FakePlatform, PlatConn
from .weights.conftest import BASE, CHUNK, RID, Server

MakeBox = Callable[..., Box]


class Release:
    def __init__(self, tmp_path: Path, plat: FakePlatform) -> None:
        src, out = tmp_path / "src", tmp_path / "out"
        src.mkdir()
        out.mkdir()
        (src / "a.bin").write_bytes(os.urandom(CHUNK * 3 + 7))
        (src / "b.json").write_bytes(b"{}")
        self.key = os.urandom(32)
        self.manifest: dict[str, Any] = encrypt_dir(src, out, RID, BASE, CHUNK, self.key, None)
        self.server = Server(out)
        self.plat = plat
        plat.weights_keys[RID] = self.key

    def load_body(self, sign_key: Any = None, release: str = RID) -> dict[str, Any]:
        ch = self.plat.issue("load_model", model_release_id=release)
        sig = sign_manifest(self.manifest, sign_key or self.plat.control_key)
        return {
            "model_release_id": release,
            "manifest": self.manifest,
            "manifest_sig": sig,
            "challenge": self.plat.body(ch),
        }


@pytest.fixture
def release(tmp_path: Path, plat: FakePlatform) -> Release:
    return Release(tmp_path, plat)


def statuses(conn: PlatConn) -> list[dict[str, Any]]:
    return conn.of("status")


async def start_box(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> tuple[Box, PlatConn]:
    box = make_box(plat, http=release.server.client())
    return box, await plat.wait_admitted()


async def do_load(plat: FakePlatform, conn: PlatConn, release: Release) -> None:
    await plat.send(conn, "load_model", release.load_body())
    await plat.wait_for(
        lambda: any(s["step"] == "engine_ready" or s["error_code"] for s in statuses(conn))
    )


async def test_load_model_flow(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)

    st = statuses(conn)
    steps = [s["step"] for s in st]
    assert steps[0] == "proof"
    assert "ready" in steps and steps.index("engine_starting") > steps.index("ready")
    assert steps[-1] == "engine_ready" and st[-1]["state"] == "active"
    assert any(s["detail"] and s["detail"].endswith("bytes") for s in st)
    assert all(s["error_code"] is None for s in st)
    # proof named the model, was accepted, and no refusals happened
    ev = [e for e in conn.of("evidence") if e["purpose"] == "load_model"]
    assert len(ev) == 1 and ev[0]["model_release_id"] == RID and plat.refusals == []
    assert ev[0]["weight_hashes"]["files"] == {}  # nothing on disk yet at proof time
    # weights landed on disk, engine started with them
    model_dir, rid, _ = box.engine.started[0]
    assert rid == RID and (model_dir / "a.bin").stat().st_size == CHUNK * 3 + 7
    assert box.runtime.state == "active" and box.server.resumes == 1
    # heartbeat reflects it
    await plat.wait_for(lambda: conn.of("heartbeat")[-1]["state"] == "active")
    assert conn.of("heartbeat")[-1]["engine"] == {"ready": True, "model_release_id": RID}

    # requests are served now
    await plat.send(
        conn,
        "request",
        {
            "request_id": "r1",
            "model": RID,
            "params": {},
            "messages": [{"role": "user", "content": "hi"}],
            "tier": "blue",
        },
    )
    await plat.wait_for(lambda: len(conn.of("done")) == 1)
    assert conn.of("chunk")[0]["data"] == {"text": "HI"}

    # a later recheck reports the loaded weight hashes and model
    await plat.send_challenge(conn, "recheck")
    await plat.wait_for(lambda: len(conn.of("evidence")) == 3)
    last = conn.of("evidence")[-1]
    assert last["model_release_id"] == RID and set(last["weight_hashes"]["files"]) == {
        "a.bin",
        "b.json",
    }


async def test_reconnect_resumes_active_without_reload(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)
    await plat.drop_connections()
    conn2 = await plat.wait_admitted(2)
    await plat.wait_for(lambda: conn2.of("heartbeat") != [])
    assert conn2.of("heartbeat")[0]["state"] == "active"
    assert len(box.engine.started) == 1
    assert conn2.of("evidence")[0]["model_release_id"] == RID


async def test_tampered_weights_fail_and_engine_never_starts(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    data = bytearray((release.server.root / "a.bin.wenc").read_bytes())
    data[100] ^= 0xFF
    release.server.tamper["a.bin.wenc"] = bytes(data)
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)
    last = statuses(conn)[-1]
    assert last["state"] == "failed" and last["error_code"] == "weights_hash_mismatch"
    assert box.engine.started == []
    assert box.runtime.state == "failed"
    # stays stopped: no automatic retry
    n = len(release.server.requests)
    import asyncio

    await asyncio.sleep(0.2)
    assert len(release.server.requests) == n
    assert box.runtime.loaded_release is None


async def test_bad_manifest_signature_rejected(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    box, conn = await start_box(plat, make_box, release)
    await plat.send(conn, "load_model", release.load_body(sign_key=Ed25519PrivateKey.generate()))
    await plat.wait_for(lambda: statuses(conn) != [])
    st = statuses(conn)[0]
    assert st["error_code"] == "bad_manifest_sig" and st["state"] == "hardware_verified"
    assert box.runtime.state == "hardware_verified"
    assert [e["purpose"] for e in conn.of("evidence")] == ["admission"]
    assert box.engine.started == [] and release.server.requests == []


async def test_weights_key_timeout(plat: FakePlatform, make_box: MakeBox, release: Release) -> None:
    plat.weights_keys.clear()
    box = make_box(plat, http=release.server.client(), weights_key_timeout_s=0.2)
    conn = await plat.wait_admitted()
    await do_load(plat, conn, release)
    last = statuses(conn)[-1]
    assert last["state"] == "failed" and last["error_code"] == "weights_key_timeout"
    assert box.engine.started == []


async def test_engine_failure_reported(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    box.engine.fail_start = RuntimeError("boom")
    await do_load(plat, conn, release)
    assert statuses(conn)[-1]["error_code"] == "engine_failed"
    assert box.runtime.state == "failed"


async def test_drain_and_restart_engine_dispatch(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)

    await plat.send(conn, "restart_engine", {"reason": "ops"})
    await plat.wait_for(lambda: box.engine.restarts == ["ops"])
    await plat.wait_for(lambda: statuses(conn)[-1]["step"] == "engine_ready")
    assert box.runtime.state == "active"

    await plat.send(conn, "drain", {"reason": "maint", "deadline_s": 5000})
    await plat.wait_for(lambda: box.server.drains == [900.0])
    assert box.runtime.state == "draining"
    await plat.wait_for(lambda: conn.of("heartbeat")[-1]["state"] == "draining")
    await plat.send(
        conn,
        "request",
        {"request_id": "r2", "model": RID, "params": {}, "messages": [], "tier": "blue"},
    )
    await plat.wait_for(lambda: conn.of("error") != [])
    assert conn.of("error")[-1]["code"] == "not_serving"
    assert box.server.handled == []

    # a fresh load_model of the same release lifts the drain
    await plat.send(conn, "load_model", release.load_body())
    await plat.wait_for(lambda: box.runtime.state == "active")
    assert box.server.resumes == 2 and len(box.engine.started) == 1


async def test_request_when_not_active(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await plat.send(
        conn,
        "request",
        {"request_id": "r9", "model": "m", "params": {}, "messages": [], "tier": "red"},
    )
    await plat.wait_for(lambda: conn.of("error") != [])
    assert conn.of("error")[0] == {"request_id": "r9", "code": "not_serving", "message": ""}
    assert box.server.handled == []


async def test_ssh_messages_reach_gateway_in_order(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await plat.send(conn, "ssh_open", {"session_id": "s", "cert_hint": None})
    for i in range(5):
        await plat.send(conn, "ssh_data", {"session_id": "s", "data": b64url_encode(bytes([i]))})
    await plat.send(conn, "ssh_close", {"session_id": "s", "reason": "bye"})
    await plat.wait_for(lambda: len(box.gateway.calls) == 7)
    assert [c[0] for c in box.gateway.calls] == ["open", *["data"] * 5, "close"]
    assert [c[1][1] for c in box.gateway.calls[1:6]] == [bytes([i]) for i in range(5)]


async def test_no_content_or_secrets_in_logs(
    plat: FakePlatform,
    make_box: MakeBox,
    release: Release,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    marker = "MARKER-PROMPT-7f3a9c"
    buf = io.StringIO()
    root = logging.getLogger()
    saved, saved_level = root.handlers[:], root.level
    configure_logging(logging.DEBUG, stream=buf)
    root.addHandler(caplog.handler)
    try:
        caplog.set_level(logging.DEBUG)
        box, conn = await start_box(plat, make_box, release)
        await do_load(plat, conn, release)
        await plat.send(
            conn,
            "request",
            {
                "request_id": "r1",
                "model": RID,
                "params": {},
                "messages": [{"role": "user", "content": marker}],
                "tier": "blue",
            },
        )
        await plat.wait_for(lambda: len(conn.of("done")) == 1)
        await plat.send(conn, "request", {"request_id": "bad", "messages": marker})  # invalid body
        await plat.send(conn, "drain", {"reason": marker, "deadline_s": 1})
        await plat.wait_for(lambda: box.server.drains != [])
        assert conn.of("chunk")[0]["data"] == {"text": marker.upper()}
    finally:
        root.handlers[:] = saved
        root.setLevel(saved_level)

    out = capsys.readouterr()
    haystack = "\n".join(
        [buf.getvalue(), caplog.text, out.err, out.out] + [str(r.__dict__) for r in caplog.records]
    )
    assert buf.getvalue().strip(), "expected JSON log lines"
    for secret in (marker, marker.upper(), MINER_KEY):
        assert secret not in haystack
    for line in buf.getvalue().splitlines():
        rec = json.loads(line)
        assert {"ts", "level", "logger", "event"} <= set(rec)
