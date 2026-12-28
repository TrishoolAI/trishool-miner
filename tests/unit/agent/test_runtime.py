from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PublicKey

from trishool_miner.agent.attest.operator_attest import OperatorEvidenceCollector
from trishool_miner.agent.engine.errors import EngineError
from trishool_miner.agent.interfaces import ChatRequest, SendFn
from trishool_miner.agent.logs import configure_logging
from trishool_miner.agent.runtime import ACTIVE, RECHECK_SWITCH_MS, SHUTDOWN_DRAIN_S
from trishool_miner.agent.weights import ProgressEvent, sign_manifest
from trishool_miner.agent.weights.cli import encrypt_dir
from trishool_miner.agent.weights.errors import WeightsError
from trishool_miner.protocol import signing
from trishool_miner.protocol.keyset import DAY_MS, HOUR_MS
from trishool_miner.protocol.messages import OPERATOR_ATTESTED_FORMAT

from .conftest import MINER_KEY, Box
from .line.fakeplat import FakePlatform, PlatConn
from .weights.conftest import BASE, CHUNK, RID, Server

MakeBox = Callable[..., Box]


class Release:
    def __init__(self, tmp_path: Path, plat: FakePlatform, rid: str = RID) -> None:
        src, out = tmp_path / f"src-{rid}", tmp_path / f"out-{rid}"
        src.mkdir()
        out.mkdir()
        (src / "a.bin").write_bytes(os.urandom(CHUNK * 3 + 7))
        (src / "b.json").write_bytes(b"{}")
        self.rid = rid
        self.key = os.urandom(32)
        self.manifest: dict[str, Any] = encrypt_dir(src, out, rid, BASE, CHUNK, self.key, None)
        self.server = Server(out)
        self.plat = plat
        plat.weights_keys[rid] = self.key

    def load_args(
        self, conn: PlatConn, sign_key: Any = None, release: str | None = None
    ) -> dict[str, Any]:
        release = release or self.rid
        ch = self.plat.issue(conn, "load_model", model_release_id=release)
        sig = sign_manifest(self.manifest, sign_key or self.plat.control_key)
        return {
            "model_release_id": release,
            "manifest": self.manifest,
            "manifest_sig": sig,
            "nonce": ch.nonce,
        }


HASH_KEYS = ("bytes_hashed", "bytes_to_hash", "files_hashed", "files_to_hash")


@pytest.fixture
def release(tmp_path: Path, plat: FakePlatform) -> Release:
    return Release(tmp_path, plat)


def statuses(conn: PlatConn) -> list[dict[str, Any]]:
    return conn.of("status")


def request_body(request_id: str, content: str = "hi") -> dict[str, Any]:
    payload = {
        "model": RID,
        "messages": [{"role": "user", "content": content}],
        "trishool": {"client_nonce": "n-1", "cache_salt": "salt-1"},
    }
    return {"request_id": request_id, "payload": json.dumps(payload)}


async def start_box(
    plat: FakePlatform, make_box: MakeBox, release: Release, **kw: Any
) -> tuple[Box, PlatConn]:
    box = make_box(plat, http=release.server.client(), **kw)
    return box, await plat.wait_admitted()


async def order_and_wait(
    plat: FakePlatform, conn: PlatConn, action: str, args: dict[str, Any]
) -> dict[str, Any]:
    """Send an order and wait for its `order_result`."""
    body = await plat.order(conn, action, args)
    await plat.wait_for(lambda: plat.result_of(conn, body["order_id"]) is not None)
    return plat.result_of(conn, body["order_id"])  # type: ignore[return-value]


async def do_load(plat: FakePlatform, conn: PlatConn, release: Release) -> dict[str, Any]:
    return await order_and_wait(plat, conn, "load_model", release.load_args(conn))


async def test_load_model_flow(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    box, conn = await start_box(plat, make_box, release)
    result = await do_load(plat, conn, release)
    assert result["ok"] and result["code"] == "ok"

    st = statuses(conn)[1:]  # the first status is the one sent when admitted
    steps = [s["step"] for s in st]
    assert steps[0] == "proof"
    assert "ready" in steps and steps.index("engine_starting") > steps.index("ready")
    assert steps[-1] == "engine_ready" and st[-1]["state"] == "active"
    assert any("bytes_done" in s["detail"] for s in st)
    assert all(s["error_code"] == "" for s in st)
    # proof named the model, was accepted, and no refusals happened
    ev = [e["evidence"] for e in conn.of("evidence")[1:]]
    assert len(ev) == 1 and ev[0]["model_release_id"] == RID and plat.refusals == []
    assert ev[0]["weight_hashes"]["files"] == {}  # nothing on disk yet at proof time
    # weights landed on disk, engine started with them
    model_dir, rid, _ = box.engine.started[0]
    assert rid == RID and (model_dir / "a.bin").stat().st_size == CHUNK * 3 + 7
    assert box.runtime.state == "active" and box.server.resumes == 1

    # requests are served now
    await plat.send(conn, "request", request_body("r1"))
    await plat.wait_for(lambda: len(conn.of("done")) == 1)
    assert conn.of("chunk")[0]["data"] == 'data: {"text": "HI"}\n\n'
    assert box.server.handled[0].cache_salt == "salt-1"

    # a later recheck reports the loaded weight hashes and model
    ch, order = await plat.recheck(conn)
    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)
    last = conn.of("evidence")[-1]
    assert last["nonce"] == ch.nonce and last["evidence"]["model_release_id"] == RID
    assert set(last["evidence"]["weight_hashes"]["files"]) == {"a.bin", "b.json"}
    # the weights were measured into RTMR3 before the engine started, receipts name the recheck
    # (the freshest proof) once its grace has passed (N49), and every proof carries the compose
    [(event, payload)] = box.runtime.dstack.events
    assert event == "trishool.model-weights"
    assert json.loads(payload) == {
        "model_release_id": RID,
        "weights_manifest_hash": box.runtime._weight_report["manifest_hash"],
    }
    assert box.runtime.attestation_for_receipts() != last["evidence"]["report_data"]
    real_clock = box.runtime._clock_ms
    box.runtime._clock_ms = lambda: real_clock() + RECHECK_SWITCH_MS
    assert box.runtime.attestation_for_receipts() == last["evidence"]["report_data"]
    assert last["evidence"]["app_compose"] == box.runtime.dstack.app_compose


async def test_a_restarted_agent_takes_over_the_engine_still_serving_its_release(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Model resume (D62): the agent restarted but the engine container kept serving this
    release. The load checks the weights on disk and takes the engine over, no restart."""
    box, conn = await start_box(plat, make_box, release)
    box.engine.running = RID

    result = await do_load(plat, conn, release)

    assert result["code"] == "ok"
    assert box.engine.adopted == [RID] and box.engine.started == []
    steps = [s["step"] for s in statuses(conn)[1:]]
    assert "engine_adopted" in steps and "engine_starting" not in steps
    assert box.runtime.state == ACTIVE and box.runtime.loaded_release == RID


async def test_an_engine_serving_another_release_is_started_as_usual(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    box.engine.running = "another-release"

    result = await do_load(plat, conn, release)

    assert result["code"] == "ok"
    assert box.engine.adopted == [] and [rid for _, rid, _ in box.engine.started] == [RID]


async def test_a_load_still_serves_when_dstack_refuses_the_weights_event(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """dstack 0.6.x removed EmitEvent: the refusal is noted, the model still loads and serves."""
    from trishool_miner.agent.attest import AttestError

    box, conn = await start_box(plat, make_box, release)

    async def refuse(event: str, payload: bytes) -> None:
        raise AttestError("dstack_http_500")

    box.runtime.dstack.emit_event = refuse  # type: ignore[method-assign]
    result = await do_load(plat, conn, release)

    assert result["code"] == "ok" and box.engine.started != []
    assert statuses(conn)[-1]["state"] == "active"
    assert box.runtime.weights_event_recorded is False


async def test_reconnect_resumes_active_without_reload(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)
    await plat.drop_connections()
    conn2 = await plat.wait_admitted(2)
    await plat.wait_for(lambda: conn2.of("status") != [])
    assert conn2.of("status")[0]["state"] == "active"
    assert len(box.engine.started) == 1
    # full evidence, bound to the loaded release (the hub re-checks it once the proof is stale)
    assert conn2.of("evidence")[0]["evidence"]["model_release_id"] == RID


async def test_tampered_weights_fail_and_engine_never_starts(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    data = bytearray((release.server.root / "a.bin.wenc").read_bytes())
    data[100] ^= 0xFF
    release.server.tamper["a.bin.wenc"] = bytes(data)
    box, conn = await start_box(plat, make_box, release)
    result = await do_load(plat, conn, release)
    assert result["code"] == "weights_hash_mismatch" and not result["ok"]
    last = statuses(conn)[-1]
    assert last["state"] == "failed" and last["error_code"] == "weights_hash_mismatch"
    assert box.engine.started == []
    assert box.runtime.state == "failed"
    # stays stopped: no automatic retry
    n = len(release.server.requests)
    await asyncio.sleep(0.2)
    assert len(release.server.requests) == n
    assert box.runtime.loaded_release is None


@pytest.mark.parametrize("mode", ["required", "learn"])
async def test_a_load_carrying_switch_evidence_proves_the_tdx_side_and_loads(
    plat: FakePlatform, make_box: MakeBox, release: Release, mode: str
) -> None:
    _box, conn = await start_box(plat, make_box, release)
    args = {**release.load_args(conn), "switch_evidence": mode}

    result = await order_and_wait(plat, conn, "load_model", args)

    assert result["ok"] and result["code"] == "ok"
    assert conn.of("evidence")[-1]["evidence"]["gpus"] == []


async def test_bad_manifest_signature_rejected(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    args = release.load_args(conn, sign_key=Ed25519PrivateKey.generate())
    result = await order_and_wait(plat, conn, "load_model", args)
    assert result["code"] == "refused"
    st = statuses(conn)[-1]
    assert st["error_code"] == "bad_manifest_sig" and st["state"] == "hardware_verified"
    assert box.runtime.state == "hardware_verified"
    assert len(conn.of("evidence")) == 1  # the admission proof only
    assert box.engine.started == [] and release.server.requests == []


async def test_weights_key_timeout(plat: FakePlatform, make_box: MakeBox, release: Release) -> None:
    plat.weights_keys.clear()
    box = make_box(plat, http=release.server.client(), weights_key_timeout_s=0.2)
    conn = await plat.wait_admitted()
    result = await do_load(plat, conn, release)
    assert result["code"] == "unknown_model"
    last = statuses(conn)[-1]
    assert last["state"] == "failed" and last["error_code"] == "weights_key_timeout"
    assert box.engine.started == []


async def test_engine_failure_reported(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    box.engine.fail_start = RuntimeError("boom")
    result = await do_load(plat, conn, release)
    assert result["code"] == "engine_error"
    assert statuses(conn)[-1]["error_code"] == "engine_failed"
    assert box.runtime.state == "failed"


async def test_engine_startup_crash_sends_its_safe_reason_in_the_status(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    crash = {"reason": "gpu_out_of_memory", "exit_code": 137, "signal": "sigkill"}
    box.engine.fail_start = EngineError("engine_crash", crash=crash)

    result = await do_load(plat, conn, release)

    assert result["code"] == "engine_error"
    last = statuses(conn)[-1]
    assert (last["state"], last["error_code"]) == ("failed", "engine_crash")
    assert last["detail"] == {"crash": crash}


async def test_engine_failure_without_a_reason_sends_no_crash(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    box.engine.fail_start = EngineError("engine_start_timeout")

    await do_load(plat, conn, release)

    assert "crash" not in statuses(conn)[-1]["detail"]


async def test_a_plain_request_outside_the_allow_list_is_the_customers_fault(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)
    body = request_body("r-hot")
    body["payload"] = json.dumps(json.loads(body["payload"]) | {"temperature": 9})

    await plat.send(conn, "request", body)
    await plat.wait_for(lambda: conn.of("failed") != [])

    assert conn.of("failed")[-1] == {"request_id": "r-hot", "code": "invalid_input"}
    assert box.server.handled == []


async def test_a_platform_payload_that_is_not_a_chat_request_stays_a_box_error(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    _box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)

    await plat.send(conn, "request", {"request_id": "r-bad", "payload": "not json"})
    await plat.wait_for(lambda: conn.of("failed") != [])

    assert conn.of("failed")[-1] == {"request_id": "r-bad", "code": "engine_error"}


async def test_drain_and_restart_engine_orders(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)

    assert (await order_and_wait(plat, conn, "restart_engine", {"reason": "ops"}))["ok"]
    assert box.engine.restarts == ["ops"] and box.runtime.state == "active"
    assert statuses(conn)[-1]["step"] == "engine_ready"

    assert (await order_and_wait(plat, conn, "drain", {"reason": "maint", "deadline_s": 5000}))[
        "ok"
    ]
    assert box.server.drains == [900.0]
    assert box.runtime.state == "draining" and statuses(conn)[-1]["state"] == "draining"
    await plat.send(conn, "request", request_body("r2"))
    await plat.wait_for(lambda: conn.of("failed") != [])
    assert conn.of("failed")[-1] == {"request_id": "r2", "code": "overloaded"}
    assert box.server.handled == []

    # a fresh load_model of the same release lifts the drain
    assert (await do_load(plat, conn, release))["ok"]
    assert box.runtime.state == "active"
    assert box.server.resumes == 2 and len(box.engine.started) == 1


async def test_request_when_not_active(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await plat.send(conn, "request", request_body("r9"))
    await plat.wait_for(lambda: conn.of("failed") != [])
    assert conn.of("failed")[0] == {"request_id": "r9", "code": "overloaded"}
    assert box.server.handled == []


async def test_cancel_reaches_the_server(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await plat.send(conn, "cancel", {"request_id": "r1"})
    await plat.wait_for(lambda: box.server.cancelled == ["r1"])


async def test_ssh_messages_reach_gateway_in_order(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await plat.send(conn, "ssh_open", {"session_id": "s"})
    for i in range(5):
        await plat.send(conn, "ssh_data", {"session_id": "s", "data": signing.to_text(bytes([i]))})
    await plat.send(conn, "ssh_close", {"session_id": "s", "reason": "bye"})
    await plat.wait_for(lambda: len(box.gateway.calls) == 7)
    assert [c[0] for c in box.gateway.calls] == ["open", *["data"] * 5, "close"]
    assert [c[1][1] for c in box.gateway.calls[1:6]] == [bytes([i]) for i in range(5)]
    assert box.gateway.calls[-1][1] == ("s", "bye")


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
        await plat.send(conn, "request", request_body("r1", marker))
        await plat.wait_for(lambda: len(conn.of("done")) == 1)
        await plat.send(conn, "request", {"request_id": "bad", "payload": marker})  # not JSON
        await plat.wait_for(lambda: conn.of("failed") != [])
        await order_and_wait(plat, conn, "drain", {"reason": marker, "deadline_s": 1})
        assert box.server.drains != []
        assert marker.upper() in conn.of("chunk")[0]["data"]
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


async def test_normal_stop_closes_the_gateway(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, _conn = await start_box(plat, make_box, release)
    box.runtime.request_stop()
    await asyncio.wait_for(box.task, timeout=5)
    assert box.task.exception() is None
    assert ("close_all", ("line_down",)) in box.gateway.calls


async def test_stop_says_draining_then_closes_the_line_with_shutdown(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)

    box.runtime.request_stop()
    await asyncio.wait_for(box.task, timeout=5)

    assert statuses(conn)[-1]["state"] == "draining"
    assert box.server.drains == [SHUTDOWN_DRAIN_S]
    await plat.wait_for(lambda: conn.ws.close_code is not None)
    assert (conn.ws.close_code, conn.ws.close_reason) == (1001, "shutdown")
    assert len(plat.conns) == 1  # a box that is stopping never redials


async def test_stop_before_a_model_is_loaded_closes_without_draining_state(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)

    box.runtime.request_stop()
    await asyncio.wait_for(box.task, timeout=5)

    assert all(s["state"] != "draining" for s in statuses(conn))
    await plat.wait_for(lambda: conn.ws.close_code is not None)
    assert (conn.ws.close_code, conn.ws.close_reason) == (1001, "shutdown")


async def test_stop_closes_the_line_even_when_answers_never_finish(
    plat: FakePlatform, make_box: MakeBox, release: Release, monkeypatch: pytest.MonkeyPatch
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)
    monkeypatch.setattr("trishool_miner.agent.runtime.SHUTDOWN_BUDGET_S", 0.05)

    async def stuck(deadline_s: float) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(box.server, "drain", stuck)

    box.runtime.request_stop()
    await asyncio.wait_for(box.task, timeout=5)

    await plat.wait_for(lambda: conn.ws.close_code is not None)
    assert (conn.ws.close_code, conn.ws.close_reason) == (1001, "shutdown")


async def test_engine_exit_while_serving_fails_within_one_poll(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box = make_box(plat, http=release.server.client(), engine_watch_s=0.01)
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]
    assert box.runtime.state == "active"
    box.engine.exit_code = "engine_crash"
    await plat.wait_for(
        lambda: any(
            s["state"] == "failed" and s["error_code"] == "engine_crash" for s in statuses(conn)
        ),
        timeout=2,
    )
    assert box.runtime.state == "failed"


_PLATFORM_BODY = 27 * 1024 * 1024


def platform_max_payload() -> tuple[str, int]:
    """One request payload of exactly 27 MiB: the largest body the platform allows."""
    prefix = '{"model":"m","messages":[{"role":"user","content":"'
    suffix = '"}],"trishool":{"cache_salt":"salt-1","client_nonce":"n-1"}}'
    filler = _PLATFORM_BODY - len(prefix) - len(suffix)
    payload = prefix + ("x" * filler) + suffix
    assert len(payload) == _PLATFORM_BODY
    return payload, filler


async def test_27_mib_request_reaches_the_engine_and_the_line_stays_up(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    box = make_box(plat)
    conn = await plat.wait_admitted()
    await plat.wait_for(lambda: conn.of("status") != [])
    box.runtime.state = ACTIVE
    received: list[int] = []

    async def handle(req: ChatRequest, send: SendFn) -> None:
        received.append(len(req.messages[0]["content"]))
        await send("done", {"request_id": req.request_id, "receipt": {"v": "ok"}})

    box.server.handle = handle  # type: ignore[method-assign]
    payload, filler = platform_max_payload()
    body = {"request_id": "big", "payload": payload}
    env = plat.make_env(conn, "request", body)
    raw = json.dumps(env)
    assert len(raw) > len(payload)
    await conn.ws.send(raw)
    del raw, env, body, payload

    await plat.wait_for(lambda: received == [filler], timeout=60)
    await plat.wait_for(lambda: len(conn.of("done")) == 1, timeout=30)
    assert conn.of("done")[0]["request_id"] == "big"
    assert conn.of("failed") == []
    assert box.runtime.client.connected

    await plat.send(conn, "request", request_body("small", "hi"))
    await plat.wait_for(lambda: len(conn.of("done")) == 2, timeout=10)
    assert [d["request_id"] for d in conn.of("done")] == ["big", "small"]
    assert received == [filler, 2]
    assert box.runtime.client.connected and conn.ws.close_code is None


async def test_hello_carries_both_keys_and_a_load_keeps_the_old_e2e_key_for_an_hour(
    tmp_path: Path, make_box: MakeBox
) -> None:
    plat = FakePlatform(encrypted=True)
    await plat.start()
    try:
        release = Release(tmp_path, plat)
        clock = {"now": time.time_ns() // 1_000_000}
        box = make_box(plat, http=release.server.client(), clock_ms=lambda: clock["now"])
        conn = await plat.wait_admitted()
        declared = conn.hello["declared"]
        old, receipt = declared["e2e_key"], declared["receipt_key"]
        assert old == box.runtime.keys.e2e_key
        assert receipt == box.runtime.keys.receipt_key
        assert len(signing.from_text(old)) == 1184
        assert len(signing.from_text(receipt)) == 32
        assert set(box.runtime._attest_subject()) == {"replica", "release"}

        box.runtime.state = "starting"
        box.runtime.loaded_release = RID
        box.runtime._weight_report = {"manifest_hash": "ab" * 32, "files": {"a.bin": "cd" * 32}}
        assert "model_release_id" not in box.runtime._attest_subject()
        box.runtime.state = "hardware_verified"
        box.runtime.loaded_release = None
        box.runtime._weight_report = {}

        result = await do_load(plat, conn, release)
        assert result["ok"]
        await plat.wait_for(lambda: conn.of("keys") != [])
        rotated = conn.of("keys")[-1]
        assert rotated["e2e_key"] != old
        assert rotated["e2e_key"] == box.runtime.keys.e2e_key
        assert rotated["not_after"] == clock["now"] + DAY_MS
        assert box.runtime.keys.receipt_key == receipt
        assert box.runtime._attest_subject()["model_release_id"] == RID
        assert "manifest_hash" in box.runtime._attest_subject()

        public = MLKEM768PublicKey.from_public_bytes(signing.from_text(old))
        secret, ciphertext = public.encapsulate()
        assert box.runtime.keys.open_e2e(ciphertext, old, clock["now"]) == secret
        assert box.runtime.keys.open_e2e(ciphertext, old, clock["now"] + HOUR_MS - 1) == secret
        with pytest.raises(KeyError):
            box.runtime.keys.open_e2e(ciphertext, old, clock["now"] + HOUR_MS)
    finally:
        await plat.stop()


async def _load_until_engine_starting(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> tuple[Box, PlatConn, asyncio.Event]:
    """Start a load that stops inside engine start until the returned gate is set."""
    box, conn = await start_box(plat, make_box, release)
    gate = asyncio.Event()
    box.engine.start_gate = gate
    await plat.order(conn, "load_model", release.load_args(conn))
    await plat.wait_for(lambda: any(s["step"] == "engine_starting" for s in statuses(conn)))
    return box, conn, gate


async def test_line_drop_during_load_model_does_not_cancel_the_load(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, _conn, gate = await _load_until_engine_starting(plat, make_box, release)
    await plat.drop_connections()
    conn2 = await plat.wait_admitted(2)
    gate.set()
    await plat.wait_for(lambda: box.runtime.state == ACTIVE)
    assert box.runtime.loaded_release == RID and len(box.engine.started) == 1
    await plat.wait_for(
        lambda: any(s["state"] == "active" and s["step"] == "engine_ready" for s in statuses(conn2))
    )


async def test_readmission_mid_load_reports_starting_with_the_step(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, _conn, gate = await _load_until_engine_starting(plat, make_box, release)
    await plat.drop_connections()
    conn2 = await plat.wait_admitted(2)
    await plat.wait_for(lambda: statuses(conn2) != [])
    first = statuses(conn2)[0]
    assert first["state"] == "starting" and first["step"] == "engine_starting"
    # a second load_model for the same release while the first runs is still busy
    assert (await do_load(plat, conn2, release))["code"] == "busy"
    gate.set()
    await plat.wait_for(lambda: box.runtime.state == ACTIVE)
    # once it has finished, the same release answers ok without loading again
    assert (await do_load(plat, conn2, release))["ok"]
    assert len(box.engine.started) == 1


async def test_cancelled_load_resets_state_and_reports_load_interrupted(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn, _gate = await _load_until_engine_starting(plat, make_box, release)
    task = box.runtime._order_task
    assert task is not None
    task.cancel()
    await plat.wait_for(lambda: any(s["error_code"] == "load_interrupted" for s in statuses(conn)))
    last = statuses(conn)[-1]
    assert last["state"] == "hardware_verified" and last["error_code"] == "load_interrupted"
    assert box.runtime.state == "hardware_verified" and box.runtime.loaded_release is None


async def test_stopping_the_agent_cancels_a_running_load(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, _conn, _gate = await _load_until_engine_starting(plat, make_box, release)
    task = box.runtime._order_task
    box.runtime.request_stop()
    await asyncio.wait_for(box.task, timeout=5)
    assert task is not None and task.cancelled()
    assert box.runtime.state == "hardware_verified"


# A model change never reboots the box or restarts the agent: only the engine reloads, in place.


async def test_a_recheck_while_another_release_loads_never_names_the_old_one(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """The old model stops being what the box serves once a new one is loading, so a recheck in
    that window must not name it: the platform has already moved the box to the new release
    and refuses a proof bound to the old one, for good."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    second = Release(tmp_path, plat, rid="rel-2")
    release.server.root = second.server.root  # the box's CDN now serves rel-2's files
    gate = asyncio.Event()
    box.engine.start_gate = gate
    await plat.order(conn, "load_model", second.load_args(conn))
    await plat.wait_for(lambda: [s["step"] for s in statuses(conn)].count("engine_starting") == 2)

    _ch, order = await plat.recheck(conn)
    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)

    named = conn.of("evidence")[-1]["evidence"]["model_release_id"]
    assert named in (None, "rel-2")
    gate.set()
    await plat.wait_for(
        lambda: box.runtime.state == ACTIVE and box.runtime.loaded_release == "rel-2"
    )


async def test_a_load_proves_the_tdx_side_only_the_gpus_were_proven_at_join(
    plat: FakePlatform, make_box: MakeBox, release: Release, monkeypatch: pytest.MonkeyPatch
) -> None:
    """box_protocol_v1.md "PPCIe proof": a multi-GPU box proves its GPUs at its join and on a
    recheck that asks; a load's proof never runs AttestGpu again."""
    box, conn = await start_box(plat, make_box, release)
    asked: list[bool] = []
    collect = box.runtime.collector.collect

    async def records(*a: Any, full_gpu: bool = True) -> dict[str, Any]:
        asked.append(full_gpu)
        return await collect(*a, full_gpu=full_gpu)

    monkeypatch.setattr(box.runtime.collector, "collect", records)

    assert (await do_load(plat, conn, release))["ok"]

    assert asked == [False]


async def test_new_engine_settings_for_the_loaded_release_restart_only_the_engine(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)
    release.manifest["engine_settings"] = {"max_num_seqs": 8}

    result = await do_load(plat, conn, release)

    assert result["ok"]
    assert [started[2] for started in box.engine.started] == [{}, {"max_num_seqs": 8}]
    # The box's own drain matches the platform's 3-minute drain (SELF_DRAIN_S).
    assert box.runtime.state == "active" and box.server.drains == [180.0]
    assert "engine_settings" in [s["step"] for s in statuses(conn)]


async def test_a_new_admission_table_applies_with_no_engine_restart(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Admission design D13: each check's mode changes through release settings, no restart."""
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)
    release.manifest["engine_settings"] = {"admission": {"kv_fit": {"mode": "enforce"}}}

    result = await do_load(plat, conn, release)

    assert result["ok"]
    assert len(box.engine.started) == 1 and box.server.drains == []
    assert box.runtime._shown_settings() == {"admission": {"kv_fit": {"mode": "enforce"}}}


async def test_settings_that_fail_report_failed_and_a_restart_serves_again(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)
    await do_load(plat, conn, release)
    box.engine.fail_start = RuntimeError("bad settings")
    release.manifest["engine_settings"] = {"max_num_seqs": 8}

    result = await do_load(plat, conn, release)

    assert result["code"] == "engine_error"
    assert box.runtime.state == "failed" and statuses(conn)[-1]["error_code"] == "engine_failed"
    assert not box.runtime._stop.is_set()  # the agent stays up
    assert (await order_and_wait(plat, conn, "restart_engine", {"reason": "ops"}))["ok"]
    assert box.runtime.state == "active"


async def test_a_failing_watcher_is_started_again_and_never_stops_the_agent(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, _ = await start_box(plat, make_box, release)
    calls: list[int] = []

    async def flaky() -> None:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("bug in a side task")

    await box.runtime._contained("test", flaky, retry_s=0)

    assert calls == [1, 1]


async def test_a_crashed_engine_heals_itself_with_an_engine_restart(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box = make_box(
        plat, http=release.server.client(), engine_watch_s=0.01, heal_delays_s=(0.0, 0.0, 0.0)
    )
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]

    box.engine.exit_code = "engine_crash"
    await plat.wait_for(lambda: box.engine.restarts == ["self_heal"], timeout=2)
    # The state turns active just before the ready status is sent: wait for the status.
    await plat.wait_for(lambda: statuses(conn)[-1]["step"] == "engine_ready", timeout=2)

    assert any(s["error_code"] == "engine_crash" for s in statuses(conn))
    assert box.runtime.state == "active"
    assert box.exits == [] and len(box.engine.started) == 1  # no agent exit, no reload


async def test_an_engine_that_will_not_heal_gets_three_tries_then_waits_for_the_hub(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box = make_box(
        plat, http=release.server.client(), engine_watch_s=0.01, heal_delays_s=(0.0, 0.0, 0.0)
    )
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]
    box.engine.fail_restart = RuntimeError("still broken")

    box.engine.exit_code = "engine_crash"
    await plat.wait_for(lambda: len(box.engine.restarts) == 3, timeout=2)
    await asyncio.sleep(0.1)

    assert box.engine.restarts == ["self_heal"] * 3
    assert box.runtime.state == "failed" and statuses(conn)[-1]["state"] == "failed"
    assert box.exits == []


async def test_download_progress_goes_out_at_least_every_30_seconds(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """CONTRACT §9: bytes and files done/total in a status every 30 s, even with no new bytes."""
    box, _ = await start_box(plat, make_box, release)
    rt = box.runtime
    clock = [1000.0]
    rt._monotonic = lambda: clock[0]
    sent: list[dict[str, Any]] = []
    speeds: list[int | None] = []

    async def status(state: Any = None, step: str = "", error_code: str = "", detail: Any = None):
        detail = dict(detail or {})
        speeds.append(detail.pop("bytes_per_s"))
        detail.pop("download_started_at")
        sent.append({"step": step, **detail})

    rt._status = status  # type: ignore[method-assign]
    await rt._on_progress(ProgressEvent("downloading", 10, 100, "a", 0, 2))
    await rt._on_progress(ProgressEvent("downloading", 20, 100, "a", 0, 2))  # same step: held
    ticks = {"n": 0}

    async def sleep(_: float) -> None:
        ticks["n"] += 1
        clock[0] += 30
        if ticks["n"] > 2:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await rt._progress_ticker(sleep)

    first, latest = (
        {
            "step": "downloading",
            "bytes_done": n,
            "bytes_total": 100,
            "files_done": 0,
            "files_total": 2,
        }
        for n in (10, 20)
    )
    assert sent == [first, latest, latest]  # at once, then every 30 s with the latest numbers
    assert speeds == [None, 0, 0]  # no new bytes since: the speed says so


async def test_a_download_says_its_speed_and_when_it_began_and_a_later_step_does_not(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """#216: while downloading, the status detail adds bytes_per_s (over the last ~30 s) and
    download_started_at (unix seconds); the next step's status carries neither."""
    box, _ = await start_box(plat, make_box, release)
    rt = box.runtime
    clock = [1000.0]
    rt._monotonic = lambda: clock[0]
    rt._clock_ms = lambda: 1_700_000_000_000 + int(clock[0] * 1000)
    sent: list[dict[str, Any]] = []

    async def status(state: Any = None, step: str = "", error_code: str = "", detail: Any = None):
        sent.append({"step": step, **(detail or {})})

    rt._status = status  # type: ignore[method-assign]

    await rt._on_progress(ProgressEvent("downloading", 0, 9_000, "a", 0, 2))
    clock[0] += 30
    await rt._on_progress(ProgressEvent("downloading", 3_000, 9_000, "a", 0, 2))
    await rt._on_progress(ProgressEvent("weights_verified", 9_000, 9_000, None, 2, 2))

    first, second, done = sent
    assert first["bytes_per_s"] is None and first["download_started_at"] == 1_700_001_000
    assert second["bytes_per_s"] == 100 and second["download_started_at"] == 1_700_001_000
    assert "bytes_per_s" not in done and "download_started_at" not in done


async def test_a_new_load_starts_its_download_numbers_afresh(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """#216: the speed and start time end with the load, so the next one never inherits them."""
    box, _ = await start_box(plat, make_box, release)
    rt = box.runtime
    clock = [1000.0]
    rt._monotonic = lambda: clock[0]
    rt._clock_ms = lambda: int(clock[0] * 1000)
    sent: list[dict[str, Any]] = []

    async def status(state: Any = None, step: str = "", error_code: str = "", detail: Any = None):
        sent.append({"step": step, **(detail or {})})

    async def load() -> None:
        await rt._on_progress(ProgressEvent("downloading", 0, 100, "a", 0, 1))
        clock[0] += 10
        await rt._on_progress(ProgressEvent("download_resuming", 50, 100, "a", 0, 1))

    rt._status = status  # type: ignore[method-assign]
    await rt._with_progress(load())
    clock[0] += 100
    await rt._with_progress(load())

    assert [s["download_started_at"] for s in sent] == [1000, 1000, 1110, 1110]
    assert [s["bytes_per_s"] for s in sent] == [None, 5, None, 5]


async def test_a_rehash_sends_its_hashed_bytes_in_the_status_and_the_heartbeat(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Out-of-step N1: a re-hash of files on disk says how far it got, so a long one is never
    judged stuck; download numbers keep their own names."""
    box, conn = await start_box(plat, make_box, release)
    rt = box.runtime
    rt.state = "starting"  # a load runs: periodic statuses keep the step
    beats: list[dict[str, Any]] = []
    send = rt._send

    async def send_and_look(kind: str, body: dict[str, Any]) -> None:
        await send(kind, body)
        if kind == "status" and body["step"] == "checking_disk":
            beats.append(rt.step_report())  # what the next heartbeat carries

    rt._send = send_and_look  # type: ignore[method-assign]
    rehash = ProgressEvent("checking_disk", 0, 100, "a", 0, 2, 40, 90, 1, 2)

    await rt._on_progress(rehash)
    await plat.wait_for(lambda: any(s["step"] == "checking_disk" for s in statuses(conn)))

    [detail] = [s["detail"] for s in statuses(conn) if s["step"] == "checking_disk"]
    assert {key: detail[key] for key in HASH_KEYS} == {
        "bytes_hashed": 40,
        "bytes_to_hash": 90,
        "files_hashed": 1,
        "files_to_hash": 2,
    }
    assert beats == [{"step": "checking_files", "bytes_hashed": 40, "bytes_to_hash": 90}]


async def test_a_download_sends_no_hash_numbers(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    box, conn = await start_box(plat, make_box, release)

    await box.runtime._on_progress(ProgressEvent("downloading", 10, 100, "a", 0, 2))
    await plat.wait_for(lambda: any(s["step"] == "downloading" for s in statuses(conn)))

    [detail] = [s["detail"] for s in statuses(conn) if s["step"] == "downloading"]
    assert not set(HASH_KEYS) & set(detail)


async def test_the_settings_digest_is_of_the_settings_the_engine_started_with(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Echoed only while serving, from the signed manifest's settings."""
    from trishool_miner.agent.engine.features import settings_digest

    box, conn = await start_box(plat, make_box, release)
    before = box.runtime.current_settings_digest()
    release.manifest["engine_settings"] = {"max_num_seqs": 8}

    await do_load(plat, conn, release)

    assert before is None
    assert box.runtime.current_settings_digest() == settings_digest({"max_num_seqs": 8})


# ---- disk: keep or replace -------------------------------------------------------


def model_bytes(release: Release) -> int:
    return sum(int(f["size"]) for f in release.manifest["files"])


def small_disk(box: Box, capacity: int) -> None:
    """The box's model disk holds `capacity` bytes and nothing but the model folders."""
    from trishool_miner.agent.weights.cache import ModelCache

    models = box.runtime.config.data_dir / "models"

    def usage(_path: Path) -> tuple[int, int]:
        used = sum(p.stat().st_size for p in models.rglob("*") if p.is_file())
        return capacity, capacity - used

    box.runtime.cache = ModelCache(box.runtime.config.data_dir, usage=usage)


def fake_cached_model(box: Box, name: str, size: int) -> Path:
    folder = box.runtime.config.data_dir / "models" / name
    folder.mkdir(parents=True)
    (folder / "w.bin").write_bytes(b"x" * size)
    box.runtime.cache.mark_used(name, now=1.0)  # used long ago
    return folder


async def load_second(
    plat: FakePlatform, conn: PlatConn, first: Release, tmp_path: Path, **extra: Any
) -> tuple[Release, dict[str, Any]]:
    second = Release(tmp_path, plat, rid="rel-2")
    first.server.root = second.server.root  # the box's CDN now serves rel-2's files
    args = {**second.load_args(conn), **extra}
    return second, await order_and_wait(plat, conn, "load_model", args)


async def test_a_keep_order_that_does_not_fit_fails_disk_full_and_deletes_nothing(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    small_disk(box, model_bytes(release) * 3 // 2)

    _second, result = await load_second(plat, conn, release, tmp_path)

    assert result["ok"] is False
    assert statuses(conn)[-1]["error_code"] == "disk_full"
    assert (box.runtime.config.data_dir / "models" / RID / "a.bin").is_file()
    assert box.engine.stops == []


async def test_a_failed_keep_load_leaves_the_old_engine_to_take_back_at_once(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """N45: a keep load fails (disk_full) with the old engine still running. The platform rolls
    the box back with a load order for the old release: the box takes the running engine back
    at once (no file check, no restart) and serves again."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    small_disk(box, model_bytes(release) * 3 // 2)
    _second, failed = await load_second(plat, conn, release, tmp_path)
    assert failed["code"] != "ok"
    sent_before = len(statuses(conn))

    result = await do_load(plat, conn, release)

    assert result["ok"], result
    after = [(s["state"], s["step"]) for s in statuses(conn)[sent_before:]]
    assert after == [("starting", "returning"), ("starting", "proof"), ("active", "engine_ready")]
    assert len(box.engine.started) == 1
    assert box.runtime.loaded_release == RID


async def test_a_failed_keep_load_sent_again_still_leaves_the_old_engine_to_take_back(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """N62: the platform re-sends the failing keep load (it does, about every minute, while
    the download is stalled), then rolls the box back. The second order must not make the box
    forget which release its still-running engine serves: it takes the engine back at once."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    small_disk(box, model_bytes(release) * 3 // 2)
    second, failed = await load_second(plat, conn, release, tmp_path)
    assert failed["code"] != "ok"
    again = await order_and_wait(plat, conn, "load_model", second.load_args(conn))
    assert again["code"] != "ok"
    sent_before = len(statuses(conn))

    result = await do_load(plat, conn, release)

    assert result["ok"], result
    after = [(s["state"], s["step"]) for s in statuses(conn)[sent_before:]]
    assert after == [("starting", "returning"), ("starting", "proof"), ("active", "engine_ready")]
    assert len(box.engine.started) == 1
    assert box.runtime.loaded_release == RID


async def test_a_failed_replace_load_does_not_pretend_the_old_engine_runs(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """N45: after a replace stopped the old engine, a load order for the old release starts it
    again from its files; nothing is taken back that is not running."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    small_disk(box, model_bytes(release) * 3 // 2)
    box.runtime.hf_loader.load = _failing_load  # type: ignore[method-assign]
    box.runtime.loader.load = _failing_load  # type: ignore[method-assign]
    await load_second(plat, conn, release, tmp_path, disk="replace")

    assert box.engine.stops != []
    assert box.runtime.loaded_release is None


async def _failing_load(*_args: Any, **_kwargs: Any) -> Any:
    raise WeightsError("weights_download_stalled")


async def test_a_replace_order_stops_the_engine_deletes_the_old_model_then_downloads(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    small_disk(box, model_bytes(release) * 3 // 2)

    _second, result = await load_second(plat, conn, release, tmp_path, disk="replace")

    assert result["ok"], result
    models = box.runtime.config.data_dir / "models"
    assert not (models / RID).exists() and (models / "rel-2" / "a.bin").is_file()
    assert len(box.engine.stops) == 1
    steps = [s["step"] for s in statuses(conn)]
    switch = steps.index("switching_model")
    assert switch < steps.index("deleting_old_model") < steps.index("downloading", switch)
    assert box.runtime.state == ACTIVE and box.runtime.loaded_release == "rel-2"


async def test_keep_deletes_older_unprotected_models_but_never_the_serving_one(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    size = model_bytes(release)
    small_disk(box, size * 3)
    old = fake_cached_model(box, "rel-old", size)

    _second, result = await load_second(plat, conn, release, tmp_path)

    assert result["ok"], result
    assert not old.exists()
    assert (box.runtime.config.data_dir / "models" / RID / "a.bin").is_file()
    assert box.engine.stops == []


async def test_a_model_the_order_protects_is_never_deleted(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """The roll-back model of an open update is named in the order and stays."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    size = model_bytes(release)
    small_disk(box, size * 3)
    old = fake_cached_model(box, "rel-old", size)

    _second, result = await load_second(plat, conn, release, tmp_path, protect=["rel-old"])

    assert result["ok"] is False and statuses(conn)[-1]["error_code"] == "disk_full"
    assert old.exists()


async def test_a_replace_order_deletes_the_serving_model_even_when_there_is_room(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """, `replace` (staff chose "always free disk first") unloads and deletes the
    running model before the download, room or not; other cached models stay while they fit."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    size = model_bytes(release)
    small_disk(box, size * 4)
    old = fake_cached_model(box, "rel-old", size)

    _second, result = await load_second(plat, conn, release, tmp_path, disk="replace")

    assert result["ok"], result
    assert not (box.runtime.config.data_dir / "models" / RID).exists()
    assert old.exists()
    assert len(box.engine.stops) == 1


# ---- replace order and update steps --------------------------------------------------------


async def test_the_old_model_is_deleted_only_after_its_engine_is_gone(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """Drain, stop the engine (unload), then delete: the files still exist when the stop is
    asked for, and are gone only after the stop returned (the engine process ended)."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    small_disk(box, model_bytes(release) * 3 // 2)
    old = box.runtime.config.data_dir / "models" / RID
    seen: list[bool] = []
    stop = box.engine.stop

    async def stop_and_look(timeout_s: float) -> None:
        seen.append(old.exists())
        await stop(timeout_s)

    box.engine.stop = stop_and_look  # type: ignore[method-assign]

    _second, result = await load_second(plat, conn, release, tmp_path, disk="replace")

    assert result["ok"], result
    assert seen == [True] and not old.exists()
    steps = [s["step"] for s in statuses(conn)]
    assert steps.index("unloading_old_model") < steps.index("deleting_old_model")


async def test_a_replace_reports_the_old_model_deleted_with_the_bytes_freed(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """After the delete (never before), a status names it with the bytes it freed, so staff see
    the delete happened and how much room it made; then the download starts."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    size = model_bytes(release)
    small_disk(box, size * 4)
    freed = box.runtime.cache.folder_bytes(RID)

    _second, result = await load_second(plat, conn, release, tmp_path, disk="replace")

    assert result["ok"], result
    sent = statuses(conn)
    steps = [s["step"] for s in sent]
    deleted = sent[steps.index("old_model_deleted")]
    assert deleted["state"] == "starting"
    assert deleted["detail"] == {"bytes_freed": freed}
    deleting = steps.index("deleting_old_model")
    assert deleting < steps.index("old_model_deleted") < steps.index("engine_starting", deleting)


def delete_steps(conn: PlatConn) -> list[tuple[str, str, str]]:
    """(state, step, error_code) from the unload up to the download or the end."""
    sent = [(s["state"], s["step"], s.get("error_code", "")) for s in statuses(conn)]
    start = [step for _, step, _ in sent].index("unloading_old_model")
    out = []
    for item in sent[start:]:
        if item[1] in ("downloading", "ready", "checking_disk"):
            break
        out.append(item)
    return out


async def test_a_replace_checks_its_delete_and_says_verified(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """Loud delete (N40): start, result, then a check that the folder is gone, the free space
    grew by what it held and the disk list no longer names it, then `delete_verified`."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    capacity = model_bytes(release) * 4
    small_disk(box, capacity)
    freed = box.runtime.cache.folder_bytes(RID)

    _second, result = await load_second(plat, conn, release, tmp_path, disk="replace")

    assert result["ok"], result
    assert delete_steps(conn) == [
        ("starting", "unloading_old_model", ""),
        ("starting", "making_room", ""),
        ("starting", "deleting_old_model", ""),
        ("starting", "old_model_deleted", ""),
        ("starting", "delete_verified", ""),
    ]
    verified = next(s for s in statuses(conn) if s["step"] == "delete_verified")
    assert verified["detail"] == {"bytes_freed": freed, "free_bytes": capacity}


async def test_the_delete_and_its_check_are_logged_with_the_box_and_the_numbers(
    plat: FakePlatform,
    make_box: MakeBox,
    release: Release,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Structured log lines name the box, the release being loaded and the bytes, so the
    delete can be traced without the platform."""
    caplog.set_level(logging.INFO)
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    capacity = model_bytes(release) * 4
    small_disk(box, capacity)
    freed = box.runtime.cache.folder_bytes(RID)

    await load_second(plat, conn, release, tmp_path, disk="replace")

    fields = {
        r.getMessage(): r.trishool_fields for r in caplog.records if hasattr(r, "trishool_fields")
    }
    ids = {"server_id": box.runtime.client.server_id, "release_id": "rel-2"}
    assert fields["models_deleted"] == {**ids, "count": 1, "bytes_freed": freed}
    assert fields["delete_verified"] == {**ids, "bytes_freed": freed, "free_bytes": capacity}


async def test_a_folder_that_survives_its_delete_fails_the_check_and_the_load(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """The delete returned but the folder is still there: `delete_verify_failed`
    folder_still_there, then the load fails `delete_failed`; nothing is downloaded."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    small_disk(box, model_bytes(release) * 4)
    box.runtime.cache.remove = lambda names: None  # type: ignore[method-assign]

    _second, result = await load_second(plat, conn, release, tmp_path, disk="replace")

    assert not result["ok"]
    assert delete_steps(conn) == [
        ("starting", "unloading_old_model", ""),
        ("starting", "making_room", ""),
        ("starting", "deleting_old_model", ""),
        ("starting", "old_model_deleted", ""),
        ("starting", "delete_verify_failed", "folder_still_there"),
        ("failed", "", "delete_failed"),
    ]


async def test_a_delete_that_frees_too_little_says_so_and_downloads_anyway(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """The folder is gone but the free space did not grow by what it held (a file still held
    open, say): `delete_verify_failed` freed_less_than_expected, then the download goes on
    (a real shortfall ends in disk_full)."""
    from trishool_miner.agent.weights.cache import ModelCache

    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    box.runtime.cache = ModelCache(
        box.runtime.config.data_dir, usage=lambda _path: (10**12, 10**11)
    )

    _second, result = await load_second(plat, conn, release, tmp_path, disk="replace")

    assert result["ok"], result
    assert delete_steps(conn)[-1] == (
        "starting",
        "delete_verify_failed",
        "freed_less_than_expected",
    )


async def test_an_engine_that_will_not_stop_keeps_its_model_files(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """No delete while the engine may still hold the files open."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    small_disk(box, model_bytes(release) * 3 // 2)

    async def never_stops(_timeout_s: float) -> None:
        raise EngineError("engine_stop_timeout")

    box.engine.stop = never_stops  # type: ignore[method-assign]

    _second, result = await load_second(plat, conn, release, tmp_path, disk="replace")

    assert result["ok"] is False
    assert (box.runtime.config.data_dir / "models" / RID / "a.bin").is_file()


async def test_the_heartbeat_step_follows_a_replace_in_k12_order(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """The step the heartbeat reports at each status of a replace: finishing requests,
    unloading, deleting, downloading (with bytes), loading; none once it serves."""
    box, conn = await start_box(plat, make_box, release)
    assert (await do_load(plat, conn, release))["ok"]
    small_disk(box, model_bytes(release) * 3 // 2)
    seen: list[dict[str, Any]] = []
    send = box.runtime._send

    async def send_and_look(kind: str, body: dict[str, Any]) -> None:
        if kind == "status":
            seen.append(box.runtime.step_report())
        await send(kind, body)

    box.runtime._send = send_and_look  # type: ignore[method-assign]

    _second, result = await load_second(plat, conn, release, tmp_path, disk="replace")

    assert result["ok"], result
    order: list[str] = []
    for report in seen:
        if report.get("step") and (not order or order[-1] != report["step"]):
            order.append(report["step"])
    assert order[:5] == [
        "finishing_requests",
        "unloading",
        "deleting",
        "downloading",
        "engine_starting",
    ]
    downloading = next(report for report in seen if report.get("step") == "downloading")
    assert downloading["bytes_total"] == model_bytes(release)
    assert box.runtime.step_report() == {}


async def test_an_engine_that_never_got_ready_is_stopped(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Loud steps: after engine_start_timeout the engine is stopped, so it can't turn ready later
    with nothing reporting it."""
    box, conn = await start_box(plat, make_box, release)
    box.engine.fail_start = EngineError("engine_start_timeout")

    await do_load(plat, conn, release)

    assert statuses(conn)[-1]["error_code"] == "engine_start_timeout"
    assert len(box.engine.stops) == 1


@pytest.mark.parametrize("xid", [48, 63, 64, 74, 79, 92, 94, 95, 119, 120])
async def test_an_engine_that_crashed_after_a_gpu_hardware_fault_is_never_restarted(
    plat: FakePlatform, make_box: MakeBox, release: Release, xid: int
) -> None:
    """Design §12a: a model action can't fix a GPU. After a hardware-class XID the box stays
    failed with no self-heal; it serves again only through a fresh join that re-proves the GPUs."""
    box = make_box(
        plat, http=release.server.client(), engine_watch_s=0.01, heal_delays_s=(0.0, 0.0, 0.0)
    )
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]
    box.runtime.client.xid_watcher().record("0000:01:00.0", xid)

    box.engine.exit_code = "engine_crash"
    await plat.wait_for(lambda: box.runtime.state == "failed", timeout=2)
    await asyncio.sleep(0.1)

    assert box.engine.restarts == []
    assert statuses(conn)[-1]["error_code"] == "engine_crash"


async def test_an_application_xid_does_not_stop_the_self_heal(
    plat: FakePlatform, make_box: MakeBox, release: Release
) -> None:
    """Only the design §12a list stops the self-heal: XID 13 (a bad kernel) and 61 (severe in
    NVIDIA's catalogue, not on the list; the platform owns that list) heal as usual."""
    box = make_box(
        plat, http=release.server.client(), engine_watch_s=0.01, heal_delays_s=(0.0, 0.0, 0.0)
    )
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]
    box.runtime.client.xid_watcher().record("0000:01:00.0", 13)
    box.runtime.client.xid_watcher().record("0000:01:00.0", 61)

    box.engine.exit_code = "engine_crash"
    await plat.wait_for(lambda: box.engine.restarts == ["self_heal"], timeout=2)


async def test_a_gpu_fault_stays_known_across_an_agent_restart_in_the_same_boot(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    """Review P3: the fault is written to the data disk with the boot it happened in; a new
    agent in that boot still never self-heals. Only a reboot (a fresh join) clears it."""
    boot_id = tmp_path / "boot_id"
    boot_id.write_text("boot-a\n")
    box = make_box(
        plat,
        http=release.server.client(),
        engine_watch_s=0.01,
        heal_delays_s=(0.0, 0.0, 0.0),
        boot_id_file=boot_id,
    )
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]
    box.runtime.client.xid_watcher().record("0000:01:00.0", 79)
    await plat.wait_for(lambda: (tmp_path / "data" / "gpu_fault.json").exists(), timeout=2)
    box.task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await box.task

    again = make_box(
        plat,
        http=release.server.client(),
        engine_watch_s=0.01,
        heal_delays_s=(0.0, 0.0, 0.0),
        boot_id_file=boot_id,
        engine=box.engine,
    )
    conn = await plat.wait_admitted(2)
    box.engine.running = RID

    result = await do_load(plat, conn, release)

    # Vectors rev 12: the latch survives the restart, so model orders are refused and the
    # join says the fault; nothing restarts the engine.
    assert (result["ok"], result["code"]) == (False, "gpu_fault")
    assert conn.hello["declared"]["gpu_fault_xid"] == 79
    assert box.engine.restarts == [] and again.runtime.state == "failed"


async def test_a_gpu_fault_from_an_earlier_boot_does_not_stop_the_self_heal(
    plat: FakePlatform, make_box: MakeBox, release: Release, tmp_path: Path
) -> None:
    boot_id = tmp_path / "boot_id"
    boot_id.write_text("boot-b\n")
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "data" / "gpu_fault.json").write_text('{"boot_id": "boot-a", "xid": 79}')
    box = make_box(
        plat,
        http=release.server.client(),
        engine_watch_s=0.01,
        heal_delays_s=(0.0, 0.0, 0.0),
        boot_id_file=boot_id,
    )
    conn = await plat.wait_admitted()
    assert (await do_load(plat, conn, release))["ok"]

    box.engine.exit_code = "engine_crash"

    await plat.wait_for(lambda: box.engine.restarts == ["self_heal"], timeout=2)


async def test_an_operator_box_joins_loads_and_passes_a_recheck_through_the_line(
    plat: FakePlatform, make_box: MakeBox, release: Release, monkeypatch: pytest.MonkeyPatch
) -> None:
    """13 Dec 2026: #104/#107 had the line client and the runtime pass `full_gpu` and
    `switch_evidence` to the collector; the operator collector took neither, so every non-TEE box
    failed its join, load and recheck live (TypeError). This runs those three through the real
    line client and runtime with the operator collector, not a direct collect() call."""
    facts = {
        "cpu": {"model": "x", "cores": 8},
        "memory_bytes": 1 << 36,
        "disk": {"total_bytes": 1 << 40, "free_bytes": 1 << 39},
    }
    monkeypatch.setattr("trishool_miner.agent.runtime.read_host_facts", lambda _proc, _data: facts)
    plat.challenge_extra = {"switch_evidence": "learn"}
    box, conn = await start_box(
        plat,
        make_box,
        release,
        tee_mode="operator",
        agent_image_digest="sha256:" + "a" * 64,
        engine_image_digest="sha256:" + "e" * 64,
        expect_gpus=False,  # no nvidia-smi here; the call shapes are what this checks
    )
    assert isinstance(box.runtime.collector, OperatorEvidenceCollector)
    assert plat.refusals == []

    result = await do_load(plat, conn, release)
    assert result["ok"] and result["code"] == "ok"
    assert box.runtime.state == "active"

    ch, order = await plat.recheck(conn)
    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)
    assert plat.result_of(conn, order["order_id"])["ok"]  # type: ignore[index]
    last = conn.of("evidence")[-1]
    assert last["nonce"] == ch.nonce and last["evidence"]["format"] == OPERATOR_ATTESTED_FORMAT
    assert plat.refusals == []
