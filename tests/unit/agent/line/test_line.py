"""The line client against the fake platform: joining, signed ordered frames, orders,
reconnects and the cases where the box must not redial."""

from __future__ import annotations

import asyncio
import itertools
import logging
from collections.abc import Callable
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.agent.attest.gpu_setup import GpuSetupReader
from trishool_miner.agent.interfaces import NotQuietError
from trishool_miner.agent.runtime import RECHECK_SWITCH_MS
from trishool_miner.protocol import signing

from ..conftest import MINER_KEY, Box
from .fakeplat import FakePlatform, now_ms

MakeBox = Callable[..., Box]


def dropped_reasons(caplog: pytest.LogCaptureFixture) -> list[str]:
    out = []
    for r in caplog.records:
        if getattr(r, "trishool_event", None) == "frame_dropped":
            out.append(r.trishool_fields.get("reason"))  # type: ignore[attr-defined]
    return out


async def admitted(plat: FakePlatform, make_box: MakeBox, **kw: Any) -> tuple[Box, Any]:
    box = make_box(plat, **kw)
    conn = await plat.wait_admitted()
    await plat.wait_for(lambda: box.runtime.client.server_id is not None)  # the box took it
    return box, conn


async def test_handshake_declared_and_heartbeats(plat: FakePlatform, make_box: MakeBox) -> None:
    async def gpu() -> list[dict[str, Any]]:
        return [{"index": 0, "ecc_errors": 0}]

    box = make_box(plat, gpu_health_fn=gpu, gpu_every=2)
    conn = await plat.wait_admitted()
    hello = conn.hello
    assert hello["miner_key"] == MINER_KEY and hello["release"] == "box-1"
    assert signing.from_text(hello["session_key"]) == box.runtime.keys.session_pubkey
    declared = hello["declared"]
    assert declared["profile"] is None and declared["host_key"] == "ssh-ed25519 AAAAFAKE"
    assert declared["max_in_flight"] == 128
    assert signing.from_text(declared["kex_key"]) == box.runtime.keys.kex_pubkey
    assert declared["e2e_key"] == box.runtime.keys.e2e_key
    assert declared["receipt_key"] == box.runtime.keys.receipt_key
    assert len(signing.from_text(declared["e2e_key"])) == 1184
    assert len(signing.from_text(declared["receipt_key"])) == 32
    assert plat.refusals == [] and conn.rejected == []

    await plat.wait_for(lambda: len(conn.of("heartbeat")) >= 3, timeout=10)
    beat = conn.of("heartbeat")[0]
    assert beat["in_flight"] == 0 and beat["kv_cache_pct"] == 100
    health = [s["detail"] for s in conn.of("status") if "gpu_health" in s["detail"]]
    assert health and health[0]["gpu_health"] == [{"index": 0, "ecc_errors": 0}]
    first = conn.of("status")[0]
    assert first["state"] == "hardware_verified" and first["error_code"] == ""
    assert box.runtime.client.server_id == "srv-1"
    assert box.runtime.client.attestation_id == conn.of("evidence")[0]["evidence"]["report_data"]
    assert not box.runtime.watchdog.is_down
    assert conn.seqs == list(range(1, len(conn.seqs) + 1))


async def test_forged_and_replayed_frames_are_dropped(
    plat: FakePlatform, make_box: MakeBox, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    box, conn = await admitted(plat, make_box)
    close = {"session_id": "s0", "reason": ""}

    good = plat.make_env(conn, "ssh_close", close)
    await plat.send_env(conn, good)
    await plat.wait_for(lambda: len(box.gateway.calls) >= 1)
    n_ok = len(box.gateway.calls)

    tampered = plat.make_env(conn, "ssh_close", close)
    tampered["sig"] = tampered["sig"][:-2] + ("AA" if not tampered["sig"].endswith("AA") else "BB")
    forged = [
        tampered,  # bad signature
        plat.make_env(conn, "ssh_close", close, sign=False),  # unsigned
        good,  # replayed seq
        plat.make_env(conn, "ssh_close", close, seq=1),  # lower seq
        plat.make_env(conn, "ssh_close", close, key=Ed25519PrivateKey.generate()),  # wrong key
        plat.make_env(conn, "ssh_close", close, key=plat.control_key),  # control key, line message
        plat.make_env(conn, "heartbeat", {"in_flight": 1}),  # box-only type
        plat.make_env(conn, "bogus", {}),  # unknown type
        plat.make_env(conn, "ssh_close", {"session_id": "s0"}),  # missing field
    ]
    for env in forged:
        await plat.send_env(conn, env)
    await conn.ws.send("not json")
    # a valid frame after the junk proves the loop is alive and ordering has been processed
    await plat.send(conn, "ssh_close", {"session_id": "s1", "reason": ""})
    await plat.wait_for(lambda: len(box.gateway.calls) > n_ok)
    await asyncio.sleep(0.1)

    assert len(box.gateway.calls) == n_ok + 1
    reasons = dropped_reasons(caplog)
    for r in ("bad_signature", "out_of_order", "wrong_direction", "unknown_type", "bad_frame"):
        assert r in reasons, (r, reasons)
    assert reasons.count("bad_signature") >= 3  # tampered, unsigned, wrong key, control key
    assert "bad_field" in reasons


async def test_challenge_after_admission_is_ignored(plat: FakePlatform, make_box: MakeBox) -> None:
    box, conn = await admitted(plat, make_box)
    await plat.send(
        conn, "challenge", plat.challenges.issue("admission", conn.session_pubkey).body()
    )
    await plat.send(conn, "ssh_close", {"session_id": "s1", "reason": ""})
    await plat.wait_for(lambda: len(box.gateway.calls) >= 1)
    assert len(conn.of("evidence")) == 1  # no second proof for the stray challenge


async def test_recheck_order_answers_with_evidence(plat: FakePlatform, make_box: MakeBox) -> None:
    _box, conn = await admitted(plat, make_box)
    ch, order = await plat.recheck(conn)
    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)
    assert plat.result_of(conn, order["order_id"]) == {
        "order_id": order["order_id"],
        "ok": True,
        "code": "ok",
    }
    assert conn.of("evidence")[-1]["nonce"] == ch.nonce
    assert plat.verdicts[-1].ok and plat.refusals == [] and ch.used


@pytest.mark.parametrize(
    ("args", "full_gpu"),
    [({}, False), ({"full_gpu": False}, False), ({"full_gpu": True}, True)],
    ids=["absent", "false", "true"],
)
async def test_a_recheck_asks_for_a_full_gpu_proof_only_when_the_order_says_so(
    plat: FakePlatform,
    make_box: MakeBox,
    monkeypatch: pytest.MonkeyPatch,
    args: dict[str, Any],
    full_gpu: bool,
) -> None:
    box, conn = await admitted(plat, make_box)
    asked: list[bool] = []
    collect = box.runtime.collector.collect

    async def records(*a: Any, full_gpu: bool = True, **kw: Any) -> dict[str, Any]:
        asked.append(full_gpu)
        return await collect(*a, full_gpu=full_gpu, **kw)

    monkeypatch.setattr(box.runtime.collector, "collect", records)
    ch = plat.issue(conn)

    order = await plat.order(conn, "recheck", {"nonce": ch.nonce, **args})

    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)
    assert asked == [full_gpu]


async def test_a_crashing_nvml_never_blocks_the_join_a_recheck_or_an_attest(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    class CrashingNvml:
        class NVMLError(Exception):
            pass

        def nvmlInit(self) -> None:  # noqa: N802 (NVML's own name)
            raise RuntimeError("driver went away")

    plat.challenge_extra = {"switch_evidence": "learn"}
    box = make_box(plat)
    box.runtime.collector._gpu_setup = GpuSetupReader(nvml=CrashingNvml())
    conn = await plat.wait_admitted()
    ch = plat.issue(conn)
    nonce = "0123456789abcdef" * 4

    order = await plat.order(
        conn, "recheck", {"nonce": ch.nonce, "full_gpu": True, "switch_evidence": "learn"}
    )
    await plat.send(conn, "attest", {"nonce": nonce, "switch_evidence": "learn"})

    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)
    await plat.wait_for(lambda: len(conn.of("attest_result")) == 1)
    join, recheck = (e["evidence"] for e in conn.of("evidence")[:2])
    assert join["gpu_setup"]["error"] == recheck["gpu_setup"]["error"] == "nvml_failed"
    assert plat.result_of(conn, order["order_id"])["ok"]
    assert "card" in conn.of("attest_result")[0]


async def test_the_box_declares_it_understands_switch_evidence(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    make_box(plat)

    conn = await plat.wait_admitted()

    assert conn.declared["switch_evidence"] == 1


@pytest.mark.parametrize("mode", ["required", "learn"])
async def test_a_customer_attest_carrying_switch_evidence_is_answered(
    plat: FakePlatform, make_box: MakeBox, mode: str
) -> None:
    _box, conn = await admitted(plat, make_box)
    nonce = "0123456789abcdef" * 4

    await plat.send(conn, "attest", {"nonce": nonce, "switch_evidence": mode})

    await plat.wait_for(lambda: len(conn.of("attest_result")) == 1)
    assert conn.of("attest_result")[0]["nonce"] == nonce


@pytest.mark.parametrize(
    ("extra", "wanted"),
    [
        ({}, "required"),
        ({"switch_evidence": "required"}, "required"),
        ({"switch_evidence": "learn"}, "learn"),
    ],
    ids=["absent-means-required", "required", "learn"],
)
async def test_a_join_passes_the_challenges_switch_evidence_mode_to_the_proof(
    plat: FakePlatform,
    make_box: MakeBox,
    monkeypatch: pytest.MonkeyPatch,
    extra: dict[str, str],
    wanted: str,
) -> None:
    plat.challenge_extra = extra
    box = make_box(plat)
    asked: list[str] = []
    collect = box.runtime.collector.collect

    async def records(*a: Any, switch_evidence: str = "required", **kw: Any) -> dict[str, Any]:
        asked.append(switch_evidence)
        return await collect(*a, switch_evidence=switch_evidence, **kw)

    monkeypatch.setattr(box.runtime.collector, "collect", records)

    await plat.wait_admitted()

    assert asked == [wanted]


@pytest.mark.parametrize(
    ("args", "wanted"),
    [
        ({"full_gpu": True}, "required"),
        ({"full_gpu": True, "switch_evidence": "required"}, "required"),
        ({"full_gpu": True, "switch_evidence": "learn"}, "learn"),
    ],
    ids=["absent-means-required", "required", "learn"],
)
async def test_a_recheck_passes_the_orders_switch_evidence_mode_to_the_proof(
    plat: FakePlatform,
    make_box: MakeBox,
    monkeypatch: pytest.MonkeyPatch,
    args: dict[str, Any],
    wanted: str,
) -> None:
    box, conn = await admitted(plat, make_box)
    asked: list[str] = []
    collect = box.runtime.collector.collect

    async def records(*a: Any, switch_evidence: str = "required", **kw: Any) -> dict[str, Any]:
        asked.append(switch_evidence)
        return await collect(*a, switch_evidence=switch_evidence, **kw)

    monkeypatch.setattr(box.runtime.collector, "collect", records)
    ch = plat.issue(conn)

    order = await plat.order(conn, "recheck", {"nonce": ch.nonce, **args})

    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)
    assert plat.result_of(conn, order["order_id"])["ok"]
    assert asked == [wanted]


async def test_a_full_gpu_recheck_with_no_quiet_moment_is_busy_and_sends_no_evidence(
    plat: FakePlatform, make_box: MakeBox, monkeypatch: pytest.MonkeyPatch
) -> None:
    box, conn = await admitted(plat, make_box)

    async def never_quiet(*_: Any, **__: Any) -> dict[str, Any]:
        raise NotQuietError

    monkeypatch.setattr(box.runtime.collector, "collect", never_quiet)
    ch = plat.issue(conn)

    order = await plat.order(conn, "recheck", {"nonce": ch.nonce, "full_gpu": True})

    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)
    assert plat.result_of(conn, order["order_id"]) == {
        "order_id": order["order_id"],
        "ok": False,
        "code": "busy",
    }
    assert len(conn.of("evidence")) == 1  # the join's only


async def test_reused_recheck_nonce_is_refused(plat: FakePlatform, make_box: MakeBox) -> None:
    _box, conn = await admitted(plat, make_box)
    ch, first = await plat.recheck(conn)
    await plat.wait_for(lambda: plat.result_of(conn, first["order_id"]) is not None)
    again = await plat.order(conn, "recheck", {"nonce": ch.nonce})  # same nonce, new order
    await plat.wait_for(lambda: plat.result_of(conn, again["order_id"]) is not None)
    assert plat.result_of(conn, again["order_id"])["code"] == "refused"  # type: ignore[index]
    assert len(conn.of("evidence")) == 2  # admission and the first recheck only


async def test_orders_that_fail_a_check_are_refused_and_do_nothing(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    box, conn = await admitted(plat, make_box)
    ok = plat.order_body(conn, "drain", {"reason": "x", "deadline_s": 5})
    cases = {
        "wrong_recipient": plat.order_body(conn, "drain", {}, to=signing.to_text(bytes(32))),
        "expired": plat.order_body(conn, "drain", {}, expires_at=now_ms() - 31_000),
        "too_far_ahead": plat.order_body(conn, "drain", {}, expires_at=now_ms() + 120_000),
        "bad_args": plat.order_body(conn, "drain", {"deadline_s": "soon"}),
        "unknown_action": plat.order_body(conn, "reboot", {}),
        "extra_arg": plat.order_body(conn, "restart_engine", {"reason": "x", "more": 1}),
    }
    for body in cases.values():
        await plat.send(conn, "order", body)
    await plat.wait_for(lambda: len(conn.of("order_result")) == len(cases))
    assert all(r["code"] == "refused" and not r["ok"] for r in conn.of("order_result"))
    assert box.server.drains == [] and box.engine.restarts == []

    await plat.send(conn, "order", ok)
    await plat.wait_for(lambda: plat.result_of(conn, ok["order_id"]) is not None)
    assert box.server.drains == [5.0]
    await plat.send(conn, "order", ok)  # replayed order_id
    await plat.wait_for(lambda: len(conn.of("order_result")) == len(cases) + 2)
    assert conn.of("order_result")[-1]["code"] == "refused" and box.server.drains == [5.0]


async def test_order_signed_by_line_key_is_dropped(
    plat: FakePlatform, make_box: MakeBox, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    box, conn = await admitted(plat, make_box)
    body = plat.order_body(conn, "drain", {})
    await plat.send(conn, "order", body, key=conn.line_key)
    await plat.send(conn, "ssh_close", {"session_id": "s1", "reason": ""})
    await plat.wait_for(lambda: len(box.gateway.calls) >= 1)
    assert conn.of("order_result") == [] and box.server.drains == []
    assert "bad_signature" in dropped_reasons(caplog)


async def test_expired_challenge_box_side_redials(plat: FakePlatform, make_box: MakeBox) -> None:
    plat.challenges.ttl_ms = -31_000  # past the 30 s clock allowance
    make_box(plat)
    await plat.wait_for(lambda: len(plat.conns) >= 2)
    assert not any(c.admitted for c in plat.conns)
    assert all(c.of("evidence") == [] for c in plat.conns)


async def test_a_box_refused_for_good_stands_down(plat: FakePlatform, make_box: MakeBox) -> None:
    plat.refuse_with = "server_revoked"
    box = make_box(plat)
    await plat.wait_for(lambda: box.runtime.client.stood_down == "server_revoked")
    await asyncio.sleep(0.4)  # backoff is 0.02 s: a redial would have happened by now
    assert len(plat.conns) == 1
    assert box.runtime.watchdog.is_down


@pytest.mark.parametrize("code", [4401, 4403])
async def test_close_4401_4403_stands_down(
    plat: FakePlatform, make_box: MakeBox, code: int
) -> None:
    plat.close_code = code
    box = make_box(plat)
    await plat.wait_for(lambda: box.runtime.client.stood_down is not None)
    await asyncio.sleep(0.3)
    assert len(plat.conns) == 1


@pytest.mark.parametrize(
    "reason",
    [
        "report_data_mismatch",
        "gpu_proof_invalid",  # seen on dev: the platform's GPU keys were stale, not the box
        "bad_evidence",
        "nras_unavailable",
        "dstack_verifier_unavailable",
        "not_registered",
        "server_failed",
        "wrong_app_id",  # retired 12 Dec 2026: the app id is no longer checked, so never final
        "a_code_this_box_has_never_heard_of",
    ],
)
async def test_a_refusal_that_may_clear_is_redialled_with_the_same_keys(
    plat: FakePlatform, make_box: MakeBox, reason: str
) -> None:
    """Chaos E1: a hub that lost its state refused a redial (report_data_mismatch) and the boxes
    stayed silent until the watchdog restarted them 5 minutes later."""
    plat.refuse_with = reason
    box = make_box(plat)

    await plat.wait_for(lambda: len(plat.refusals) >= 3)

    assert box.runtime.client.stood_down is None
    assert plat.refusals[:3] == [reason] * 3
    assert len({c.hello["session_key"] for c in plat.conns}) == 1  # keys and identity kept
    assert all(c.of("evidence") for c in plat.conns[:3])  # each try answered a fresh challenge


async def test_a_box_comes_back_once_the_refusal_clears(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    plat.refuse_with = "report_data_mismatch"
    box = make_box(plat)
    await plat.wait_for(lambda: len(plat.refusals) >= 2)

    plat.refuse_with = None

    await plat.wait_for(lambda: box.runtime.client.connected)
    assert box.runtime.client.backoff.refusals == 0


@pytest.mark.parametrize(
    "reason",
    [
        "wrong_compose",
        "wrong_os_image",
        "wrong_tee",
        "server_deleted",
        "server_revoked",
        "unknown_miner",
    ],
)
async def test_a_permanent_refusal_stands_down(
    plat: FakePlatform, make_box: MakeBox, reason: str
) -> None:
    plat.refuse_with = reason
    box = make_box(plat)

    await plat.wait_for(lambda: box.runtime.client.stood_down == reason)
    await asyncio.sleep(0.3)  # refusal waits are 0.02 to 0.1 s here: a redial would show

    assert len(plat.conns) == 1
    assert box.runtime.watchdog.is_down
    assert box.runtime.watchdog.held == reason  # no watchdog restart: the box re-checks itself


async def test_a_refusal_that_may_clear_is_not_redialled_in_a_tight_loop(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    plat.refuse_with = "gpu_proof_invalid"
    box = make_box(plat, refusal_backoff_s=5.0, refusal_backoff_cap_s=900.0)
    await plat.wait_for(lambda: len(plat.refusals) >= 1)

    await asyncio.sleep(1.0)  # the normal redial wait here is 0.02 s

    assert len(plat.conns) == 1
    assert box.runtime.client.stood_down is None


async def test_other_close_codes_redial(plat: FakePlatform, make_box: MakeBox) -> None:
    plat.close_code = 4409
    make_box(plat)
    await plat.wait_for(lambda: len(plat.conns) >= 3)


async def test_handshake_timeout_redials(plat: FakePlatform, make_box: MakeBox) -> None:
    plat.auto_admit = False  # platform never sends a challenge
    make_box(plat, handshake_timeout_s=0.2)
    await plat.wait_for(lambda: len(plat.conns) >= 2)
    assert not any(c.admitted for c in plat.conns)


async def test_retry_after_is_the_backoff_floor(plat: FakePlatform, make_box: MakeBox) -> None:
    plat.throttle_s = 1
    make_box(plat)
    await plat.wait_for(lambda: len(plat.attempts) >= 2)
    assert plat.attempts[1] - plat.attempts[0] >= 1.0


async def test_network_cut_redial_same_session_sends_full_evidence(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    box, conn1 = await admitted(plat, make_box)
    await plat.wait_for(lambda: len(conn1.of("heartbeat")) >= 1)
    attestation_id = box.runtime.client.attestation_id

    await plat.stop()
    await plat.wait_for(lambda: ("close_all", ("line_down",)) in box.gateway.calls)
    assert box.runtime.watchdog.is_down
    await asyncio.sleep(0.3)  # failed dials with backoff
    await plat.start()

    conn2 = await plat.wait_admitted(2)
    assert conn2 is not conn1
    assert conn2.hello["session_key"] == conn1.hello["session_key"]
    # Full evidence on a reconnect too (the hub re-checks it once the proof is stale), bound
    # to this connection's challenge; receipts keep naming the first admission's proof.
    evidence = conn2.of("evidence")[0]["evidence"]
    assert evidence["report_data"] and evidence["report_data"] != attestation_id
    assert conn2.seqs[:2] == [1, 2]  # a new line counts from 1
    await plat.wait_for(lambda: len(conn2.of("heartbeat")) >= 1)
    assert not box.runtime.watchdog.is_down
    assert box.runtime.client.attestation_id == attestation_id
    assert box.engine.started == []  # engine untouched by the blip


async def test_each_connection_gets_its_own_challenge(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    box, conn1 = await admitted(plat, make_box)
    first_nonce = conn1.of("evidence")[0]["nonce"]
    await plat.drop_connections()
    conn2 = await plat.wait_admitted(2)
    assert conn2.of("evidence")[0]["nonce"] != first_nonce
    assert box.runtime.client.connections >= 2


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


# The box answers every message the platform waits on, even when its handler breaks or stalls.


async def test_a_recheck_whose_evidence_stalls_is_answered_timeout(
    plat: FakePlatform, make_box: MakeBox, monkeypatch: pytest.MonkeyPatch
) -> None:
    box, conn = await admitted(plat, make_box, recheck_budget_s=0.05)

    async def stalls(*_: Any, **__: Any) -> dict[str, Any]:
        await asyncio.Event().wait()
        raise AssertionError

    monkeypatch.setattr(box.runtime.collector, "collect", stalls)

    _ch, order = await plat.recheck(conn)

    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)
    assert plat.result_of(conn, order["order_id"]) == {
        "order_id": order["order_id"],
        "ok": False,
        "code": "timeout",
    }


async def test_an_order_whose_handler_breaks_is_answered_internal_error(
    plat: FakePlatform, make_box: MakeBox, monkeypatch: pytest.MonkeyPatch
) -> None:
    box, conn = await admitted(plat, make_box)

    async def breaks(*_: Any) -> str:
        raise RuntimeError

    monkeypatch.setattr(box.runtime, "run_order", breaks)

    _ch, order = await plat.recheck(conn)

    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)
    assert plat.result_of(conn, order["order_id"]) == {
        "order_id": order["order_id"],
        "ok": False,
        "code": "internal_error",
    }


async def test_an_attest_whose_handler_breaks_is_answered_internal_error(
    plat: FakePlatform, make_box: MakeBox, monkeypatch: pytest.MonkeyPatch
) -> None:
    box, conn = await admitted(plat, make_box)

    async def breaks(_: str) -> dict[str, Any]:
        raise RuntimeError

    monkeypatch.setattr(box.runtime.attestor, "run", breaks)

    await plat.send(conn, "attest", {"nonce": "ab" * 32})

    await plat.wait_for(lambda: conn.of("attest_result") != [])
    assert conn.of("attest_result") == [{"error": "internal_error", "nonce": "ab" * 32}]


async def test_a_request_whose_handler_breaks_is_answered_failed(
    plat: FakePlatform, make_box: MakeBox, monkeypatch: pytest.MonkeyPatch
) -> None:
    box, conn = await admitted(plat, make_box)

    async def breaks(_: dict[str, Any]) -> None:
        raise RuntimeError

    monkeypatch.setattr(box.runtime, "_request", breaks)

    await plat.send(conn, "request", {"request_id": "r1", "payload": "{}"})

    await plat.wait_for(lambda: conn.of("failed") != [])
    assert conn.of("failed") == [{"request_id": "r1", "code": "engine_error"}]


async def test_a_stood_down_box_rechecks_after_its_wait_and_joins_once_cleared(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    plat.refuse_with = "wrong_compose"
    box = make_box(plat, standdown_recheck_s=0.1, standdown_recheck_cap_s=0.4)
    await plat.wait_for(lambda: box.runtime.client.stood_down == "wrong_compose")

    plat.refuse_with = None  # the platform now accepts this image

    await plat.wait_for(lambda: box.runtime.client.connected)
    assert box.runtime.client.stood_down is None
    assert box.runtime.watchdog.held is None and not box.runtime.watchdog.is_down
    assert len(plat.conns) == 2  # one refused join, one re-check that joined normally
    assert len({c.hello["session_key"] for c in plat.conns}) == 1
    assert box.runtime.client.backoff.standdowns == 0


async def test_a_still_permanent_refusal_stays_stood_down_and_keeps_rechecking(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    plat.refuse_with = "server_deleted"
    box = make_box(plat, standdown_recheck_s=0.1, standdown_recheck_cap_s=0.2)
    t0 = asyncio.get_running_loop().time()
    stamps: list[float] = []

    async def stamp() -> None:
        # a connection is counted when it opens, its refusal a moment later: wait for both
        while len(stamps) < 4 or len(plat.refusals) < 4:
            if len(plat.conns) > len(stamps) and len(stamps) < 4:
                stamps.append(asyncio.get_running_loop().time() - t0)
            await asyncio.sleep(0.005)

    await asyncio.wait_for(stamp(), 5)

    assert box.runtime.client.stood_down == "server_deleted"
    assert box.runtime.watchdog.held == "server_deleted" and box.exits == []
    assert plat.refusals[:4] == ["server_deleted"] * 4
    gaps = [b - a for a, b in itertools.pairwise(stamps)]
    # waits are 0.1 then 0.2 capped, each from 4/5 of that to all of it: never a tight loop
    assert gaps[0] >= 0.08 and gaps[1] >= 0.16 and gaps[2] >= 0.16


async def test_a_recheck_refused_at_hello_stops_before_any_proof(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    """Key and miner refusals come before the challenge: a re-check of those costs the
    platform one hello, no proof check."""
    plat.close_code = 4401
    box = make_box(plat, standdown_recheck_s=0.05, standdown_recheck_cap_s=0.1)
    await plat.wait_for(lambda: len(plat.conns) >= 3)

    assert box.runtime.client.stood_down is not None
    assert all(c.of("evidence") == [] for c in plat.conns)


async def test_a_stood_down_box_does_not_recheck_before_its_wait(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    plat.refuse_with = "wrong_os_image"
    box = make_box(plat, standdown_recheck_s=5.0, standdown_recheck_cap_s=3600.0)
    await plat.wait_for(lambda: box.runtime.client.stood_down == "wrong_os_image")

    await asyncio.sleep(1.0)

    assert len(plat.conns) == 1


# N49 (night13): receipts named a recheck's attestation the moment its evidence went out, but the
# platform records the check as passed only after verifying it (about a second later). Requests
# received in between named a check that "passed after the request arrived" and every receipt
# check refused them. The previous check stays valid (a refused recheck ends the line and revokes
# every check), so receipts keep naming it for a grace period, then switch.


async def test_receipts_keep_the_previous_check_until_the_platform_has_had_time_to_record_the_new(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    clock = {"now": now_ms()}
    box, conn = await admitted(plat, make_box, clock_ms=lambda: clock["now"])
    admitted_check = box.runtime.attestation_for_receipts()
    _, order = await plat.recheck(conn)
    await plat.wait_for(lambda: plat.result_of(conn, order["order_id"]) is not None)
    rechecked = conn.of("evidence")[-1]["evidence"]["report_data"]

    during_grace = box.runtime.attestation_for_receipts()
    clock["now"] += RECHECK_SWITCH_MS
    after_grace = box.runtime.attestation_for_receipts()

    assert (admitted_check, during_grace, after_grace) == (
        admitted_check,
        admitted_check,
        rechecked,
    )
    assert rechecked != admitted_check


async def test_after_a_refused_join_the_box_names_the_join_that_was_admitted(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    """N51: receipts must name the check the platform admitted, not a refused one."""
    plat.refuse_with = "wrong_compose"
    box = make_box(plat, standdown_recheck_s=0.1, standdown_recheck_cap_s=0.4)
    await plat.wait_for(lambda: box.runtime.client.stood_down == "wrong_compose")
    plat.refuse_with = None

    await plat.wait_for(lambda: box.runtime.client.connected)

    admitted = plat.conns[-1].of("evidence")[0]["evidence"]["report_data"]
    refused = plat.conns[0].of("evidence")[0]["evidence"]["report_data"]
    assert admitted != refused
    assert box.runtime.client.attestation_id == admitted
