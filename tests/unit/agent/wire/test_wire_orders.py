"""Joining and every order, end to end over the real line: what the hub sends, what the box
answers, each answer checked by the strict hub."""

from __future__ import annotations

from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.agent.runtime import RECHECK_SWITCH_MS
from trishool_miner.protocol import signing

from ..weights.conftest import RID
from .conftest import MakeBox, Release, active_box
from .hub import StrictHub


def states(conn: Any) -> list[tuple[str, str, str]]:
    return [(s["state"], s["step"], s["error_code"]) for s in conn.of("status")]


@pytest.mark.parametrize("hub", ["aes-256-gcm", "none"], indirect=True)
@pytest.mark.frames("hello", "challenge", "evidence", "admitted", "heartbeat", "status")
async def test_join_then_heartbeats_and_status(hub: StrictHub, make_real_box: MakeBox) -> None:
    box = make_real_box(hub)
    conn = await hub.wait_admitted()
    await hub.wait_for(lambda: len(conn.of("heartbeat")) >= 2)

    assert [t for t, _ in conn.received[:2]] == ["hello", "evidence"]
    assert signing.from_text(conn.hello["session_key"]) == box.keys.session_pubkey
    assert conn.of("evidence")[0]["evidence"]["report_data"] == box.runtime.client.attestation_id
    assert hub.verdicts[0].ok
    assert states(conn)[0] == ("hardware_verified", "idle", "")
    assert conn.of("heartbeat")[0]["in_flight"] == 0
    assert conn.encrypted == hub.encrypted


@pytest.mark.frames("refused")
async def test_a_refused_box_stands_down(hub: StrictHub, make_real_box: MakeBox) -> None:
    # A final refusal (the key or box is refused for good) stands the box down at once.
    # Refusals that may clear (e.g. gpu_nonce) are redialled with back-off since #36.
    hub.refuse_with = "key_revoked"
    box = make_real_box(hub)
    await hub.wait_for(lambda: box.runtime.client.stood_down == "key_revoked")
    assert len(hub.conns) == 1 and hub.refusals == ["key_revoked"]


@pytest.mark.frames("order", "evidence", "weights_key", "status", "order_result", "keys")
@pytest.mark.orders("load_model")
async def test_load_model(hub: StrictHub, make_real_box: MakeBox, release: Release) -> None:
    box, conn = await active_box(hub, make_real_box, release)

    proof = conn.of("evidence")[1]["evidence"]
    assert proof["model_release_id"] == RID and hub.verdicts[-1].ok
    steps = [s for _, s, _ in states(conn)]
    assert steps[1] == "proof" and steps[-1] == "engine_ready"
    assert states(conn)[-1][0] == "active" and all(c == "" for _, _, c in states(conn))
    assert box.engine.started[0][1] == RID
    [keys] = conn.of("keys")
    assert keys["e2e_key"] == box.keys.e2e_key != conn.declared["e2e_key"]


@pytest.mark.frames("order", "order_result", "status")
@pytest.mark.orders("load_model")
async def test_load_model_with_a_forged_manifest_is_refused(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box = make_real_box(hub)
    conn = await hub.wait_admitted()
    args = release.load_args(conn, sign_key=Ed25519PrivateKey.generate())

    result = await hub.order_wait(conn, "load_model", args)

    assert (result["ok"], result["code"]) == (False, "refused")
    assert states(conn)[-1][2] == "bad_manifest_sig"
    assert box.engine.started == [] and len(conn.of("evidence")) == 1


@pytest.mark.frames("order", "evidence", "order_result")
@pytest.mark.orders("recheck")
async def test_recheck(hub: StrictHub, make_real_box: MakeBox, release: Release) -> None:
    box, conn = await active_box(hub, make_real_box, release)
    ch = hub.issue(conn)

    result = await hub.order_wait(conn, "recheck", {"nonce": ch.nonce})

    assert (result["ok"], result["code"]) == (True, "ok")
    last = conn.of("evidence")[-1]
    assert last["nonce"] == ch.nonce and last["evidence"]["model_release_id"] == RID
    assert hub.verdicts[-1].ok and ch.used
    assert box.runtime.attestation_for_receipts() != last["evidence"]["report_data"]
    real_clock = box.runtime._clock_ms
    box.runtime._clock_ms = lambda: real_clock() + RECHECK_SWITCH_MS
    assert box.runtime.attestation_for_receipts() == last["evidence"]["report_data"]


@pytest.mark.frames("order", "status", "order_result")
@pytest.mark.orders("restart_engine")
async def test_restart_engine(hub: StrictHub, make_real_box: MakeBox, release: Release) -> None:
    box, conn = await active_box(hub, make_real_box, release)
    before = len(conn.of("status"))

    result = await hub.order_wait(conn, "restart_engine", {"reason": "hub_asked"})

    assert (result["ok"], result["code"]) == (True, "ok")
    assert states(conn)[before:] == [
        ("starting", "engine_restart", ""),
        ("active", "engine_ready", ""),
    ]
    assert box.engine.restarts == ["hub_asked"]


@pytest.mark.frames("order", "status", "order_result")
@pytest.mark.orders("restart_engine")
async def test_restart_engine_that_fails(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, release)
    box.engine.fail_restart = RuntimeError("cuda")

    result = await hub.order_wait(conn, "restart_engine", {"reason": "hub_asked"})

    assert (result["ok"], result["code"]) == (False, "engine_error")
    assert states(conn)[-1] == ("failed", "", "engine_failed")


@pytest.mark.frames("order", "status", "order_result", "request", "failed")
@pytest.mark.orders("drain")
async def test_drain_then_a_request_is_overloaded(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    _box, conn = await active_box(hub, make_real_box, release)

    result = await hub.order_wait(conn, "drain", {"reason": "move", "deadline_s": 5})
    await hub.send(conn, "request", _payload("r-late"))

    assert (result["ok"], result["code"]) == (True, "ok")
    assert states(conn)[-1][0] == "draining"
    assert await hub.wait_ending(conn, "r-late") == (
        "failed",
        {"request_id": "r-late", "code": "overloaded"},
    )


@pytest.mark.frames("weights_key", "request", "done")
async def test_a_weights_key_nobody_waits_for_is_ignored(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    _box, conn = await active_box(hub, make_real_box, release)
    from trishool_miner.agent.weights import wrap_key

    kex = signing.from_text(conn.declared["kex_key"])
    await hub.send(
        conn, "weights_key", {"model_release_id": "rel-x", **wrap_key(b"k" * 32, kex, "rel-x")}
    )
    await hub.send(conn, "request", _payload("r1"))

    assert (await hub.wait_ending(conn, "r1"))[0] == "done"


def _payload(rid: str) -> dict[str, Any]:
    import json

    payload = {
        "messages": [{"role": "user", "content": "hi"}],
        "trishool": {"client_nonce": "n-1", "cache_salt": "salt-1"},
    }
    return {"request_id": rid, "payload": json.dumps(payload)}


@pytest.mark.frames("order", "status", "order_result")
@pytest.mark.orders("clean", "load_model")
async def test_clean_and_target_gen_end_to_end(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    """Box state: a gen-carrying load, its re-send, a stale one, then a clean keeping only the
    serving release. Every status the box sends passes the strict hub with the new fields."""
    box, conn = await active_box(hub, make_real_box, release)
    old = box.runtime.config.data_dir / "models" / "rel-old"
    old.mkdir(parents=True)
    (old / "w.bin").write_bytes(b"x" * 64)
    args = {**release.load_args(conn), "target_gen": 2}
    assert (await hub.order_wait(conn, "load_model", args))["ok"]

    again = await hub.order_wait(conn, "load_model", {**release.load_args(conn), "target_gen": 2})
    stale = await hub.order_wait(conn, "load_model", {**release.load_args(conn), "target_gen": 1})
    cleaned = await hub.order_wait(conn, "clean", {"target_gen": 3, "keep": [RID]})

    assert (again["ok"], again["code"]) == (True, "ok")
    assert (stale["ok"], stale["code"]) == (False, "stale")
    assert (cleaned["ok"], cleaned["code"]) == (True, "ok")
    last = conn.of("status")[-1]
    assert last["observed_gen"] == 3 and last["serving_release"] == RID
    assert set(last["inventory"]["folders"]) == {RID}
    assert not old.exists()
