"""Customer answers end to end: `request` / `e2e_request` / `cancel` from the hub, `chunk`,
`done` and `failed` from the box, through the real RequestServer and LineClient.

The `done` + `aci_receipt` case is the one a stub sink could not see: before a29bfa9 the line's
own outgoing check refused that `done`, and every answer ended `failed engine_error` after its
last token on a live box."""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any

import pytest

from trishool_miner.protocol import aci_receipt, keyset, signing
from trishool_miner.protocol.e2e import Opener
from trishool_miner.protocol.receipt import verify_receipt
from trishool_miner.protocol.receipt_v2 import plain_sha256
from trishool_miner.protocol.receipt_v2 import signature_ok as v2_ok

from .conftest import LLM, PROOF, SERVED, MakeBox, Release, active_box
from .hub import StrictHub

RECEIPT_ID = "rcpt-06H4RJS6RT593FK4QV8XV6TBB4"


def payload(**extra: Any) -> dict[str, Any]:
    return {
        "messages": [{"role": "user", "content": "hi"}],
        "trishool": {"client_nonce": "n-1", "cache_salt": "salt-1"},
        **extra,
    }


def request(rid: str, body: dict[str, Any] | None = None, **receipt: Any) -> dict[str, Any]:
    msg: dict[str, Any] = {"request_id": rid, "payload": json.dumps(body or payload())}
    if receipt:
        msg["receipt"] = {
            "receipt_id": RECEIPT_ID,
            "request_id": "chatcmpl-" + "0" * 32,
            "endpoint": "/v1/chat/completions",
            "req_sha256": plain_sha256(msg["payload"]),
            **receipt,
        }
    return msg


def text_of(events: list[dict[str, Any]]) -> str:
    return "".join(c["delta"].get("content") or "" for e in events for c in e.get("choices") or [])


@pytest.mark.parametrize("hub", ["aes-256-gcm", "none"], indirect=True)
@pytest.mark.frames("request", "chunk", "done")
async def test_plain_request_v1_receipt(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, release)

    await hub.send(conn, "request", request("r1"))
    mtype, done = await hub.wait_ending(conn, "r1")

    assert mtype == "done", done
    assert set(done) == {"request_id", "receipt"}
    assert text_of(hub.events(conn, "r1")) == "Hello"
    assert hub.events(conn, "r1")[-1]["usage"]["completion_tokens"] == 2
    receipt = done["receipt"]
    assert verify_receipt(receipt, box.keys.session_pubkey).ok
    assert receipt["outcome"] == "completed" and receipt["toploc_commitment"] is None
    assert receipt["attestation_id"] == box.runtime.client.attestation_id
    sent = box.llm.seen[0]
    assert sent["stream"] is True and sent["model"] == SERVED and sent["cache_salt"] == "salt-1"
    assert "trishool" not in sent and "kv_transfer_params" not in sent


@pytest.mark.frames("request", "chunk", "done")
async def test_request_with_a_receipt_context_gets_v2(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, release)

    await hub.send(conn, "request", request("r1"))  # no receipt object: v1
    await hub.send(conn, "request", request("r2", aci=False))
    _, done = await hub.wait_ending(conn, "r2")

    assert "aci_receipt" not in done
    receipt = done["receipt"]
    assert receipt["v"] == 2 and receipt["receipt_id"] == RECEIPT_ID
    assert v2_ok(receipt, box.keys.session_pubkey)
    assert receipt["toploc_commitment"] is None


@pytest.mark.parametrize("hub", ["aes-256-gcm", "none"], indirect=True)
@pytest.mark.frames("request", "chunk", "done")
async def test_done_carries_the_aci_receipt_when_asked(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    """Bug A (fixed in a29bfa9): the box's own outgoing check refused this `done`."""
    box, conn = await active_box(hub, make_real_box, release)
    msg = request("r-aci", aci=True)

    await hub.send(conn, "request", msg)
    mtype, done = await hub.wait_ending(conn, "r-aci")

    assert mtype == "done", f"expected done with aci_receipt, the box sent {mtype} {done}"
    assert set(done) == {"request_id", "receipt", "aci_receipt"}
    receipt, aci = done["receipt"], done["aci_receipt"]
    assert v2_ok(receipt, box.keys.session_pubkey)
    assert aci_receipt.signature_ok(aci, box.keys.session_pubkey)
    assert aci["api_version"] == "aci/1" and aci["receipt_id"] == RECEIPT_ID
    assert aci["event_log"][0]["body_hash"] == "sha256:" + plain_sha256(msg["payload"])
    assert aci["event_log"][-1]["receipt_sha256"] == aci_receipt.receipt_sha256(receipt)
    assert aci["workload_keyset_digest"] == keyset.fingerprint(box.runtime.attestor.card())


@pytest.mark.frames("request", "chunk", "done")
async def test_an_aci_receipt_that_cannot_be_built_still_ends_in_done(
    hub: StrictHub, make_real_box: MakeBox, release: Release, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ae1a469: the answer was served; a broken extra receipt must not turn it into `failed`."""
    box, conn = await active_box(hub, make_real_box, release)

    def broken(*_a: Any, **_k: Any) -> dict[str, Any]:
        raise ValueError("cannot build")

    monkeypatch.setattr(box.server._receipts, "build_aci", broken)
    await hub.send(conn, "request", request("r1", aci=True))
    mtype, done = await hub.wait_ending(conn, "r1")

    assert mtype == "done", done
    assert "aci_receipt" not in done and v2_ok(done["receipt"], box.keys.session_pubkey)


@pytest.mark.frames("request", "chunk", "done")
async def test_toploc_proof_when_the_request_asks(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, release)

    await hub.send(
        conn, "request", request("r1", payload(provider={"require_proof": True}), aci=True)
    )
    mtype, done = await hub.wait_ending(conn, "r1")

    assert mtype == "done", done
    last = hub.events(conn, "r1")[-1]
    assert last["proof"] == {"toploc": PROOF} and last["choices"] == []
    canonical = json.dumps(last["proof"], sort_keys=True, separators=(",", ":")).encode()
    commitment = "sha256:" + hashlib.sha256(canonical).hexdigest()
    assert done["receipt"]["toploc_commitment"] == commitment
    assert v2_ok(done["receipt"], box.keys.session_pubkey)
    assert aci_receipt.signature_ok(done["aci_receipt"], box.keys.session_pubkey)
    assert "kv_transfer_params" in box.llm.seen[0] and len(box.llm.proofs_asked) == 1


@pytest.mark.frames("request", "chunk", "done")
async def test_toploc_proof_server_down_still_ends_in_done(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    _box, conn = await active_box(hub, make_real_box, release, llm=LLM(proof_status=500))

    await hub.send(
        conn, "request", request("r1", payload(provider={"require_proof": True}), aci=True)
    )
    mtype, done = await hub.wait_ending(conn, "r1")

    assert mtype == "done", done
    assert done["receipt"]["toploc_commitment"] is None
    assert all("proof" not in e for e in hub.events(conn, "r1"))


@pytest.mark.frames("request", "chunk", "done")
async def test_stream_first_piece_goes_before_the_engine_finishes(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    gate = asyncio.Event()
    llm = LLM(gate=gate, gate_after=2)  # role + "Hel", then the engine stalls
    box, conn = await active_box(hub, make_real_box, release, llm=llm)

    await hub.send(conn, "request", request("r1", payload(stream=True), aci=True))
    await llm.paused.wait()
    await hub.wait_for(lambda: len(hub.answer(conn, "r1")) >= 1)
    first = hub.answer(conn, "r1")[0]
    gate.set()
    mtype, done = await hub.wait_ending(conn, "r1")

    assert first[0] == "chunk" and first[1]["index"] == 0
    assert mtype == "done" and "aci_receipt" in done
    assert len([t for t, _ in hub.answer(conn, "r1") if t == "chunk"]) >= 2
    assert text_of(hub.events(conn, "r1")) == "Hello"
    assert box.llm.seen[0]["stream_options"] == {"include_usage": True}


@pytest.mark.frames("request", "cancel", "chunk", "done")
async def test_cancel_stops_the_answer(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    gate = asyncio.Event()
    llm = LLM(gate=gate, gate_after=2)
    box, conn = await active_box(hub, make_real_box, release, llm=llm)

    await hub.send(conn, "request", request("r1"))
    await llm.paused.wait()
    await hub.send(conn, "cancel", {"request_id": "r1"})
    await hub.wait_for(lambda: llm.closed == 1 and box.server.in_flight == 0)
    llm.gate = None
    await hub.send(conn, "request", request("r2"))
    await hub.wait_ending(conn, "r2")

    ending = hub.ending(conn, "r1")
    assert ending is None or ending == ("failed", {"request_id": "r1", "code": "cancelled"})


@pytest.mark.frames("request", "failed")
async def test_request_failures(hub: StrictHub, make_real_box: MakeBox, release: Release) -> None:
    llm = LLM()
    _box, conn = await active_box(hub, make_real_box, release, llm=llm)

    no_salt = {"request_id": "r-bad", "payload": json.dumps({"messages": []})}
    await hub.send(conn, "request", no_salt)
    assert await hub.wait_ending(conn, "r-bad") == (
        "failed",
        {"request_id": "r-bad", "code": "engine_error"},
    )
    llm.status, llm.error_body = 400, "maximum context length is 8192 tokens"
    await hub.send(conn, "request", request("r-long"))
    assert await hub.wait_ending(conn, "r-long") == (
        "failed",
        {"request_id": "r-long", "code": "context_too_long"},
    )


@pytest.mark.frames("request", "failed")
async def test_request_before_a_model_is_loaded_is_overloaded(
    hub: StrictHub, make_real_box: MakeBox
) -> None:
    make_real_box(hub)
    conn = await hub.wait_admitted()
    await hub.send(conn, "request", request("r1"))
    assert await hub.wait_ending(conn, "r1") == (
        "failed",
        {"request_id": "r1", "code": "overloaded"},
    )


# ---- sealed requests ----------------------------------------------------------------------------


def sealed(
    conn: Any, rid: str, *, stream: bool, receipt: dict[str, Any] | None = None
) -> tuple[Opener, dict[str, Any]]:
    """A customer sealing to the box's newest end-to-end key (the last `keys` it sent)."""
    opener = Opener(signing.from_text(conn.of("keys")[-1]["e2e_key"]))
    body = {"model": SERVED, "messages": [{"role": "user", "content": "secret"}], "stream": stream}
    blob, nbytes = opener.seal_blob(body)
    headers = {
        "model": SERVED,
        "max_tokens": 16,
        "body_bytes": nbytes,
        "stream": stream,
        "path": "/v1/chat/completions",
    }
    msg = {
        "request_id": rid,
        "blob": blob,
        "headers": headers,
        "trishool": {"client_nonce": "n-1", "cache_salt": "salt-1"},
    }
    if receipt is not None:
        msg["receipt"] = receipt
    return opener, msg


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.frames("e2e_request", "chunk", "done")
async def test_sealed_request(
    hub: StrictHub, make_real_box: MakeBox, release: Release, stream: bool
) -> None:
    box, conn = await active_box(hub, make_real_box, release)
    opener, msg = sealed(
        conn, "r-e2e", stream=stream, receipt={"receipt_id": RECEIPT_ID, "aci": True}
    )

    await hub.send(conn, "e2e_request", msg)
    mtype, done = await hub.wait_ending(conn, "r-e2e")

    assert mtype == "done", done
    pieces = [json.loads(b["data"]) for t, b in hub.answer(conn, "r-e2e") if t == "chunk"]
    if stream:
        assert opener.open_stream(pieces) == ["Hel", "lo"]
    else:
        [piece] = pieces
        assert opener.open_answer(piece)["choices"][0]["message"]["content"] == "Hello"
    receipt = done["receipt"]
    assert v2_ok(receipt, box.keys.session_pubkey) and receipt["e2ee"] is not None
    assert aci_receipt.signature_ok(done["aci_receipt"], box.keys.session_pubkey)
    assert "secret" not in json.dumps([b for _, b in conn.received])


@pytest.mark.frames("e2e_request", "failed")
async def test_sealed_request_failures(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    _box, conn = await active_box(hub, make_real_box, release)

    _, good = sealed(conn, "r1", stream=False)
    await hub.send(conn, "e2e_request", good)
    assert (await hub.wait_ending(conn, "r1"))[0] == "done"
    await hub.send(conn, "e2e_request", {**good, "request_id": "r-replay"})
    _, broken = sealed(conn, "r-broken", stream=False)
    broken["blob"] = broken["blob"][:-12] + "AAAAAAAAAAA="
    await hub.send(conn, "e2e_request", broken)
    _, lying = sealed(conn, "r-headers", stream=False)
    lying["headers"]["body_bytes"] += 1
    await hub.send(conn, "e2e_request", lying)

    codes = {
        rid: (await hub.wait_ending(conn, rid))[1].get("code")
        for rid in ("r-replay", "r-broken", "r-headers")
    }
    assert codes == {
        "r-replay": "e2e_replay",
        "r-broken": "e2e_open_failed",
        "r-headers": "e2e_header_mismatch",
    }


@pytest.mark.frames("e2e_request", "failed")
async def test_sealed_request_on_a_box_with_ssh_is_refused(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    _box, conn = await active_box(
        hub, make_real_box, release, ssh_ca_pubkeys=["ssh-ed25519 AAAAFAKE"]
    )
    _, msg = sealed(conn, "r1", stream=False)
    await hub.send(conn, "e2e_request", msg)
    assert await hub.wait_ending(conn, "r1") == (
        "failed",
        {"request_id": "r1", "code": "e2e_not_confidential"},
    )


# ---- served aliases: a renamed model's public id in a sealed body ------------------------------


def renamed(conn: Any, rid: str, model: str) -> dict[str, Any]:
    """A sealed request whose body and headers name `model`."""
    _, msg = sealed(conn, rid, stream=False)
    opener = Opener(signing.from_text(conn.of("keys")[-1]["e2e_key"]))
    body = {"model": model, "messages": [{"role": "user", "content": "secret"}], "stream": False}
    msg["blob"], msg["headers"]["body_bytes"] = opener.seal_blob(body)
    msg["headers"]["model"] = model
    return msg


@pytest.mark.frames("hello", "e2e_request", "chunk", "done", "failed")
async def test_a_sealed_body_may_name_the_loads_served_alias(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box = make_real_box(hub)
    conn = await hub.wait_admitted()
    [hello] = conn.of("hello")
    assert hello["declared"]["served_aliases"] == 1
    args = {**release.load_args(conn), "served_aliases": ["public-name"]}
    result = await hub.order_wait(conn, "load_model", args)
    assert result == {**result, "ok": True, "code": "ok"}, result
    await hub.wait_for(lambda: len(conn.of("keys")) >= 1)

    await hub.send(conn, "e2e_request", renamed(conn, "r-new", "public-name"))
    await hub.send(conn, "e2e_request", renamed(conn, "r-old", SERVED))
    await hub.send(conn, "e2e_request", renamed(conn, "r-other", "someone-else"))

    assert (await hub.wait_ending(conn, "r-new"))[0] == "done"
    assert (await hub.wait_ending(conn, "r-old"))[0] == "done"
    assert (await hub.wait_ending(conn, "r-other"))[1].get("code") == "e2e_model_mismatch"
    assert box is not None


@pytest.mark.frames("e2e_request", "failed")
async def test_without_served_aliases_only_the_served_name_is_accepted(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    _box, conn = await active_box(hub, make_real_box, release)

    await hub.send(conn, "e2e_request", renamed(conn, "r-new", "public-name"))

    assert (await hub.wait_ending(conn, "r-new"))[1].get("code") == "e2e_model_mismatch"


# ---- answer time limit: the platform's time_limit_s reaches the answer -------------------------


@pytest.mark.frames("hello", "request", "chunk", "done")
async def test_a_requests_time_limit_reaches_the_answer(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, release)
    limits: list[int | None] = []
    handle = box.runtime.server.handle

    async def recording(req: Any, send: Any) -> None:
        limits.append(req.time_limit_s)
        await handle(req, send)

    box.runtime.server.handle = recording
    [hello] = conn.of("hello")

    await hub.send(conn, "request", {**request("r1"), "time_limit_s": 1800})
    mtype, done = await hub.wait_ending(conn, "r1")

    assert hello["declared"]["time_limit"] == 1
    assert mtype == "done", done
    assert limits == [1800]


# ---- resuming an answer: the platform's resume mark reaches the request -------------------------


@pytest.mark.frames("hello", "request", "chunk", "done")
async def test_a_requests_resume_mark_reaches_the_answer(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, release)
    marks: list[bool] = []
    handle = box.runtime.server.handle

    async def recording(req: Any, send: Any) -> None:
        marks.append(req.resume)
        await handle(req, send)

    box.runtime.server.handle = recording
    [hello] = conn.of("hello")

    await hub.send(conn, "request", {**request("r1"), "resume": True})
    await hub.wait_ending(conn, "r1")
    await hub.send(conn, "request", request("r2"))
    mtype, done = await hub.wait_ending(conn, "r2")

    assert hello["declared"]["resume"] == 1
    assert mtype == "done", done
    assert marks == [True, False]
