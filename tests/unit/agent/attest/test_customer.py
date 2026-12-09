"""Customer attest: a bad nonce never reaches dstack, and proofs run one at a time. A
operator-attested box signs the same statement with its box key instead of asking dstack."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from trishool_miner.agent.attest.box_key import BoxKey
from trishool_miner.agent.attest.customer import CustomerAttestor, operator_attested_result
from trishool_miner.agent.attest.fake import FakeDstack
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import keyset, messages, signing

from ..line.fakeplat import FakePlatform
from .conftest import OPERATOR_VECTORS

NONCE = "ab" * 32
OTHER = "cd" * 32


class _Gate(FakeDstack):
    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()
        self.entered = asyncio.Event()
        self.bodies = 0

    async def attest_body(self, report_data64: bytes) -> str:
        self.bodies += 1
        self.attest_calls.append(report_data64)
        if self.bodies == 1:
            self.entered.set()
            await self.release.wait()
        return '{"quote":"aa"}'

    async def info_body(self) -> str:
        return "{}"


def attestor(dstack: FakeDstack, now: int = 1_700_000_000_000, **timing: float) -> CustomerAttestor:
    keys = BoxKeys.generate(now)
    return CustomerAttestor(
        dstack,
        keys,
        lambda: now,
        lambda: {"replica": "srv-1", "release": "box-1"},
        **timing,
    )


async def test_bad_and_zero_nonces_do_not_call_dstack() -> None:
    dstack = _Gate()
    box = attestor(dstack)
    for bad in ("", "ab" * 31, "ab" * 33, "AB" * 32, "g" * 64, "0" * 64):
        assert await box.run(bad) == {"error": "bad_nonce"}
    assert dstack.bodies == 0


async def test_the_second_attest_waits_for_the_first() -> None:
    dstack = _Gate()
    box = attestor(dstack)
    first = asyncio.create_task(box.run(NONCE))
    await dstack.entered.wait()
    second = asyncio.create_task(box.run(OTHER))
    await asyncio.sleep(0.05)
    assert dstack.bodies == 1 and not second.done()
    dstack.release.set()
    results = await asyncio.gather(first, second)
    assert dstack.bodies == 2
    assert all("keyset_digest" in item for item in results)
    assert all(item["gpu"] == "" for item in results)  # no AttestGpu: boot record instead


async def test_a_fifth_while_four_are_waiting_is_busy() -> None:
    dstack = _Gate()
    box = attestor(dstack)
    running = asyncio.create_task(box.run(NONCE))
    await dstack.entered.wait()
    waiting = [asyncio.create_task(box.run(f"{i:064x}")) for i in range(1, 5)]
    for _ in range(50):
        if box._waiting == 4:
            break
        await asyncio.sleep(0.01)
    assert box._waiting == 4
    fifth = await box.run("f" * 64)
    assert fifth == {"error": "busy"}
    assert dstack.bodies == 1
    dstack.release.set()
    await running
    await asyncio.gather(*waiting)
    assert dstack.bodies == 5


class _SlowAfterJoin(FakeDstack):
    """The joining Attest returns at once. A later one waits, so heartbeats can pass it."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()
        self.entered = asyncio.Event()
        self._n = 0

    async def attest_body(self, report_data64: bytes) -> str:
        self._n += 1
        if self._n == 1:
            return await super().attest_body(report_data64)
        self.attest_calls.append(report_data64)
        self.entered.set()
        await self.release.wait()
        return '{"quote":"bb","event_log":"[]"}'


async def test_heartbeats_pass_a_proof_on_the_encrypted_line(
    make_box: Callable[..., object],
) -> None:
    plat = FakePlatform(encrypted=True, heartbeat_s=1)
    await plat.start()
    dstack = _SlowAfterJoin()
    try:
        make_box(plat, dstack=dstack)
        conn = await plat.wait_admitted()
        beats = len(conn.of("heartbeat"))
        await plat.send(conn, "attest", {"nonce": NONCE})
        await dstack.entered.wait()
        await plat.send(conn, "attest", {"nonce": "0" * 64})
        await plat.wait_for(
            lambda: any(body.get("error") == "bad_nonce" for body in conn.of("attest_result"))
        )
        await plat.wait_for(lambda: len(conn.of("heartbeat")) > beats)
        assert dstack._n == 2  # join, then the one proof still inside dstack
        assert conn.rejected == []
        dstack.release.set()
        await plat.wait_for(
            lambda: any("keyset_digest" in body for body in conn.of("attest_result"))
        )
    finally:
        await plat.stop()


async def test_the_answer_carries_the_card_its_digest_names() -> None:
    """The customer gets the card's exact bytes, so it can check them against keyset_digest
    and read the box's e2e_key and receipt_key from a proven card."""
    import hashlib
    import json

    from trishool_miner.protocol import messages

    result = await attestor(FakeDstack()).run(NONCE)

    card = result["card"]
    assert result["keyset_digest"] == "sha256:" + hashlib.sha256(card.encode()).hexdigest()
    parsed = json.loads(card)
    assert set(parsed) >= {"e2e_key", "receipt_key", "not_after", "subject"}
    messages.check_body("attest_result", result)


async def test_the_card_is_phala_acis_workload_keyset() -> None:
    """spec/aci.md section 3.1: not_after in Unix seconds, the receipt-signing key (the session
    key, which signs receipts) and the ML-KEM-768 key under Phala's names; the first card's
    e2e_key and receipt_key stay for older readers."""
    import hashlib
    import json

    keys = BoxKeys.generate()
    attest = CustomerAttestor(
        FakeDstack(), keys, lambda: 1_700_000_000_000, lambda: {"replica": "x", "release": "r"}
    )
    parsed = json.loads((await attest.run(NONCE))["card"])

    assert parsed["not_after"] == 1_700_000_000 + 24 * 3600
    [signing] = parsed["receipt_signing_keys"]
    assert signing == {
        "key_id": "ed25519:" + hashlib.sha256(keys.session_pubkey).hexdigest()[:32],
        "algo": "ed25519",
        "public_key": keys.session_pubkey.hex(),
    }
    [e2ee] = parsed["e2ee_public_keys"]
    assert e2ee["algo"] == "mlkem768" and e2ee["public_key"] == keys.e2e_key == parsed["e2e_key"]
    assert e2ee["key_id"].startswith("mlkem768:") and len(e2ee["key_id"]) == 9 + 32
    assert parsed["tls_public_keys"] == [] and parsed["receipt_key"] == keys.receipt_key


# Every attest is answered in time: a stuck dstack never leaves the hub waiting in silence.


async def test_a_stuck_proof_is_answered_timeout_within_its_budget() -> None:
    dstack = _Gate()
    box = attestor(dstack, budget_s=0.05)

    result = await asyncio.wait_for(box.run(NONCE), 2)

    assert result == {"error": "timeout"}


async def test_attests_queued_behind_a_stuck_proof_fail_fast_when_it_times_out() -> None:
    dstack = _Gate()
    box = attestor(dstack, budget_s=0.2, stall_s=60)
    stuck = asyncio.create_task(box.run(NONCE))
    await dstack.entered.wait()
    queued = asyncio.create_task(box.run(OTHER))

    results = await asyncio.wait_for(asyncio.gather(stuck, queued), 2)

    assert results == [{"error": "timeout"}, {"error": "timeout"}]
    assert dstack.bodies == 1  # the queued one never called dstack


async def test_after_a_stall_new_attests_fail_at_once_then_run_again() -> None:
    dstack = _Gate()
    now = [0.0]
    box = attestor(dstack, budget_s=0.05, stall_s=30, monotonic=lambda: now[0])
    first = asyncio.create_task(box.run(NONCE))
    await dstack.entered.wait()
    now[0] = 0.06
    assert await first == {"error": "timeout"}

    assert await box.run(OTHER) == {"error": "timeout"}
    assert dstack.bodies == 1

    now[0] = 31.0
    dstack.release.set()
    assert "keyset_digest" in await box.run(OTHER)


async def test_the_budget_is_under_the_hubs_15_second_customer_cap() -> None:
    from trishool_miner.agent.attest import customer

    assert customer.PROOF_BUDGET_S < 15 and customer.QUEUE_WAIT_S < customer.PROOF_BUDGET_S


async def test_a_queued_attest_is_answered_busy_when_the_proof_ahead_is_slow() -> None:
    dstack = _Gate()
    box = attestor(dstack, budget_s=5, queue_wait_s=0.05)
    slow = asyncio.create_task(box.run(NONCE))
    await dstack.entered.wait()

    queued = await asyncio.wait_for(box.run(OTHER), 2)
    dstack.release.set()

    assert queued == {"error": "busy"}
    assert "keyset_digest" in await slow  # the slow proof still finishes for its caller


async def test_each_answer_is_logged_with_its_code_and_time_never_the_nonce(caplog) -> None:
    import logging

    caplog.set_level(logging.INFO, logger="trishool_miner.agent.attest")
    dstack = _Gate()
    dstack.release.set()
    box = attestor(dstack)

    await box.run(NONCE)
    await box.run("ab")

    answered = [r for r in caplog.records if r.getMessage() == "attest_answered"]
    assert [r.trishool_fields["code"] for r in answered] == ["ok", "bad_nonce"]
    assert all(isinstance(r.trishool_fields["duration_ms"], int) for r in answered)
    assert NONCE not in caplog.text


class _Slow(FakeDstack):
    """Every quote takes `seconds`, as dstack's one-quote-at-a-time lock makes it under load."""

    def __init__(self, seconds: float) -> None:
        super().__init__()
        self.seconds = seconds

    async def attest_body(self, report_data64: bytes) -> str:
        await asyncio.sleep(self.seconds)
        return '{"quote":"aa"}'

    async def info_body(self) -> str:
        return "{}"


async def test_a_burst_of_attests_never_waits_past_the_budget() -> None:
    """Night9: attests arriving faster than proofs finish must not pile up past the hub's cap;
    every one is answered (a proof, busy or timeout) within the budget."""
    box = attestor(_Slow(0.1), budget_s=0.4, queue_wait_s=0.15)
    loop = asyncio.get_running_loop()

    async def timed(nonce: str) -> tuple[dict, float]:
        started = loop.time()
        result = await box.run(nonce)
        return result, loop.time() - started

    answers = await asyncio.gather(*(timed(f"{i:02x}" * 32) for i in range(1, 9)))

    assert all(elapsed < 0.45 for _, elapsed in answers)
    codes = [result.get("error", "ok") for result, _ in answers]
    assert set(codes) <= {"ok", "busy", "timeout"} and "ok" in codes and "busy" in codes


# ---- operator-attested box (TRISHOOL_TEE_MODE=operator) -----------------------------------


def operator_attestor() -> CustomerAttestor:
    now = 1_700_000_000_000
    box_key = BoxKey.from_seed(bytes.fromhex(OPERATOR_VECTORS["box_private_seed_hex"]))
    return CustomerAttestor(
        None,
        BoxKeys.generate(now),
        lambda: now,
        lambda: {"replica": "srv-1", "release": "box-1"},
        box_key=box_key,
    )


async def test_a_operator_attested_box_refuses_a_bad_nonce_too() -> None:
    assert await operator_attestor().run("0" * 64) == {"error": "bad_nonce"}


def test_the_operator_attested_signature_matches_the_shared_vector() -> None:
    vector = OPERATOR_VECTORS["customer_attest"]
    box_key = BoxKey.from_seed(bytes.fromhex(OPERATOR_VECTORS["box_private_seed_hex"]))
    statement = keyset.statement_bytes(vector["keyset_digest"], vector["nonce"])

    result = operator_attested_result(box_key, statement, vector["keyset_digest"], b"{}")

    assert statement.hex() == vector["statement_hex"]
    assert result["operator_attested"] == {
        "format": vector["format"],
        "box_key": vector["box_key"],
        "sig": vector["sig"],
    }


async def test_a_operator_attested_box_signs_the_aci_statement_and_sends_no_quote() -> None:
    box = operator_attestor()

    result = await box.run(NONCE)

    statement = keyset.statement_bytes(result["keyset_digest"], NONCE)
    proof = result.pop("operator_attested")
    signing.verify_bytes(proof["box_key"], statement, proof["sig"])
    assert result == {
        "attestation": "",
        "info": "",
        "gpu": "",
        "keyset_digest": keyset.fingerprint(box.card()),
        "card": box.card().decode(),
    }
    messages.check_body("attest_result", result | {"operator_attested": proof})
