import copy
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.protocol import binding
from trishool_miner.protocol.canonical import canonicalize
from trishool_miner.protocol.keys import b64url_encode, public_key_bytes
from trishool_miner.protocol.receipt import (
    AttestationRecord,
    build_receipt,
    session_key_id,
    verify_receipt,
)

KEY = Ed25519PrivateKey.generate()
PUB = public_key_bytes(KEY)
CHALLENGE = bytes(range(32))


def make(**over: Any) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "request_id": "req-1",
        "client_nonce": "nonce",
        "server_id": "srv",
        "worker_id": "w1",
        "attestation_id": "att-1",
        "box_release_id": "box-1",
        "patch_id": "p1",
        "model_release_id": "rel-1",
        "weights_manifest_hash": "ab" * 32,
        "tokens": {"input": 10, "cached_input": 2, "output": 5},
        "times": {"received_at": 1000, "first_token_at": 1100, "finished_at": 1500},
        "outcome": "completed",
        "finish_reason": "stop",
        "toploc_commitment": None,
        "private_key": KEY,
    }
    kw.update(over)
    return build_receipt(**kw)


def record(**over: Any) -> AttestationRecord:
    kw: dict[str, Any] = {
        "attestation_id": "att-1",
        "session_pubkey": PUB,
        "challenge": CHALLENGE,
        "miner_key_id": "mk",
        "hotkey": "5H",
        "server_id": "srv",
        "model_release_id": "rel-1",
        "verdict": "pass",
        "admitted_at": 900,
        "revoked_at": None,
    }
    kw.update(over)
    if "report_data" not in kw:
        kw["report_data"] = binding.report_data(
            kw["challenge"],
            kw["session_pubkey"],
            kw["miner_key_id"],
            kw["hotkey"],
            kw["server_id"],
            kw["model_release_id"],
        )
    return AttestationRecord(**kw)


def resign(r: dict[str, Any]) -> dict[str, Any]:
    r = {k: v for k, v in r.items() if k != "sig"}
    r["sig"] = b64url_encode(KEY.sign(b"trishool-receipt-v1\n" + canonicalize(r)))
    return r


def test_valid() -> None:
    r = make()
    assert verify_receipt(r, PUB).ok
    assert verify_receipt(r, PUB, lambda _id: record(), lambda _r: True).ok
    assert r["session_key_id"] == session_key_id(PUB)
    assert len(r["receipt_id"]) == 32


def test_valid_policy_refused_without_first_token() -> None:
    r = make(
        outcome="policy_refused",
        finish_reason=None,
        tokens={"input": 3, "cached_input": 0, "output": 0},
        times={"received_at": 1000, "first_token_at": None, "finished_at": 1010},
    )
    assert verify_receipt(r, PUB).ok


MUTATIONS: dict[str, Any] = {
    "receipt_id": "other",
    "request_id": "req-2",
    "client_nonce": "other",
    "server_id": "srv2",
    "worker_id": "w2",
    "attestation_id": "att-2",
    "session_key_id": "ed25519:" + "0" * 32,
    "box_release_id": "box-2",
    "patch_id": None,
    "model_release_id": "rel-2",
    "weights_manifest_hash": "cd" * 32,
    "outcome": "interrupted",
    "finish_reason": "length",
    "toploc_commitment": "tl",
}


@pytest.mark.parametrize("field", sorted(MUTATIONS))
def test_any_top_level_change_breaks_signature(field: str) -> None:
    r = make()
    r[field] = MUTATIONS[field]
    assert verify_receipt(r, PUB).failed_step == "signature"


@pytest.mark.parametrize(
    ("group", "field"),
    [
        ("tokens", "input"),
        ("tokens", "cached_input"),
        ("tokens", "output"),
        ("times", "received_at"),
        ("times", "first_token_at"),
        ("times", "finished_at"),
    ],
)
def test_nested_change_breaks_signature(group: str, field: str) -> None:
    r = make()
    r[group][field] += 1
    assert verify_receipt(r, PUB).failed_step == "signature"


def test_covers_every_field() -> None:
    r = make()
    covered = set(MUTATIONS) | {"v", "tokens", "times", "sig"}
    assert covered == set(r)


def test_sig_and_version_and_missing_fields() -> None:
    r = make()
    assert verify_receipt({**r, "v": "trishool-receipt-v2"}, PUB).failed_step == "format"
    assert verify_receipt({**r, "sig": "AAAA"}, PUB).failed_step == "signature"
    no_sig = {k: v for k, v in r.items() if k != "sig"}
    assert verify_receipt(no_sig, PUB).failed_step == "format"
    for k in r:
        assert verify_receipt({x: y for x, y in r.items() if x != k}, PUB).failed_step == "format"
    assert verify_receipt({**r, "extra": 1}, PUB).failed_step == "format"


def test_format_checks() -> None:
    assert verify_receipt(resign({**make(), "client_nonce": "x" * 65}), PUB).failed_step == "format"
    assert verify_receipt(resign({**make(), "client_nonce": "x" * 64}), PUB).ok
    assert verify_receipt(resign({**make(), "outcome": "weird"}), PUB).failed_step == "format"
    assert verify_receipt(resign({**make(), "finish_reason": None}), PUB).failed_step == "format"
    bad_tokens = {"input": 1, "cached_input": 0, "output": "5"}
    assert verify_receipt(resign({**make(), "tokens": bad_tokens}), PUB).failed_step == "format"
    assert verify_receipt(resign({**make(), "tokens": {"input": 1}}), PUB).failed_step == "format"


def test_wrong_key() -> None:
    other = public_key_bytes(Ed25519PrivateKey.generate())
    assert verify_receipt(make(), other).failed_step == "signature"


def test_policy_refused_with_output_fails_sanity() -> None:
    r = make(
        outcome="policy_refused",
        finish_reason=None,
        tokens={"input": 3, "cached_input": 0, "output": 1},
        times={"received_at": 1000, "first_token_at": None, "finished_at": 1010},
    )
    assert verify_receipt(r, PUB).failed_step == "sanity"


def test_sanity_other_cases() -> None:
    t = {"received_at": 1000, "first_token_at": 900, "finished_at": 1500}
    assert verify_receipt(make(times=t), PUB).failed_step == "sanity"
    t = {"received_at": 1000, "first_token_at": 1600, "finished_at": 1500}
    assert verify_receipt(make(times=t), PUB).failed_step == "sanity"
    tok = {"input": -1, "cached_input": 0, "output": 1}
    assert verify_receipt(make(tokens=tok), PUB).failed_step == "sanity"


def test_attestation_failures() -> None:
    r = make()

    def check(rec: AttestationRecord | None) -> str | None:
        return verify_receipt(r, PUB, lambda _id: rec).failed_step

    assert check(None) == "attestation"
    assert check(record(revoked_at=1499)) == "attestation"
    assert check(record(revoked_at=1500)) is None
    assert check(record(revoked_at=2000)) is None
    other = public_key_bytes(Ed25519PrivateKey.generate())
    assert check(record(session_pubkey=other)) == "attestation"
    assert check(record(report_data=bytes(32))) == "attestation"
    assert check(record(hotkey="tampered", report_data=record().report_data)) == "attestation"
    assert check(record(verdict="fail")) == "attestation"
    assert check(record(admitted_at=1001)) == "attestation"
    assert check(record(admitted_at=1000)) is None


def test_attestation_lookup_receives_id() -> None:
    seen: list[str] = []

    def lookup(i: str) -> AttestationRecord | None:
        seen.append(i)
        return record()

    assert verify_receipt(make(), PUB, lookup).ok
    assert seen == ["att-1"]


def test_release_check() -> None:
    r = make()
    assert verify_receipt(r, PUB, release_check=lambda _r: False).failed_step == "release"
    seen = copy.deepcopy(r)
    assert verify_receipt(seen, PUB, release_check=lambda x: x["model_release_id"] == "rel-1").ok


def test_step_order() -> None:
    bad = make(
        outcome="policy_refused",
        finish_reason=None,
        tokens={"input": 3, "cached_input": 0, "output": 1},
        times={"received_at": 1000, "first_token_at": None, "finished_at": 1010},
    )
    res = verify_receipt(bad, PUB, lambda _i: None, lambda _r: False)
    assert res.failed_step == "attestation"
    res = verify_receipt(bad, PUB, lambda _i: record(), lambda _r: False)
    assert res.failed_step == "release"
