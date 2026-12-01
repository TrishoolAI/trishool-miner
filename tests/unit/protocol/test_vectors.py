"""Checks our protocol code against `tests/vectors/box_protocol_v1.json`, the vectors the
platform side implements against. Ed25519 is deterministic, so every signature must match
byte for byte."""

import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.protocol import binding, canonical, envelope, keys, receipt
from trishool_miner.protocol.messages import parse_body

VECTORS: dict[str, Any] = json.loads(
    (Path(__file__).resolve().parents[2] / "vectors" / "box_protocol_v1.json").read_text()
)


def _verifier(
    signer: str, allowed: set[str], *, expected_conn: str | None = None, last_seq: int = 0
) -> envelope.EnvelopeVerifier:
    public_key = keys.load_public_key_b64(VECTORS["keys"][signer]["public_key"])
    verifier = envelope.EnvelopeVerifier(public_key, allowed, expected_conn=expected_conn)
    verifier.last_seq = last_seq
    return verifier


@pytest.mark.parametrize("case", VECTORS["canonical_json"], ids=lambda case: case["name"])
def test_canonical_json_matches_vector(case: dict[str, Any]) -> None:
    assert canonical.canonicalize(case["input"]).decode() == case["canonical"]


@pytest.mark.parametrize("case", VECTORS["valid_envelopes"], ids=lambda case: case["name"])
def test_valid_envelope_verifies_and_has_exact_bytes(case: dict[str, Any]) -> None:
    signed = case["envelope"]
    unsigned = {name: value for name, value in signed.items() if name != "sig"}

    assert canonical.canonicalize(unsigned).decode() == case["canonical"]
    assert envelope._signing_input(unsigned).hex() == case["signing_input_hex"]
    accepted = _verifier(case["signer"], {signed["type"]}, expected_conn=VECTORS["conn"]).verify(
        json.dumps(signed)
    )
    assert accepted.type == signed["type"]
    parse_body(accepted.type, accepted.body)


@pytest.mark.parametrize("case", VECTORS["valid_envelopes"], ids=lambda case: case["name"])
def test_signing_reproduces_vector_signature(case: dict[str, Any]) -> None:
    signed = case["envelope"]
    private_key = keys.load_private_key(
        __import__("hashlib")
        .sha256(f"trishool line protocol v1 test {case['signer']}".encode())
        .digest()
    )

    resigned = envelope.sign_envelope(
        signed["type"],
        signed["seq"],
        signed["body"],
        private_key,
        ts=signed["ts"],
        conn=signed["conn"],
    )

    assert resigned == signed


@pytest.mark.parametrize("case", VECTORS["invalid_envelopes"], ids=lambda case: case["name"])
def test_invalid_envelope_is_refused_with_reason(case: dict[str, Any]) -> None:
    verifier = _verifier(
        case["signer"],
        {"heartbeat"},
        expected_conn=case.get("expected_conn"),
        last_seq=case.get("last_seq", 0),
    )

    with pytest.raises(envelope.EnvelopeRejectedError) as refused:
        verifier.verify(json.dumps(case["envelope"]))

    assert refused.value.reason == case["reason"]


@pytest.mark.parametrize("case", VECTORS["report_data"], ids=lambda case: case["name"])
def test_report_data_binding_matches_vector(case: dict[str, Any]) -> None:
    digest = binding.report_data(
        bytes.fromhex(case["challenge_hex"]),
        bytes.fromhex(case["session_pubkey_hex"]),
        case["miner_key_id"],
        case["hotkey"],
        case["server_id"],
        case["model_release_id"],
    )

    assert digest.hex() == case["report_data_hex"]
    assert binding.tdx_report_data(digest).hex() == case["tdx_report_data_hex"]
    assert binding.gpu_nonce_hex(digest) == case["gpu_nonce_hex"]


def test_receipt_vector_verifies_and_has_exact_bytes() -> None:
    case = VECTORS["receipt"]
    signed = case["receipt"]
    unsigned = {name: value for name, value in signed.items() if name != "sig"}
    session_public_key = keys.b64url_decode(VECTORS["keys"][case["signer"]]["public_key"])

    assert canonical.canonicalize(unsigned).decode() == case["canonical_without_sig"]
    assert receipt._signing_input(signed).hex() == case["signing_input_hex"]
    assert receipt.session_key_id(session_public_key) == case["session_key_id"]
    assert receipt.verify_receipt(signed, session_public_key).ok


def test_receipt_vector_with_changed_token_count_is_refused() -> None:
    case = VECTORS["receipt"]
    tampered = json.loads(json.dumps(case["receipt"]))
    tampered["tokens"]["output"] += 1
    session_public_key = keys.b64url_decode(VECTORS["keys"][case["signer"]]["public_key"])

    result = receipt.verify_receipt(tampered, session_public_key)

    assert (result.ok, result.failed_step) == (False, "signature")
