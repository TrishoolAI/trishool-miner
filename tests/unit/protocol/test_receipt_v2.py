"""Receipt v2: the shared vector (signed by the platform's Go code) verifies here; a box's own
v2 receipt carries the platform's context, its hashes and, for a sealed request, its proof; any
change after signing breaks the signature; the answer hash joins text and tool calls."""

import copy
import hashlib
import json
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.protocol import signing
from trishool_miner.protocol.receipt_v2 import (
    AnswerHash,
    answer_sha256,
    build_receipt_v2,
    sealed_proof,
    signature_ok,
)

VECTOR = json.loads((Path(__file__).parents[2] / "vectors" / "receipt_v2.json").read_text())
KEY = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
PUBLIC = signing.public_key_bytes(KEY)
CONTEXT = {
    "receipt_id": "rcpt-06H4RJS6RT593FK4QV8XV6TBB4",
    "request_id": "chatcmpl-" + "0" * 32,
    "endpoint": "/v1/chat/completions",
    "req_sha256": "ab" * 32,
}


def receipt(**changes):
    values = {
        "context": CONTEXT,
        "request_id": "r-1",
        "server_id": "s-1",
        "attestation_id": "7d" * 32,
        "box_release_id": "r42",
        "model": "m",
        "model_release_id": "rel-1",
        "weights_manifest_hash": "cd" * 32,
        "tokens": (12, 0, 3),
        "times": {"received_at": 1, "first_token_at": 2, "finished_at": 3},
        "outcome": "completed",
        "finish_reason": "stop",
        "req_sha256": "ef" * 32,
        "resp_sha256": answer_sha256("Hello"),
        "e2ee": None,
        "tee": "dstack-gcp-tdx+nvidia-cc",
        "keyset_digest": None,
        "private_key": KEY,
    } | changes
    return build_receipt_v2(**values)


def test_the_shared_vector_signed_by_the_platform_verifies_here() -> None:
    session = signing.from_text(VECTOR["session_key"])

    for signed in VECTOR["receipts"]:
        assert signature_ok(signed, session)
    assert answer_sha256(VECTOR["answer_text"]) == VECTOR["answer_resp_sha256"]


def test_a_plain_receipt_carries_the_platforms_context_and_hashes() -> None:
    signed = receipt()

    assert signature_ok(signed, PUBLIC)
    assert (signed["v"], signed["kind"], signed["receipt_id"]) == (
        2,
        "trishool-receipt",
        CONTEXT["receipt_id"],
    )
    assert signed["request_id"] == CONTEXT["request_id"]
    assert signed["req_sha256"] == CONTEXT["req_sha256"]
    assert signed["weights_manifest_hash"] == "sha256:" + "cd" * 32
    assert signed["served"] == {
        "zdr": True,
        "tee": "dstack-gcp-tdx+nvidia-cc",
        "trust": "hardware",
        "sealed": False,
    }
    assert signed["session_id"] == "sha256:" + "7d" * 32
    assert signed["e2ee"] is None and signed["caller"] is None
    assert len(signed) == 26


def test_a_sealed_receipt_hashes_what_the_box_opened_and_proves_the_seal() -> None:
    blob = bytes(1200)
    proof = sealed_proof(
        blob=blob, ct=blob[:1088], response_pk=b"k" * 1184, e2e_public_key=b"e" * 1184
    )

    signed = receipt(e2ee=proof)

    assert (
        signed["req_sha256"] == "ef" * 32
    )  # the box's own hash of the plaintext, not the context's
    assert signed["served"]["sealed"] is True
    assert signed["e2ee"]["request_blob_sha256"] == hashlib.sha256(blob).hexdigest()
    assert (
        signed["e2ee"]["e2ee_key_id"] == "mlkem768:" + hashlib.sha256(b"e" * 1184).hexdigest()[:32]
    )
    assert signature_ok(signed, PUBLIC)


def test_a_caller_signature_is_copied_from_the_context() -> None:
    caller = {
        "key": "a" * 64,
        "time": "1",
        "nonce": "b" * 32,
        "auth_sha256": "c" * 64,
        "sig": "d" * 128,
    }

    assert receipt(context=CONTEXT | {"caller": caller})["caller"] == caller


def test_any_change_after_signing_breaks_the_signature() -> None:
    for change in (
        lambda r: r["usage"].update(completion_tokens=1),
        lambda r: r.update(resp_sha256="00" * 32),
        lambda r: r["served"].update(sealed=True),
    ):
        signed = copy.deepcopy(receipt())
        change(signed)
        assert not signature_ok(signed, PUBLIC)


def test_the_answer_hash_joins_text_and_tool_calls_however_the_stream_was_cut() -> None:
    answer = AnswerHash()
    for event in (
        {"choices": [{"index": 0, "delta": {"content": "Hel"}}]},
        {"choices": [{"index": 0, "delta": {"content": "lo"}}]},
        {"choices": [{"index": 1, "delta": {"content": "other choice"}}]},
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "get", "arguments": '{"a"'},
                            }
                        ]
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ":1}"}}]},
                }
            ]
        },
        {"choices": [], "usage": {"prompt_tokens": 1}},
    ):
        answer.add(event)

    whole = answer_sha256(
        "Hello",
        [
            {
                "index": 0,
                "id": "c1",
                "type": "function",
                "function": {"name": "get", "arguments": '{"a":1}'},
            }
        ],
    )
    assert answer.hexdigest() == whole


def test_the_cache_block_follows_the_engine_salt() -> None:
    from trishool_miner.protocol.receipt_v2 import cache_block

    assert cache_block("salt", "account") == {"salted": True, "scope": "account"}
    assert cache_block("salt", "account_and_customer") == {
        "salted": True,
        "scope": "account_and_customer",
    }
    assert cache_block("", "account") == {"salted": False, "scope": "none"}
    assert cache_block(None, "account_and_customer") == {"salted": False, "scope": "none"}
    for bad in ("none", "global"):
        try:
            cache_block("salt", bad)
        except ValueError:
            continue
        raise AssertionError(f"scope {bad} with a salt was accepted")


def test_a_hugging_face_release_signs_its_weights_root() -> None:
    signed = receipt(weights_root="ab" * 32)

    assert signed["weights_root"] == "ab" * 32
    assert signature_ok(signed, PUBLIC)
    assert not signature_ok({**signed, "weights_root": "cd" * 32}, PUBLIC)


def test_a_wenc_release_has_no_weights_root() -> None:
    assert "weights_root" not in receipt()


def test_a_operator_attested_receipt_says_no_tee_and_operator_attested_trust() -> None:
    signed = receipt(tee="none", trust="operator_attested")

    assert signature_ok(signed, PUBLIC)
    assert signed["served"] == {
        "zdr": True,
        "tee": "none",
        "trust": "operator_attested",
        "sealed": False,
    }


def test_the_shared_format_cases_are_signed_by_the_vector_session_key() -> None:
    """PL-102: the format cases the hub judges (a one-token answer with its first token, and one
    without) are the platform's signed bytes, unchanged in this copy."""
    session = signing.from_text(VECTOR["session_key"])

    for case in VECTOR["format_cases"]:
        assert signature_ok(case["receipt"], session)
