"""ACI-format receipts (Phala spec/aci.md section 7): the shared vector verifies here, the
signature is hex Ed25519 over JCS without `signature` by the keyset's receipt key, any change
breaks it, and only hashes the box made itself go under the spec's event names."""

import copy
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.protocol import keyset, signing
from trishool_miner.protocol.aci_receipt import build_aci_receipt, receipt_sha256, signature_ok
from trishool_miner.protocol.messages import canonical_json

VECTOR = json.loads((Path(__file__).parents[2] / "vectors" / "aci_receipt.json").read_text())
KEY = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
PUBLIC = signing.public_key_bytes(KEY)
V2 = VECTOR["v2_receipt"]


def receipt(**changes):
    values = {
        "v2": V2,
        "chat_id": "chatcmpl-" + "0" * 32,
        "model": "m",
        "keyset_digest": "sha256:" + "11" * 32,
        "served_at_s": 1_765_000_000,
        "received_sha256": "ef" * 32,
        "gateway_req_sha256": "ab" * 32,
        "answer_sha256": "cd" * 32,
        "server_id": "s-1",
        "attestation_id": "7d" * 32,
        "private_key": KEY,
    } | changes
    return build_aci_receipt(**values)


def test_the_shared_vector_is_what_the_builder_makes() -> None:
    assert receipt() == VECTOR["aci_receipt"]


def test_the_vector_verifies() -> None:
    assert signature_ok(VECTOR["aci_receipt"], bytes.fromhex(VECTOR["session_public_hex"]))


def test_the_signature_is_lowercase_hex_over_jcs_without_signature() -> None:
    signed = receipt()
    unsigned = {key: value for key, value in signed.items() if key != "signature"}

    KEY.public_key().verify(bytes.fromhex(signed["signature"]), canonical_json(unsigned))

    assert signed["signature"] == signed["signature"].lower() and len(signed["signature"]) == 128


def test_the_key_id_is_the_keysets_receipt_signing_key() -> None:
    card = keyset.aci_card({"replica": "r", "release": "b"}, 1, PUBLIC, "AA", "BB")

    assert receipt()["key_id"] == card["receipt_signing_keys"][0]["key_id"]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("served_at",), 1_765_000_001),
        (("workload_keyset_digest",), "sha256:" + "22" * 32),
        (("event_log", 0, "body_hash"), "sha256:" + "00" * 32),
        (("api_version",), "aci/2"),
    ],
)
def test_any_change_after_signing_breaks_the_signature(path, value) -> None:
    changed = copy.deepcopy(receipt())
    target = changed
    for step in path[:-1]:
        target = target[step]
    target[path[-1]] = value

    assert not signature_ok(changed, PUBLIC)


def test_another_key_does_not_verify() -> None:
    other = signing.public_key_bytes(Ed25519PrivateKey.from_private_bytes(bytes(32)))

    assert not signature_ok(receipt(), other)


def test_it_reuses_the_v2_receipts_id_endpoint_and_method_and_hashes_it() -> None:
    signed = receipt()
    link = [event for event in signed["event_log"] if event["type"] == "trishool.receipt_v2"]

    assert (signed["receipt_id"], signed["endpoint"], signed["method"]) == (
        V2["receipt_id"],
        V2["endpoint"],
        V2["method"],
    )
    assert link == [
        {
            "type": "trishool.receipt_v2",
            "receipt_id": V2["receipt_id"],
            "receipt_sha256": receipt_sha256(V2),
        }
    ]


def test_request_received_comes_first_and_response_returned_is_never_claimed() -> None:
    types = [event["type"] for event in receipt()["event_log"]]

    assert types[0] == "request.received"
    assert "response.returned" not in types and "request.forwarded" not in types


def test_the_gateway_hash_is_labelled_and_left_out_when_absent_or_malformed() -> None:
    def gateway_events(signed):
        return [e for e in signed["event_log"] if e["type"] == "trishool.gateway_request"]

    assert gateway_events(receipt()) == [
        {
            "type": "trishool.gateway_request",
            "body_hash": "sha256:" + "ab" * 32,
            "asserted_by": "gateway",
        }
    ]
    assert gateway_events(receipt(gateway_req_sha256=None)) == []
    assert gateway_events(receipt(gateway_req_sha256="xyz")) == []


def test_unknown_values_are_null_not_made_up() -> None:
    signed = receipt(chat_id=None, model=None)

    assert signed["chat_id"] is None and signed["model"] is None
