"""The box side of the protocol against the shared test vectors. The platform checks its
side against the same file, so the two stay compatible without sharing code."""

import base64
import hashlib
import json

import pytest
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from tests.unit.box_state_overlay import bad_order_args, box_state, overlaid, raw_vectors
from trishool_miner.agent.serve.covered import locate_cut, rebuild
from trishool_miner.agent.serve.policy import BadRequestError, parse_request
from trishool_miner.agent.weights import keywrap, manifest
from trishool_miner.protocol import (
    binding,
    keyset,
    linecrypt,
    messages,
    objects,
    orders,
    receipt,
    signing,
)
from trishool_miner.protocol.errors import ProtocolError

VECTORS = overlaid(raw_vectors())
VALID = {vector["name"]: vector for vector in VECTORS["valid"]}


def vector_key(name: str) -> signing.Ed25519PrivateKey:
    seed = VECTORS["test_key_seed_text"].format(name=name).encode()
    return signing.private_key_from_bytes(hashlib.sha256(seed).digest())


def test_test_keys_match_their_published_public_keys() -> None:
    for name, public_key in VECTORS["public_keys"].items():
        assert signing.public_key_text(vector_key(name)) == public_key


@pytest.mark.parametrize("vector", VECTORS["valid"], ids=lambda vector: vector["name"])
def test_every_valid_frame_parses_and_verifies(vector: dict) -> None:
    parsed = messages.parse(vector["frame"], sender=vector["sender"])

    signing.verify(VECTORS["public_keys"][vector["signed_by"]], parsed.raw)
    assert messages.canonical(parsed.raw).decode() == vector["canonical"]


@pytest.mark.parametrize(
    "vector",
    [vector for vector in VECTORS["valid"] if vector["sender"] == "box"],
    ids=lambda vector: vector["name"],
)
def test_the_box_signs_its_messages_byte_for_byte_as_the_vectors(vector: dict) -> None:
    message = json.loads(vector["frame"])
    unsigned = {key: value for key, value in message.items() if key != "sig"}

    signed = signing.sign(vector_key(vector["signed_by"]), unsigned)

    assert signed["sig"] == message["sig"]


@pytest.mark.parametrize(
    "vector",
    [vector for vector in VECTORS["invalid"] if vector not in bad_order_args()],
    ids=lambda vector: vector["name"],
)
def test_every_invalid_frame_is_refused_with_its_code(vector: dict) -> None:
    with pytest.raises(ProtocolError) as refused:
        parsed = messages.parse(vector["frame"], sender=vector["sender"])
        signing.verify(VECTORS["public_keys"][vector["signed_by"]], parsed.raw)

    assert refused.value.code == vector["code"]


# SHA-256 of the canonical JSON of the cases the backend tested the draft against.
DRAFT_DIGESTS = {
    "valid": (13, "573567ea89ac5d1c6231d2c9ed65d7adcbf54929da961c2fd9d0581d54b38c37"),
    "invalid": (9, "2da257f2499560d973c70d469bce1aa50057113a4c0cf04f6b401f4dfd48d56c"),
}
DRAFT_PUBLIC_KEYS_DIGEST = "4c5480bec0e0c76c4646a20c66b29f9cc3e1e7427abd6300f98976bd08835912"


@pytest.mark.parametrize("kind", ["valid", "invalid"])
def test_the_original_draft_cases_are_still_first_in_the_file_and_unchanged(kind: str) -> None:
    count, digest = DRAFT_DIGESTS[kind]

    original = VECTORS[kind][:count]

    assert hashlib.sha256(messages.canonical_json(original)).hexdigest() == digest


def test_the_draft_test_keys_are_unchanged() -> None:
    digest = hashlib.sha256(messages.canonical_json(VECTORS["public_keys"])).hexdigest()

    assert digest == DRAFT_PUBLIC_KEYS_DIGEST


@pytest.mark.parametrize("case", VECTORS["report_data"], ids=lambda case: case["name"])
def test_report_data_binding_matches_the_vector(case: dict) -> None:
    digest = binding.report_data(
        case["nonce"], signing.from_text(case["session_key"]), case["model_release_id"]
    )

    assert digest.hex() == case["report_data"]
    assert binding.tdx_report_data(digest).hex() == case["tdx_report_data"]
    assert binding.gpu_nonce_hex(digest) == case["gpu_nonce"]


@pytest.mark.parametrize("case", VECTORS["report_data_binding2"], ids=lambda case: case["name"])
def test_binding_2_matches_the_vector(case: dict) -> None:
    """One request, bound three ways: binding 1, binding 2 with the compose's own engine, and
    binding 2 after a swap."""
    engine = case["engine"] and binding.Engine(**case["engine"])

    digest = binding.report_data(
        case["nonce"], signing.from_text(case["session_key"]), case["model_release_id"], engine
    )

    assert digest.hex() == case["report_data"]
    assert binding.tdx_report_data(digest).hex() == case["tdx_report_data"]
    assert binding.gpu_nonce_hex(digest) == case["gpu_nonce"]


def test_receipt_vector_is_signed_and_verifies() -> None:
    case = VECTORS["receipt"]
    unsigned = {key: value for key, value in case["receipt"].items() if key != "sig"}
    session_key = signing.from_text(VECTORS["public_keys"][case["signed_by"]])

    assert messages.canonical_json(unsigned).decode() == case["canonical"]
    assert (receipt.SIG_PREFIX + messages.canonical_json(unsigned)).hex() == case[
        "signing_input_hex"
    ]
    assert receipt.verify_receipt(case["receipt"], session_key).ok


def test_the_box_builds_the_receipt_vector_byte_for_byte() -> None:
    case = VECTORS["receipt"]["receipt"]

    built = receipt.build_receipt(
        request_id=case["request_id"],
        client_nonce=case["client_nonce"],
        server_id=case["server_id"],
        worker_id=case["worker_id"],
        attestation_id=case["attestation_id"],
        box_release_id=case["box_release_id"],
        patch_id=case["patch_id"],
        model_release_id=case["model_release_id"],
        weights_manifest_hash=case["weights_manifest_hash"],
        tokens=case["tokens"],
        times=case["times"],
        outcome=case["outcome"],
        finish_reason=case["finish_reason"],
        toploc_commitment=case["toploc_commitment"],
        private_key=vector_key(VECTORS["receipt"]["signed_by"]),
        receipt_id=case["receipt_id"],
    )

    assert built == case


def test_manifest_vector_signature_verifies_over_its_signing_input() -> None:
    case = VECTORS["manifest"]
    control = signing.load_public_key(VECTORS["public_keys"][case["signed_by"]])

    manifest.verify_manifest(case["manifest"], case["manifest_sig"], control)

    signing_input = manifest.SIG_PREFIX + messages.canonical_json(case["manifest"])
    assert signing_input.hex() == case["signing_input_hex"]


def test_weights_key_vector_unwraps_to_the_data_key() -> None:
    case = VECTORS["weights_key"]
    kex = X25519PrivateKey.from_private_bytes(
        hashlib.sha256(case["kex_private_key_seed_text"].encode()).digest()
    )
    kex_public = kex.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    wrapped = case["body"]

    data_key = keywrap.unwrap_key(
        wrapped,
        lambda peer: kex.exchange(X25519PublicKey.from_public_bytes(peer)),
        kex_public,
        case["model_release_id"],
    )

    assert signing.to_text(kex_public) == case["kex_public_key"]
    assert data_key.hex() == case["data_key_hex"]


# The training order's frames live in box_state.training.rev1 (training_rev 1).
ORDER_VECTORS = [
    vector
    for vector in [
        *VECTORS["valid"],
        *box_state()["training"]["rev1"]["valid"],
        *box_state()["launcher_order"]["valid"],
    ]
    if json.loads(vector["frame"])["type"] == "order"
]


@pytest.mark.parametrize("vector", ORDER_VECTORS, ids=lambda vector: vector["name"])
def test_order_vectors_carry_args_of_their_action(vector: dict) -> None:
    body = json.loads(vector["frame"])["body"]

    args = objects.ARGS[body["action"]].model_validate(body["args"])

    assert args.model_dump(mode="json", exclude_unset=True) == body["args"]


def test_every_order_action_has_a_vector() -> None:
    actions = {json.loads(vector["frame"])["body"]["action"] for vector in ORDER_VECTORS}

    assert actions == set(objects.ARGS)


@pytest.mark.parametrize(
    "vector",
    [vector for vector in VECTORS["valid"] if vector["name"] in {"hello_with_e2e"}],
    ids=lambda vector: vector["name"],
)
def test_declared_vector_has_the_documented_shape(vector: dict) -> None:
    declared = json.loads(vector["frame"])["body"]["declared"]

    dumped = objects.Declared.model_validate(declared).model_dump(mode="json", exclude_none=False)
    dumped = {key: value for key, value in dumped.items() if key in declared or value is not None}
    assert dumped == declared


@pytest.mark.parametrize("case", VECTORS["covered_parts"], ids=lambda case: case["name"])
def test_covered_part_examples_rebuild_exactly(case: dict) -> None:
    located = locate_cut(case["tools"] or None, case["messages"], case["chars"])

    if case["entry"] is None:
        assert located is None and case["covered"] is None
        return
    assert located == (case["entry"]["msg"], case["entry"]["end"])
    assert rebuild(case["messages"], case["tools"] or None, *located) == case["covered"]


def test_clock_allowance_in_the_test_file_matches_the_box() -> None:
    clock = VECTORS["clock"]
    guard = orders.OrderGuard(
        VECTORS["public_keys"]["control"], VECTORS["public_keys"]["box_session"]
    )
    body = {
        "order_id": "clock",
        "action": "drain",
        "args": {},
        "to": VECTORS["public_keys"]["box_session"],
        "expires_at": 0,
    }
    issued = 1_800_000_000_000
    body["expires_at"] = issued + clock["ttl_ms"]
    signed = signing.sign(vector_key("control"), {"v": 1, "type": "order", "seq": 1, "body": body})

    assert clock["skew_ms"] == orders.CLOCK_SKEW_MS
    guard.check(signed, now_ms=issued + clock["ttl_ms"] + clock["late_accepted_ms"])
    with pytest.raises(ProtocolError):
        guard.check(signed, now_ms=issued + clock["ttl_ms"] + clock["late_refused_ms"])


def test_payload_examples_accept_prefix_and_refuse_a_missing_salt() -> None:
    payloads = VECTORS["payloads"]
    request = parse_request("r-1", json.dumps(payloads["with_prefix"]))

    assert request.cache_salt == "salt-1"
    assert request.prefix[0].fp == payloads["with_prefix"]["trishool"]["prefix"][0]["fp"]
    for name in ("missing_cache_salt", "unknown_trishool_key", "with_tier"):
        with pytest.raises(BadRequestError):
            parse_request("r-1", json.dumps(payloads[name]))
    assert not request.activation_capture
    assert parse_request("r-1", json.dumps(payloads["with_activation_capture"])).activation_capture
    with pytest.raises(BadRequestError):
        parse_request("r-1", json.dumps(payloads["activation_capture_not_bool"]))


def test_line_crypt_vectors_match_the_published_keys_and_frames() -> None:
    """HKDF vectors for the fixed seeds. The hub copies ``line_crypt`` and checks these bytes."""
    case = VECTORS["line_crypt"]
    box_seed = hashlib.sha256(case["box_kex_seed_text"].encode()).digest()
    hub_seed = hashlib.sha256(case["hub_kex_seed_text"].encode()).digest()
    box = X25519PrivateKey.from_private_bytes(box_seed)
    hub = X25519PrivateKey.from_private_bytes(hub_seed)
    box_pub = box.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    line_kex = hub.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    shared = box.exchange(X25519PublicKey.from_public_bytes(line_kex))

    assert box_pub.hex() == case["box_kex_public_hex"]
    assert line_kex.hex() == case["line_kex_hex"]
    assert (line_kex + box_pub).hex() == case["salt_hex"]
    assert case["info_hub_to_box"].encode() == linecrypt.INFO_HUB_TO_BOX
    assert case["info_box_to_hub"].encode() == linecrypt.INFO_BOX_TO_HUB
    keys = linecrypt.derive_line_keys(shared, line_kex, box_pub)
    assert keys.hub_to_box().hex() == case["hub_to_box_hex"]
    assert keys.box_to_hub().hex() == case["box_to_hub_hex"]
    assert repr(keys) == "LineKeys()"
    assert case["hub_to_box_hex"] not in repr(keys)
    assert case["box_to_hub_hex"] not in repr(keys)

    for frame in case["frames"]:
        key = keys.hub_to_box() if frame["direction"] == "hub-to-box" else keys.box_to_hub()
        raw = bytes.fromhex(frame["frame_hex"])
        flags = linecrypt.FLAG_COMPRESSED if frame["compressed"] else 0
        assert raw[: linecrypt.HEADER_LEN] == linecrypt.header(flags, frame["number"])
        opened_flags, payload = linecrypt.open_payload(key, frame["number"], raw)
        if frame["compressed"]:
            assert opened_flags & linecrypt.FLAG_COMPRESSED
            payload = linecrypt.inflate_raw(payload)
        else:
            assert opened_flags == 0
        assert payload == frame["plaintext"].encode()
        assert linecrypt.seal(key, frame["number"], payload, compress=frame["compressed"]) == raw

    with pytest.raises(linecrypt.LineCryptoError) as refused:
        linecrypt.derive_line_keys(bytes(32), line_kex, box_pub)
    assert refused.value.code == "bad_kex"
    keys.forget()
    assert keys.hub_to_box() == bytes(32) and keys.box_to_hub() == bytes(32)


def test_customer_attest_vector_is_locked() -> None:
    """Card, statement, report_data and GPU nonce from the fixed keys and nonce."""
    case = VECTORS["aci"]
    e2e = MLKEM768PrivateKey.from_seed_bytes(
        hashlib.sha512(case["e2e_seed_text"].encode()).digest()
    )
    receipt = signing.private_key_from_bytes(
        hashlib.sha256(case["receipt_seed_text"].encode()).digest()
    )
    e2e_key = signing.to_text(e2e.public_key().public_bytes_raw())
    receipt_key = signing.public_key_text(receipt)
    assert e2e_key == case["e2e_key"]
    assert receipt_key == case["receipt_key"]

    raw = keyset.card_bytes(
        keyset.subject(
            case["replica"], case["release"], case["model_release_id"], case["manifest_hash"]
        ),
        case["not_after"],
        e2e_key,
        receipt_key,
    )
    digest = keyset.fingerprint(raw)
    statement = keyset.statement_bytes(digest, case["nonce"])

    assert raw.decode() == case["card"]
    assert digest == case["keyset_digest"]
    assert statement.decode() == case["statement"]
    assert keyset.report_data(statement).hex() == case["report_data"]
    assert keyset.gpu_nonce(statement).hex() == case["gpu_nonce"]
    assert case["report_data"].endswith("00" * 32)
    assert len(bytes.fromhex(case["report_data"])) == 64


@pytest.mark.parametrize("name", ["evidence_bound", "evidence_load_model"])
def test_evidence_vectors_have_the_documented_shape(name: str) -> None:
    evidence = json.loads(VALID[name]["frame"])["body"]["evidence"]

    assert objects.EvidenceObject.model_validate(evidence).model_dump(mode="json") == evidence


def test_the_box_seals_the_stream_end_vector_byte_for_byte() -> None:
    """v1.1: from the stream's ML-KEM secret the box derives both keys and seals the text piece,
    the end piece and [DONE] exactly as the vector; a v1 reader still opens the texts."""
    from trishool_miner.protocol.e2e import (
        DONE_TEXT,
        INFO_STREAM,
        canonical,
        derive_key,
        seal_end,
        seal_piece,
        stream_end_key,
    )

    vector = VECTORS["e2e_stream_end"]
    shared = bytes.fromhex(vector["shared_secret_hex"])
    ct = base64.b64decode(vector["pieces"][0]["e2e_init"])
    key = derive_key(shared, ct, INFO_STREAM)
    end_key = bytes(stream_end_key(shared, ct))

    assert key.hex() == vector["stream_key_hex"] and end_key.hex() == vector["end_key_hex"]
    assert canonical(vector["end"]).decode() == vector["end_plaintext"]
    assert seal_piece(key, 0, "Hi") == vector["pieces"][1]["e2e"]
    assert seal_end(end_key, vector["end"]) == vector["pieces"][3]["e2e_end"]
    assert seal_piece(key, 1, DONE_TEXT) == vector["pieces"][4]["e2e"]
    assert vector["pieces"][3]["usage"] == vector["end"]["usage"]


def test_the_box_seals_the_delta_stream_vector_byte_for_byte() -> None:
    """v1.2: text pieces as in v1, delta pieces as 0xff + compact JSON, under the same key."""
    from trishool_miner.protocol.e2e import INFO_STREAM, derive_key, read_piece, seal_piece

    vector = VECTORS["e2e_stream_delta"]
    ct = base64.b64decode(vector["pieces"][0]["e2e_init"])
    key = derive_key(bytes.fromhex(vector["shared_secret_hex"]), ct, INFO_STREAM)
    plains = [bytes.fromhex(text) for text in vector["plaintexts_hex"]]

    assert key.hex() == vector["stream_key_hex"]
    assert [seal_piece(key, n, plain) for n, plain in enumerate(plains)] == [
        piece["e2e"] for piece in vector["pieces"][1:]
    ]
    assert [read_piece(plain) for plain in plains[:-1]] == vector["opened"]
    assert plains[-1] == b"[DONE]" and all(
        plain[:1] == b"\xff" for plain in (plains[0], plains[2], plains[3])
    )
