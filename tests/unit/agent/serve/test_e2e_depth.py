"""Sealed bodies nested too deep are the customer's fault (`e2e_open_failed`), never a box error."""

from __future__ import annotations

import base64
import gzip
import hashlib
import tracemalloc
from secrets import token_bytes

import pytest
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.serve.policy import BadRequestError, parse_request
from trishool_miner.protocol import signing
from trishool_miner.protocol.e2e import (
    INFO_REQ,
    MAX_BODY_DEPTH,
    E2EError,
    Opener,
    _encapsulate,
    derive_key,
    open_request,
)


def _seal_text(opener: Opener, extra: str) -> str:
    """Seal a chat body whose message carries `extra` as raw JSON text: json.dumps can't
    write nesting deeper than Python's recursion limit, so the plain text is built by hand."""
    response_pk = base64.b64encode(opener._resp_pk).decode()
    plain = (
        '{"model":"served-m","messages":[{"role":"user","content":"hi","extra":'
        + extra
        + '}],"e2e_response_pk":"'
        + response_pk
        + '"}'
    ).encode()
    ct, shared = _encapsulate(opener._box)
    key = derive_key(bytes(shared), ct, INFO_REQ)
    nonce = token_bytes(12)
    sealed = ChaCha20Poly1305(key).encrypt(nonce, gzip.compress(plain), None)
    return base64.b64encode(ct + nonce + sealed).decode()


def _nested(depth: int) -> str:
    return "[" * depth + "]" * depth


# The body's own levels around `extra`: the object, messages, and the message.
AROUND = 3


@pytest.mark.parametrize(
    "extra",
    [
        _nested(MAX_BODY_DEPTH - AROUND + 1),
        "{" + '"a":{' * (MAX_BODY_DEPTH - AROUND) + "}" * (MAX_BODY_DEPTH - AROUND) + "}",
        _nested(20_000),  # past Python's recursion limit: json raises RecursionError
        _nested(20_000_000),  # 40 MB, under the 64 MiB gunzip cap
    ],
    ids=["one past the cap", "objects past the cap", "past the recursion limit", "40 MB"],
)
def test_a_body_nested_past_the_cap_is_e2e_open_failed_and_keeps_its_capsule(
    extra: str,
) -> None:
    keys = BoxKeys.generate(now_ms=0)
    blob = _seal_text(Opener(signing.from_text(keys.e2e_key)), extra)

    with pytest.raises(E2EError) as failed:
        open_request(keys, blob, 0)

    assert failed.value.code == "e2e_open_failed"
    digest = hashlib.sha256(base64.b64decode(blob)[:1088]).digest()
    assert digest not in keys._opened.get(keys.e2e_key, set())


def test_a_body_nested_exactly_to_the_cap_opens() -> None:
    keys = BoxKeys.generate(now_ms=0)
    blob = _seal_text(Opener(signing.from_text(keys.e2e_key)), _nested(MAX_BODY_DEPTH - AROUND))

    opened = open_request(keys, blob, 0)

    assert opened.body["messages"][0]["content"] == "hi"


@pytest.mark.parametrize(
    "depth",
    [MAX_BODY_DEPTH - AROUND + 1, 5_000, 20_000],
    ids=["one past the cap", "deep but parses", "past the recursion limit"],
)
def test_a_plain_payload_nested_past_the_cap_is_a_bad_request(depth: int) -> None:
    payload = (
        '{"model":"m","messages":[{"role":"user","content":"hi","extra":'
        + _nested(depth)
        + '}],"trishool":{"client_nonce":"n-1","cache_salt":"s"}}'
    )

    with pytest.raises(BadRequestError):
        parse_request("r-1", payload)


def test_after_refusing_a_40_mb_body_the_same_keys_open_the_next_request() -> None:
    keys = BoxKeys.generate(now_ms=0)
    opener = Opener(signing.from_text(keys.e2e_key))
    with pytest.raises(E2EError):
        open_request(keys, _seal_text(opener, _nested(20_000_000)), 0)

    opened = open_request(keys, _seal_text(opener, '"plain"'), 0)

    assert opened.body["messages"][0]["extra"] == "plain"


def test_refusing_a_40_mb_body_holds_little_more_than_the_body_itself() -> None:
    keys = BoxKeys.generate(now_ms=0)
    blob = _seal_text(Opener(signing.from_text(keys.e2e_key)), _nested(20_000_000))
    tracemalloc.start()

    with pytest.raises(E2EError):
        open_request(keys, blob, 0)

    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 128 * 2**20


def test_a_capsule_opened_for_admission_is_marked_used_only_when_claimed() -> None:
    """Admission D10: a refused sealed request may be sent again; an admitted one only once."""
    keys = BoxKeys.generate(now_ms=0)
    blob = _seal_text(Opener(signing.from_text(keys.e2e_key)), "1")

    refused = open_request(keys, blob, 0, claim=False)
    again = open_request(keys, blob, 0, claim=False)

    assert refused.claim is not None and again.claim is not None
    assert again.claim() is False  # admitted: marked used
    assert refused.claim() is True  # the other copy loses: e2e_replay
    with pytest.raises(E2EError) as replay:
        open_request(keys, blob, 0, claim=False)
    assert replay.value.code == "e2e_replay"
