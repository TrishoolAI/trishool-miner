import copy
import json
import time
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.protocol.envelope import (
    EnvelopeRejectedError,
    EnvelopeVerifier,
    SeqCounter,
    sign_envelope,
)

KEY = Ed25519PrivateKey.generate()


def verifier(**kw: Any) -> EnvelopeVerifier:
    return EnvelopeVerifier(KEY.public_key(), {"hello", "heartbeat"}, **kw)


def reason(v: EnvelopeVerifier, raw: Any) -> str:
    with pytest.raises(EnvelopeRejectedError) as ei:
        v.verify(raw)
    return ei.value.reason


def test_roundtrip_all_input_forms() -> None:
    env = sign_envelope("hello", 1, {"a": 1}, KEY)
    assert env["v"] == "trishool-line-v1"
    for raw in (env, json.dumps(env), json.dumps(env).encode()):
        e = verifier().verify(raw)
        assert (e.type, e.seq, e.body) == ("hello", 1, {"a": 1})


def test_tampered_body() -> None:
    env = sign_envelope("hello", 1, {"a": 1}, KEY)
    env["body"]["a"] = 2
    assert reason(verifier(), env) == "bad_signature"


def test_wrong_key() -> None:
    env = sign_envelope("hello", 1, {}, Ed25519PrivateKey.generate())
    assert reason(verifier(), env) == "bad_signature"


def test_garbage_signature() -> None:
    env = sign_envelope("hello", 1, {}, KEY)
    env["sig"] = "!!!"
    assert reason(verifier(), env) == "bad_signature"


def test_unsigned() -> None:
    env = sign_envelope("hello", 1, {}, KEY)
    del env["sig"]
    assert reason(verifier(), env) == "unsigned"


def test_malformed_and_version() -> None:
    assert reason(verifier(), "not json") == "malformed"
    assert reason(verifier(), "[1]") == "malformed"
    env = sign_envelope("hello", 1, {}, KEY)
    env["v"] = "other"
    assert reason(verifier(), env) == "bad_version"


def test_bad_seq_types() -> None:
    for seq in (-1, "1", 1.5, True):
        env = sign_envelope("hello", seq, {}, KEY)  # type: ignore[arg-type]
        assert reason(verifier(), env) == "malformed"


def test_replay_and_lower_seq() -> None:
    v = verifier()
    v.verify(sign_envelope("hello", 5, {}, KEY))
    assert reason(v, sign_envelope("hello", 5, {}, KEY)) == "stale_seq"
    assert reason(v, sign_envelope("hello", 3, {}, KEY)) == "stale_seq"
    assert v.verify(sign_envelope("hello", 6, {}, KEY)).seq == 6


def test_disallowed_type() -> None:
    assert reason(verifier(), sign_envelope("request", 1, {}, KEY)) == "type_not_allowed"


def test_last_seq_not_advanced_on_failure() -> None:
    v = verifier()
    bad = sign_envelope("hello", 10, {"a": 1}, KEY)
    tampered = copy.deepcopy(bad)
    tampered["body"]["a"] = 2
    assert reason(v, tampered) == "bad_signature"
    assert reason(v, sign_envelope("request", 11, {}, KEY)) == "type_not_allowed"
    assert v.last_seq == 0
    assert v.verify(bad).seq == 10


def test_skew() -> None:
    now = int(time.time() * 1000)
    v = verifier(max_skew_ms=1000)
    assert reason(v, sign_envelope("hello", 1, {}, KEY, ts=now - 60_000)) == "stale_seq"
    assert v.last_seq == 0
    v.verify(sign_envelope("hello", 1, {}, KEY, ts=now))


def test_seq_counter() -> None:
    c = SeqCounter()
    assert [c.next(), c.next(), c.next()] == [1, 2, 3]


def test_conn_binding() -> None:
    v = verifier(expected_conn="c1")
    assert reason(v, sign_envelope("hello", 1, {}, KEY)) == "wrong_conn"
    assert reason(v, sign_envelope("hello", 1, {}, KEY, conn="c2")) == "wrong_conn"
    assert v.last_seq == 0
    assert v.verify(sign_envelope("hello", 1, {}, KEY, conn="c1")).seq == 1


def test_conn_is_signed() -> None:
    env = sign_envelope("hello", 1, {}, KEY, conn="c1")
    env["conn"] = "c2"
    assert reason(verifier(expected_conn="c2"), env) == "bad_signature"


def test_conn_omitted_when_none() -> None:
    assert "conn" not in sign_envelope("hello", 1, {}, KEY)
    assert verifier().verify(sign_envelope("hello", 1, {}, KEY, conn="x")).seq == 1
