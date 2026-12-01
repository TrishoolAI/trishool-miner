from __future__ import annotations

import os
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey

from trishool_miner.agent.weights import (
    WeightsError,
    manifest_hash,
    sign_manifest,
    unwrap_key,
    verify_manifest,
    wrap_key,
)
from trishool_miner.protocol.messages import WrappedKey

SHA = "a" * 64


def mk(path: str = "w/model.safetensors") -> dict[str, Any]:
    return {
        "model_release_id": "rel-1",
        "files": [{"path": path, "size": 10, "sha256": SHA, "chunks": 1}],
        "chunk_size": 1024,
        "ciphertext_base_url": "https://x/y",
        "engine_settings": {},
    }


def test_sign_verify_and_hash() -> None:
    k = Ed25519PrivateKey.generate()
    m = mk()
    sig = sign_manifest(m, k)
    verify_manifest(m, sig, k.public_key())
    assert len(manifest_hash(m)) == 64


def test_bad_signature() -> None:
    k = Ed25519PrivateKey.generate()
    m = mk()
    sig = sign_manifest(m, k)
    m2 = mk()
    m2["files"][0]["sha256"] = "b" * 64
    for bad_m, bad_sig, pub in [
        (m2, sig, k.public_key()),
        (m, sig, Ed25519PrivateKey.generate().public_key()),
        (m, "!!notb64", k.public_key()),
    ]:
        with pytest.raises(WeightsError) as ei:
            verify_manifest(bad_m, bad_sig, pub)
        assert ei.value.code == "bad_manifest_sig"


@pytest.mark.parametrize(
    "path", ["../x", "/etc/passwd", "a\\b", "a/../b", "a//b", "", "./a", "a/."]
)
def test_bad_paths(path: str) -> None:
    k = Ed25519PrivateKey.generate()
    m = mk(path)
    with pytest.raises(WeightsError) as ei:
        verify_manifest(m, sign_manifest(m, k), k.public_key())
    assert ei.value.code == "bad_manifest"


def test_bad_structure() -> None:
    k = Ed25519PrivateKey.generate()
    m = mk()
    m["files"][0]["chunks"] = 7
    with pytest.raises(WeightsError) as ei:
        verify_manifest(m, sign_manifest(m, k), k.public_key())
    assert ei.value.code == "bad_manifest"


def box() -> tuple[bytes, Any]:
    priv = X25519PrivateKey.generate()
    pub = priv.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return pub, lambda peer: priv.exchange(X25519PublicKey.from_public_bytes(peer))


def test_keywrap_roundtrip() -> None:
    pub, ex = box()
    dk = os.urandom(32)
    w = wrap_key(dk, pub, "rel-1")
    assert unwrap_key(w, ex, pub, "rel-1") == dk
    assert unwrap_key(WrappedKey(**w), ex, pub, "rel-1") == dk


def test_keywrap_failures() -> None:
    pub, ex = box()
    pub2, ex2 = box()
    w = wrap_key(os.urandom(32), pub, "rel-1")
    for args in [(w, ex, pub, "rel-2"), (w, ex2, pub, "rel-1"), ({"epk": "x"}, ex, pub, "rel-1")]:
        with pytest.raises(WeightsError) as ei:
            unwrap_key(*args)
        assert ei.value.code == "key_unwrap_failed"
    assert pub2
