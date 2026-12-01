import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.protocol import keys


def test_b64url_roundtrip_and_no_padding() -> None:
    for n in range(0, 10):
        data = bytes(range(250, 250 - n, -1))
        enc = keys.b64url_encode(data)
        assert "=" not in enc
        assert keys.b64url_decode(enc) == data


def test_b64url_rejects_bad() -> None:
    for bad in ("a=", "!!!!", "a+b/"):
        with pytest.raises(ValueError):
            keys.b64url_decode(bad)


def test_key_helpers() -> None:
    sk = Ed25519PrivateKey.generate()
    raw = keys.public_key_bytes(sk)
    assert len(raw) == 32
    assert keys.public_key_bytes(sk.public_key()) == raw
    assert keys.public_key_bytes(keys.load_public_key_b64(keys.public_key_b64(sk))) == raw
    assert keys.private_key_bytes(keys.load_private_key(keys.private_key_bytes(sk))) == (
        keys.private_key_bytes(sk)
    )
    assert keys.key_id(raw).startswith("ed25519:")
    assert len(keys.key_id(raw)) == len("ed25519:") + 32
    with pytest.raises(ValueError):
        keys.load_public_key(b"short")
