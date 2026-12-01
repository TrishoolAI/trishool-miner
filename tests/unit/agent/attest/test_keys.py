import copy
import pickle

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol.signing import key_id


def test_generations_differ() -> None:
    a, b = BoxKeys.generate(), BoxKeys.generate()
    assert a.session_pubkey != b.session_pubkey
    assert a.kex_pubkey != b.kex_pubkey
    assert a.session_key_id == key_id(a.session_pubkey)


def test_repr_hides_material() -> None:
    k = BoxKeys.generate()
    r = repr(k)
    assert k.session_pubkey.hex() not in r and k.kex_pubkey.hex() not in r
    assert "private" not in r.lower()


def test_no_private_export_and_no_pickle() -> None:
    k = BoxKeys.generate()
    assert not hasattr(k, "private_bytes")
    assert not hasattr(k, "__dict__")
    with pytest.raises(TypeError):
        pickle.dumps(k)
    with pytest.raises(TypeError):
        copy.deepcopy(k)


def test_sign_and_exchange() -> None:
    a, b = BoxKeys.generate(), BoxKeys.generate()
    sig = a.sign(b"hi")
    Ed25519PublicKey.from_public_bytes(a.session_pubkey).verify(sig, b"hi")
    assert a.exchange(b.kex_pubkey) == b.exchange(a.kex_pubkey)
