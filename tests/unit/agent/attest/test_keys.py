import copy
import logging
import pickle

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM768PublicKey

from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import signing
from trishool_miner.protocol.keyset import DAY_MS, E2E_PUBLIC_BYTES, HOUR_MS, RECEIPT_PUBLIC_BYTES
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


def test_boot_keys_and_the_hour_the_previous_end_to_end_key_still_opens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    now = 1_700_000_000_000
    keys = BoxKeys.generate(now)
    assert len(signing.from_text(keys.e2e_key)) == E2E_PUBLIC_BYTES
    assert len(signing.from_text(keys.receipt_key)) == RECEIPT_PUBLIC_BYTES
    assert keys.e2e_not_after == now + DAY_MS
    receipt = keys.receipt_key
    e2e_seed = keys._e2e.private.private_bytes_raw()  # gitleaks:allow
    receipt_seed = signing.private_key_bytes(keys._receipt)  # gitleaks:allow

    public = MLKEM768PublicKey.from_public_bytes(signing.from_text(keys.e2e_key))
    old = signing.to_text(public.public_bytes_raw())
    secret, ciphertext = public.encapsulate()
    rotated, not_after = keys.rotate_e2e(now + DAY_MS)
    previous_seed = keys._previous.private.private_bytes_raw()  # gitleaks:allow
    logging.getLogger("trishool_miner.agent.keys").info("%s", keys)

    assert rotated != old and keys.e2e_key == rotated
    assert not_after == now + 2 * DAY_MS
    assert keys.receipt_key == receipt
    assert keys.open_e2e(ciphertext, old, now + DAY_MS) == secret
    assert keys.open_e2e(ciphertext, old, now + DAY_MS + HOUR_MS - 1) == secret
    with pytest.raises(KeyError):
        keys.open_e2e(ciphertext, old, now + DAY_MS + HOUR_MS)
    shown = repr(keys) + repr(keys._e2e) + repr(keys._previous) + caplog.text
    for blob in (e2e_seed, receipt_seed, previous_seed):
        assert blob.hex() not in shown
        assert signing.to_text(blob) not in shown


def test_sign_and_exchange() -> None:
    a, b = BoxKeys.generate(), BoxKeys.generate()
    sig = a.sign(b"hi")
    Ed25519PublicKey.from_public_bytes(a.session_pubkey).verify(sig, b"hi")
    assert a.exchange(b.kex_pubkey) == b.exchange(a.kex_pubkey)
