import hashlib

import pytest

from trishool_miner.protocol import binding

CH = bytes(range(32))
PK = bytes(range(32, 64))
VECTOR_ALL = "4847d14d63d021c80996977401ddd25a13bf6aff718c91ce98b75f6a22698eaa"
VECTOR_NONE = "55150334e27f76f5a841d1e6625edc3994c72bd9437b3c4afef8e1508865dbd2"


def test_vector_all_fields() -> None:
    rd = binding.report_data(CH, PK, "ed25519:abc", "5Hotkey", "srv-1", "rel-1")
    assert rd.hex() == VECTOR_ALL


def test_vector_unknown_server_and_model() -> None:
    rd = binding.report_data(CH, PK, "ed25519:abc", "5Hotkey", None, None)
    assert rd.hex() == VECTOR_NONE
    assert rd == binding.report_data(CH, PK, "ed25519:abc", "5Hotkey", "none", "none")


def test_manual_encoding_matches() -> None:
    def f(b: bytes) -> bytes:
        return len(b).to_bytes(4, "big") + b

    data = b"".join(f(x) for x in [b"trishool-report-data-v1", CH, PK, b"m", b"h", b"s", b"r"])
    assert binding.report_data(CH, PK, "m", "h", "s", "r") == hashlib.sha256(data).digest()


def test_fields_are_unambiguous() -> None:
    a = binding.report_data(CH, PK, "ab", "c", "s", "r")
    b = binding.report_data(CH, PK, "a", "bc", "s", "r")
    assert a != b


@pytest.mark.parametrize(("ch", "pk"), [(b"x" * 31, PK), (CH, b"x" * 33), (b"", PK)])
def test_length_errors(ch: bytes, pk: bytes) -> None:
    with pytest.raises(ValueError):
        binding.report_data(ch, pk, "m", "h", None, None)


def test_tdx_report_data() -> None:
    rd = binding.report_data(CH, PK, "m", "h", None, None)
    out = binding.tdx_report_data(rd)
    assert len(out) == 64
    assert out[:32] == rd
    assert out[32:] == bytes(32)
    with pytest.raises(ValueError):
        binding.tdx_report_data(b"short")


def test_gpu_nonce() -> None:
    rd = binding.report_data(CH, PK, "m", "h", None, None)
    expected = hashlib.sha256(b"trishool-gpu-nonce-v1" + rd).digest()
    assert binding.gpu_nonce(rd) == expected
    assert binding.gpu_nonce_hex(rd) == expected.hex()
    with pytest.raises(ValueError):
        binding.gpu_nonce(b"short")
