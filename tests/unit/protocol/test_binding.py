import hashlib

import pytest

from trishool_miner.protocol import binding

NONCE = "bm9uY2Utb25l"
SESSION_KEY = bytes(range(32, 64))


def field(data: bytes) -> bytes:
    return len(data).to_bytes(4, "big") + data


def test_matches_the_written_encoding() -> None:
    parts = [b"trishool-report-data-v1", NONCE.encode(), SESSION_KEY, b"rel-1"]

    expected = hashlib.sha256(b"".join(field(part) for part in parts)).digest()

    assert binding.report_data(NONCE, SESSION_KEY, "rel-1") == expected


def test_no_model_is_encoded_as_none() -> None:
    assert binding.report_data(NONCE, SESSION_KEY, None) == binding.report_data(
        NONCE, SESSION_KEY, "none"
    )


@pytest.mark.parametrize(
    "other",
    [
        (NONCE + "x", SESSION_KEY, "rel-1"),
        (NONCE, bytes(32), "rel-1"),
        (NONCE, SESSION_KEY, "rel-2"),
    ],
)
def test_every_input_changes_the_digest(other: tuple[str, bytes, str]) -> None:
    assert binding.report_data(NONCE, SESSION_KEY, "rel-1") != binding.report_data(*other)


def test_fields_are_unambiguous() -> None:
    assert binding.report_data("ab", SESSION_KEY, "c") != binding.report_data(
        "a", SESSION_KEY, "bc"
    )


@pytest.mark.parametrize(
    ("nonce", "session_key"),
    [("", SESSION_KEY), ("x" * 257, SESSION_KEY), (NONCE, b"x" * 31), (NONCE, b"x" * 33)],
)
def test_refuses_bad_inputs(nonce: str, session_key: bytes) -> None:
    with pytest.raises(ValueError):
        binding.report_data(nonce, session_key, None)


def test_tdx_report_data_is_the_digest_zero_padded() -> None:
    digest = binding.report_data(NONCE, SESSION_KEY, None)

    padded = binding.tdx_report_data(digest)

    assert padded == digest + bytes(32)
    with pytest.raises(ValueError):
        binding.tdx_report_data(b"short")


def test_gpu_nonce_is_a_domain_separated_hash_of_the_digest() -> None:
    digest = binding.report_data(NONCE, SESSION_KEY, None)
    expected = hashlib.sha256(b"trishool-gpu-nonce-v1" + digest).digest()

    assert binding.gpu_nonce(digest) == expected
    assert binding.gpu_nonce_hex(digest) == expected.hex()
    with pytest.raises(ValueError):
        binding.gpu_nonce(b"short")


# ---- binding 2: the engine the launcher runs is bound too ---------------------------------

COMPOSE_ENGINE = binding.Engine(release_id="compose", digest="sha256:" + "1" * 64)


def test_binding_2_matches_the_written_encoding() -> None:
    parts = [
        b"trishool-report-data-v2",
        NONCE.encode(),
        SESSION_KEY,
        b"rel-1",
        b"compose",
        b"sha256:" + b"1" * 64,
    ]

    expected = hashlib.sha256(b"".join(field(part) for part in parts)).digest()

    assert binding.report_data(NONCE, SESSION_KEY, "rel-1", COMPOSE_ENGINE) == expected


def test_binding_2_never_equals_binding_1() -> None:
    assert binding.report_data(NONCE, SESSION_KEY, "rel-1", COMPOSE_ENGINE) != (
        binding.report_data(NONCE, SESSION_KEY, "rel-1")
    )


@pytest.mark.parametrize(
    "other",
    [
        binding.Engine(release_id="c15a", digest="sha256:" + "1" * 64),
        binding.Engine(release_id="compose", digest="sha256:" + "2" * 64),
    ],
)
def test_a_swapped_engine_changes_the_digest(other: binding.Engine) -> None:
    assert binding.report_data(NONCE, SESSION_KEY, None, COMPOSE_ENGINE) != (
        binding.report_data(NONCE, SESSION_KEY, None, other)
    )


@pytest.mark.parametrize(
    "engine",
    [
        binding.Engine(release_id="", digest="sha256:" + "1" * 64),
        binding.Engine(release_id="compose", digest="1" * 64),
        binding.Engine(release_id="compose", digest="sha256:" + "1" * 63),
        binding.Engine(release_id="compose", digest="sha256:" + "A" * 64),
    ],
)
def test_binding_2_refuses_an_engine_it_cannot_name(engine: binding.Engine) -> None:
    with pytest.raises(ValueError):
        binding.report_data(NONCE, SESSION_KEY, None, engine)
