from __future__ import annotations

import asyncio
import os
from typing import Any

import pytest

from devplatform.admission import (
    ChallengeStore,
    check_challenge,
    derive_server_id,
    tdx_quote_report_data,
    verify_evidence,
)
from trishool_miner.agent.attest import EvidenceCollector
from trishool_miner.agent.attest.fake import FakeDstack
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import binding
from trishool_miner.protocol.objects import EvidenceObject


def tdx_quote(report_data64: bytes, version: int = 4) -> bytes:
    header = version.to_bytes(2, "little") + bytes(2) + (0x81).to_bytes(4, "little") + bytes(40)
    assert len(header) == 48
    body = bytearray(584)
    body[520:584] = report_data64
    extra = (2).to_bytes(2, "little") + len(body).to_bytes(4, "little") if version == 5 else b""
    return header + extra + bytes(body) + b"signature-and-certs"


class TdxDstack(FakeDstack):
    def __init__(self, version: int = 4, corrupt: bool = False) -> None:
        super().__init__()
        self.version, self.corrupt = version, corrupt

    async def attest(self, report_data64: bytes) -> dict[str, Any]:
        rd = bytes(64) if self.corrupt else report_data64
        return {"quote": tdx_quote(rd, self.version).hex(), "event_log": "[]"}


@pytest.mark.parametrize("version", [4, 5])
def test_tdx_report_data_offsets(version: int) -> None:
    rd = os.urandom(64)
    assert tdx_quote_report_data(tdx_quote(rd, version)) == rd
    with pytest.raises(ValueError):
        tdx_quote_report_data(tdx_quote(rd, version)[:100])
    bad = bytearray(tdx_quote(rd, version))
    bad[4] = 0  # not a TDX tee type
    with pytest.raises(ValueError):
        tdx_quote_report_data(bytes(bad))


async def _evidence(dstack: Any, challenge: Any = None) -> tuple[Any, Any, BoxKeys, Any]:
    store = ChallengeStore()
    keys = BoxKeys.generate()
    ch = store.issue("admission", keys.session_pubkey) if challenge is None else challenge
    collector = EvidenceCollector(keys, dstack, expect_gpus=True)
    ev = EvidenceObject.model_validate(await collector.collect(ch.nonce, ch.expires_at, None))
    return ev, ch, keys, store


def _verify(ev: Any, ch: Any, keys: BoxKeys, **kw: Any) -> Any:
    return verify_evidence(ev, ch, session_pubkey=keys.session_pubkey, **kw)


@pytest.mark.parametrize("version", [4, 5])
async def test_real_tdx_quote_layout_accepted(version: int) -> None:
    ev, ch, keys, _ = await _evidence(TdxDstack(version))
    v = _verify(ev, ch, keys, allow_fake_quotes=False)
    assert v.ok and v.quote_kind == "tdx"


async def test_quote_without_our_report_data_refused() -> None:
    ev, ch, keys, _ = await _evidence(TdxDstack(corrupt=True))
    assert _verify(ev, ch, keys).failed_check == "cpu_report_data"


async def test_fake_quote_rejected_when_not_allowed() -> None:
    ev, ch, keys, _ = await _evidence(FakeDstack())
    assert _verify(ev, ch, keys, allow_fake_quotes=False).failed_check == "cpu_quote"
    assert _verify(ev, ch, keys).ok


async def test_gpu_nonce_must_match_where_present() -> None:
    ev, ch, keys, _ = await _evidence(FakeDstack())
    ev.gpus[1].evidence["nonce"] = "00" * 32
    assert _verify(ev, ch, keys).failed_check == "gpu_nonce"
    ev.gpus[1].evidence.pop("nonce")
    assert _verify(ev, ch, keys, require_gpus=False).ok


def _nvattest(nonce: str) -> dict[str, Any]:
    return {
        "vendor": "nvidia",
        "evidence_json": [{"arch": "HOPPER", "certificate": "c", "evidence": "e", "nonce": nonce}],
    }


def _expected_nonce(ev: Any, ch: Any, keys: BoxKeys) -> str:
    rd = binding.report_data(ch.nonce, keys.session_pubkey, None)
    return binding.gpu_nonce_hex(rd)


async def test_nvattest_evidence_json_nonce_accepted() -> None:
    ev, ch, keys, _ = await _evidence(FakeDstack())
    nonce = _expected_nonce(ev, ch, keys)
    for g in ev.gpus:
        g.evidence = _nvattest(nonce)
    assert _verify(ev, ch, keys).ok


async def test_nvattest_wrong_nonce_refused() -> None:
    ev, ch, keys, _ = await _evidence(FakeDstack())
    ev.gpus[0].evidence = _nvattest("00" * 32)
    v = _verify(ev, ch, keys)
    assert (v.failed_check, v.reason) == ("gpu_nonce", "mismatch")


async def test_gpu_without_any_nonce_refused_when_required() -> None:
    ev, ch, keys, _ = await _evidence(FakeDstack())
    ev.gpus[0].evidence = {"vendor": "nvidia", "evidence_json": [{"arch": "HOPPER"}]}
    v = _verify(ev, ch, keys)
    assert (v.failed_check, v.reason) == ("gpu_nonce", "missing")
    assert _verify(ev, ch, keys, require_gpus=False).ok


async def test_uppercase_hex_nonce_accepted() -> None:
    ev, ch, keys, _ = await _evidence(FakeDstack())
    nonce = _expected_nonce(ev, ch, keys).upper()
    for g in ev.gpus:
        g.evidence = _nvattest(nonce)
    assert _verify(ev, ch, keys).ok


async def test_challenge_rules() -> None:
    ev, ch, keys, _ = await _evidence(FakeDstack())
    ch.used = True
    assert _verify(ev, ch, keys).reason == "reused"
    ch.used = False
    other = ch.session_pubkey
    ch.session_pubkey = bytes(32)
    assert _verify(ev, ch, keys).reason == "wrong_session"
    ch.session_pubkey = other
    ch.expires_at = 0
    assert _verify(ev, ch, keys).reason == "expired"
    assert _verify(ev, None, keys).reason == "unknown"
    ch.expires_at = 2**62
    assert _verify(ev, ch, keys).ok


async def test_challenge_for_a_release_needs_evidence_bound_to_it() -> None:
    ev, ch, keys, _ = await _evidence(FakeDstack())
    ch.model_release_id = "mr-1"  # the platform asked for a proof about this release
    v = _verify(ev, ch, keys)
    assert (v.failed_check, v.reason) == ("model_release_id", "not_the_requested_release")


async def test_report_data_must_come_from_this_nonce_and_session() -> None:
    ev, ch, keys, store = await _evidence(FakeDstack())
    other_nonce = store.issue("admission", keys.session_pubkey)
    assert _verify(ev, other_nonce, keys).failed_check == "report_data"
    stranger = BoxKeys.generate()  # the same evidence offered on another session
    ch.session_pubkey = stranger.session_pubkey
    assert _verify(ev, ch, stranger).failed_check == "report_data"


def test_check_challenge_is_the_evidence_free_path() -> None:
    store = ChallengeStore()
    ch = store.issue("admission", b"k" * 32)
    assert check_challenge(ch, b"k" * 32) is None
    verdict = check_challenge(ch, b"x" * 32)
    assert verdict is not None and verdict.reason == "wrong_session"


async def test_server_id_is_stable_across_sessions() -> None:
    ev1, *_ = await _evidence(FakeDstack())
    ev2, *_ = await _evidence(FakeDstack())
    assert ev1.report_data != ev2.report_data
    assert derive_server_id("hk", ev1) == derive_server_id("hk", ev2)
    assert derive_server_id("hk", ev1) != derive_server_id("other", ev1)


def test_challenge_store_ttl_and_uniqueness() -> None:
    store = ChallengeStore(ttl_ms=60_000)
    a, b = store.issue("admission", b"k" * 32), store.issue("admission", b"k" * 32)
    assert a.nonce != b.nonce and len(a.nonce) >= 43
    assert store.get(a.nonce) is a
    assert asyncio  # keep import used for pytest-asyncio mode
