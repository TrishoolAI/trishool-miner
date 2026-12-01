from __future__ import annotations

import asyncio
import os
from typing import Any

import pytest

from devplatform.admission import (
    ChallengeStore,
    derive_server_id,
    tdx_quote_report_data,
    verify_evidence,
)
from trishool_miner.agent.attest import BindingContext, EvidenceCollector
from trishool_miner.agent.attest.fake import FakeDstack
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import binding
from trishool_miner.protocol.keys import b64url_encode
from trishool_miner.protocol.messages import Challenge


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
    ch = store.issue("admission", "conn-1") if challenge is None else challenge
    keys = BoxKeys.generate()
    collector = EvidenceCollector(keys, dstack, expect_gpus=True)
    body = Challenge.model_validate(ch.body("mk", "hk"))
    ev = await collector.collect(body, BindingContext("mk", "hk", None, None))
    return ev, ch, keys, store


def _verify(ev: Any, ch: Any, keys: BoxKeys, **kw: Any) -> Any:
    return verify_evidence(
        ev,
        ch,
        conn_id="conn-1",
        session_pubkey=keys.session_pubkey,
        kex_pubkey=keys.kex_pubkey,
        miner_key_id="mk",
        hotkey="hk",
        server_id=derive_server_id("hk", ev),
        **kw,
    )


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
    rd = binding.report_data(ch.raw, keys.session_pubkey, "mk", "hk", ev.server_id, None)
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
    ch.conn_id = "other-connection"
    assert _verify(ev, ch, keys).failed_check == "challenge"
    ch.conn_id = "conn-1"
    ch.expires_at = 0
    assert _verify(ev, ch, keys).reason == "expired"
    assert _verify(ev, None, keys).reason == "unknown"
    ch.expires_at = 2**62
    ev.hotkey = "someone-else"
    assert _verify(ev, ch, keys).failed_check == "binding"


async def test_server_id_is_stable_across_sessions() -> None:
    ev1, *_ = await _evidence(FakeDstack())
    ev2, *_ = await _evidence(FakeDstack())
    assert ev1.session_pubkey != ev2.session_pubkey
    assert derive_server_id("hk", ev1) == derive_server_id("hk", ev2)
    assert derive_server_id("hk", ev1) != derive_server_id("other", ev1)


def test_challenge_store_ttl_and_uniqueness() -> None:
    store = ChallengeStore(ttl_ms=60_000)
    a, b = store.issue("admission", "c"), store.issue("admission", "c")
    assert a.raw != b.raw and len(a.raw) == 32
    assert store.get(a.challenge_id) is a
    assert b64url_encode(a.raw)
    assert asyncio  # keep import used for pytest-asyncio mode
