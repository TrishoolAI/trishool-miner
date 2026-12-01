import os
import time
from typing import Any

import pytest

from trishool_miner.agent.attest import (
    AttestError,
    BindingContext,
    EvidenceCollector,
    evidence_digest,
)
from trishool_miner.agent.attest.fake import FakeDstack, fake_quote_report_data
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import binding
from trishool_miner.protocol.keys import b64url_decode, b64url_encode
from trishool_miner.protocol.messages import Challenge


def make_challenge(
    cid: str = "c1",
    raw: bytes | None = None,
    ttl_ms: int = 60_000,
    **kw: Any,
) -> Challenge:
    return Challenge(
        challenge_id=cid,
        challenge=b64url_encode(raw if raw is not None else os.urandom(32)),
        expires_at=time.time_ns() // 1_000_000 + ttl_ms,
        purpose=kw.pop("purpose", "admission"),
        **kw,
    )


CTX = BindingContext("ed25519:abc", "5Hot", "srv-ctx", "mr-ctx")


def setup(**kw: Any) -> tuple[EvidenceCollector, BoxKeys, FakeDstack]:
    keys, fake = BoxKeys.generate(), FakeDstack(n_gpus=3)
    inv = "0, NVIDIA H100, GPU-1, 81559\n"

    async def runner(argv: list[str]) -> tuple[int, str]:
        return (0, "CC status: ON") if "conf-compute" in argv else (0, inv)

    return EvidenceCollector(keys, fake, gpu_runner=runner, **kw), keys, fake


async def test_binding_and_gpus() -> None:
    col, keys, _ = setup()
    ch = make_challenge(purpose="recheck")
    ev = await col.collect(ch, CTX)
    rd = binding.report_data(
        b64url_decode(ch.challenge), keys.session_pubkey, "ed25519:abc", "5Hot", "srv-ctx", "mr-ctx"
    )
    assert ev.report_data == rd.hex()
    assert ev.purpose == "recheck"
    assert fake_quote_report_data(ev.cpu.quote) == binding.tdx_report_data(rd)
    assert len(ev.gpus) == 3
    assert [g.index for g in ev.gpus] == [0, 1, 2]
    assert all(g.evidence["nonce"] == binding.gpu_nonce(rd).hex() for g in ev.gpus)
    assert ev.gpu_raw is not None and ev.cpu.raw is not None
    assert ev.gpu_inventory[0].cc_mode == "on"
    assert ev.session_pubkey == b64url_encode(keys.session_pubkey)
    assert len(evidence_digest(ev)) == 64


async def test_challenge_values_preferred() -> None:
    col, keys, _ = setup()
    ch = make_challenge(server_id="srv-ch", model_release_id="mr-ch")
    ev = await col.collect(ch, CTX)
    rd = binding.report_data(
        b64url_decode(ch.challenge), keys.session_pubkey, "ed25519:abc", "5Hot", "srv-ch", "mr-ch"
    )
    assert ev.report_data == rd.hex()
    assert ev.server_id == "srv-ch" and ev.model_release_id == "mr-ch"


async def test_expired_and_bad() -> None:
    col, _, _ = setup()
    with pytest.raises(AttestError) as e:
        await col.collect(make_challenge(ttl_ms=-1000), CTX)
    assert e.value.code == "challenge_expired"
    with pytest.raises(AttestError) as e:
        await col.collect(make_challenge(raw=b"short"), CTX)
    assert e.value.code == "bad_challenge"


async def test_reuse_refused() -> None:
    col, _, _ = setup()
    raw = os.urandom(32)
    await col.collect(make_challenge("a", raw), CTX)
    with pytest.raises(AttestError) as e:
        await col.collect(make_challenge("a"), CTX)
    assert e.value.code == "challenge_reused"
    with pytest.raises(AttestError) as e:
        await col.collect(make_challenge("b", raw), CTX)
    assert e.value.code == "challenge_reused"


async def test_no_gpus_and_optionals() -> None:
    async def wr() -> dict[str, Any]:
        return {"manifest_hash": "h", "files": {"a": "b"}}

    async def sm() -> str | None:
        return "model-x"

    col, _, fake = setup(expect_gpus=False, weight_report=wr, served_model=sm)
    ev = await col.collect(make_challenge(), CTX)
    assert ev.gpus == [] and ev.gpu_raw is None and fake.gpu_calls == []
    assert ev.weight_hashes.manifest_hash == "h" and ev.served_model == "model-x"


async def test_challenge_supplies_miner_key_id_and_hotkey() -> None:
    col, keys, _ = setup()
    ch = make_challenge(miner_key_id="ed25519:fromchal", hotkey="5FromChal")
    ev = await col.collect(ch, BindingContext("", "", None, None))
    assert (ev.miner_key_id, ev.hotkey) == ("ed25519:fromchal", "5FromChal")
    expect = binding.report_data(
        b64url_decode(ch.challenge),
        keys.session_pubkey,
        "ed25519:fromchal",
        "5FromChal",
        None,
        None,
    )
    assert ev.report_data == expect.hex()


async def test_missing_binding_without_challenge_values() -> None:
    col, _, _ = setup()
    with pytest.raises(AttestError) as ei:
        await col.collect(make_challenge(), BindingContext("", "", None, None))
    assert ei.value.code == "missing_binding"
