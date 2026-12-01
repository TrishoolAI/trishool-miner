"""EvidenceCollector: the evidence object, its binding to the nonce and session key, the
checks on the nonce, and the rule that evidence carries no floats."""

import os
import time
from typing import Any

import pytest

from trishool_miner.agent.attest import AttestError, EvidenceCollector
from trishool_miner.agent.attest.fake import FakeDstack, fake_quote_report_data
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import binding, signing
from trishool_miner.protocol.objects import EvidenceObject


def nonce() -> str:
    return signing.to_text(os.urandom(32))


def expires(ttl_ms: int = 60_000) -> int:
    return time.time_ns() // 1_000_000 + ttl_ms


def has_float(value: Any) -> bool:
    if isinstance(value, float):
        return True
    if isinstance(value, dict):
        return any(has_float(v) for v in value.values())
    if isinstance(value, list):
        return any(has_float(v) for v in value)
    return False


def setup(**kw: Any) -> tuple[EvidenceCollector, BoxKeys, FakeDstack]:
    keys, fake = BoxKeys.generate(), FakeDstack(n_gpus=3)
    inv = "0, NVIDIA H100, GPU-1, 81559\n"

    async def runner(argv: list[str]) -> tuple[int, str]:
        return (0, "CC status: ON") if "conf-compute" in argv else (0, inv)

    return EvidenceCollector(keys, fake, gpu_runner=runner, **kw), keys, fake


async def test_binding_and_gpus() -> None:
    col, keys, _ = setup()
    n = nonce()
    ev = await col.collect(n, expires(), "mr-1")
    rd = binding.report_data(n, keys.session_pubkey, "mr-1")
    assert ev["report_data"] == rd.hex() and ev["model_release_id"] == "mr-1"
    obj = EvidenceObject.model_validate(ev)
    assert fake_quote_report_data(obj.cpu.quote) == binding.tdx_report_data(rd)
    assert [g.index for g in obj.gpus] == [0, 1, 2]
    assert all(g.evidence["nonce"] == binding.gpu_nonce(rd).hex() for g in obj.gpus)
    assert obj.gpu_raw is not None and obj.cpu.raw is not None
    assert obj.gpu_inventory[0].cc_mode == "on"
    assert not has_float(ev)


async def test_no_model_loaded_is_bound_as_none() -> None:
    col, keys, _ = setup()
    n = nonce()
    ev = await col.collect(n, expires(), None)
    assert ev["model_release_id"] is None
    assert ev["report_data"] == binding.report_data(n, keys.session_pubkey, None).hex()


async def test_hardware_inventory() -> None:
    col, _, _ = setup()
    hw = await col.hardware()
    assert hw[0].uuid == "GPU-1" and hw[0].memory_mib == 81559 and hw[0].cc_mode == "on"


async def test_expired_and_bad() -> None:
    col, _, _ = setup()
    await col.collect(nonce(), expires(-29_000), None)
    with pytest.raises(AttestError) as e:
        await col.collect(nonce(), expires(-31_000), None)
    assert e.value.code == "challenge_expired"
    with pytest.raises(AttestError) as e:
        await col.collect(nonce(), expires(60_000 + 30_000 + 1), None)
    assert e.value.code == "challenge_expired"
    for bad in ("", "x" * (binding.MAX_NONCE_BYTES + 1)):
        with pytest.raises(AttestError) as e:
            await col.collect(bad, expires(), None)
        assert e.value.code == "bad_challenge"


async def test_reuse_refused() -> None:
    col, _, _ = setup()
    n = nonce()
    await col.collect(n, expires(), None)
    with pytest.raises(AttestError) as e:
        await col.collect(n, expires(), None)
    assert e.value.code == "challenge_reused"
    with pytest.raises(AttestError) as e:
        col.check_nonce(n, expires())  # the `{}` answer on a reconnect checks the same rules
    assert e.value.code == "challenge_reused"


async def test_no_gpus_and_optionals() -> None:
    async def wr() -> dict[str, Any]:
        return {"manifest_hash": "h", "files": {"a": "b"}}

    async def sm() -> str | None:
        return "model-x"

    col, _, fake = setup(expect_gpus=False, weight_report=wr, served_model=sm)
    ev = EvidenceObject.model_validate(await col.collect(nonce(), expires(), None))
    assert ev.gpus == [] and ev.gpu_raw is None and fake.gpu_calls == []
    assert ev.weight_hashes.manifest_hash == "h" and ev.served_model == "model-x"
