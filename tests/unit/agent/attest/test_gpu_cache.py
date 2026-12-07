"""The background GPU refresh: AttestGpu for the hub's nonce, one at a time, never while an
abandoned call may still hold dstack's lock, and never in a proof's way."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time

from trishool_miner.agent.attest import EvidenceCollector
from trishool_miner.agent.attest.customer import CustomerAttestor
from trishool_miner.agent.attest.dstack import AttestError
from trishool_miner.agent.attest.fake import FakeDstack
from trishool_miner.agent.attest.gpu import GpuTools
from trishool_miner.agent.attest.gpu_cache import GpuEvidenceCache
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import binding, keyset

NONCE = "ab" * 32
OTHER = "cd" * 32


class LoadedGpu(FakeDstack):
    """A GPU busy serving: AttestGpu hangs until released (NVML stalls under load)."""

    def __init__(self) -> None:
        super().__init__(n_gpus=2)
        self.release = asyncio.Event()
        self.entered = asyncio.Event()

    async def gpu_body(self, nonce32: bytes) -> str:
        self.entered.set()
        await self.release.wait()
        return await super().gpu_body(nonce32)


def cache(dstack: FakeDstack, now: list[float] | None = None, **kw: float) -> GpuEvidenceCache:
    clock = now or [0.0]
    return GpuEvidenceCache(dstack, GpuTools(lambda argv: _ok()), monotonic=lambda: clock[0], **kw)


async def _ok() -> tuple[int, str]:
    return 0, ""


def soon() -> int:
    return time.time_ns() // 1_000_000 + 60_000


async def test_a_refresh_keeps_attest_gpu_for_the_hubs_nonce() -> None:
    dstack = FakeDstack()
    gpus = cache(dstack)

    assert await gpus.refresh(NONCE) == "ok"

    assert dstack.gpu_calls == [bytes.fromhex(NONCE)]
    current = gpus.current
    assert current is not None and current.nonce == NONCE
    assert current.sha256 == hashlib.sha256(current.body.encode()).digest()


async def test_a_bad_nonce_is_refused_without_calling_dstack() -> None:
    dstack = FakeDstack()
    gpus = cache(dstack)

    for bad in ("", "AB" * 32, "0" * 64, "ab" * 31):
        assert await gpus.refresh(bad) == "refused"

    assert dstack.gpu_calls == []


async def test_only_one_refresh_runs_at_a_time() -> None:
    dstack = LoadedGpu()
    gpus = cache(dstack)
    first = asyncio.create_task(gpus.refresh(NONCE))
    await dstack.entered.wait()

    assert await gpus.refresh(OTHER) == "busy"

    dstack.release.set()
    assert await first == "ok"


async def test_after_a_timeout_no_refresh_starts_while_dstack_may_still_hold_its_lock() -> None:
    dstack = LoadedGpu()
    now = [0.0]
    gpus = cache(dstack, now, budget_s=0.05, dstack_holds_s=300)

    assert await gpus.refresh(NONCE) == "timeout"
    now[0] = 299.0
    assert await gpus.refresh(OTHER) == "busy"
    now[0] = 301.0
    dstack.release.set()
    assert await gpus.refresh(OTHER) == "ok"


async def test_a_failed_refresh_keeps_the_older_evidence() -> None:
    class Failing(FakeDstack):
        async def gpu_body(self, nonce32: bytes) -> str:
            raise AttestError("dstack_http_500")

    dstack = FakeDstack()
    gpus = cache(dstack)
    await gpus.refresh(NONCE)
    kept = gpus.current
    gpus._dstack = Failing()

    assert await gpus.refresh(OTHER) == "gpu_attest_failed"
    assert gpus.current == kept


async def test_no_nvidia_smi_runs_while_attest_gpu_does() -> None:
    dstack = LoadedGpu()
    runs: list[list[str]] = []

    async def smi(argv: list[str]) -> tuple[int, str]:
        runs.append(argv)
        return 0, ""

    tools = GpuTools(smi)
    gpus = GpuEvidenceCache(dstack, tools)
    refresh = asyncio.create_task(gpus.refresh(NONCE))
    await dstack.entered.wait()
    smi_call = asyncio.create_task(tools(["nvidia-smi", "-q"]))
    await asyncio.sleep(0.05)

    assert runs == []  # held back until AttestGpu is done
    dstack.release.set()
    await refresh
    await smi_call
    assert runs == [["nvidia-smi", "-q"]]


# Proofs bind the current evidence and stay fast while the GPU is loaded.


async def test_a_recheck_binds_the_current_evidence_and_never_waits_on_a_stuck_refresh() -> None:
    dstack = LoadedGpu()
    gpus = cache(dstack)
    dstack.release.set()
    await gpus.refresh(NONCE)
    dstack.release.clear()
    stuck = asyncio.create_task(gpus.refresh(OTHER))  # a refresh hangs in dstack
    keys = BoxKeys.generate()
    collector = EvidenceCollector(
        keys, dstack, gpu_runner=lambda argv: _ok(), gpu_evidence=lambda: gpus.current
    )

    evidence = await asyncio.wait_for(collector.collect("n-1", soon(), None), 1)

    current = gpus.current
    assert current is not None and current.nonce == NONCE
    digest = binding.report_data("n-1", keys.session_pubkey, None)
    assert dstack.attest_calls[-1] == binding.tdx_report_data(digest, current.binding)
    assert evidence["gpu_cache"] == {"nonce": NONCE, "evidence_sha256": current.sha256.hex()}
    stuck.cancel()


async def test_before_the_first_refresh_the_upper_half_stays_zero() -> None:
    dstack = FakeDstack()
    keys = BoxKeys.generate()
    collector = EvidenceCollector(keys, dstack, gpu_runner=lambda argv: _ok())

    evidence = await collector.collect("n-1", soon(), None)

    assert dstack.attest_calls[-1][32:] == bytes(32) and "gpu_cache" not in evidence


async def test_a_customer_proof_keeps_phalas_quote_and_adds_one_binding_the_evidence() -> None:
    dstack = FakeDstack()
    gpus = cache(dstack)
    await gpus.refresh(NONCE)
    keys = BoxKeys.generate(1_700_000_000_000)
    attestor = CustomerAttestor(
        dstack,
        keys,
        lambda: 1_700_000_000_000,
        lambda: {"replica": "srv-1", "release": "box-1"},
        gpu_evidence=lambda: gpus.current,
    )

    answer = await attestor.run(OTHER)

    current = gpus.current
    assert current is not None
    statement = keyset.statement_bytes(answer["keyset_digest"], OTHER)
    plain = keyset.report_data(statement)
    assert dstack.attest_calls == [plain, plain[:32] + current.binding]
    assert plain[32:] == bytes(32)  # Phala's SDK requires the upper half zero
    assert answer["gpu_evidence_sha256"] == current.sha256.hex()
    assert answer["gpu_refresh_nonce"] == NONCE
    assert json.loads(answer["gpu_attestation"])["quote"]
