"""Evidence from a plain TDX guest (configfs-tsm, no dstack): a bare quote bound to the nonce
and session key, and NVIDIA evidence from each GPU over the GPU nonce. Nothing here measures
the guest, so a box on this path proves genuine hardware, not a sealed guest."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from trishool_miner.agent.attest.collector import EvidenceCollector
from trishool_miner.agent.attest.dstack import AttestError
from trishool_miner.agent.attest.gpu import Runner
from trishool_miner.agent.attest.tsm import TsmQuoter
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import binding
from trishool_miner.protocol.messages import without_floats
from trishool_miner.protocol.objects import (
    CpuEvidence,
    EvidenceObject,
    GpuEvidence,
    WeightHashes,
)

PLAIN_TDX_FORMAT = "tdx-quote-v4"
GPU_EVIDENCE_FORMAT = "nvidia-nvml-evidence-v1"
GpuEvidenceSource = Callable[[bytes], list[dict[str, str]]]


class PlainTdxCollector(EvidenceCollector):
    def __init__(
        self,
        keys: BoxKeys,
        quoter: TsmQuoter,
        gpu_evidence: GpuEvidenceSource,
        gpu_runner: Runner | None = None,
        weight_report: Callable[[], Awaitable[dict[str, Any]]] | None = None,
        served_model: Callable[[], Awaitable[str | None]] | None = None,
        expect_gpus: bool = True,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        super().__init__(
            keys,
            dstack=None,  # type: ignore[arg-type]  # never called on this path
            gpu_runner=gpu_runner,
            weight_report=weight_report,
            served_model=served_model,
            expect_gpus=expect_gpus,
            clock_ms=clock_ms,
        )
        self._quoter = quoter
        self._gpu_evidence = gpu_evidence

    async def collect(
        self, nonce: str, expires_at: int, model_release_id: str | None
    ) -> dict[str, Any]:
        self.check_nonce(nonce, expires_at)
        digest = binding.report_data(nonce, self._keys.session_pubkey, model_release_id)
        quote = await self._quoter.quote(binding.tdx_report_data(digest))
        # NVML calls block (up to seconds per GPU), so they run off the event loop.
        gpu_items = await asyncio.to_thread(self._gpu_evidence, binding.gpu_nonce(digest))
        if self._expect_gpus and not gpu_items:
            raise AttestError("gpu_evidence_unavailable")
        gpus = (
            [
                GpuEvidence(
                    index=0,
                    evidence={
                        "vendor": "nvidia",
                        "format": GPU_EVIDENCE_FORMAT,
                        "evidence_json": gpu_items,
                    },
                )
            ]
            if gpu_items
            else []
        )
        weights = (
            WeightHashes.model_validate(await self._weight_report())
            if self._weight_report
            else WeightHashes()
        )
        evidence = EvidenceObject(
            report_data=digest.hex(),
            model_release_id=model_release_id,
            cpu=CpuEvidence(
                quote=quote.hex(),
                event_log=[],
                raw={"format": PLAIN_TDX_FORMAT, "source": "configfs-tsm"},
            ),
            gpus=gpus,
            gpu_inventory=await self.hardware(),
            weight_hashes=weights,
            served_model=await self._served_model() if self._served_model else None,
        )
        dumped = without_floats(evidence.model_dump(mode="json"))
        dumped.pop("boot_gpu_evidence", None)
        return dumped

    async def measure_weights(self, model_release_id: str, manifest_hash: str) -> None:
        """No measurement register a plain guest's owner can't also write; carry on without."""
        raise AttestError("emit_event_unavailable")
