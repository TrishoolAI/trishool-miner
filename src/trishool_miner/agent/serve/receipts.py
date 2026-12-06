"""Receipt construction: build_receipt + the box's receipt context and session key."""

from __future__ import annotations

from typing import Any

from trishool_miner.agent.interfaces import ChatRequest, ReceiptContext
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol.receipt import build_receipt
from trishool_miner.protocol.receipt_v2 import build_receipt_v2

# How a box serves: an Intel TDX confidential VM with its GPUs in confidential-computing mode.
TEE = "tdx+h100-cc"


class ReceiptBuilder:
    def __init__(self, keys: BoxKeys) -> None:
        self._keys = keys

    def build(
        self,
        ctx: ReceiptContext,
        *,
        request_id: str,
        client_nonce: str | None,
        outcome: str,
        finish_reason: str | None,
        input_tokens: int,
        cached_input_tokens: int,
        output_tokens: int,
        received_at: int,
        first_token_at: int | None,
        finished_at: int,
    ) -> dict[str, Any]:
        return build_receipt(
            request_id=request_id,
            client_nonce=client_nonce,
            server_id=ctx.server_id,
            worker_id=ctx.worker_id,
            attestation_id=ctx.attestation_id,
            box_release_id=ctx.box_release_id,
            patch_id=ctx.patch_id,
            model_release_id=ctx.model_release_id,
            weights_manifest_hash=ctx.weights_manifest_hash,
            tokens={
                "input": max(0, input_tokens),
                "cached_input": max(0, cached_input_tokens),
                "output": max(0, output_tokens),
            },
            times={
                "received_at": received_at,
                "first_token_at": first_token_at,
                "finished_at": finished_at,
            },
            outcome=outcome,
            finish_reason=finish_reason,
            toploc_commitment=None,
            private_key=self._keys.session_private,
        )

    def build_v2(
        self,
        ctx: ReceiptContext,
        req: ChatRequest,
        *,
        model: str,
        answer_sha256: str,
        outcome: str,
        finish_reason: str | None,
        tokens: tuple[int, int, int],
        times: dict[str, int | None],
        toploc_commitment: str | None = None,
    ) -> dict[str, Any]:
        """A v2 receipt for a request that carried a receipt context (receipt_versions 2)."""
        return build_receipt_v2(
            context=req.receipt_context or {},
            request_id=req.request_id,
            server_id=ctx.server_id,
            attestation_id=ctx.attestation_id,
            box_release_id=ctx.box_release_id,
            model=model,
            model_release_id=ctx.model_release_id,
            weights_manifest_hash=ctx.weights_manifest_hash,
            tokens=tokens,
            times=times,
            outcome=outcome,
            finish_reason=finish_reason,
            req_sha256=req.received_sha256,
            resp_sha256=answer_sha256,
            e2ee=req.e2ee_proof,
            tee=TEE,
            keyset_digest=None,
            private_key=self._keys.session_private,
            toploc_commitment=toploc_commitment,
        )
