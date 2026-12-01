"""Receipt construction: build_receipt + the box's receipt context and session key."""

from __future__ import annotations

from typing import Any

from trishool_miner.agent.interfaces import ReceiptContext
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol.receipt import build_receipt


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
