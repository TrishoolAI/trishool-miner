"""Receipt construction: build_receipt + the box's receipt context and session key."""

from __future__ import annotations

from typing import Any

from trishool_miner.agent.interfaces import ChatRequest, ReceiptContext
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol.aci_receipt import build_aci_receipt
from trishool_miner.protocol.receipt import build_receipt
from trishool_miner.protocol.receipt_v2 import build_receipt_v2

# A Trishool-run box without a TEE: no hardware proof; the operator vouches for it.
OPERATOR_ATTESTED = {"tee": "none", "trust": "operator_attested"}


class ReceiptBuilder:
    def __init__(self, keys: BoxKeys, *, operator_attested: bool = False) -> None:
        self._keys = keys
        self._operator_attested = operator_attested

    def _served(self, ctx: ReceiptContext) -> dict[str, str]:
        """served.tee/trust. A TEE box signs only the label its last proof carried (never a
        constant); with none it refuses to sign rather than guess."""
        if self._operator_attested:
            return OPERATOR_ATTESTED
        if not ctx.served_tee or ctx.served_tee == "none":
            raise ValueError("served_tee_unproven")
        return {"tee": ctx.served_tee, "trust": "hardware"}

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
        cache: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """A v2 receipt for a request that carried a receipt context (receipt_versions 2)."""
        served = self._served(ctx)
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
            tee=served["tee"],
            trust=served["trust"],
            keyset_digest=None,
            private_key=self._keys.session_private,
            toploc_commitment=toploc_commitment,
            cache=cache,
            weights_root=ctx.weights_root,
        )

    def build_aci(
        self,
        ctx: ReceiptContext,
        req: ChatRequest,
        v2: dict[str, Any],
        *,
        answer_sha256: str,
        received_at: int,
    ) -> dict[str, Any] | None:
        """The ACI receipt next to `v2`, when the platform asked for one (`aci: true` in the
        receipt context) and the box has a keyset card to name; otherwise None."""
        context = req.receipt_context or {}
        if context.get("aci") is not True or ctx.keyset_digest is None:
            return None
        chat_id = context.get("request_id")
        model = req.params.get("model")
        gateway_hash = context.get("req_sha256") if req.e2ee_proof is None else None
        return build_aci_receipt(
            v2=v2,
            chat_id=chat_id if isinstance(chat_id, str) and chat_id else None,
            model=model if isinstance(model, str) and model else None,
            keyset_digest=ctx.keyset_digest,
            served_at_s=received_at // 1000,
            received_sha256=req.received_sha256,
            gateway_req_sha256=gateway_hash if isinstance(gateway_hash, str) else None,
            answer_sha256=answer_sha256,
            server_id=ctx.server_id,
            attestation_id=ctx.attestation_id,
            private_key=self._keys.session_private,
        )
