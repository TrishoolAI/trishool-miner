from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from trishool_miner.agent.attest import versioned
from trishool_miner.agent.attest.dstack import AttestError
from trishool_miner.agent.attest.gpu import Runner, gpu_inventory
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import binding
from trishool_miner.protocol.canonical import canonicalize
from trishool_miner.protocol.keys import b64url_decode, b64url_encode
from trishool_miner.protocol.messages import (
    Challenge,
    CpuEvidence,
    Evidence,
    GpuEvidence,
    GpuInventoryItem,
    WeightHashes,
)

_GPU_LIST_KEYS = ("evidence_list", "evidences", "gpus")
_TPM_KEYS = ("tpm", "vtpm")


class DstackLike(Protocol):
    async def attest(self, report_data64: bytes) -> dict[str, Any]: ...

    async def attest_gpu(self, nonce32: bytes) -> dict[str, Any]: ...


@dataclass
class BindingContext:
    miner_key_id: str
    hotkey: str
    server_id: str | None
    model_release_id: str | None
    break_glass: bool = False


def _bundle_evidence(bundle: Any) -> dict[str, Any]:
    if not isinstance(bundle, dict):
        return {"value": bundle}
    out: dict[str, Any] = {k: bundle.get(k) for k in ("vendor", "format")}
    try:
        data = versioned.to_bytes(bundle.get("evidence"))
    except AttestError:
        out["evidence_hex"] = bundle.get("evidence")
        return out
    out["evidence_hex"] = data.hex()
    with contextlib.suppress(ValueError):
        out["evidence_json"] = json.loads(data.decode("utf-8"))
    return out


def _split_gpus(raw: dict[str, Any]) -> list[GpuEvidence]:
    bundles = raw.get("bundles")
    if isinstance(bundles, list):
        return [GpuEvidence(index=i, evidence=_bundle_evidence(b)) for i, b in enumerate(bundles)]
    for key in _GPU_LIST_KEYS:
        entries = raw.get(key)
        if isinstance(entries, list):
            out: list[GpuEvidence] = []
            for pos, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    entry = {"value": entry}
                idx = next(
                    (
                        entry[k]
                        for k in ("index", "gpu")
                        if isinstance(entry.get(k), int) and not isinstance(entry.get(k), bool)
                    ),
                    pos,
                )
                out.append(GpuEvidence(index=idx, evidence=entry))
            return out
    return [GpuEvidence(index=0, evidence=raw)]


def _attestation_bytes(value: Any) -> bytes:
    if not isinstance(value, str) or not value:
        raise AttestError("dstack_bad_response")
    try:
        return bytes.fromhex(value)
    except ValueError:
        pass
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise AttestError("dstack_bad_response") from exc


def _v1_cpu_evidence(resp: dict[str, Any], expected_report_data: bytes | None) -> CpuEvidence:
    raw_bytes = _attestation_bytes(resp["attestation"])
    att = versioned.decode_attestation(raw_bytes)
    kind = versioned.platform_kind(att)
    if kind not in ("tdx", "gcp-tdx"):
        raise AttestError("dstack_bad_response")
    quote = versioned.quote(att)
    if not quote:
        raise AttestError("dstack_bad_response")
    if expected_report_data is not None and versioned.report_data(att) != expected_report_data:
        raise AttestError("report_data_mismatch")
    vm_config: dict[str, Any] | None = None
    try:
        parsed = json.loads(versioned.config(att))
        if isinstance(parsed, dict):
            vm_config = parsed
    except ValueError:
        pass
    return CpuEvidence(
        quote=quote.hex(),
        event_log=versioned.event_log(att),
        vm_config=vm_config,
        tpm=versioned.tpm_quote(att) if kind == "gcp-tdx" else None,
        raw={
            "format": "dstack-attestation-v1",
            "attestation": raw_bytes.hex(),
            "platform_kind": kind,
        },
    )


def _cpu_evidence(resp: dict[str, Any], expected_report_data: bytes | None = None) -> CpuEvidence:
    if "attestation" in resp:
        return _v1_cpu_evidence(resp, expected_report_data)
    quote = resp.get("quote")
    if not isinstance(quote, str) or not quote:
        raise AttestError("dstack_bad_response")
    event_log = resp.get("event_log", "")
    if not isinstance(event_log, str | list):
        raise AttestError("dstack_bad_response")
    vm_config = resp.get("vm_config")
    if not isinstance(vm_config, dict):
        vm_config = None
    tpm = next((resp[k] for k in _TPM_KEYS if isinstance(resp.get(k), dict)), None)
    return CpuEvidence(quote=quote, event_log=event_log, vm_config=vm_config, tpm=tpm, raw=resp)


class EvidenceCollector:
    """Builds the evidence bundle. The only caller of DstackClient; report_data is always
    derived here from the box's own session key."""

    def __init__(
        self,
        keys: BoxKeys,
        dstack: DstackLike,
        gpu_runner: Runner | None = None,
        weight_report: Callable[[], Awaitable[dict[str, Any]]] | None = None,
        served_model: Callable[[], Awaitable[str | None]] | None = None,
        expect_gpus: bool = True,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._keys = keys
        self._dstack = dstack
        self._gpu_runner = gpu_runner
        self._weight_report = weight_report
        self._served_model = served_model
        self._expect_gpus = expect_gpus
        self._clock_ms = clock_ms or (lambda: time.time_ns() // 1_000_000)
        self._seen_ids: set[str] = set()
        self._seen_bytes: set[bytes] = set()

    async def collect(self, challenge_body: Challenge, ctx: BindingContext) -> Evidence:
        ch = challenge_body
        if ch.expires_at < self._clock_ms():
            raise AttestError("challenge_expired")
        try:
            challenge = b64url_decode(ch.challenge)
        except ValueError as exc:
            raise AttestError("bad_challenge") from exc
        if len(challenge) != 32:
            raise AttestError("bad_challenge")
        miner_key_id = ch.miner_key_id if ch.miner_key_id is not None else ctx.miner_key_id
        hotkey = ch.hotkey if ch.hotkey is not None else ctx.hotkey
        if not miner_key_id or not hotkey:
            raise AttestError("missing_binding")
        if ch.challenge_id in self._seen_ids or challenge in self._seen_bytes:
            raise AttestError("challenge_reused")
        self._seen_ids.add(ch.challenge_id)
        self._seen_bytes.add(challenge)

        server_id = ch.server_id if ch.server_id is not None else ctx.server_id
        model_release_id = (
            ch.model_release_id if ch.model_release_id is not None else ctx.model_release_id
        )
        rd = binding.report_data(
            challenge,
            self._keys.session_pubkey,
            miner_key_id,
            hotkey,
            server_id,
            model_release_id,
        )

        tdx_rd = binding.tdx_report_data(rd)
        cpu = _cpu_evidence(await self._dstack.attest(tdx_rd), tdx_rd)

        gpus: list[GpuEvidence] = []
        gpu_raw: dict[str, Any] | None = None
        if self._expect_gpus:
            gpu_raw = await self._dstack.attest_gpu(binding.gpu_nonce(rd))
            gpus = _split_gpus(gpu_raw)

        inventory = [
            GpuInventoryItem.model_validate(i) for i in await gpu_inventory(self._gpu_runner)
        ]
        weights = (
            WeightHashes.model_validate(await self._weight_report())
            if self._weight_report
            else WeightHashes()
        )
        served = await self._served_model() if self._served_model else None

        return Evidence(
            challenge_id=ch.challenge_id,
            purpose=ch.purpose,
            report_data=rd.hex(),
            session_pubkey=b64url_encode(self._keys.session_pubkey),
            kex_pubkey=b64url_encode(self._keys.kex_pubkey),
            miner_key_id=miner_key_id,
            hotkey=hotkey,
            server_id=server_id,
            model_release_id=model_release_id,
            cpu=cpu,
            gpus=gpus,
            gpu_raw=gpu_raw,
            gpu_inventory=inventory,
            weight_hashes=weights,
            served_model=served,
            break_glass=ctx.break_glass,
        )


def evidence_digest(evidence: Evidence) -> str:
    return hashlib.sha256(canonicalize(evidence.model_dump(mode="json"))).hexdigest()
