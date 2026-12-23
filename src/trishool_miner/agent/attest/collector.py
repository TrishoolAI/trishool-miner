"""Builds the evidence object for one challenge: hardware proofs bound to the nonce and the
box's session key (see protocol/binding.py). Never hands out a nonce twice."""

from __future__ import annotations

import base64
import binascii
import json
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from trishool_miner.agent.attest import ppcie, versioned
from trishool_miner.agent.attest.dstack import AttestError
from trishool_miner.agent.attest.fake import fake_quote_report_data
from trishool_miner.agent.attest.gpu import Runner, gpu_inventory
from trishool_miner.agent.attest.gpu_gate import GpuGate
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.logs import log_event
from trishool_miner.protocol import binding, orders
from trishool_miner.protocol.messages import without_floats
from trishool_miner.protocol.objects import (
    CpuEvidence,
    EngineIdentity,
    EvidenceObject,
    GpuEvidence,
    Hardware,
    WeightHashes,
)

_TPM_KEYS = ("tpm", "vtpm")
log = logging.getLogger("trishool_miner.agent.attest")


class EngineSilent(Exception):  # noqa: N818 - a state, not an error to show
    """Binding 2: the launcher gave no answer in time about the engine it runs (23 Dec,
    option A). The proof falls back to binding 1 (the path older boxes use), says so in
    `evidence.binding_fallback` and logs `proof_binding_fallback`. A launcher that answered is
    never a fallback: no engine is `engine_unknown`, another engine is bound as it is."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class DstackLike(Protocol):
    async def attest(self, report_data64: bytes) -> dict[str, Any]: ...


class GpuSetupSource(Protocol):
    async def read(self) -> dict[str, Any]: ...


# How the box proves its GPUs: dstack's boot record (CC on, the default), or fresh GPU +
# NVSwitch evidence over our nonce (ppcie.py). `auto` picks one from what the box measures
# (detect_gpu_plan); a compose never says which.
GPU_PROOFS = ("auto", "boot_record", "ppcie")
NO_GPU = "none"
# The NVSwitch device nodes the container was given: nvattest can only reach these.
NVSWITCH_GLOB = "nvidia-nvswitch[0-9]*"


@dataclass(frozen=True)
class GpuPlan:
    """What this box proves its GPUs with, measured once per boot (GPUs are fixed for a VM's
    life): the proof kind, how many GPUs nvidia-smi lists and how many NVSwitches it can attest."""

    proof: str
    gpu_count: int
    nvswitch_count: int


def detect_gpu_plan(
    inventory: list[Hardware],
    expect_gpus: bool,
    has_boot_record: bool,
    nvswitch_nodes: int,
    can_attest_gpu: bool = True,
) -> GpuPlan:
    """The proof from measured facts only. No GPU: none. One GPU with dstack's boot record and
    no NVSwitch: the boot record (single-GPU CC). Anything else with GPUs (several GPUs, or no
    boot record because dstack's GPU check was off): fresh AttestGpu evidence for every GPU, plus
    every NVSwitch the box can reach. The platform then holds that evidence to the layout of the
    shape NVIDIA proves; the box never refuses itself on a count. dstack's measured boot record
    is GPU evidence of its own: with nvidia-smi silent it is still sent (the platform then holds
    its claims to the inventory, as before). A box given GPUs with neither fails closed: its
    driver is not answering yet. A dstack with no AttestGpu (the test FakeDstack) keeps the
    boot record."""
    count = len(inventory)
    if has_boot_record and nvswitch_nodes == 0 and (count <= 1 or not can_attest_gpu):
        return GpuPlan("boot_record", count, 0)
    if count == 0:
        if expect_gpus:
            raise AttestError("no_gpus")
        return GpuPlan(NO_GPU, 0, 0)
    return GpuPlan("ppcie", count, nvswitch_nodes)


# Opens a quiet moment: no answer in flight and none accepted until it closes (the request
# server's `quiet_moment`); raises serve.server.NotQuietError when none comes in time.
QuietMoment = Callable[[], AbstractAsyncContextManager[None]]


def _skip_string(text: str, index: int) -> int:
    index += 1
    size = len(text)
    while index < size:
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == '"':
            return index + 1
        index += 1
    raise ValueError("truncated string")


def _skip_value(text: str, index: int) -> int:
    char = text[index]
    if char == '"':
        return _skip_string(text, index)
    if char in "{[":
        return _skip_container(text, index)
    if text.startswith(("true", "null"), index):
        return index + 4
    if text.startswith("false", index):
        return index + 5
    end = index + (1 if char == "-" else 0)
    while end < len(text) and text[end] in "0123456789.eE+-":
        end += 1
    if end == index:
        raise ValueError("bad value")
    return end


def _skip_container(text: str, index: int) -> int:
    stack = [text[index]]
    index += 1
    pairs = {"}": "{", "]": "["}
    size = len(text)
    while index < size and stack:
        char = text[index]
        if char == '"':
            index = _skip_string(text, index)
            continue
        if char in "{[":
            stack.append(char)
        elif char in "}]":
            if pairs[char] != stack[-1]:
                raise ValueError("mismatch")
            stack.pop()
            if not stack:
                return index + 1
        index += 1
    raise ValueError("truncated")


def _string_at(text: str, index: int) -> tuple[str, int]:
    """Decoded JSON string starting at the quote, and the index after it."""
    end = _skip_string(text, index)
    return json.loads(text[index:end]), end


def raw_json_field(text: str, key: str) -> str | None:
    """Exact JSON text of top-level `key`, or None when the object does not have it.

    The slice is the value as dstack sent it. It is not parsed and written back.
    """
    index = 0
    size = len(text)
    while index < size and text[index] in " \t\r\n":
        index += 1
    if index >= size or text[index] != "{":
        raise ValueError("not an object")
    index += 1
    while index < size:
        while index < size and text[index] in " \t\r\n":
            index += 1
        if index < size and text[index] == "}":
            return None
        if index >= size or text[index] != '"':
            raise ValueError("bad key")
        name, index = _string_at(text, index)
        while index < size and text[index] in " \t\r\n":
            index += 1
        if index >= size or text[index] != ":":
            raise ValueError("bad key")
        index += 1
        while index < size and text[index] in " \t\r\n":
            index += 1
        start = index
        index = _skip_value(text, index)
        if name == key:
            return text[start:index]
        while index < size and text[index] in " \t\r\n":
            index += 1
        if index < size and text[index] == ",":
            index += 1
            continue
        return None
    raise ValueError("truncated")


def _loads_object(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise AttestError("dstack_bad_response") from exc
    if not isinstance(data, dict):
        raise AttestError("dstack_bad_response")
    return data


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
            "format": V1_FORMAT,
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


WEIGHTS_EVENT = "trishool.model-weights"
BOOT_GPU_FIELD = "boottime_gpu_evidence"
V1_FORMAT = "dstack-attestation-v1"
GPU_CC = "+nvidia-cc"


class Collector(Protocol):
    """What the line client and the runtime call on a box's evidence collector, TEE or operator.
    Both collectors are typed against this, so a call one of them can't take fails in mypy, not
    live (13 Dec 2026: `full_gpu` / `switch_evidence` reached the operator collector as a
    TypeError on every non-TEE box)."""

    served_tee: str | None

    async def hardware(self) -> list[Hardware]: ...

    async def collect(
        self,
        nonce: str,
        expires_at: int,
        model_release_id: str | None,
        full_gpu: bool = True,
        switch_evidence: str = ppcie.REQUIRED,
    ) -> dict[str, Any]: ...

    async def measure_weights(self, model_release_id: str, manifest_hash: str) -> None: ...


def served_tee(cpu: CpuEvidence, boot_gpu: str | None) -> str | None:
    """served.tee from what this evidence proves: `dstack-<platform.kind>`, plus `+nvidia-cc` only
    when it carries dstack's measured boot GPU record. `fake` for a FakeDstack quote. None when
    the evidence names no platform kind (a legacy dstack answer): never a guessed label."""
    try:
        fake_quote_report_data(cpu.quote)
        return "fake"
    except ValueError:
        pass
    raw = cpu.raw or {}
    kind = raw.get("platform_kind") if raw.get("format") == V1_FORMAT else None
    if kind not in ("tdx", "gcp-tdx"):
        return None
    return f"dstack-{kind}" + (GPU_CC if boot_gpu is not None else "")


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
        gpu_proof: str = "boot_record",
        switch_runner: Runner | None = None,
        gpu_count: int = 0,
        nvswitch_count: int = 0,
        quiet: QuietMoment | None = None,
        gpu_setup: GpuSetupSource | None = None,
        dev_dir: Path = Path("/dev"),
        engine: Callable[[], Awaitable[binding.Engine]] | None = None,
        gpu_gate: GpuGate | None = None,
    ) -> None:
        if gpu_proof not in GPU_PROOFS:
            raise ValueError(f"gpu_proof must be one of {GPU_PROOFS}")
        if gpu_proof == "ppcie" and (gpu_count < 1 or nvswitch_count < 0 or quiet is None):
            raise ValueError("ppcie needs the release's GPU and NVSwitch counts and a quiet gate")
        self._gpu_proof = gpu_proof
        self._switch_runner = switch_runner or ppcie.nvattest_runner
        self._gpu_count = gpu_count
        self._nvswitch_count = nvswitch_count
        self._quiet = quiet
        # Shared with customer attests' fresh GPU evidence: one AttestGpu at a time on the box.
        self._gpu_gate = gpu_gate or GpuGate()
        self._gpu_setup = gpu_setup
        self._dev_dir = Path(dev_dir)
        # Binding 2: asked afresh for every proof, so the quote names the engine that runs now.
        self._engine = engine
        self._plan: GpuPlan | None = None
        # Learn mode: a failed switch try is not repeated for the rest of this boot.
        self._switch_learning_stopped = False
        self._keys = keys
        self._dstack = dstack
        self._gpu_runner = gpu_runner
        self._weight_report = weight_report
        self._served_model = served_model
        self._expect_gpus = expect_gpus
        self._clock_ms = clock_ms or (lambda: time.time_ns() // 1_000_000)
        self._seen_nonces: set[str] = set()
        # served.tee of the last evidence this box proved with; None until the first proof.
        self.served_tee: str | None = None

    async def hardware(self) -> list[Hardware]:
        return [Hardware.model_validate(item) for item in await gpu_inventory(self._gpu_runner)]

    def check_nonce(self, nonce: str, expires_at: int) -> None:
        """Refuse a challenge that is expired, malformed or already answered; remember it."""
        if not orders.within_clock(expires_at, self._clock_ms()):
            raise AttestError("challenge_expired")
        if not nonce or len(nonce.encode()) > binding.MAX_NONCE_BYTES:
            raise AttestError("bad_challenge")
        if nonce in self._seen_nonces:
            raise AttestError("challenge_reused")
        self._seen_nonces.add(nonce)

    async def collect(
        self,
        nonce: str,
        expires_at: int,
        model_release_id: str | None,
        full_gpu: bool = True,
        switch_evidence: str = ppcie.REQUIRED,
    ) -> dict[str, Any]:
        """The evidence object for `nonce`, bound to `model_release_id` (None: nothing loaded).
        A ppcie box sends fresh GPU + NVSwitch evidence only when `full_gpu` (its join and a
        recheck that asks for it); otherwise the TDX side only, with `gpus` empty. With
        `switch_evidence` "learn" the switch side is best effort and reported as
        `switch_learning` (box_protocol_v1.md "PPCIe proof"). The GPU setup
        self-report goes with a full proof only, on every box kind."""
        self.check_nonce(nonce, expires_at)
        engine: binding.Engine | None = None
        fallback: str | None = None
        if self._engine is not None:
            try:
                engine = await self._engine()
            except EngineSilent as silent:
                fallback = silent.reason
                log_event(log, "proof_binding_fallback", level=logging.WARNING, reason=fallback)
        digest = binding.report_data(nonce, self._keys.session_pubkey, model_release_id, engine)
        tdx_digest = binding.tdx_report_data(digest)
        cpu_resp, attest_text = await self._attest(tdx_digest)
        cpu = _cpu_evidence(cpu_resp, tdx_digest)
        plan = await self._gpu_plan(attest_text)
        gpus: list[GpuEvidence] = []
        learning: dict[str, Any] | None = None
        if plan.proof == "ppcie":
            if full_gpu:
                gpus, learning = await self._ppcie(binding.gpu_nonce(digest), switch_evidence, plan)
            # Detected: dstack's boot record goes along when it has one, so a platform that
            # checks this box on the single-GPU path still has it for a plain recheck.
            boot_gpu = self._boot_gpu(attest_text) if self._gpu_proof == "auto" else None
        elif plan.proof == "boot_record":
            boot_gpu = self._boot_record(attest_text)
        else:
            boot_gpu = None
        weights = (
            WeightHashes.model_validate(await self._weight_report())
            if self._weight_report
            else WeightHashes()
        )
        evidence = EvidenceObject(
            report_data=digest.hex(),
            model_release_id=model_release_id,
            cpu=cpu,
            boot_gpu_evidence=boot_gpu,
            gpus=gpus,
            gpu_inventory=await self.hardware(),
            weight_hashes=weights,
            served_model=await self._served_model() if self._served_model else None,
            app_compose=await self._app_compose(),
            gpu_setup=await self._gpu_setup.read() if full_gpu and self._gpu_setup else None,
            switch_learning=learning,
            engine=EngineIdentity(release_id=engine.release_id, digest=engine.digest)
            if engine is not None
            else None,
            binding_fallback=fallback,
        )
        dumped = without_floats(evidence.model_dump(mode="json"))
        if boot_gpu is None:
            dumped.pop("boot_gpu_evidence", None)
        self.served_tee = served_tee(cpu, boot_gpu)
        return dumped

    async def _gpu_plan(self, attest_text: str | None) -> GpuPlan:
        """A forced mode as given; `auto` measured on the first proof and kept for the boot
        (only a measurement that listed the GPUs is kept, so a driver still starting is asked
        again)."""
        if self._gpu_proof != "auto":
            return GpuPlan(self._gpu_proof, self._gpu_count, self._nvswitch_count)
        if self._plan is None:
            inventory = await self.hardware()
            has_boot_record = self._boot_gpu(attest_text) is not None
            plan = detect_gpu_plan(
                inventory,
                self._expect_gpus,
                has_boot_record,
                self._nvswitch_nodes(),
                can_attest_gpu=getattr(self._dstack, "attest_gpu_body", None) is not None,
            )
            log_event(
                log,
                "hardware_detected",
                gpus=plan.gpu_count,
                gpu_model=inventory[0].name if inventory else "",
                nvswitches=plan.nvswitch_count,
                proof=plan.proof,
                boot_record=has_boot_record,
            )
            # A box given GPUs whose nvidia-smi listed none is measured again next time.
            if inventory or not self._expect_gpus:
                self._plan = plan
            return plan
        return self._plan

    def _nvswitch_nodes(self) -> int:
        return sum(1 for _ in self._dev_dir.glob(NVSWITCH_GLOB))

    def _boot_record(self, attest_text: str | None) -> str | None:
        # The GPUs are proven by the record dstack's measured boot wrote (its sha256 is the
        # RTMR3 `gpu-attestation` event), not by AttestGpu: that stalls under load and its
        # evidence is not bound to the TD (dstack's own docs). Fail closed without it.
        boot_gpu = self._boot_gpu(attest_text)
        if self._expect_gpus and boot_gpu is None:
            raise AttestError("no_boot_gpu_evidence")
        return boot_gpu

    async def _ppcie(
        self, gpu_nonce: bytes, switch_mode: str, plan: GpuPlan
    ) -> tuple[list[GpuEvidence], dict[str, Any] | None]:
        """GPU evidence from AttestGpu and NVSwitch evidence from nvattest, for one nonce, only
        inside a quiet moment: AttestGpu stalls when the GPUs are busy, so it never runs while an
        answer is in flight. dstack sent no boot record (attest_gpu false). AttestGpu runs here
        and for a customer's fresh GPU evidence, one at a time through the GPU gate: a running
        customer collection or its back-off raises GpuBusyError (a recheck answers busy)."""
        attest_gpu = getattr(self._dstack, "attest_gpu_body", None)
        if attest_gpu is None or self._quiet is None:
            raise AttestError("attest_gpu_unavailable")
        async with self._gpu_gate.hold(), self._quiet():
            found, learning = await ppcie.collect(
                attest_gpu,
                gpu_nonce,
                self._switch_runner,
                plan.gpu_count,
                plan.nvswitch_count,
                switch_mode,
                self._switch_learning_stopped,
            )
        if learning is not None and "error" in learning:
            self._switch_learning_stopped = True
        return [GpuEvidence.model_validate(item) for item in found], learning

    async def _app_compose(self) -> str | None:
        """dstack Info's tcb_info.app_compose; None if dstack can't say (never fails a proof)."""
        info = getattr(self._dstack, "info", None)
        if info is None:
            return None
        try:
            tcb = (await info()).get("tcb_info")
            tcb = json.loads(tcb) if isinstance(tcb, str) else tcb
        except (AttestError, ValueError):
            return None
        text = tcb.get("app_compose") if isinstance(tcb, dict) else None
        return text if isinstance(text, str) else None

    async def measure_weights(self, model_release_id: str, manifest_hash: str) -> None:
        """Extends RTMR3 with the weights about to be served (event `trishool.model-weights`,
        payload sorted compact JSON {model_release_id, weights_manifest_hash}), so every later
        quote's event log names them. Raises AttestError if dstack refuses."""
        emit = getattr(self._dstack, "emit_event", None)
        if emit is None:
            raise AttestError("emit_event_unavailable")
        payload = json.dumps(
            {"model_release_id": model_release_id, "weights_manifest_hash": manifest_hash},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        await emit(WEIGHTS_EVENT, payload)

    async def _attest(self, report_data64: bytes) -> tuple[dict[str, Any], str | None]:
        """Parsed Attest object, plus the raw body when the client can return it."""
        body = getattr(self._dstack, "attest_body", None)
        if body is None:
            return await self._dstack.attest(report_data64), None
        text = await body(report_data64)
        return _loads_object(text), text

    @staticmethod
    def _boot_gpu(attest_text: str | None) -> str | None:
        """Exact JSON text of Attest's `boottime_gpu_evidence` (dstack's name for it); None when
        dstack sent none, or the empty list (no GPU, or no record from boot)."""
        if attest_text is None:
            return None
        try:
            text = raw_json_field(attest_text, BOOT_GPU_FIELD)
        except ValueError as exc:
            raise AttestError("dstack_bad_response") from exc
        if text is None or not json.loads(text):
            return None
        return text
