"""Evidence for an operator-attested box (TRISHOOL_TEE_MODE=operator): a statement of the box's
facts, signed by the box key and bound to the challenge by the v1 report_data. It never talks
to dstack. Missing or malformed image digests, or no GPUs on a box that expects them, refuse the
challenge. GPU evidence and the TPM quote are optional: their absence is `null`, never a refusal.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol

from trishool_miner.agent.attest.box_key import BoxKey
from trishool_miner.agent.attest.dstack import AttestError
from trishool_miner.agent.attest.gpu import Runner, gpu_inventory
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.logs import log_event
from trishool_miner.protocol import binding, orders, signing
from trishool_miner.protocol.messages import OPERATOR_ATTESTED_FORMAT, without_floats
from trishool_miner.protocol.objects import Hardware, WeightHashes

log = logging.getLogger("trishool_miner.agent.attest")

FORMAT = OPERATOR_ATTESTED_FORMAT
PURPOSE = "trishool.operator.evidence.v1"
GPU_EVIDENCE_FORMAT = "nvidia-nvattest-collect-evidence-json-v1"
IMAGE_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}\Z")
FACTS_QUERY = "index,name,uuid,memory.total,driver_version"
EXIT_NOT_FOUND = 127

HostFacts = Callable[[], dict[str, Any]]


class GpuReportSource(Protocol):
    async def read(self, nonce: str) -> dict[str, Any] | None: ...


class GpuSetupSource(Protocol):
    async def read(self) -> dict[str, Any]: ...


# What identifies one physical GPU: the signed statement is published whole, so these stay home.
GPU_IDENTIFIERS = ("serial", "pdi")


def topology_only(setup: dict[str, Any]) -> dict[str, Any]:
    """The NVML setup report without each GPU's serial number and PDI."""
    if "gpus" not in setup:
        return setup
    gpus = [
        {key: value for key, value in gpu.items() if key not in GPU_IDENTIFIERS}
        for gpu in setup["gpus"]
    ]
    return {**setup, "gpus": gpus}


def read_host_facts(proc: Path, data_dir: Path) -> dict[str, Any]:
    """CPU model and physical cores, total RAM, and the data disk's size and free space."""
    try:
        cpuinfo = (proc / "cpuinfo").read_text()
        meminfo = (proc / "meminfo").read_text()
        disk = os.statvfs(data_dir)
    except OSError as exc:
        raise AttestError("host_facts_unavailable") from exc
    model = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
    memory_kb = re.search(r"^MemTotal:\s*(\d+)\s*kB", meminfo, re.MULTILINE)
    if model is None or memory_kb is None:
        raise AttestError("host_facts_unavailable")
    return {
        "cpu": {"model": model.group(1).strip(), "cores": _physical_cores(cpuinfo)},
        "memory_bytes": int(memory_kb.group(1)) * 1024,
        "disk": {
            "total_bytes": disk.f_blocks * disk.f_frsize,
            "free_bytes": disk.f_bavail * disk.f_frsize,
        },
    }


def _physical_cores(cpuinfo: str) -> int:
    """Distinct (socket, core) pairs; the logical CPU count where the kernel lists no cores."""
    cores: set[tuple[str, str]] = set()
    logical = 0
    for block in cpuinfo.strip().split("\n\n"):
        fields = dict(
            (name.strip(), value.strip())
            for name, _, value in (line.partition(":") for line in block.splitlines())
        )
        if "processor" in fields:
            logical += 1
        if "core id" in fields:
            cores.add((fields.get("physical id", "0"), fields["core id"]))
    return len(cores) or logical


def parse_gpu_facts(output: str) -> list[dict[str, Any]]:
    """`nvidia-smi --query-gpu=FACTS_QUERY` lines as the statement's `gpus`, in index order."""
    found: list[tuple[int, dict[str, Any]]] = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 5 or not parts[0].isdigit() or not parts[-2].isdigit():
            continue
        found.append(
            (
                int(parts[0]),
                {
                    "name": ",".join(parts[1:-3]),
                    "uuid": parts[-3],
                    "memory_mib": int(parts[-2]),
                    "driver": parts[-1],
                },
            )
        )
    return [facts for _, facts in sorted(found, key=lambda item: item[0])]


def parse_nvattest(code: int, output: str) -> tuple[list[Any] | None, str]:
    """The `evidences` list of `nvattest collect-evidence --format json`, or None and why."""
    if code == EXIT_NOT_FOUND:
        return None, "nvattest_missing"
    if code != 0:
        return None, "nvattest_failed"
    try:
        parsed = json.loads(output)
    except ValueError:
        return None, "nvattest_bad_output"
    if not isinstance(parsed, dict) or parsed.get("result_code") != 0:
        return None, "nvattest_no_evidence"
    evidences = parsed.get("evidences")
    if not isinstance(evidences, list) or not evidences:
        # What a GPU with confidential computing off answers: it has no report to sign.
        return None, "nvattest_no_evidence"
    return evidences, "ok"


class OperatorEvidenceCollector:
    """Same interface and nonce rules as EvidenceCollector, for a box with no TEE."""

    # served.tee: no TEE, whatever it has proved.
    served_tee: str | None = "none"

    def __init__(
        self,
        keys: BoxKeys,
        box_key: BoxKey,
        images: dict[str, str],
        gpu_runner: Runner,
        host_facts: HostFacts,
        weight_report: Callable[[], Awaitable[dict[str, Any]]] | None = None,
        served_model: Callable[[], Awaitable[str | None]] | None = None,
        expect_gpus: bool = True,
        clock_ms: Callable[[], int] | None = None,
        gpu_report: GpuReportSource | None = None,
        gpu_setup: GpuSetupSource | None = None,
    ) -> None:
        self._keys = keys
        self._box_key = box_key
        # None: a box built before the self-report, whose statement has no `gpu_report` key.
        self._gpu_report = gpu_report
        # None: no `gpu_setup` key, for a platform that doesn't accept it yet.
        self._gpu_setup = gpu_setup
        self._images = dict(images)
        self._gpu_runner = gpu_runner
        self._host_facts = host_facts
        self._weight_report = weight_report
        self._served_model = served_model
        self._expect_gpus = expect_gpus
        self._clock_ms = clock_ms or (lambda: time.time_ns() // 1_000_000)
        self._seen_nonces: set[str] = set()

    def set_image_digest(self, name: str, digest: str) -> None:
        """The launcher swapped an image (v1 box): later statements name the running one."""
        self._images[name] = digest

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
        switch_evidence: str = "required",
    ) -> dict[str, Any]:
        """Same call as the TEE collector's (the line client and the runtime pass `full_gpu` and
        `switch_evidence` to whichever collector the box has). Both are ignored here: an operator
        box sends its GPU self-report every time and has no NVSwitch (ppcie) evidence."""
        self.check_nonce(nonce, expires_at)
        images = self._checked_images()
        digest = binding.report_data(nonce, self._keys.session_pubkey, model_release_id)
        gpus = await self._gpu_facts()
        if self._expect_gpus and not gpus:
            raise AttestError("no_gpus")
        statement = {
            "purpose": PURPOSE,
            "box_key": self._box_key.public_text,
            "session_key": signing.to_text(self._keys.session_pubkey),
            "report_data": digest.hex(),
            "images": images,
            "gpus": gpus,
            "gpu_evidence": await self._gpu_evidence(digest) if gpus else None,
            **self._host_facts(),
            # A TPM quote needs the TPM device in the container and an attestation key the
            # platform can check; neither exists yet, so the field is always null for now.
            "tpm": None,
        }
        if self._gpu_report is not None:
            # NVML's own answers, echoing the nonce; signed below with the rest (not by the GPU).
            statement["gpu_report"] = await self._gpu_report.read(nonce) if gpus else None
        if self._gpu_setup is not None:
            # NVLinks and fabric as NVML sees them, for the platform to compare with the layout.
            statement["gpu_setup"] = topology_only(await self._gpu_setup.read()) if gpus else None
        weights = (
            WeightHashes.model_validate(await self._weight_report())
            if self._weight_report
            else WeightHashes()
        )
        evidence = {
            "format": FORMAT,
            "report_data": digest.hex(),
            "model_release_id": model_release_id,
            "operator_attestation": self._box_key.sign_object(without_floats(statement)),
            "gpu_inventory": [
                item.model_dump(mode="json", exclude_none=True) for item in await self.hardware()
            ],
            "weight_hashes": weights.model_dump(mode="json"),
            "served_model": await self._served_model() if self._served_model else None,
        }
        return without_floats(evidence)  # type: ignore[no-any-return]

    async def measure_weights(self, model_release_id: str, manifest_hash: str) -> None:
        """No measurement register without a TEE; the runtime carries on without the event."""
        raise AttestError("emit_event_unavailable")

    def _checked_images(self) -> dict[str, str]:
        if set(self._images) != {"agent", "engine"} or not all(
            IMAGE_DIGEST.match(value) for value in self._images.values()
        ):
            raise AttestError("image_digest_missing")
        return dict(self._images)

    async def _gpu_facts(self) -> list[dict[str, Any]]:
        code, output = await self._gpu_runner(
            ["nvidia-smi", f"--query-gpu={FACTS_QUERY}", "--format=csv,noheader,nounits"]
        )
        return parse_gpu_facts(output) if code == 0 else []

    async def _gpu_evidence(self, digest: bytes) -> dict[str, Any] | None:
        nonce = binding.gpu_nonce_hex(digest)
        code, output = await self._gpu_runner(
            [
                "nvattest",
                "collect-evidence",
                "--device",
                "gpu",
                "--nonce",
                nonce,
                "--format",
                "json",
            ]
        )
        evidences, reason = parse_nvattest(code, output)
        if evidences is None:
            log_event(log, "operator_gpu_evidence_unavailable", reason=reason)
            return None
        return {
            "vendor": "nvidia",
            "format": GPU_EVIDENCE_FORMAT,
            "nonce": nonce,
            "evidence_json": evidences,
        }
