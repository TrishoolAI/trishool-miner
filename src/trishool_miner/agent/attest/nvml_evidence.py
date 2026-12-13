"""NVIDIA evidence from each GPU over the GPU nonce, through NVML (the same calls NVIDIA's own
attestation SDK makes): the signed attestation report and its certificate chain, base64, in
the shape NVIDIA's remote verifier takes. Used where no dstack boot record proves the GPUs."""

from __future__ import annotations

import base64
from typing import Any

from trishool_miner.agent.attest.dstack import AttestError

NONCE_BYTES = 32


def _architectures(nvml: Any) -> dict[int, str]:
    return {
        nvml.NVML_DEVICE_ARCH_HOPPER: "HOPPER",
        nvml.NVML_DEVICE_ARCH_BLACKWELL: "BLACKWELL",
    }


def _b64(raw: Any, size: int) -> str:
    return base64.b64encode(bytes(raw[:size])).decode()


def gpu_evidence(nonce: bytes, nvml: Any = None) -> list[dict[str, str]]:
    """One {arch, certificate, evidence} per GPU. All GPUs must be one known architecture."""
    if len(nonce) != NONCE_BYTES:
        raise ValueError("the GPU nonce must be 32 bytes")
    if nvml is None:
        import pynvml as nvml  # loads the driver library only when proving
    try:
        nvml.nvmlInit()
    except Exception as error:  # NVML raises its own NVMLError subclasses, one per code
        raise AttestError("gpu_evidence_unavailable") from error
    try:
        return _collect(nonce, nvml)
    finally:
        nvml.nvmlShutdown()


def _collect(nonce: bytes, nvml: Any) -> list[dict[str, str]]:
    names = _architectures(nvml)
    items: list[dict[str, str]] = []
    try:
        for index in range(nvml.nvmlDeviceGetCount()):
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            arch = names.get(nvml.nvmlDeviceGetArchitecture(handle))
            if arch is None:
                raise AttestError("gpu_evidence_unavailable")
            report = nvml.nvmlDeviceGetConfComputeGpuAttestationReport(handle, nonce)
            chain = nvml.nvmlDeviceGetConfComputeGpuCertificate(handle)
            items.append(
                {
                    "arch": arch,
                    "certificate": _b64(chain.attestationCertChain, chain.attestationCertChainSize),
                    "evidence": _b64(report.attestationReport, report.attestationReportSize),
                }
            )
    except AttestError:
        raise
    except Exception as error:  # NVMLError: CC off, no GPU, driver too old
        raise AttestError("gpu_evidence_unavailable") from error
    if not items or len({item["arch"] for item in items}) != 1:
        raise AttestError("gpu_evidence_unavailable")
    return items
