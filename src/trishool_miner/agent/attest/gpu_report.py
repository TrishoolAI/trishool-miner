"""GPU self-report for an operator-attested box: NVML's own answers about every GPU (never parsed
nvidia-smi text), with the platform's nonce echoed, for the box key to sign inside the statement.
It is not hardware-signed: a GPU with confidential computing off signs nothing. A read that
fails or hangs gives None with one log line, never a refusal."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

from trishool_miner.agent.logs import log_event

log = logging.getLogger("trishool_miner.agent.attest")

REPORT_VERSION = 1
MIB = 1024 * 1024
# The first nvmlInit can stall on a GPU busy serving; the recheck must still answer in time.
READ_BUDGET_S = 20.0


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _cuda_version(packed: int) -> str:
    """NVML packs the CUDA driver version as major * 1000 + minor * 10."""
    return f"{packed // 1000}.{(packed % 1000) // 10}"


def _cuda(nvml: Any) -> str:
    """Not _v2: it reads libcuda, which the agent image doesn't carry (N61, Not Found). Optional:
    "" when NVML can't say, so one field never drops the whole report."""
    try:
        return _cuda_version(int(nvml.nvmlSystemGetCudaDriverVersion()))
    except nvml.NVMLError:
        return ""


def _cc_state(nvml: Any) -> dict[str, int] | None:
    try:
        state = nvml.nvmlSystemGetConfComputeState()
    except nvml.NVMLError:
        return None  # drivers or GPUs without confidential computing
    return {
        "environment": int(state.environment),
        "feature": int(state.ccFeature),
        "devtools": int(state.devToolsMode),
    }


def _gpu(nvml: Any, index: int) -> dict[str, Any]:
    handle = nvml.nvmlDeviceGetHandleByIndex(index)
    pci = nvml.nvmlDeviceGetPciInfo_v3(handle)
    return {
        "index": index,
        "name": _text(nvml.nvmlDeviceGetName(handle)),
        "uuid": _text(nvml.nvmlDeviceGetUUID(handle)),
        "memory_mib": int(nvml.nvmlDeviceGetMemoryInfo(handle).total) // MIB,
        "vbios": _text(nvml.nvmlDeviceGetVbiosVersion(handle)),
        "pci_bus_id": _text(pci.busId),
        "pci_device_id": f"0x{int(pci.pciDeviceId):08x}",
        "pci_subsystem_id": f"0x{int(pci.pciSubSystemId):08x}",
    }


def read_gpu_report(nvml: Any, nonce: str) -> dict[str, Any]:
    """The report for `nonce`. Raises nvml.NVMLError when NVML can't answer."""
    nvml.nvmlInit()
    try:
        return {
            "v": REPORT_VERSION,
            "source": "nvml",
            "nonce": nonce,
            "driver": _text(nvml.nvmlSystemGetDriverVersion()),
            "cuda": _cuda(nvml),
            "cc": _cc_state(nvml),
            "gpus": [_gpu(nvml, index) for index in range(nvml.nvmlDeviceGetCount())],
        }
    finally:
        nvml.nvmlShutdown()


class GpuReportReader:
    """Reads the report on a worker thread under a time budget; one read at a time."""

    def __init__(self, nvml: Any = None, budget_s: float = READ_BUDGET_S) -> None:
        self._nvml = nvml
        self._budget_s = budget_s
        self._busy = threading.Lock()

    def _lib(self) -> Any:
        if self._nvml is None:
            import pynvml  # nvidia-ml-py: ctypes over the driver's libnvidia-ml

            self._nvml = pynvml
        return self._nvml

    def _read(self, nonce: str) -> dict[str, Any] | None:
        if not self._busy.acquire(blocking=False):
            log_event(log, "gpu_report_unavailable", reason="nvml_busy")
            return None  # an earlier read is still stuck in the driver
        try:
            nvml = self._lib()
            try:
                return read_gpu_report(nvml, nonce)
            except nvml.NVMLError as error:
                log_event(log, "gpu_report_unavailable", reason="nvml_failed", error=str(error))
                return None
        # The edge of an outside library (CODING_STANDARDS 1a.1): whatever the binding or the
        # driver throws, the report is optional and the proof must still go out.
        except Exception as error:  # noqa: BLE001
            log_event(
                log, "gpu_report_unavailable", reason="nvml_failed", error=type(error).__name__
            )
            return None
        finally:
            self._busy.release()

    async def read(self, nonce: str) -> dict[str, Any] | None:
        try:
            return await asyncio.wait_for(asyncio.to_thread(self._read, nonce), self._budget_s)
        except TimeoutError:
            log_event(log, "gpu_report_unavailable", reason="nvml_timeout")
            return None
