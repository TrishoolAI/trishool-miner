"""GPU setup self-report: what NVML says about the box's GPUs, its confidential-computing settings
(multi-GPU mode, CC feature, environment) and NVLink, sent beside a full GPU proof. Unsigned by
any GPU: the platform compares it with the signed evidence and refuses on a mismatch; it never
replaces that evidence. A missing library, a failing call or a stall gives a named `error`,
never a crash and never a refusal by the box itself."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from trishool_miner.agent.logs import log_event

log = logging.getLogger("trishool_miner.agent.attest")

SETUP_VERSION = 1
MIB = 1024 * 1024
# NVML reads take well under a second on an idle box; the budget covers an nvmlInit that stalls
# on a busy driver, so a join never waits on it for long.
READ_BUDGET_S = 10.0
NVML_SUCCESS = 0
NVML_ERROR_LIBRARY_NOT_FOUND = 12

# NVML's enum values (nvml.h), named so the platform and the admin page read words, not numbers.
_ENVIRONMENTS = {0: "unavailable", 1: "simulation", 2: "production"}
_MULTI_GPU_MODES = {0: "none", 1: "protected_pcie", 2: "nvle"}
_FABRIC_STATES = {0: "not_supported", 1: "not_started", 2: "in_progress", 3: "completed"}
_NVLINK_SWITCH = 2  # NVML_NVLINK_DEVICE_TYPE_SWITCH
_NVLINK_MAX_LINKS = 18  # H100 has 18; NVML answers "invalid argument" past a GPU's last link


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _named(table: dict[int, str], value: int) -> str:
    return table.get(int(value), f"unknown_{int(value)}")


def _on_off(value: int) -> str:
    return "on" if int(value) else "off"


def _checked(nvml: Any, ret: int) -> None:
    if ret != NVML_SUCCESS:
        raise nvml.NVMLError(ret)


def _cc(nvml: Any) -> dict[str, Any] | None:
    """System CC settings. The settings call (driver 550 on) carries the multi-GPU mode; an older
    driver answers only the state call, and a driver with no CC query gives None."""
    try:
        settings = nvml.c_nvmlSystemConfComputeSettings_v1_t()
        settings.version = nvml.nvmlSystemConfComputeSettings_v1
        _checked(nvml, nvml.nvmlSystemGetConfComputeSettings(nvml.byref(settings)))
        values = (settings.environment, settings.ccFeature, settings.devToolsMode)
        multi_gpu: str | None = _named(_MULTI_GPU_MODES, settings.multiGpuMode)
    except nvml.NVMLError:
        try:
            state = nvml.nvmlSystemGetConfComputeState()
        except nvml.NVMLError:
            return None
        values = (state.environment, state.ccFeature, state.devToolsMode)
        multi_gpu = None
    return {
        "environment": _named(_ENVIRONMENTS, values[0]),
        "feature": _on_off(values[1]),
        "devtools": _on_off(values[2]),
        "multi_gpu": multi_gpu,
        "ready": _ready(nvml),
    }


def _ready(nvml: Any) -> bool | None:
    try:
        return bool(nvml.nvmlSystemGetConfComputeGpusReadyState())
    except nvml.NVMLError:
        return None


def _optional_text(nvml: Any, call: str, handle: Any) -> str | None:
    try:
        return _text(getattr(nvml, call)(handle))
    except nvml.NVMLError:
        return None


def _module_id(nvml: Any, handle: Any) -> int | None:
    try:
        return int(nvml.nvmlDeviceGetModuleId(handle))
    except nvml.NVMLError:
        return None


def _pdi(nvml: Any, handle: Any) -> str | None:
    """The chip's platform data identifier, 16 upper-case hex digits: the id NVIDIA's signed
    switch reports list GPUs by. pynvml's own wrapper leaves the struct version 0, which the
    driver refuses, so the call is made here with the version set (driver 580 on)."""
    pdi = nvml.c_nvmlPdi_t()
    pdi.version = nvml.nvmlPdi_v1
    try:
        _checked(nvml, nvml._nvmlGetFunctionPointer("nvmlDeviceGetPdi")(handle, nvml.byref(pdi)))
    except nvml.NVMLError:
        return None
    return f"{int(pdi.value):016X}"


def _fabric(nvml: Any, handle: Any) -> dict[str, Any] | None:
    """NVSwitch fabric registration; None on GPUs with no fabric (PCIe cards, older drivers)."""
    info = nvml.c_nvmlGpuFabricInfo_t()
    try:
        nvml.nvmlDeviceGetGpuFabricInfo(handle, nvml.byref(info))
    except nvml.NVMLError:
        return None
    return {
        "state": _named(_FABRIC_STATES, info.state),
        "status": int(info.status),
        "clique_id": int(info.cliqueId),
        "cluster_uuid": bytes(info.clusterUuid).hex(),
    }


def _nvlinks(nvml: Any, handle: Any, switches: set[str]) -> int:
    """Links up on one GPU; adds the PCI bus id of every NVSwitch a link reaches to `switches`."""
    up = 0
    for link in range(_NVLINK_MAX_LINKS):
        try:
            if not nvml.nvmlDeviceGetNvLinkState(handle, link):
                continue
        except nvml.NVMLError:
            continue
        up += 1
        try:
            if nvml.nvmlDeviceGetNvLinkRemoteDeviceType(handle, link) == _NVLINK_SWITCH:
                switches.add(_text(nvml.nvmlDeviceGetNvLinkRemotePciInfo(handle, link).busId))
        except nvml.NVMLError:
            continue
    return up


def _gpu(nvml: Any, index: int, switches: set[str]) -> dict[str, Any]:
    handle = nvml.nvmlDeviceGetHandleByIndex(index)
    return {
        "index": index,
        "name": _text(nvml.nvmlDeviceGetName(handle)),
        "uuid": _text(nvml.nvmlDeviceGetUUID(handle)),
        "serial": _optional_text(nvml, "nvmlDeviceGetSerial", handle),
        "pdi": _pdi(nvml, handle),
        "module_id": _module_id(nvml, handle),
        "board_part_number": _optional_text(nvml, "nvmlDeviceGetBoardPartNumber", handle),
        "memory_mib": int(nvml.nvmlDeviceGetMemoryInfo(handle).total) // MIB,
        "vbios": _text(nvml.nvmlDeviceGetVbiosVersion(handle)),
        "pci_bus_id": _text(nvml.nvmlDeviceGetPciInfo_v3(handle).busId),
        "nvlinks_up": _nvlinks(nvml, handle, switches),
        "fabric": _fabric(nvml, handle),
    }


def read_gpu_setup(nvml: Any) -> dict[str, Any]:
    """The setup report without `read_ms`. Raises nvml.NVMLError when a required call fails;
    an optional field NVML can't answer is None."""
    nvml.nvmlInit()
    try:
        switches: set[str] = set()
        gpus = [_gpu(nvml, index, switches) for index in range(nvml.nvmlDeviceGetCount())]
        return {
            "v": SETUP_VERSION,
            "source": "nvml",
            "driver": _text(nvml.nvmlSystemGetDriverVersion()),
            "gpu_count": len(gpus),
            "cc": _cc(nvml),
            "gpus": gpus,
            "nvswitch_count": len(switches),
        }
    finally:
        nvml.nvmlShutdown()


def failed(reason: str, read_ms: int) -> dict[str, Any]:
    return {"v": SETUP_VERSION, "source": "nvml", "read_ms": read_ms, "error": reason}


class GpuSetupReader:
    """Reads the setup on a worker thread under a time budget; one read at a time."""

    def __init__(
        self,
        nvml: Any = None,
        budget_s: float = READ_BUDGET_S,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._nvml = nvml
        self._budget_s = budget_s
        self._monotonic = monotonic
        self._busy = threading.Lock()

    def _read(self) -> dict[str, Any] | str:
        if not self._busy.acquire(blocking=False):
            return "nvml_busy"  # an earlier read is still stuck in the driver
        try:
            if self._nvml is None:
                import pynvml  # nvidia-ml-py: ctypes over the driver's libnvidia-ml

                self._nvml = pynvml
            nvml = self._nvml
            try:
                return read_gpu_setup(nvml)
            except nvml.NVMLError as error:
                missing = getattr(error, "value", None) == NVML_ERROR_LIBRARY_NOT_FOUND
                return "nvml_unavailable" if missing else "nvml_failed"
        except ImportError:
            return "nvml_unavailable"
        # The edge of an outside library (CODING_STANDARDS 1a.1): whatever the binding or the
        # driver throws, the report is optional and the proof must still go out.
        except Exception:  # noqa: BLE001
            return "nvml_failed"
        finally:
            self._busy.release()

    async def read(self) -> dict[str, Any]:
        started = self._monotonic()
        try:
            result = await asyncio.wait_for(asyncio.to_thread(self._read), self._budget_s)
        except TimeoutError:
            result = "nvml_timeout"
        read_ms = int((self._monotonic() - started) * 1000)
        if isinstance(result, str):
            log_event(log, "gpu_setup_unavailable", reason=result)
            return failed(result, read_ms)
        return {**result, "read_ms": read_ms}
