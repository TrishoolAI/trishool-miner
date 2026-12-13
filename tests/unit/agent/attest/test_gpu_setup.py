# ruff: noqa: N802, N815  (the fake keeps NVML's own names)
"""The GPU setup self-report sent beside a full GPU proof: NVML's answers on count, board, CC
settings (multi-GPU mode, feature, environment) and NVLink, in words; a named error, never a
crash, when NVML is missing, fails or stalls."""

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from trishool_miner.agent.attest.gpu_setup import (
    _ENVIRONMENTS,
    _FABRIC_STATES,
    _MULTI_GPU_MODES,
    GpuSetupReader,
    read_gpu_setup,
)

VECTOR = json.loads((Path(__file__).parents[3] / "vectors" / "box_protocol_v1.json").read_text())[
    "box_state"
]["gpu_setup"]


class NvmlError(Exception):
    def __init__(self, value: Any = 999) -> None:
        super().__init__(value)
        self.value = value


class Settings:
    def __init__(self) -> None:
        self.version = 0
        self.environment = self.ccFeature = self.devToolsMode = self.multiGpuMode = 0


class FabricInfo:
    def __init__(self) -> None:
        self.clusterUuid = bytes(16)
        self.status = self.cliqueId = self.state = 0


class Pdi:
    def __init__(self) -> None:
        self.version = self.value = 0


class FakeNvml:
    """pynvml as an HGX H100 box answers. ppcie=True: Protected PCIe, production, CC feature off
    (what a PPCIe box shows); False: everything off, as on a non-TEE cloud VM."""

    NVMLError = NvmlError
    c_nvmlSystemConfComputeSettings_v1_t = Settings
    c_nvmlGpuFabricInfo_t = FabricInfo
    c_nvmlPdi_t = Pdi
    nvmlSystemConfComputeSettings_v1 = 0x1000014
    nvmlPdi_v1 = 0x1000010

    def __init__(self, gpus: int = 8, links: int = 18, ppcie: bool = True) -> None:
        self.gpus, self.links, self.ppcie = gpus, links, ppcie
        self.fail_on: set[str] = set()
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)

    def _call(self, name: str) -> None:
        self.calls.append(name)
        if name in self.fail_on:
            raise NvmlError()

    @staticmethod
    def byref(value: Any) -> Any:
        return value

    def nvmlInit(self) -> None:
        self._call("nvmlInit")

    def nvmlShutdown(self) -> None:
        self._call("nvmlShutdown")

    def nvmlSystemGetDriverVersion(self) -> str:
        self._call("nvmlSystemGetDriverVersion")
        return "580.196.07"

    def nvmlSystemGetConfComputeSettings(self, settings: Settings) -> int:
        self._call("nvmlSystemGetConfComputeSettings")
        if self.ppcie:
            settings.environment, settings.multiGpuMode = 2, 1
        return 0

    def nvmlSystemGetConfComputeState(self) -> Any:
        self._call("nvmlSystemGetConfComputeState")
        return SimpleNamespace(environment=2, ccFeature=1, devToolsMode=0)

    def nvmlSystemGetConfComputeGpusReadyState(self) -> int:
        self._call("nvmlSystemGetConfComputeGpusReadyState")
        return 1 if self.ppcie else 0

    def nvmlDeviceGetCount(self) -> int:
        self._call("nvmlDeviceGetCount")
        return self.gpus

    def nvmlDeviceGetHandleByIndex(self, index: int) -> int:
        self._call("nvmlDeviceGetHandleByIndex")
        return index

    def nvmlDeviceGetName(self, handle: int) -> bytes:
        self._call("nvmlDeviceGetName")
        return b"NVIDIA H100 80GB HBM3"

    def nvmlDeviceGetUUID(self, handle: int) -> str:
        self._call("nvmlDeviceGetUUID")
        return f"GPU-{handle}"

    def nvmlDeviceGetSerial(self, handle: int) -> str:
        self._call("nvmlDeviceGetSerial")
        return f"165222000000{handle}"

    def nvmlDeviceGetModuleId(self, handle: int) -> int:
        self._call("nvmlDeviceGetModuleId")
        return handle + 1

    def _nvmlGetFunctionPointer(self, name: str) -> Any:
        def get_pdi(handle: int, pdi: Pdi) -> int:
            self._call(name)
            if pdi.version != self.nvmlPdi_v1:
                return 25  # NVML_ERROR_ARGUMENT_VERSION_MISMATCH
            pdi.value = 0x1A2B3C4D5E6F7000 + handle
            return 0

        assert name == "nvmlDeviceGetPdi"
        return get_pdi

    def nvmlDeviceGetBoardPartNumber(self, handle: int) -> bytes:
        self._call("nvmlDeviceGetBoardPartNumber")
        return b"692-2G520-0200-000"

    def nvmlDeviceGetMemoryInfo(self, handle: int) -> Any:
        self._call("nvmlDeviceGetMemoryInfo")
        return SimpleNamespace(total=81559 * 1024 * 1024)

    def nvmlDeviceGetVbiosVersion(self, handle: int) -> str:
        self._call("nvmlDeviceGetVbiosVersion")
        return "96.00.DB.00.02"

    def nvmlDeviceGetPciInfo_v3(self, handle: int) -> Any:
        self._call("nvmlDeviceGetPciInfo_v3")
        return SimpleNamespace(busId=f"00000000:0{handle}:00.0".encode())

    def nvmlDeviceGetNvLinkState(self, handle: int, link: int) -> int:
        self._call("nvmlDeviceGetNvLinkState")
        if link >= self.links:
            raise NvmlError(2)  # invalid argument: past this GPU's last link
        return 1

    def nvmlDeviceGetNvLinkRemoteDeviceType(self, handle: int, link: int) -> int:
        self._call("nvmlDeviceGetNvLinkRemoteDeviceType")
        return 2  # switch

    def nvmlDeviceGetNvLinkRemotePciInfo(self, handle: int, link: int) -> Any:
        self._call("nvmlDeviceGetNvLinkRemotePciInfo")
        # HGX H100: 4 NVSwitches, each GPU's 18 links spread over all four.
        return SimpleNamespace(busId=f"00000000:1{link % 4}:00.0".encode())

    def nvmlDeviceGetGpuFabricInfo(self, handle: int, info: FabricInfo) -> int:
        self._call("nvmlDeviceGetGpuFabricInfo")
        info.state, info.cliqueId = 3, 7
        return 0


def test_reads_count_board_cc_settings_and_nvlink_of_a_ppcie_box() -> None:
    setup = read_gpu_setup(FakeNvml())

    assert setup["v"] == 1
    assert setup["source"] == "nvml"
    assert setup["driver"] == "580.196.07"
    assert setup["gpu_count"] == 8
    assert setup["cc"] == {
        "environment": "production",
        "feature": "off",
        "devtools": "off",
        "multi_gpu": "protected_pcie",
        "ready": True,
    }
    assert setup["nvswitch_count"] == 4
    assert setup["gpus"][0] == {
        "index": 0,
        "name": "NVIDIA H100 80GB HBM3",
        "uuid": "GPU-0",
        "serial": "1652220000000",
        "pdi": "1A2B3C4D5E6F7000",
        "module_id": 1,
        "board_part_number": "692-2G520-0200-000",
        "memory_mib": 81559,
        "vbios": "96.00.DB.00.02",
        "pci_bus_id": "00000000:00:00.0",
        "nvlinks_up": 18,
        "fabric": {"state": "completed", "status": 0, "clique_id": 7, "cluster_uuid": "0" * 32},
    }


def test_a_non_tee_box_reads_every_field_with_cc_off() -> None:
    setup = read_gpu_setup(FakeNvml(gpus=2, ppcie=False))

    assert setup["cc"] == {
        "environment": "unavailable",
        "feature": "off",
        "devtools": "off",
        "multi_gpu": "none",
        "ready": False,
    }
    assert setup["gpu_count"] == 2


def test_an_older_driver_without_the_settings_call_reads_cc_state_and_no_multi_gpu_mode() -> None:
    nvml = FakeNvml()
    nvml.fail_on = {"nvmlSystemGetConfComputeSettings"}

    setup = read_gpu_setup(nvml)

    assert setup["cc"]["multi_gpu"] is None
    assert setup["cc"]["feature"] == "on"


def test_a_driver_with_no_cc_query_reports_cc_as_null() -> None:
    nvml = FakeNvml()
    nvml.fail_on = {"nvmlSystemGetConfComputeSettings", "nvmlSystemGetConfComputeState"}

    assert read_gpu_setup(nvml)["cc"] is None


def test_a_gpu_without_nvlink_or_fabric_reports_zero_links_and_no_fabric() -> None:
    nvml = FakeNvml(gpus=1, links=0)
    nvml.fail_on = {"nvmlDeviceGetGpuFabricInfo"}

    setup = read_gpu_setup(nvml)

    assert setup["gpus"][0]["nvlinks_up"] == 0
    assert setup["gpus"][0]["fabric"] is None
    assert setup["nvswitch_count"] == 0


@pytest.mark.parametrize(
    ("optional", "field"),
    [
        ("nvmlDeviceGetBoardPartNumber", "board_part_number"),
        ("nvmlDeviceGetSerial", "serial"),
        ("nvmlDeviceGetPdi", "pdi"),
        ("nvmlDeviceGetModuleId", "module_id"),
    ],
)
def test_an_optional_gpu_field_nvml_cannot_give_is_null_and_the_report_still_goes_out(
    optional: str, field: str
) -> None:
    nvml = FakeNvml()
    nvml.fail_on = {optional}

    setup = read_gpu_setup(nvml)

    assert setup["gpu_count"] == 8
    assert setup["gpus"][0][field] is None


def test_a_ready_state_nvml_cannot_give_is_null() -> None:
    nvml = FakeNvml()
    nvml.fail_on = {"nvmlSystemGetConfComputeGpusReadyState"}

    assert read_gpu_setup(nvml)["cc"]["ready"] is None


def test_a_settings_call_that_answers_an_error_code_falls_back_to_the_state_call() -> None:
    """pynvml's settings call returns NVML's code instead of raising: non-zero is an error."""

    class Coded(FakeNvml):
        def nvmlSystemGetConfComputeSettings(self, settings: Settings) -> int:
            return 3  # not supported

    assert read_gpu_setup(Coded())["cc"]["multi_gpu"] is None


def test_always_shuts_nvml_down_after_a_read() -> None:
    nvml = FakeNvml()
    nvml.fail_on = {"nvmlDeviceGetUUID"}

    with pytest.raises(NvmlError):
        read_gpu_setup(nvml)

    assert nvml.calls[-1] == "nvmlShutdown"


def test_holds_no_floats() -> None:
    setup = read_gpu_setup(FakeNvml())

    values = [*setup.values(), *setup["gpus"][0].values(), *setup["cc"].values()]
    assert not any(isinstance(value, float) for value in values)


async def test_the_reader_adds_how_long_the_read_took() -> None:
    ticks = iter([10.0, 10.25])

    setup = await GpuSetupReader(FakeNvml(), monotonic=lambda: next(ticks)).read()

    assert setup["read_ms"] == 250
    assert "error" not in setup


@pytest.mark.parametrize(
    "failing", ["nvmlInit", "nvmlDeviceGetCount", "nvmlDeviceGetUUID", "nvmlDeviceGetPciInfo_v3"]
)
async def test_a_required_call_failing_gives_nvml_failed(failing: str) -> None:
    nvml = FakeNvml()
    nvml.fail_on = {failing}

    setup = await GpuSetupReader(nvml).read()

    assert setup["error"] == "nvml_failed"
    assert set(setup) == {"v", "source", "read_ms", "error"}


async def test_a_missing_libnvidia_ml_gives_nvml_unavailable() -> None:
    class Missing(FakeNvml):
        def nvmlInit(self) -> None:
            raise NvmlError(12)  # NVML_ERROR_LIBRARY_NOT_FOUND

    assert (await GpuSetupReader(Missing()).read())["error"] == "nvml_unavailable"


@pytest.mark.parametrize("error", [AttributeError, RuntimeError, ValueError])
async def test_any_other_error_from_the_binding_gives_nvml_failed_never_a_crash(
    error: type[BaseException],
) -> None:
    class Broken(FakeNvml):
        def nvmlDeviceGetVbiosVersion(self, handle: Any) -> str:
            raise error

    assert (await GpuSetupReader(Broken()).read())["error"] == "nvml_failed"


async def test_a_read_past_the_budget_gives_nvml_timeout() -> None:
    release = threading.Event()

    class Stuck(FakeNvml):
        def nvmlInit(self) -> None:
            release.wait(5)

    setup = await GpuSetupReader(Stuck(), budget_s=0.01).read()
    release.set()

    assert setup["error"] == "nvml_timeout"


async def test_a_read_while_an_earlier_one_is_stuck_gives_nvml_busy() -> None:
    release = threading.Event()

    class Stuck(FakeNvml):
        def nvmlInit(self) -> None:
            release.wait(5)

    reader = GpuSetupReader(Stuck(), budget_s=0.01)
    await reader.read()

    setup = await reader.read()
    release.set()

    assert setup["error"] == "nvml_busy"


def test_the_shared_vector_holds_what_the_box_sends() -> None:
    """The platform copies this vector: the box's report and enum words must match it exactly."""
    sent = {**read_gpu_setup(FakeNvml(gpus=2)), "read_ms": 412}

    assert sent == VECTOR["ppcie_box"]
    assert list(_ENVIRONMENTS.values()) == VECTOR["environment"]
    assert list(_MULTI_GPU_MODES.values()) == VECTOR["multi_gpu"]
    assert list(_FABRIC_STATES.values()) == VECTOR["fabric_state"]


def test_every_gpu_carries_its_own_identifiers_to_match_one_signed_report() -> None:
    gpus = read_gpu_setup(FakeNvml())["gpus"]

    for name in ("uuid", "serial", "pdi", "module_id", "pci_bus_id"):
        assert len({gpu[name] for gpu in gpus}) == len(gpus), name
