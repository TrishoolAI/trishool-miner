# ruff: noqa: N802  (the fake keeps NVML's own function names)
"""The GPU self-report of an operator-attested box: NVML's own answers (never nvidia-smi text) for
every GPU, the platform's nonce echoed, integers and text only; None with a reason when NVML
can't be read, never a refusal."""

from types import SimpleNamespace
from typing import Any

import pytest

from trishool_miner.agent.attest.gpu_report import GpuReportReader, read_gpu_report

NONCE = "n-gpu-1"


class NvmlError(Exception):
    pass


class FakeNvml:
    """pynvml as one CC-off H100 answers, bytes where pynvml gives bytes."""

    NVMLError = NvmlError

    def __init__(self, gpus: int = 1) -> None:
        self.gpus = gpus
        self.calls: list[str] = []
        self.fail_on: str | None = None

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)

    def _call(self, name: str) -> None:
        self.calls.append(name)
        if name == self.fail_on:
            raise NvmlError(name)

    def nvmlInit(self) -> None:
        self._call("nvmlInit")

    def nvmlShutdown(self) -> None:
        self._call("nvmlShutdown")

    def nvmlSystemGetDriverVersion(self) -> str:
        self._call("nvmlSystemGetDriverVersion")
        return "580.196.07"

    def nvmlSystemGetCudaDriverVersion(self) -> int:
        self._call("nvmlSystemGetCudaDriverVersion")
        return 13000

    def nvmlSystemGetCudaDriverVersion_v2(self) -> int:
        # The agent image carries no libcuda, which _v2 reads: NVML answers Not Found (N61).
        self._call("nvmlSystemGetCudaDriverVersion_v2")
        raise NvmlError("Not Found")

    def nvmlSystemGetConfComputeState(self) -> Any:
        self._call("nvmlSystemGetConfComputeState")
        return SimpleNamespace(environment=0, ccFeature=0, devToolsMode=0)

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
        return f"GPU-00000000-0000-0000-0000-00000000000{handle + 1}"

    def nvmlDeviceGetMemoryInfo(self, handle: int) -> Any:
        self._call("nvmlDeviceGetMemoryInfo")
        return SimpleNamespace(total=81559 * 1024 * 1024, used=0, free=0)

    def nvmlDeviceGetVbiosVersion(self, handle: int) -> str:
        self._call("nvmlDeviceGetVbiosVersion")
        return "96.00.DB.00.02"

    def nvmlDeviceGetPciInfo_v3(self, handle: int) -> Any:
        self._call("nvmlDeviceGetPciInfo_v3")
        return SimpleNamespace(
            busId=f"00000000:0{handle + 4}:00.0".encode(),
            pciDeviceId=0x233010DE,
            pciSubSystemId=0x16C110DE,
        )


GPU_0 = {
    "index": 0,
    "name": "NVIDIA H100 80GB HBM3",
    "uuid": "GPU-00000000-0000-0000-0000-000000000001",
    "memory_mib": 81559,
    "vbios": "96.00.DB.00.02",
    "pci_bus_id": "00000000:04:00.0",
    "pci_device_id": "0x233010de",
    "pci_subsystem_id": "0x16c110de",
}


def test_reads_every_gpu_through_nvml_and_echoes_the_nonce() -> None:
    report = read_gpu_report(FakeNvml(), NONCE)

    assert report == {
        "v": 1,
        "source": "nvml",
        "nonce": NONCE,
        "driver": "580.196.07",
        "cuda": "13.0",
        "cc": {"environment": 0, "feature": 0, "devtools": 0},
        "gpus": [GPU_0],
    }


def test_reads_the_cuda_version_without_libcuda_in_the_image() -> None:
    """N61: on a real box the agent container has no libcuda, so the version comes from the
    kernel driver, never from the call that needs the library."""
    nvml = FakeNvml()

    report = read_gpu_report(nvml, NONCE)

    assert report["cuda"] == "13.0"
    assert "nvmlSystemGetCudaDriverVersion_v2" not in nvml.calls


def test_a_cuda_version_nvml_cannot_give_is_empty_and_the_report_still_goes_out() -> None:
    """One optional field never drops the report: "" is still text, as the contract wants."""
    nvml = FakeNvml()
    nvml.fail_on = "nvmlSystemGetCudaDriverVersion"

    report = read_gpu_report(nvml, NONCE)

    assert report["cuda"] == ""
    assert report["gpus"] == [GPU_0]


def test_lists_gpus_in_index_order() -> None:
    report = read_gpu_report(FakeNvml(gpus=2), NONCE)

    assert [gpu["index"] for gpu in report["gpus"]] == [0, 1]
    assert report["gpus"][1]["uuid"].endswith("2")


def test_a_driver_without_cc_support_reports_cc_as_null() -> None:
    nvml = FakeNvml()
    nvml.fail_on = "nvmlSystemGetConfComputeState"

    report = read_gpu_report(nvml, NONCE)

    assert report["cc"] is None


def test_always_shuts_nvml_down_after_a_read() -> None:
    nvml = FakeNvml()

    read_gpu_report(nvml, NONCE)

    assert nvml.calls[0] == "nvmlInit"
    assert nvml.calls[-1] == "nvmlShutdown"


def test_holds_no_floats() -> None:
    report = read_gpu_report(FakeNvml(), NONCE)

    values = [*report.values(), *report["gpus"][0].values(), *report["cc"].values()]
    assert not any(isinstance(value, float) for value in values)


@pytest.mark.parametrize(
    "failing", ["nvmlInit", "nvmlDeviceGetCount", "nvmlDeviceGetUUID", "nvmlDeviceGetPciInfo_v3"]
)
async def test_an_nvml_failure_gives_none_and_one_reason(failing: str) -> None:
    nvml = FakeNvml()
    nvml.fail_on = failing

    assert await GpuReportReader(nvml).read(NONCE) is None


@pytest.mark.parametrize(
    "error",
    [AttributeError, UnicodeDecodeError("utf-8", b"\xff", 0, 1, "x"), RuntimeError, ImportError],
)
async def test_any_other_error_while_reading_gives_none_never_a_broken_proof(
    error: BaseException | type[BaseException],
) -> None:
    """The report is optional: whatever NVML or its binding throws, the proof still goes out."""

    class Broken(FakeNvml):
        def nvmlDeviceGetVbiosVersion(self, handle: Any) -> bytes:
            raise error

    assert await GpuReportReader(Broken()).read(NONCE) is None


async def test_the_reader_reads_off_the_event_loop() -> None:
    assert await GpuReportReader(FakeNvml()).read(NONCE) == read_gpu_report(FakeNvml(), NONCE)


async def test_a_stuck_driver_gives_none_after_the_budget() -> None:
    class Stuck(FakeNvml):
        def nvmlInit(self) -> None:
            import time

            time.sleep(0.2)

    assert await GpuReportReader(Stuck(), budget_s=0.01).read(NONCE) is None
