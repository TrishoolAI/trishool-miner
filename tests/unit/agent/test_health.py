# ruff: noqa: N802  (the fake keeps NVML's own function names)
"""Whole-box health for the heartbeat (night7): NVML for the GPU, /proc for the machine. Whole
numbers only; a failing reader drops only its own fields, and never blocks the heartbeat."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from trishool_miner.agent.health import MachineReader, NvmlReader
from trishool_miner.protocol import messages
from trishool_miner.protocol.errors import ProtocolError


class FakeNvml:
    NVML_TEMPERATURE_GPU = 0
    NVML_MEMORY_ERROR_TYPE_UNCORRECTED = 1
    NVML_VOLATILE_ECC = 0

    def __init__(self, gpus: list[dict], fail: bool = False, block: threading.Event | None = None):
        self.gpus, self.fail, self.block, self.inits = gpus, fail, block, 0

    def nvmlInit(self):
        self.inits += 1
        if self.block is not None:
            self.block.wait(5)
        if self.fail:
            raise RuntimeError("NVML_ERROR_DRIVER_NOT_LOADED")

    def nvmlDeviceGetCount(self):
        return len(self.gpus)

    def nvmlDeviceGetHandleByIndex(self, i):
        return self.gpus[i]

    def nvmlDeviceGetUtilizationRates(self, h):
        return SimpleNamespace(gpu=h["util"])

    def nvmlDeviceGetMemoryInfo(self, h):
        return SimpleNamespace(used=h["used"], total=h["total"])

    def nvmlDeviceGetTemperature(self, h, _kind):
        return h["temp"]

    def nvmlDeviceGetPowerUsage(self, h):
        return h["mw"]

    def nvmlDeviceGetCurrentClocksEventReasons(self, h):
        return h["reasons"]

    def nvmlDeviceGetTotalEccErrors(self, h, _kind, _counter):
        return h["ecc"]


GIB = 1024**3


def test_two_gpus_are_read_as_one_box():
    nv = FakeNvml(
        [
            {
                "util": 90,
                "used": 60 * GIB,
                "total": 80 * GIB,
                "temp": 70,
                "mw": 500_000,
                "reasons": 0x40,
                "ecc": 0,
            },
            {
                "util": 50,
                "used": 20 * GIB,
                "total": 80 * GIB,
                "temp": 61,
                "mw": 300_500,
                "reasons": 0x0,
                "ecc": 2,
            },
        ]
    )

    got = asyncio.run(NvmlReader(nv).read())

    assert got == {
        "gpu_util_pct": 70,
        "gpu_mem_used_mib": 80 * 1024,
        "gpu_mem_total_mib": 160 * 1024,
        "gpu_temp_c": 70,
        "gpu_power_w": 800,
        "gpu_throttle_thermal": 1,
        "gpu_throttle_power": 0,
        "gpu_ecc_errors": 2,
    }


def test_handles_are_opened_once():
    nv = FakeNvml(
        [{"util": 1, "used": 0, "total": GIB, "temp": 30, "mw": 1000, "reasons": 0, "ecc": 0}]
    )
    reader = NvmlReader(nv)

    asyncio.run(reader.read())
    asyncio.run(reader.read())

    assert nv.inits == 1


def test_nvml_failing_drops_only_the_gpu_fields():
    assert asyncio.run(NvmlReader(FakeNvml([], fail=True)).read()) == {}


def test_a_stuck_nvml_never_blocks_the_heartbeat_and_reads_never_pile_up(monkeypatch):
    import trishool_miner.agent.health as health

    monkeypatch.setattr(health, "NVML_DEADLINE_S", 0.05)
    gate = threading.Event()
    nv = FakeNvml(
        [{"util": 1, "used": 0, "total": GIB, "temp": 30, "mw": 1000, "reasons": 0, "ecc": 0}],
        block=gate,
    )
    reader = NvmlReader(nv)

    async def two():
        return await reader.read(), await reader.read()

    first, second = asyncio.run(two())
    gate.set()

    assert (first, second) == ({}, {})
    assert nv.inits == 1  # the second read skipped while the first was stuck in the driver


def test_machine_cpu_ram_and_disk():
    stats = iter(["cpu  100 0 100 800 0 0 0 0\n", "cpu  150 0 150 850 0 0 0 0\n"])
    files = {"/proc/meminfo": "MemTotal:       65536000 kB\nMemAvailable:   40960000 kB\n"}
    reader = MachineReader(read_file=lambda p: next(stats) if p == "/proc/stat" else files[p])

    first = reader.read()
    second = reader.read()

    assert "box_cpu_pct" not in first  # needs two samples
    assert second["box_cpu_pct"] == 67
    assert second["box_ram_used_mib"] == (65536000 - 40960000) // 1024
    assert second["box_disk_free_gib"] >= 0


def test_a_heartbeat_with_every_health_field_is_one_the_platform_accepts():
    body = {"in_flight": 3, "kv_cache_pct": 50, **dict.fromkeys(messages.HEALTH_FIELDS, 7)}
    messages.check_body("heartbeat", body)  # raises on anything the protocol refuses


def test_a_health_percent_over_100_is_refused():
    import pytest

    from trishool_miner.protocol.errors import ProtocolError

    with pytest.raises(ProtocolError):
        messages.check_body("heartbeat", {"in_flight": 0, "gpu_util_pct": 101})


def test_the_boot_time_is_read_from_proc_stat() -> None:
    stat = "cpu  100 0 100 800 0 0 0 0\nbtime 1765177200\n"
    reader = MachineReader(read_file=lambda p: stat if p == "/proc/stat" else "")

    assert reader.read()["box_booted_at"] == 1765177200


def test_engine_start_time_comes_from_its_metrics() -> None:
    from trishool_miner.agent.engine.metrics import parse_metrics

    page = "vllm:kv_cache_usage_perc 0.5\nprocess_start_time_seconds 1.7651808e+09\n"

    assert parse_metrics(page).started_at == 1765180800  # type: ignore[union-attr]


def test_machine_reports_total_disk_next_to_free_disk():
    """K2: the platform needs the disk's size, not only what is free."""
    reader = MachineReader(read_file=lambda p: "")

    out = reader.read()

    assert out["box_disk_total_gib"] >= out["box_disk_free_gib"] >= 0


def test_a_heartbeat_with_models_on_disk_is_one_the_platform_accepts():
    body = {"in_flight": 0, "box_disk_total_gib": 1000, "disk_models": {"rel-1": 5_000_000_000}}
    messages.check_body("heartbeat", body)


@pytest.mark.parametrize(
    "models",
    [{"../x": 1}, {"rel-1": -1}, {"rel-1": "1"}, {f"r{i}": 1 for i in range(65)}],
)
def test_models_on_disk_with_a_bad_folder_name_or_size_are_refused(models):
    with pytest.raises(ProtocolError):
        messages.check_body("heartbeat", {"in_flight": 0, "disk_models": models})
