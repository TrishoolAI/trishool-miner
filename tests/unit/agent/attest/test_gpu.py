import asyncio

import pytest

from trishool_miner.agent.attest.gpu import (
    EXIT_TIMED_OUT,
    HEALTH_QUERY,
    INVENTORY_QUERY,
    GpuTools,
    gpu_health,
    gpu_inventory,
    parse_multi_gpu_mode,
)

INV = "0, NVIDIA H100 80GB HBM3, GPU-aaa, 81559\n1, NVIDIA H100 80GB HBM3, GPU-bbb, 81559\n"
HEALTH = (
    "0, 45, 120.50, 1024, 0, 0x0000000000000000\n"
    "1, [N/A], [N/A], [N/A], [N/A], 0x0000000000000044\n"
)


def runner_for(inv: tuple[int, str], cc: tuple[int, str]):  # type: ignore[no-untyped-def]
    async def run(argv: list[str]) -> tuple[int, str]:
        return cc if "conf-compute" in argv else inv

    return run


async def test_inventory() -> None:
    items = await gpu_inventory(runner_for((0, INV), (0, "CC status: ON\n")))
    assert [i["index"] for i in items] == [0, 1]
    assert items[0]["memory_mib"] == 81559 and items[0]["uuid"] == "GPU-aaa"
    assert items[0]["cc_mode"] == "on"


async def test_inventory_cc_missing_and_no_smi() -> None:
    items = await gpu_inventory(runner_for((0, INV), (127, "")))
    assert items[0]["cc_mode"] is None
    assert await gpu_inventory(runner_for((127, ""), (127, ""))) == []


async def test_health_na() -> None:
    async def run(argv: list[str]) -> tuple[int, str]:
        return 0, HEALTH

    h = await gpu_health(run)
    assert h[0] == {
        "index": 0,
        "xid_errors": 0,
        "ecc_errors": 0,
        "throttle_reasons": [],
        "temp_c": 45,
        "power_w": 120,
        "mem_used_mib": 1024,
    }
    assert h[1]["temp_c"] is None and h[1]["ecc_errors"] == 0
    assert h[1]["throttle_reasons"] == ["sw_power_cap", "hw_thermal_slowdown"]
    from trishool_miner.protocol.objects import GpuHealth

    GpuHealth.model_validate(h[1])


async def test_a_hung_nvidia_smi_is_killed_and_fails() -> None:
    from trishool_miner.agent.attest.gpu import EXIT_TIMED_OUT, default_runner

    code, out = await default_runner(["sleep", "5"], timeout_s=0.05)

    assert (code, out) == (EXIT_TIMED_OUT, "")


# GpuTools: the box's one owner of nvidia-smi. One run at a time, answers kept.

HEALTH_ARGV = ["nvidia-smi", f"--query-gpu={HEALTH_QUERY}", "--format=csv,noheader,nounits"]
INVENTORY_ARGV = ["nvidia-smi", f"--query-gpu={INVENTORY_QUERY}", "--format=csv,noheader,nounits"]


class _Smi:
    """A fake nvidia-smi: counts runs, and the next run can be held until released."""

    def __init__(self, code: int = 0) -> None:
        self.code = code
        self.runs = 0
        self.in_flight = 0
        self.most_in_flight = 0
        self.hold = asyncio.Event()
        self.hold.set()
        self.started = asyncio.Event()

    async def __call__(self, argv: list[str]) -> tuple[int, str]:
        self.runs += 1
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        self.started.set()
        await self.hold.wait()
        self.in_flight -= 1
        return self.code, f"run {self.runs}"


async def test_only_one_nvidia_smi_runs_at_a_time() -> None:
    smi = _Smi()
    tools = GpuTools(smi)

    await asyncio.gather(
        tools(HEALTH_ARGV), tools(INVENTORY_ARGV), tools(["nvidia-smi", "conf-compute", "-f"])
    )

    assert smi.most_in_flight == 1


async def test_inventory_is_asked_once_for_the_life_of_the_box() -> None:
    smi = _Smi()
    now = [0.0]
    tools = GpuTools(smi, monotonic=lambda: now[0])

    first = await tools(INVENTORY_ARGV)
    now[0] = 10_000.0
    again = await tools(INVENTORY_ARGV)

    assert first == again == (0, "run 1") and smi.runs == 1


async def test_health_is_reused_while_fresh_then_asked_again() -> None:
    smi = _Smi()
    now = [0.0]
    tools = GpuTools(smi, fresh_s=10, monotonic=lambda: now[0])

    await tools(HEALTH_ARGV)
    now[0] = 5.0
    assert await tools(HEALTH_ARGV) == (0, "run 1")
    now[0] = 11.0
    assert await tools(HEALTH_ARGV) == (0, "run 2")


async def test_a_caller_with_an_older_answer_never_waits_behind_a_stuck_run() -> None:
    smi = _Smi()
    now = [0.0]
    tools = GpuTools(smi, fresh_s=10, monotonic=lambda: now[0])
    await tools(HEALTH_ARGV)
    now[0] = 60.0
    smi.hold.clear()
    smi.started.clear()
    stuck = asyncio.create_task(tools(HEALTH_ARGV))
    await smi.started.wait()

    answer = await asyncio.wait_for(tools(HEALTH_ARGV), 1)

    assert answer == (0, "run 1")
    smi.hold.set()
    await stuck


async def test_a_failed_run_is_returned_not_hidden_behind_an_older_answer() -> None:
    smi = _Smi()
    now = [0.0]
    tools = GpuTools(smi, fresh_s=10, monotonic=lambda: now[0])
    await tools(HEALTH_ARGV)
    now[0] = 60.0
    smi.code = EXIT_TIMED_OUT

    assert await tools(HEALTH_ARGV) == (EXIT_TIMED_OUT, "run 2")


async def test_nvattest_answers_are_never_kept() -> None:
    # Each GPU proof is bound to one challenge's nonce: keeping it would hold every answer (one
    # per join, recheck and load) for the box's life, and replay a one-shot proof.
    smi = _Smi()
    tools = GpuTools(smi)

    for nonce in ("aa" * 32, "bb" * 32, "aa" * 32):
        await tools(["nvattest", "collect-evidence", "--nonce", nonce, "--format", "json"])

    assert smi.runs == 3
    assert not any(key[0] == "nvattest" for key in tools._kept)


# NVIDIA's guest deployment guide, "Validating the GPU State" (Hopper PPCIe on Intel TDX):
# https://docs.nvidia.com/confidential-computing/virtual-machines/deployment-guide/guest.md
CONF_COMPUTE_Q = """==============NVSMI CONF-COMPUTE LOG==============

    CC State                   : ON
    Multi-GPU Mode             : Protected PCIe
    CPU CC Capabilities        : INTEL TDX
    GPU CC Capabilities        : CC Capable
    CC GPUs Ready State        : Ready
"""


def runner_by_flag(q: tuple[int, str]):  # type: ignore[no-untyped-def]
    async def run(argv: list[str]) -> tuple[int, str]:
        if "conf-compute" not in argv:
            return 0, INV
        return q if "-q" in argv else (0, "CC status: ON\n")

    return run


async def test_inventory_reports_the_multi_gpu_mode_nvidia_smi_shows() -> None:
    items = await gpu_inventory(runner_by_flag((0, CONF_COMPUTE_Q)))

    assert [i["multi_gpu_mode"] for i in items] == ["Protected PCIe", "Protected PCIe"]
    assert items[0]["cc_mode"] == "on"


async def test_a_driver_without_conf_compute_q_reports_no_multi_gpu_mode() -> None:
    items = await gpu_inventory(runner_by_flag((2, "")))

    assert items[0]["multi_gpu_mode"] is None and items[0]["cc_mode"] == "on"


@pytest.mark.parametrize("value", ["N/A", "[Not Supported]", ""])
def test_an_unknown_multi_gpu_mode_is_none(value: str) -> None:
    assert parse_multi_gpu_mode(f"    Multi-GPU Mode             : {value}\n") is None


def test_a_long_multi_gpu_mode_is_cut_to_its_limit() -> None:
    assert parse_multi_gpu_mode("Multi-GPU Mode : " + "x" * 200) == "x" * 64
