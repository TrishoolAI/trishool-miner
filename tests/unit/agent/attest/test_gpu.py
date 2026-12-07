from trishool_miner.agent.attest.gpu import gpu_health, gpu_inventory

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
