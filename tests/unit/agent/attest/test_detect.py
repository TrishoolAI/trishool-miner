"""The box detects its own GPU proof (DECIDED.md, 14 Dec 2026: no hardware in the compose): the
GPU count from nvidia-smi, the NVSwitches it was given, and whether dstack wrote a boot GPU
record decide what a proof carries. The same compose serves a CPU box, a single GPU and a
multi-GPU board. Refusals first."""

import json
import os
import time
from pathlib import Path

import pytest

from tests.unit.agent.attest.test_ppcie import GPU_BODY, VECTOR, PpcieDstack, Quiet
from trishool_miner.agent.attest import AttestError, EvidenceCollector
from trishool_miner.agent.attest.collector import GpuPlan, detect_gpu_plan
from trishool_miner.agent.attest.fake import FakeDstack
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import signing
from trishool_miner.protocol.objects import Hardware


def gpus(count: int, name: str = "NVIDIA B300 SXM6 AC") -> list[Hardware]:
    return [Hardware(index=n, name=name, uuid=f"GPU-{n}", memory_mib=1000) for n in range(count)]


def nonce() -> str:
    return signing.to_text(os.urandom(32))


def expires() -> int:
    return time.time_ns() // 1_000_000 + 60_000


def test_a_box_given_gpus_that_lists_none_fails_closed() -> None:
    with pytest.raises(AttestError) as refused:
        detect_gpu_plan([], expect_gpus=True, has_boot_record=False, nvswitch_nodes=0)

    assert refused.value.code == "no_gpus"


def test_a_dstack_without_attest_gpu_keeps_the_boot_record() -> None:
    plan = detect_gpu_plan(gpus(2), True, True, 0, can_attest_gpu=False)

    assert plan == GpuPlan("boot_record", 2, 0)


@pytest.mark.parametrize(
    ("count", "expect", "boot", "switches", "plan"),
    [
        (0, False, False, 0, GpuPlan("none", 0, 0)),
        (0, True, True, 0, GpuPlan("boot_record", 0, 0)),
        (1, True, True, 0, GpuPlan("boot_record", 1, 0)),
        (1, True, False, 0, GpuPlan("ppcie", 1, 0)),
        (4, True, True, 0, GpuPlan("ppcie", 4, 0)),
        (4, True, False, 0, GpuPlan("ppcie", 4, 0)),
        (8, True, False, 4, GpuPlan("ppcie", 8, 4)),
    ],
    ids=[
        "cpu-box",
        "nvidia-smi-silent-boot-record",
        "one-gpu-boot-record",
        "one-gpu-gpu-check-off",
        "4xB300-default-policy",
        "4xB300-gpu-check-off",
        "8xH200-switches",
    ],
)
def test_the_proof_follows_the_measured_hardware(
    count: int, expect: bool, boot: bool, switches: int, plan: GpuPlan
) -> None:
    assert detect_gpu_plan(gpus(count), expect, boot, switches) == plan


def four_gpu_collector(
    dstack: PpcieDstack, dev_dir: Path
) -> tuple[EvidenceCollector, list[list[str]]]:
    inventory = "".join(f"{n}, NVIDIA B300 SXM6 AC, GPU-{n}, 275040\n" for n in range(4))
    runs: list[list[str]] = []

    async def gpu_runner(argv: list[str]) -> tuple[int, str]:
        runs.append(argv)
        return (0, "CC status: ON") if "conf-compute" in argv else (0, inventory)

    async def no_switch_tool(argv: list[str]) -> tuple[int, str]:
        raise AssertionError("a box with no NVSwitch nodes never runs nvattest")

    collector = EvidenceCollector(
        BoxKeys.generate(),
        dstack,
        gpu_runner=gpu_runner,
        gpu_proof="auto",
        switch_runner=no_switch_tool,
        quiet=Quiet(),
        dev_dir=dev_dir,
    )
    return collector, runs


class BootRecordPpcieDstack(PpcieDstack):
    """Phala's default GPU policy: dstack's boot record AND AttestGpu for a fresh nonce."""

    def __init__(self, body: str, n_gpus: int) -> None:
        super().__init__(body)
        self.n_gpus = n_gpus


def four_gpu_body() -> str:
    one = json.loads(GPU_BODY)["bundles"][0]
    items = json.loads(bytes.fromhex(one["evidence"]))[:4]
    return json.dumps({"bundles": [one | {"evidence": json.dumps(items).encode().hex()}]})


async def test_a_four_gpu_box_with_no_hardware_lines_sends_fresh_evidence_for_every_gpu(
    tmp_path: Path,
) -> None:
    dstack = BootRecordPpcieDstack(four_gpu_body(), n_gpus=4)
    collector, _ = four_gpu_collector(dstack, tmp_path)

    evidence = await collector.collect(nonce(), expires(), None)

    assert len(dstack.gpu_nonces) == 1
    assert [len(item["evidence"]["evidence_json"]) for item in evidence["gpus"]] == [4]
    assert len(evidence["gpu_inventory"]) == 4
    # dstack's boot record goes along, for a platform that rechecks on the single-GPU path.
    assert json.loads(evidence["boot_gpu_evidence"]) == [dstack.boot_gpu_bundle()]


async def test_a_plain_recheck_on_a_detected_multi_gpu_box_sends_no_gpu_evidence(
    tmp_path: Path,
) -> None:
    dstack = BootRecordPpcieDstack(four_gpu_body(), n_gpus=4)
    collector, _ = four_gpu_collector(dstack, tmp_path)

    evidence = await collector.collect(nonce(), expires(), None, full_gpu=False)

    assert evidence["gpus"] == [] and dstack.gpu_nonces == []


async def test_a_wrong_count_from_attest_gpu_is_refused_against_the_measured_count(
    tmp_path: Path,
) -> None:
    collector, _ = four_gpu_collector(BootRecordPpcieDstack(GPU_BODY, n_gpus=4), tmp_path)

    with pytest.raises(AttestError) as refused:
        await collector.collect(nonce(), expires(), None)

    assert refused.value.code == "ppcie_gpu_count_mismatch"


async def test_nvswitch_nodes_the_box_was_given_are_attested(tmp_path: Path) -> None:
    for node in ("nvidia-nvswitchctl", *(f"nvidia-nvswitch{n}" for n in range(4))):
        (tmp_path / node).touch()
    inventory = "".join(f"{n}, NVIDIA H200, GPU-{n}, 143771\n" for n in range(8))
    switch_calls: list[list[str]] = []

    async def gpu_runner(argv: list[str]) -> tuple[int, str]:
        return (0, "CC status: OFF") if "conf-compute" in argv else (0, inventory)

    async def switch_runner(argv: list[str]) -> tuple[int, str]:
        switch_calls.append(argv)
        return 0, VECTOR["nvswitch_stdout"]

    collector = EvidenceCollector(
        BoxKeys.generate(),
        PpcieDstack(),
        gpu_runner=gpu_runner,
        gpu_proof="auto",
        switch_runner=switch_runner,
        quiet=Quiet(),
        dev_dir=tmp_path,
    )

    evidence = await collector.collect(nonce(), expires(), None)

    assert len(switch_calls) == 1
    assert evidence["gpus"] == VECTOR["gpus"]


async def test_a_single_gpu_box_with_no_hardware_lines_proves_with_the_boot_record(
    tmp_path: Path,
) -> None:
    async def gpu_runner(argv: list[str]) -> tuple[int, str]:
        return (0, "CC status: ON") if "conf-compute" in argv else (0, "0, NVIDIA H100, G, 81559\n")

    collector = EvidenceCollector(
        BoxKeys.generate(),
        FakeDstack(n_gpus=1),
        gpu_runner=gpu_runner,
        gpu_proof="auto",
        quiet=Quiet(),
        dev_dir=tmp_path,
    )

    evidence = await collector.collect(nonce(), expires(), None)

    assert evidence["gpus"] == []
    assert json.loads(evidence["boot_gpu_evidence"]) == [FakeDstack(n_gpus=1).boot_gpu_bundle()]


async def test_a_cpu_box_with_no_hardware_lines_sends_no_gpu_proof(tmp_path: Path) -> None:
    async def no_driver(argv: list[str]) -> tuple[int, str]:
        return 127, ""

    collector = EvidenceCollector(
        BoxKeys.generate(),
        FakeDstack(n_gpus=0),
        gpu_runner=no_driver,
        gpu_proof="auto",
        expect_gpus=False,
        quiet=Quiet(),
        dev_dir=tmp_path,
    )

    evidence = await collector.collect(nonce(), expires(), None)

    assert evidence["gpus"] == [] and evidence["gpu_inventory"] == []
    assert "boot_gpu_evidence" not in evidence


async def test_the_plan_is_measured_once_and_a_silent_driver_is_asked_again(
    tmp_path: Path,
) -> None:
    answers = [(124, ""), (0, "0, NVIDIA H100, G, 81559\n")]
    asked: list[list[str]] = []

    async def gpu_runner(argv: list[str]) -> tuple[int, str]:
        if "conf-compute" in argv:
            return 0, "CC status: ON"
        asked.append(argv)
        return answers[min(len(asked), len(answers)) - 1]

    collector = EvidenceCollector(
        BoxKeys.generate(),
        FakeDstack(n_gpus=1),
        gpu_runner=gpu_runner,
        gpu_proof="auto",
        quiet=Quiet(),
        dev_dir=tmp_path,
    )

    await collector.collect(nonce(), expires(), None)
    kept_after_silence = collector._plan
    await collector.collect(nonce(), expires(), None)

    assert kept_after_silence is None
    assert collector._plan == GpuPlan("boot_record", 1, 0)
