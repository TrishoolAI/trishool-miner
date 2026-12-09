"""PPCIe proof (box_protocol_v1.md "PPCIe proof"): an 8x H200 box on Protected PCIe sends fresh
GPU evidence from dstack's AttestGpu and NVSwitch evidence from nvattest, both for the GPU nonce,
as the two bundles in tests/vectors/ppcie_evidence_v1.json. Bad answers first."""

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.attest import AttestError, EvidenceCollector, ppcie
from trishool_miner.agent.attest.fake import FakeDstack
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import binding, keyset, signing

ROOT = Path(__file__).parents[4]
VECTOR = json.loads((ROOT / "tests" / "vectors" / "ppcie_evidence_v1.json").read_text())
PROTOCOL = json.loads((ROOT / "tests" / "vectors" / "box_protocol_v1.json").read_text())
GPU_BODY = json.dumps(VECTOR["attest_gpu_response"])
NONCE = bytes.fromhex(VECTOR["gpu_nonce"])


def gpu_body(bundles: Any) -> str:
    return json.dumps({"bundles": bundles})


def bundle(evidence: Any, **changes: Any) -> dict[str, Any]:
    text = evidence if isinstance(evidence, str) else json.dumps(evidence).encode().hex()
    return {"vendor": "nvidia", "format": ppcie.GPU_FORMAT, "evidence": text} | changes


@pytest.mark.parametrize(
    "body",
    [
        gpu_body([]),
        gpu_body([bundle([{"arch": "HOPPER"}]), bundle([{"arch": "HOPPER"}])]),
        gpu_body([bundle([{"arch": "HOPPER"}], format="nvidia-nvattest-boottime-json-v1")]),
        gpu_body([bundle([{"arch": "HOPPER"}], vendor="amd")]),
        gpu_body([bundle("zz")]),
        gpu_body([bundle({"arch": "HOPPER"})]),
        gpu_body([bundle([])]),
        "not json",
    ],
    ids=[
        "none",
        "two",
        "boot-record",
        "other-vendor",
        "not-hex",
        "not-a-list",
        "empty",
        "not-json",
    ],
)
def test_refuses_an_attest_gpu_answer_that_is_not_one_evidence_list(body: str) -> None:
    with pytest.raises(AttestError) as refused:
        ppcie.gpu_items(body)

    assert refused.value.code == "ppcie_gpu_evidence_bad"


@pytest.mark.parametrize(
    "stdout",
    [
        "",
        "{}",
        json.dumps({"evidences": [], "result_code": 0}),
        json.dumps({"evidences": [{"arch": "LS10"}], "result_code": 1}),
        json.dumps({"evidences": ["x"], "result_code": 0}),
    ],
    ids=["empty", "no-evidences", "none-collected", "failed", "not-objects"],
)
def test_refuses_nvattest_output_that_is_not_switch_evidence(stdout: str) -> None:
    with pytest.raises(AttestError) as refused:
        ppcie.switch_items(stdout)

    assert refused.value.code == "ppcie_switch_evidence_bad"


async def test_a_failed_or_missing_nvattest_is_unavailable() -> None:
    async def missing(argv: list[str]) -> tuple[int, str]:
        return 127, ""

    with pytest.raises(AttestError) as refused:
        await ppcie.collect_switches(NONCE, missing)

    assert refused.value.code == "nvattest_unavailable"


async def test_nvattest_is_asked_for_nvswitch_evidence_for_the_gpu_nonce() -> None:
    seen: list[list[str]] = []

    async def runner(argv: list[str]) -> tuple[int, str]:
        seen.append(argv)
        return 0, "INFO some log line\n" + VECTOR["nvswitch_stdout"]

    items = await ppcie.collect_switches(NONCE, runner)

    assert seen == [VECTOR["nvswitch_command"]]
    assert items == VECTOR["gpus"][1]["evidence"]["evidence_json"]


def test_the_two_bundles_are_the_shared_vector() -> None:
    switches = ppcie.switch_items(VECTOR["nvswitch_stdout"])

    assert ppcie.bundles(ppcie.gpu_items(GPU_BODY), switches) == VECTOR["gpus"]


def test_the_vector_nonce_is_the_bindings_gpu_nonce() -> None:
    case = next(c for c in PROTOCOL["report_data"] if c["name"] == VECTOR["report_data_case"])

    assert binding.gpu_nonce(bytes.fromhex(case["report_data"])).hex() == VECTOR["gpu_nonce"]


class PpcieDstack(FakeDstack):
    """dstack on a PPCIe box: no boot record (attest_gpu false); AttestGpu answers."""

    def __init__(self) -> None:
        super().__init__(n_gpus=0)
        self.gpu_nonces: list[bytes] = []

    async def attest_gpu_body(self, nonce32: bytes) -> str:
        self.gpu_nonces.append(nonce32)
        return GPU_BODY


def ppcie_collector() -> tuple[EvidenceCollector, BoxKeys, PpcieDstack, list[list[str]]]:
    keys, dstack, switch_calls = BoxKeys.generate(), PpcieDstack(), []
    inventory = "".join(f"{n}, NVIDIA H200, GPU-{n}, 143771\n" for n in range(8))

    async def gpu_runner(argv: list[str]) -> tuple[int, str]:
        return (0, "CC status: OFF") if "conf-compute" in argv else (0, inventory)

    async def switch_runner(argv: list[str]) -> tuple[int, str]:
        switch_calls.append(argv)
        return 0, VECTOR["nvswitch_stdout"]

    collector = EvidenceCollector(
        keys, dstack, gpu_runner=gpu_runner, gpu_proof="ppcie", switch_runner=switch_runner
    )
    return collector, keys, dstack, switch_calls


async def test_a_ppcie_box_proves_its_gpus_and_switches_over_the_gpu_nonce() -> None:
    collector, keys, dstack, switch_calls = ppcie_collector()
    nonce = signing.to_text(os.urandom(32))

    evidence = await collector.collect(nonce, time.time_ns() // 1_000_000 + 60_000, None)

    gpu_nonce = binding.gpu_nonce(binding.report_data(nonce, keys.session_pubkey, None))
    assert dstack.gpu_nonces == [gpu_nonce]
    assert switch_calls[0][switch_calls[0].index("--nonce") + 1] == gpu_nonce.hex()
    assert evidence["gpus"] == VECTOR["gpus"]
    assert "boot_gpu_evidence" not in evidence
    assert len(evidence["gpu_inventory"]) == 8


async def test_a_ppcie_box_that_cannot_reach_nvattest_does_not_prove() -> None:
    async def missing(argv: list[str]) -> tuple[int, str]:
        return 127, ""

    collector = EvidenceCollector(
        BoxKeys.generate(), PpcieDstack(), gpu_proof="ppcie", switch_runner=missing
    )

    with pytest.raises(AttestError) as refused:
        await collector.collect("bm9uY2U", time.time_ns() // 1_000_000 + 60_000, None)

    assert refused.value.code == "nvattest_unavailable"


def test_an_unknown_gpu_proof_setting_is_refused_at_start() -> None:
    with pytest.raises(ValueError):
        EvidenceCollector(BoxKeys.generate(), PpcieDstack(), gpu_proof="off")


def test_nvattest_runs_from_the_os_under_the_os_loader() -> None:
    """Borrowed from the dstack OS (/usr mounted read-only at /run/dstack-os/usr), never ours."""
    command = ppcie.os_command(VECTOR["nvswitch_command"])

    assert command[:4] == [
        "/run/dstack-os/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
        "--library-path",
        "/run/dstack-os/usr/lib/x86_64-linux-gnu:/run/dstack-os/usr/lib",
        "/run/dstack-os/usr/bin/nvattest",
    ]
    assert command[4:] == VECTOR["nvswitch_command"][1:]


def test_nothing_but_nvattest_runs_from_the_os() -> None:
    with pytest.raises(ValueError):
        ppcie.os_command(["sh", "-c", "true"])


async def test_without_the_os_mount_nvattest_is_unavailable() -> None:
    with pytest.raises(AttestError) as refused:
        await ppcie.collect_switches(NONCE, ppcie.nvattest_runner)

    assert refused.value.code == "nvattest_unavailable"


async def test_a_provider_proven_box_sends_no_gpu_evidence_only_its_inventory() -> None:
    """GPU proof by the provider: dstack wrote no boot record (attest_gpu false), the host
    provider vouches for the GPUs, so the box asks nothing of dstack or nvattest."""
    keys, dstack, switch_calls = BoxKeys.generate(), PpcieDstack(), []
    inventory = "".join(f"{n}, NVIDIA H200, GPU-{n}, 143771\n" for n in range(8))

    async def gpu_runner(argv: list[str]) -> tuple[int, str]:
        return (0, "CC status: OFF") if "conf-compute" in argv else (0, inventory)

    async def switch_runner(argv: list[str]) -> tuple[int, str]:
        switch_calls.append(argv)
        return 0, ""

    collector = EvidenceCollector(
        keys, dstack, gpu_runner=gpu_runner, gpu_proof="provider", switch_runner=switch_runner
    )

    evidence = await collector.collect("bm9uY2U", time.time_ns() // 1_000_000 + 60_000, None)

    assert evidence["gpus"] == []
    assert "boot_gpu_evidence" not in evidence
    assert len(evidence["gpu_inventory"]) == 8
    assert (dstack.gpu_nonces, switch_calls) == ([], [])


# A customer's proof (box_protocol_v1.md "Customer attestation"): a PPCIe box has no boot record,
# so it answers with dstack's AttestGpu bundle unchanged and its NVSwitch bundle, both over the
# customer's GPU nonce; every other box sends "".


async def test_a_ppcie_box_answers_a_customer_with_its_gpus_and_switches() -> None:
    collector, _, dstack, switch_calls = ppcie_collector()
    statement = keyset.statement_bytes("sha256:" + "ab" * 32, "cd" * 32)
    customer_nonce = keyset.gpu_nonce(statement)

    body = json.loads(await collector.customer_gpu_body(statement))

    assert dstack.gpu_nonces == [customer_nonce]
    assert switch_calls[0][switch_calls[0].index("--nonce") + 1] == customer_nonce.hex()
    gpu_bundle, switch_bundle = body["bundles"]
    assert gpu_bundle == VECTOR["attest_gpu_response"]["bundles"][0]
    assert (switch_bundle["vendor"], switch_bundle["format"]) == ("nvidia", ppcie.SWITCH_FORMAT)
    assert (
        json.loads(bytes.fromhex(switch_bundle["evidence"]))
        == VECTOR["gpus"][1]["evidence"]["evidence_json"]
    )


async def test_a_ppcie_box_that_cannot_reach_nvattest_does_not_answer_a_customer() -> None:
    async def missing(argv: list[str]) -> tuple[int, str]:
        return 127, ""

    collector = EvidenceCollector(
        BoxKeys.generate(), PpcieDstack(), gpu_proof="ppcie", switch_runner=missing
    )

    with pytest.raises(AttestError) as refused:
        await collector.customer_gpu_body(b"{}")

    assert refused.value.code == "nvattest_unavailable"


@pytest.mark.parametrize("gpu_proof", ["boot_record", "provider"])
async def test_other_boxes_answer_a_customer_with_no_gpu_body(gpu_proof: str) -> None:
    dstack = PpcieDstack()
    collector = EvidenceCollector(BoxKeys.generate(), dstack, gpu_proof=gpu_proof)

    assert await collector.customer_gpu_body(b"{}") == ""
    assert dstack.gpu_nonces == []
