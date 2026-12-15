"""PPCIe proof (box_protocol_v1.md "PPCIe proof"): a multi-GPU box sends fresh GPU evidence from
dstack's AttestGpu and NVSwitch evidence from nvattest, both for the GPU nonce, as the bundles in
tests/vectors/ppcie_evidence_v1.json (8 GPUs, 4 NVSwitches); only at its join or when a recheck
asks, and only at a quiet moment. Counts come from the release. Bad answers first."""

import asyncio
import contextlib
import json
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.attest import AttestError, EvidenceCollector, ppcie
from trishool_miner.agent.attest.fake import FakeDstack
from trishool_miner.agent.attest.gpu_setup import GpuSetupReader
from trishool_miner.agent.interfaces import NotQuietError
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import binding, signing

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
    def __init__(self, body: str = GPU_BODY) -> None:
        super().__init__(n_gpus=0)
        self.body = body
        self.gpu_nonces: list[bytes] = []

    async def attest_gpu_body(self, nonce32: bytes) -> str:
        self.gpu_nonces.append(nonce32)
        return self.body


class Quiet:
    """The request server's quiet gate as the collector sees it: records when it was open."""

    def __init__(self, is_quiet: bool = True) -> None:
        self.is_quiet = is_quiet
        self.open = False
        self.opened = 0

    @contextlib.asynccontextmanager
    async def __call__(self) -> AsyncIterator[None]:
        if not self.is_quiet:
            raise NotQuietError
        self.open, self.opened = True, self.opened + 1
        try:
            yield
        finally:
            self.open = False


def ppcie_collector(
    dstack: PpcieDstack | None = None,
    switch_stdout: str = VECTOR["nvswitch_stdout"],
    gpu_count: int = 8,
    nvswitch_count: int = 4,
    quiet: Quiet | None = None,
    gpu_setup: Any = None,
    switch_result: Any = None,
) -> tuple[EvidenceCollector, BoxKeys, PpcieDstack, list[list[str]], Quiet]:
    keys, switch_calls = BoxKeys.generate(), []
    dstack = dstack or PpcieDstack()
    quiet = quiet or Quiet()
    inventory = "".join(f"{n}, NVIDIA H200, GPU-{n}, 143771\n" for n in range(8))

    async def gpu_runner(argv: list[str]) -> tuple[int, str]:
        return (0, "CC status: OFF") if "conf-compute" in argv else (0, inventory)

    async def switch_runner(argv: list[str]) -> tuple[int, str]:
        assert quiet.open, "nvattest ran outside a quiet moment"
        switch_calls.append(argv)
        if switch_result is not None:
            return await switch_result()
        return 0, switch_stdout

    collector = EvidenceCollector(
        keys,
        dstack,
        gpu_runner=gpu_runner,
        gpu_proof="ppcie",
        switch_runner=switch_runner,
        gpu_count=gpu_count,
        nvswitch_count=nvswitch_count,
        quiet=quiet,
        gpu_setup=gpu_setup,
    )
    return collector, keys, dstack, switch_calls, quiet


def expires() -> int:
    return time.time_ns() // 1_000_000 + 60_000


async def refusal(collector: EvidenceCollector) -> str:
    with pytest.raises(AttestError) as refused:
        await collector.collect(signing.to_text(os.urandom(32)), expires(), None)
    return refused.value.code


async def test_a_ppcie_box_proves_its_gpus_and_switches_over_the_gpu_nonce() -> None:
    collector, keys, dstack, switch_calls, quiet = ppcie_collector()
    nonce = signing.to_text(os.urandom(32))

    evidence = await collector.collect(nonce, expires(), None)

    gpu_nonce = binding.gpu_nonce(binding.report_data(nonce, keys.session_pubkey, None))
    assert dstack.gpu_nonces == [gpu_nonce]
    assert switch_calls[0][switch_calls[0].index("--nonce") + 1] == gpu_nonce.hex()
    assert evidence["gpus"] == VECTOR["gpus"]
    assert "boot_gpu_evidence" not in evidence
    assert len(evidence["gpu_inventory"]) == 8
    assert quiet.opened == 1


async def test_a_proof_that_does_not_ask_for_the_gpus_proves_the_tdx_side_only() -> None:
    collector, _, dstack, switch_calls, quiet = ppcie_collector()

    evidence = await collector.collect("bm9uY2U", expires(), "rel-1", full_gpu=False)

    assert evidence["gpus"] == []
    assert "boot_gpu_evidence" not in evidence
    assert evidence["cpu"]["quote"]
    assert (dstack.gpu_nonces, switch_calls, quiet.opened) == ([], [], 0)


async def test_a_box_that_is_never_quiet_sends_no_gpu_evidence() -> None:
    collector, _, dstack, switch_calls, _ = ppcie_collector(quiet=Quiet(is_quiet=False))

    with pytest.raises(NotQuietError):
        await collector.collect("bm9uY2U", expires(), None)

    assert (dstack.gpu_nonces, switch_calls) == ([], [])


@pytest.mark.parametrize(
    ("gpu_count", "nvswitch_count", "code"),
    [
        (7, 4, "ppcie_gpu_count_mismatch"),
        (9, 4, "ppcie_gpu_count_mismatch"),
        (8, 3, "ppcie_switch_count_mismatch"),
        (8, 5, "ppcie_switch_count_mismatch"),
    ],
    ids=["fewer-gpus-expected", "more-gpus-expected", "fewer-switches", "more-switches"],
)
async def test_evidence_that_is_not_the_releases_count_is_refused(
    gpu_count: int, nvswitch_count: int, code: str
) -> None:
    collector, *_ = ppcie_collector(gpu_count=gpu_count, nvswitch_count=nvswitch_count)

    assert await refusal(collector) == code


async def test_missing_switch_evidence_is_refused() -> None:
    none_collected = json.dumps({"evidences": [], "result_code": 0})
    collector, *_ = ppcie_collector(switch_stdout=none_collected)

    assert await refusal(collector) == "ppcie_switch_evidence_bad"


@pytest.mark.parametrize("asked", [{}, {"switch_evidence": "required"}], ids=["absent", "required"])
async def test_required_switch_evidence_is_collected_and_no_learning_is_reported(
    asked: dict[str, str],
) -> None:
    collector, _, _, switch_calls, _ = ppcie_collector()

    evidence = await collector.collect("bm9uY2U", expires(), None, **asked)

    assert len(switch_calls) == 1
    assert evidence["gpus"] == VECTOR["gpus"]
    assert "switch_learning" not in evidence


async def test_required_switch_evidence_that_fails_is_refused_as_today() -> None:
    async def missing() -> tuple[int, str]:
        return 127, ""

    collector, *_ = ppcie_collector(switch_result=missing)

    with pytest.raises(AttestError) as refused:
        await collector.collect("bm9uY2U", expires(), None, switch_evidence="required")

    assert refused.value.code == "nvattest_unavailable"


async def test_learn_sends_the_switch_reports_and_says_how_many_it_collected() -> None:
    collector, _, _, switch_calls, _ = ppcie_collector()

    evidence = await collector.collect("bm9uY2U", expires(), None, switch_evidence="learn")

    assert len(switch_calls) == 1
    assert evidence["gpus"] == VECTOR["gpus"]
    learning = evidence["switch_learning"]
    assert {k: learning[k] for k in ("tried", "collected", "stopped")} == {
        "tried": True,
        "collected": 4,
        "stopped": False,
    }
    assert "error" not in learning
    assert isinstance(learning["took_ms"], int)


async def unavailable() -> tuple[int, str]:
    return 127, ""


async def killed_for_time() -> tuple[int, str]:
    return 124, ""


async def not_switch_evidence() -> tuple[int, str]:
    return 0, "not json"


async def three_switches() -> tuple[int, str]:
    stdout = json.loads(VECTOR["nvswitch_stdout"])
    stdout["evidences"] = stdout["evidences"][:3]
    return 0, json.dumps(stdout)


async def crashes() -> tuple[int, str]:
    raise OSError("nvattest could not start")


@pytest.mark.parametrize(
    ("switch_result", "error", "collected"),
    [
        (unavailable, "nvattest_unavailable", 0),
        (killed_for_time, "ppcie_collect_timeout", 0),
        (not_switch_evidence, "ppcie_switch_evidence_bad", 0),
        (three_switches, "ppcie_switch_count_mismatch", 3),
        (crashes, "switch_learning_failed", 0),
    ],
    ids=["unavailable", "killed-for-time", "bad-output", "wrong-count", "crash"],
)
async def test_learn_reports_a_failure_passes_the_proof_and_stops_trying_this_boot(
    switch_result: Any, error: str, collected: int
) -> None:
    collector, _, dstack, switch_calls, _ = ppcie_collector(switch_result=switch_result)

    first = await collector.collect("bm9uY2U", expires(), None, switch_evidence="learn")
    second = await collector.collect("bm9uY2Uy", expires(), None, switch_evidence="learn")

    assert first["gpus"] == second["gpus"] == VECTOR["gpus"][:1]
    assert first["switch_learning"]["error"] == error
    assert first["switch_learning"]["collected"] == collected
    assert (first["switch_learning"]["tried"], first["switch_learning"]["stopped"]) == (True, False)
    assert second["switch_learning"] == {
        "tried": False,
        "collected": 0,
        "stopped": True,
        "took_ms": 0,
    }
    assert len(switch_calls) == 1
    assert len(dstack.gpu_nonces) == 2


class CrashingNvml:
    """An NVML binding that blows up with something no one planned for."""

    class NVMLError(Exception):
        pass

    def nvmlInit(self) -> None:  # noqa: N802 (NVML's own name)
        raise RuntimeError("driver went away")


@pytest.mark.parametrize(
    ("release", "label"), [(None, "join"), ("rel-1", "full-gpu-recheck")], ids=lambda v: str(v)
)
async def test_a_crashing_nvml_and_bad_switch_output_in_learn_mode_never_block_a_full_proof(
    release: str | None, label: str
) -> None:
    collector, _, dstack, switch_calls, _ = ppcie_collector(
        gpu_setup=GpuSetupReader(nvml=CrashingNvml()), switch_result=not_switch_evidence
    )

    evidence = await collector.collect(
        "bm9uY2U", expires(), release, full_gpu=True, switch_evidence="learn"
    )

    assert evidence["gpus"] == VECTOR["gpus"][:1], label
    assert len(dstack.gpu_nonces) == 1 and len(switch_calls) == 1
    assert evidence["gpu_setup"]["error"] == "nvml_failed"
    assert evidence["switch_learning"]["error"] == "ppcie_switch_evidence_bad"
    assert evidence["cpu"]["quote"]


async def test_learn_gives_up_on_a_hung_switch_collection_within_its_own_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ppcie, "LEARN_TIMEOUT_S", 0.01)

    async def hangs() -> tuple[int, str]:
        await asyncio.Event().wait()
        return 0, ""

    collector, *_ = ppcie_collector(switch_result=hangs)

    evidence = await collector.collect("bm9uY2U", expires(), None, switch_evidence="learn")

    assert evidence["gpus"] == VECTOR["gpus"][:1]
    assert evidence["switch_learning"]["error"] == "ppcie_collect_timeout"


async def test_learn_on_a_tdx_only_proof_reports_nothing() -> None:
    collector, _, _, switch_calls, _ = ppcie_collector()

    evidence = await collector.collect(
        "bm9uY2U", expires(), "rel-1", full_gpu=False, switch_evidence="learn"
    )

    assert switch_calls == [] and "switch_learning" not in evidence


async def test_a_box_without_nvswitches_sends_the_gpu_bundle_only_and_never_runs_nvattest() -> None:
    collector, _, _, switch_calls, _ = ppcie_collector(nvswitch_count=0)

    evidence = await collector.collect("bm9uY2U", expires(), None)

    assert evidence["gpus"] == VECTOR["gpus"][:1]
    assert switch_calls == []


async def test_a_collection_that_hangs_is_refused_as_a_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ppcie, "COLLECT_TIMEOUT_S", 0.01)

    class Hung(PpcieDstack):
        async def attest_gpu_body(self, nonce32: bytes) -> str:
            await asyncio.Event().wait()
            return GPU_BODY

    collector, _, _, _, quiet = ppcie_collector(dstack=Hung())

    assert await refusal(collector) == "ppcie_collect_timeout"
    assert quiet.open is False


async def test_an_nvattest_run_that_was_killed_for_time_is_a_timeout() -> None:
    async def killed(argv: list[str]) -> tuple[int, str]:
        return 124, ""

    with pytest.raises(AttestError) as refused:
        await ppcie.collect_switches(NONCE, killed)

    assert refused.value.code == "ppcie_collect_timeout"


async def test_a_ppcie_box_that_cannot_reach_nvattest_does_not_prove() -> None:
    async def missing(argv: list[str]) -> tuple[int, str]:
        return 127, ""

    collector = EvidenceCollector(
        BoxKeys.generate(),
        PpcieDstack(),
        gpu_proof="ppcie",
        switch_runner=missing,
        gpu_count=8,
        nvswitch_count=4,
        quiet=Quiet(),
    )

    assert await refusal(collector) == "nvattest_unavailable"


async def test_a_dstack_without_attest_gpu_does_not_prove() -> None:
    collector = EvidenceCollector(
        BoxKeys.generate(),
        FakeDstack(n_gpus=0),
        gpu_proof="ppcie",
        gpu_count=8,
        nvswitch_count=4,
        quiet=Quiet(),
    )

    assert await refusal(collector) == "attest_gpu_unavailable"


@pytest.mark.parametrize(
    "missing",
    [{"gpu_count": 0}, {"nvswitch_count": -1}, {"quiet": None}],
    ids=["no-gpu-count", "no-switch-count", "no-quiet-gate"],
)
def test_a_ppcie_collector_without_its_counts_or_quiet_gate_does_not_start(
    missing: dict[str, Any],
) -> None:
    settings: dict[str, Any] = {"gpu_count": 8, "nvswitch_count": 4, "quiet": Quiet()}

    with pytest.raises(ValueError):
        EvidenceCollector(
            BoxKeys.generate(), PpcieDstack(), gpu_proof="ppcie", **(settings | missing)
        )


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


async def test_a_ppcie_join_sends_the_gpu_setup_and_a_tdx_only_proof_does_not() -> None:
    class Setup:
        async def read(self) -> dict[str, Any]:
            return {"v": 1, "source": "nvml", "read_ms": 5, "gpu_count": 8}

    collector, *_ = ppcie_collector(gpu_setup=Setup())

    join = await collector.collect(signing.to_text(os.urandom(32)), expires(), None)
    load = await collector.collect(signing.to_text(os.urandom(32)), expires(), "rel-1", False)

    assert join["gpu_setup"]["gpu_count"] == 8
    assert "gpu_setup" not in load
