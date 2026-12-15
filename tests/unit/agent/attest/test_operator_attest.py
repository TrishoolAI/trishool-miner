"""Operator-attested evidence (TRISHOOL_TEE_MODE=operator): the refusals first (nonce rules,
missing or malformed image digests, no GPUs), then the exact bytes of the shared vector, and GPU
evidence that is `null` whenever NVIDIA gives none (CC off, no nvattest, bad output)."""

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.attest import AttestError
from trishool_miner.agent.attest.operator_attest import (
    OperatorEvidenceCollector,
    parse_gpu_facts,
    parse_nvattest,
    read_host_facts,
)
from trishool_miner.protocol import binding, signing
from trishool_miner.protocol.messages import canonical_json

from .conftest import IMAGES, NOW_MS, OPERATOR_VECTORS, FakeGpuTools

JOIN = OPERATOR_VECTORS["join"]
EXPIRES = NOW_MS + 60_000
Make = Callable[..., OperatorEvidenceCollector]


# ---- refusals ---------------------------------------------------------------------------------


async def test_refuses_an_expired_challenge(make_collector: Make) -> None:
    with pytest.raises(AttestError, match="challenge_expired"):
        await make_collector().collect("n-1", NOW_MS - 31_000, None)


@pytest.mark.parametrize("nonce", ["", "x" * 257])
async def test_refuses_a_malformed_nonce(make_collector: Make, nonce: str) -> None:
    with pytest.raises(AttestError, match="bad_challenge"):
        await make_collector().collect(nonce, EXPIRES, None)


async def test_refuses_a_nonce_it_already_answered(make_collector: Make) -> None:
    collector = make_collector()
    await collector.collect("n-1", EXPIRES, None)

    with pytest.raises(AttestError, match="challenge_reused"):
        await collector.collect("n-1", EXPIRES, None)


@pytest.mark.parametrize(
    "images",
    [
        {"agent": "", "engine": IMAGES["engine"]},
        {"agent": IMAGES["agent"], "engine": ""},
        {"agent": "sha256:" + "A" * 64, "engine": IMAGES["engine"]},
        {"agent": "a" * 64, "engine": IMAGES["engine"]},
        {"agent": "sha256:" + "a" * 63, "engine": IMAGES["engine"]},
        {"agent": "registry/agent:latest", "engine": IMAGES["engine"]},
        {"agent": IMAGES["agent"]},
    ],
)
async def test_refuses_to_collect_without_both_image_digests(
    make_collector: Make, images: dict[str, str]
) -> None:
    with pytest.raises(AttestError, match="image_digest_missing"):
        await make_collector(images=images).collect("n-1", EXPIRES, None)


async def test_refuses_when_a_box_that_expects_gpus_sees_none(
    make_collector: Make, gpu_tools: FakeGpuTools
) -> None:
    gpu_tools.facts = (9, "")

    with pytest.raises(AttestError, match="no_gpus"):
        await make_collector().collect("n-1", EXPIRES, None)


async def test_weights_are_never_measured_without_a_tee(make_collector: Make) -> None:
    with pytest.raises(AttestError, match="emit_event_unavailable"):
        await make_collector().measure_weights("rel-1", "ab" * 32)


# ---- the shared vector ------------------------------------------------------------------------


async def test_the_evidence_matches_the_shared_vector(make_collector: Make) -> None:
    evidence = await make_collector().collect(JOIN["nonce"], EXPIRES, None)

    statement = evidence["operator_attestation"]
    assert statement == JOIN["evidence"]["operator_attestation"]
    assert (
        canonical_json({k: v for k, v in statement.items() if k != "sig"}).decode()
        == (JOIN["canonical_statement"])
    )
    assert {key: evidence[key] for key in JOIN["evidence"]} == JOIN["evidence"]
    assert evidence["weight_hashes"] == {"manifest_hash": None, "files": {}}
    assert evidence["served_model"] is None


async def test_the_statement_verifies_with_the_box_key_and_binds_the_session(
    make_collector: Make,
) -> None:
    evidence = await make_collector().collect("n-2", EXPIRES, "rel-9")

    statement = evidence["operator_attestation"]
    signing.verify(statement["box_key"], statement)
    session = signing.from_text(statement["session_key"])
    assert statement["report_data"] == binding.report_data("n-2", session, "rel-9").hex()
    assert evidence["report_data"] == statement["report_data"]
    assert evidence["model_release_id"] == "rel-9"


async def test_a_changed_statement_no_longer_verifies(make_collector: Make) -> None:
    evidence = await make_collector().collect("n-3", EXPIRES, None)
    statement = evidence["operator_attestation"] | {"memory_bytes": 1}

    with pytest.raises(Exception, match="bad_signature"):
        signing.verify(statement["box_key"], statement)


# ---- GPU evidence: null unless NVIDIA gives it ------------------------------------------------


async def test_a_gpu_with_cc_off_gives_null_evidence_and_one_info_line(
    make_collector: Make, gpu_tools: FakeGpuTools, caplog: pytest.LogCaptureFixture
) -> None:
    gpu_tools.nvattest = (0, json.dumps({"result_code": 0, "evidences": []}))
    caplog.set_level(logging.INFO, logger="trishool_miner.agent.attest")

    evidence = await make_collector().collect("n-4", EXPIRES, None)

    assert evidence["operator_attestation"]["gpu_evidence"] is None
    assert [record.message for record in caplog.records] == ["operator_gpu_evidence_unavailable"]
    assert caplog.records[0].exc_info is None


async def test_gpu_evidence_is_bound_to_the_gpu_nonce_of_the_report_data(
    make_collector: Make, gpu_tools: FakeGpuTools
) -> None:
    gpu_tools.nvattest = (0, json.dumps({"result_code": 0, "evidences": [{"evidence": "ab"}]}))

    evidence = await make_collector().collect("n-5", EXPIRES, None)

    digest = bytes.fromhex(evidence["report_data"])
    assert evidence["operator_attestation"]["gpu_evidence"] == {
        "vendor": "nvidia",
        "format": "nvidia-nvattest-collect-evidence-json-v1",
        "nonce": binding.gpu_nonce_hex(digest),
        "evidence_json": [{"evidence": "ab"}],
    }
    nonce = binding.gpu_nonce_hex(digest)
    collect = ["nvattest", "collect-evidence", "--device", "gpu", "--nonce", nonce]
    assert [*collect, "--format", "json"] in gpu_tools.calls


async def test_a_dev_box_without_gpus_proves_with_no_gpu_evidence(
    make_collector: Make, gpu_tools: FakeGpuTools
) -> None:
    gpu_tools.facts = (9, "")

    evidence = await make_collector(expect_gpus=False).collect("n-6", EXPIRES, None)

    assert evidence["operator_attestation"]["gpus"] == []
    assert evidence["operator_attestation"]["gpu_evidence"] is None
    assert not any(call[0] == "nvattest" for call in gpu_tools.calls)


@pytest.mark.parametrize(
    ("code", "output", "reason"),
    [
        (127, "", "nvattest_missing"),
        (1, "", "nvattest_failed"),
        (124, "", "nvattest_failed"),
        (0, "not json", "nvattest_bad_output"),
        (0, "[]", "nvattest_no_evidence"),
        (0, '{"result_code": 3, "evidences": [{}]}', "nvattest_no_evidence"),
        (0, '{"result_code": 0}', "nvattest_no_evidence"),
        (0, '{"result_code": 0, "evidences": {}}', "nvattest_no_evidence"),
    ],
)
def test_nvattest_answers_without_evidence_give_none_and_a_reason(
    code: int, output: str, reason: str
) -> None:
    assert parse_nvattest(code, output) == (None, reason)


# ---- facts --------------------------------------------------------------------------------------


def test_gpu_facts_keep_commas_in_names_like_the_inventory_and_sort_by_index() -> None:
    output = "1, NVIDIA H100, PCIe, GPU-2, 81559, 580.1\n0, NVIDIA H100, GPU-1, 81559, 580.1\n"

    assert parse_gpu_facts(output) == [
        {"name": "NVIDIA H100", "uuid": "GPU-1", "memory_mib": 81559, "driver": "580.1"},
        {"name": "NVIDIA H100,PCIe", "uuid": "GPU-2", "memory_mib": 81559, "driver": "580.1"},
    ]


CPUINFO = "".join(
    f"processor\t: {cpu}\nmodel name\t: AMD EPYC 9554 64-Core Processor\n"
    f"physical id\t: 0\ncore id\t\t: {cpu % 2}\n\n"
    for cpu in range(4)
)


def write_proc(proc: Path, cpuinfo: str, meminfo: str) -> Path:
    proc.mkdir()
    (proc / "cpuinfo").write_text(cpuinfo)
    (proc / "meminfo").write_text(meminfo)
    return proc


def test_host_facts_count_physical_cores_and_read_memory_and_disk(tmp_path: Path) -> None:
    proc = write_proc(tmp_path / "proc", CPUINFO, "MemTotal:       1056964608 kB\n")

    facts: dict[str, Any] = read_host_facts(proc, tmp_path)

    assert facts["cpu"] == {"model": "AMD EPYC 9554 64-Core Processor", "cores": 2}
    assert facts["memory_bytes"] == 1056964608 * 1024
    assert facts["disk"]["total_bytes"] >= facts["disk"]["free_bytes"] > 0


def test_host_facts_count_logical_cpus_when_no_core_ids(tmp_path: Path) -> None:
    cpuinfo = "processor : 0\nmodel name : X\n\nprocessor : 1\nmodel name : X\n"
    proc = write_proc(tmp_path / "proc", cpuinfo, "MemTotal: 8 kB\n")

    assert read_host_facts(proc, tmp_path)["cpu"] == {"model": "X", "cores": 2}


@pytest.mark.parametrize(
    ("cpuinfo", "meminfo"),
    [("processor : 0\n", "MemTotal: 8 kB\n"), ("model name : X\n", "MemFree: 8 kB\n")],
)
def test_host_facts_refuse_when_the_kernel_does_not_say(
    tmp_path: Path, cpuinfo: str, meminfo: str
) -> None:
    proc = write_proc(tmp_path / "proc", cpuinfo, meminfo)

    with pytest.raises(AttestError, match="host_facts_unavailable"):
        read_host_facts(proc, tmp_path)


def test_host_facts_refuse_without_proc(tmp_path: Path) -> None:
    with pytest.raises(AttestError, match="host_facts_unavailable"):
        read_host_facts(tmp_path / "missing", tmp_path)


# ---- GPU self-report (NVML, signed with the statement) ------------------------------------------


class FakeReport:
    """A GpuReportReader that answers `report` (None: NVML could not be read)."""

    def __init__(self, report: dict[str, Any] | None = None, *, missing: bool = False) -> None:
        self.nonces: list[str] = []
        self.missing = missing
        self.report = report

    async def read(self, nonce: str) -> dict[str, Any] | None:
        self.nonces.append(nonce)
        if self.missing:
            return None
        return (self.report or OPERATOR_VECTORS["join_gpu_report"]["gpu_report"]) | {"nonce": nonce}


async def test_the_self_report_is_signed_inside_the_statement_and_echoes_the_nonce(
    make_collector: Make,
) -> None:
    reader = FakeReport()

    evidence = await make_collector(gpu_report=reader).collect("n-7", EXPIRES, None)

    statement = evidence["operator_attestation"]
    signing.verify(statement["box_key"], statement)
    assert statement["gpu_report"]["nonce"] == "n-7"
    assert reader.nonces == ["n-7"]


async def test_a_signed_self_report_no_longer_verifies_once_changed(make_collector: Make) -> None:
    evidence = await make_collector(gpu_report=FakeReport()).collect("n-8", EXPIRES, None)
    statement = evidence["operator_attestation"]
    statement["gpu_report"]["gpus"][0]["uuid"] = "GPU-swapped"

    with pytest.raises(Exception, match="bad_signature"):
        signing.verify(statement["box_key"], statement)


async def test_an_unreadable_nvml_sends_a_null_self_report(make_collector: Make) -> None:
    evidence = await make_collector(gpu_report=FakeReport(missing=True)).collect(
        "n-9", EXPIRES, None
    )

    assert evidence["operator_attestation"]["gpu_report"] is None


async def test_a_dev_box_without_gpus_sends_no_self_report(
    make_collector: Make, gpu_tools: FakeGpuTools
) -> None:
    gpu_tools.facts = (9, "")
    reader = FakeReport()

    evidence = await make_collector(gpu_report=reader, expect_gpus=False).collect(
        "n-10", EXPIRES, None
    )

    assert evidence["operator_attestation"]["gpu_report"] is None
    assert reader.nonces == []


async def test_a_box_built_without_the_reader_sends_the_v1_statement_unchanged(
    make_collector: Make,
) -> None:
    evidence = await make_collector().collect(JOIN["nonce"], EXPIRES, None)

    assert "gpu_report" not in evidence["operator_attestation"]


async def test_the_self_report_evidence_matches_the_shared_vector(make_collector: Make) -> None:
    vector = OPERATOR_VECTORS["join_gpu_report"]

    evidence = await make_collector(gpu_report=FakeReport()).collect(vector["nonce"], EXPIRES, None)

    statement = evidence["operator_attestation"]
    assert statement == vector["evidence"]["operator_attestation"]
    assert (
        canonical_json({k: v for k, v in statement.items() if k != "sig"}).decode()
        == vector["canonical_statement"]
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"full_gpu": False},  # a load or weights grant (runtime)
        {"full_gpu": True, "switch_evidence": "required"},  # a recheck (runtime)
        {"switch_evidence": "learn"},  # a join or reconnect (line client, #107)
    ],
)
async def test_takes_the_same_call_as_the_tee_collector(make_collector: Make, kwargs: dict) -> None:
    # 13 Dec 2026: miner #104/#107 passed these to every collector; this one raised TypeError, so
    # no operator box could join, load or pass a recheck.
    evidence = await make_collector().collect("n-k", EXPIRES, None, **kwargs)
    assert evidence["format"]


# ---- GPU setup (NVML topology, signed with the statement) --------------------------------------


class FakeSetup:
    """A GpuSetupReader that answers `setup`, counting reads."""

    def __init__(self, setup: dict[str, Any]) -> None:
        self.reads = 0
        self.setup = setup

    async def read(self) -> dict[str, Any]:
        self.reads += 1
        return self.setup


def nvml_setup() -> dict[str, Any]:
    gpu = {
        "index": 0,
        "name": "NVIDIA H100 80GB HBM3",
        "uuid": "GPU-e68d7fde-1717-f908-87a7-474bff1c71e8",
        "serial": "1652823054127",
        "pdi": "0x5a1f00c3d2e1b4a7",
        "module_id": 5,
        "memory_mib": 81559,
        "nvlinks_up": 18,
        "fabric": {"state": "completed", "status": 0, "clique_id": 0, "cluster_uuid": "00" * 16},
    }
    return {
        "v": 1,
        "source": "nvml",
        "read_ms": 40,
        "driver": "580.196.07",
        "gpu_count": 1,
        "cc": None,
        "gpus": [gpu],
        "nvswitch_count": 1,
    }


async def test_the_gpu_setup_is_signed_inside_the_statement(make_collector: Make) -> None:
    evidence = await make_collector(gpu_setup=FakeSetup(nvml_setup())).collect("s-1", EXPIRES, None)

    statement = evidence["operator_attestation"]
    signing.verify(statement["box_key"], statement)
    assert statement["gpu_setup"]["gpus"][0]["nvlinks_up"] == 18
    assert statement["gpu_setup"]["gpus"][0]["fabric"]["state"] == "completed"


async def test_the_signed_gpu_setup_leaves_out_serial_numbers_and_pdi(make_collector: Make) -> None:
    """A signed statement is published whole, so what identifies one physical GPU stays home."""
    evidence = await make_collector(gpu_setup=FakeSetup(nvml_setup())).collect("s-2", EXPIRES, None)

    gpu = evidence["operator_attestation"]["gpu_setup"]["gpus"][0]
    assert "serial" not in gpu
    assert "pdi" not in gpu
    assert gpu["uuid"] == "GPU-e68d7fde-1717-f908-87a7-474bff1c71e8"


async def test_a_changed_gpu_setup_no_longer_verifies(make_collector: Make) -> None:
    evidence = await make_collector(gpu_setup=FakeSetup(nvml_setup())).collect("s-3", EXPIRES, None)
    statement = evidence["operator_attestation"]
    statement["gpu_setup"]["gpus"][0]["nvlinks_up"] = 0

    with pytest.raises(Exception, match="bad_signature"):
        signing.verify(statement["box_key"], statement)


async def test_an_unreadable_gpu_setup_is_sent_as_its_reason(make_collector: Make) -> None:
    failed = {"v": 1, "source": "nvml", "read_ms": 20000, "error": "nvml_timeout"}

    evidence = await make_collector(gpu_setup=FakeSetup(failed)).collect("s-4", EXPIRES, None)

    assert evidence["operator_attestation"]["gpu_setup"] == failed


async def test_a_dev_box_without_gpus_reads_no_gpu_setup(
    make_collector: Make, gpu_tools: FakeGpuTools
) -> None:
    gpu_tools.facts = (9, "")
    reader = FakeSetup(nvml_setup())

    evidence = await make_collector(gpu_setup=reader, expect_gpus=False).collect(
        "s-5", EXPIRES, None
    )

    assert evidence["operator_attestation"]["gpu_setup"] is None
    assert reader.reads == 0


async def test_a_box_built_without_the_setup_reader_sends_no_gpu_setup_key(
    make_collector: Make,
) -> None:
    evidence = await make_collector().collect("s-6", EXPIRES, None)

    assert "gpu_setup" not in evidence["operator_attestation"]


def test_both_collectors_are_typed_as_the_one_collector_protocol() -> None:
    # mypy checks these assignments: a collect() signature drift fails `make check`.
    from trishool_miner.agent.attest import Collector, EvidenceCollector

    tee: type[Collector] = EvidenceCollector
    operator: type[Collector] = OperatorEvidenceCollector
    assert tee and operator
