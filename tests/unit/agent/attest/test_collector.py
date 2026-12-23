"""EvidenceCollector: the evidence object, its binding to the nonce and session key, the
checks on the nonce, and the rule that evidence carries no floats."""

import json
import os
import time
from typing import Any

import httpx
import pytest

from tests.unit.agent.attest.test_versioned import attestation
from trishool_miner.agent.attest import AttestError, EvidenceCollector
from trishool_miner.agent.attest.dstack import DstackClient
from trishool_miner.agent.attest.fake import FakeDstack, fake_quote_report_data
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import binding, messages, signing
from trishool_miner.protocol.objects import (
    CpuEvidence,
    EvidenceObject,
    Hardware,
    WeightHashes,
)


def nonce() -> str:
    return signing.to_text(os.urandom(32))


def expires(ttl_ms: int = 60_000) -> int:
    return time.time_ns() // 1_000_000 + ttl_ms


def has_float(value: Any) -> bool:
    if isinstance(value, float):
        return True
    if isinstance(value, dict):
        return any(has_float(v) for v in value.values())
    if isinstance(value, list):
        return any(has_float(v) for v in value)
    return False


def setup(**kw: Any) -> tuple[EvidenceCollector, BoxKeys, FakeDstack]:
    keys, fake = BoxKeys.generate(), FakeDstack(n_gpus=3)
    inv = "0, NVIDIA H100, GPU-1, 81559\n"

    async def runner(argv: list[str]) -> tuple[int, str]:
        return (0, "CC status: ON") if "conf-compute" in argv else (0, inv)

    return EvidenceCollector(keys, fake, gpu_runner=runner, **kw), keys, fake


async def test_binding_and_gpus() -> None:
    col, keys, _ = setup()
    n = nonce()
    ev = await col.collect(n, expires(), "mr-1")
    rd = binding.report_data(n, keys.session_pubkey, "mr-1")
    assert ev["report_data"] == rd.hex() and ev["model_release_id"] == "mr-1"
    obj = EvidenceObject.model_validate(ev)
    assert fake_quote_report_data(obj.cpu.quote) == binding.tdx_report_data(rd)
    assert obj.gpus == []  # no AttestGpu: the boot record proves the GPUs
    assert json.loads(obj.boot_gpu_evidence or "") == [FakeDstack(n_gpus=3).boot_gpu_bundle()]
    assert "gpu_raw" not in ev and obj.cpu.raw is not None
    assert obj.gpu_inventory[0].cc_mode == "on"
    assert not has_float(ev)


async def test_no_model_loaded_is_bound_as_none() -> None:
    col, keys, _ = setup()
    n = nonce()
    ev = await col.collect(n, expires(), None)
    assert ev["model_release_id"] is None
    assert ev["report_data"] == binding.report_data(n, keys.session_pubkey, None).hex()


async def test_hardware_inventory() -> None:
    col, _, _ = setup()
    hw = await col.hardware()
    assert hw[0].uuid == "GPU-1" and hw[0].memory_mib == 81559 and hw[0].cc_mode == "on"


async def test_expired_and_bad() -> None:
    col, _, _ = setup()
    await col.collect(nonce(), expires(-29_000), None)
    with pytest.raises(AttestError) as e:
        await col.collect(nonce(), expires(-31_000), None)
    assert e.value.code == "challenge_expired"
    with pytest.raises(AttestError) as e:
        await col.collect(nonce(), expires(60_000 + 30_000 + 1), None)
    assert e.value.code == "challenge_expired"
    for bad in ("", "x" * (binding.MAX_NONCE_BYTES + 1)):
        with pytest.raises(AttestError) as e:
            await col.collect(bad, expires(), None)
        assert e.value.code == "bad_challenge"


async def test_reuse_refused() -> None:
    col, _, _ = setup()
    n = nonce()
    await col.collect(n, expires(), None)
    with pytest.raises(AttestError) as e:
        await col.collect(n, expires(), None)
    assert e.value.code == "challenge_reused"
    with pytest.raises(AttestError) as e:
        col.check_nonce(n, expires())  # the `{}` answer on a reconnect checks the same rules
    assert e.value.code == "challenge_reused"


async def test_join_attest_asks_for_boot_gpu_and_copies_the_raw_field() -> None:
    raw = (
        '{"event_log":"[]","quote":"aa","boottime_gpu_evidence":'
        '[{"vendor":"nvidia", "z":1, "a":[true]}]}'
    )
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(200, content=raw.encode())

    client = DstackClient(transport=httpx.MockTransport(handler))
    col, _, _ = setup()
    col._dstack = client
    col._expect_gpus = False
    ev = await col.collect(nonce(), expires(), None)

    assert seen[0]["include_boottime_gpu_evidence"] is True
    assert "report_data" in seen[0]
    assert ev["boot_gpu_evidence"] == '[{"vendor":"nvidia", "z":1, "a":[true]}]'


@pytest.mark.parametrize("answer", [{}, {"boottime_gpu_evidence": []}])
async def test_a_box_with_gpus_and_no_boot_record_refuses_to_prove(answer: dict[str, Any]) -> None:
    class NoBootRecord(FakeDstack):
        async def attest(self, report_data64: bytes) -> dict[str, Any]:
            base = await super().attest(report_data64)
            base.pop("boottime_gpu_evidence")
            return base | answer

    col, _, _ = setup()
    col._dstack = NoBootRecord()

    with pytest.raises(AttestError) as refused:
        await col.collect(nonce(), expires(), None)

    assert refused.value.code == "no_boot_gpu_evidence"


async def test_no_gpus_and_optionals() -> None:
    async def wr() -> dict[str, Any]:
        return {"manifest_hash": "h", "files": {"a": "b"}}

    async def sm() -> str | None:
        return "model-x"

    col, _, _ = setup(expect_gpus=False, weight_report=wr, served_model=sm)
    ev = EvidenceObject.model_validate(await col.collect(nonce(), expires(), None))
    assert ev.gpus == []
    assert ev.weight_hashes.manifest_hash == "h" and ev.served_model == "model-x"


# One claim in dstack's own H100 boot-record fixture (dstack-util/tests/fixtures) is 2,039
# bytes of JSON; this stands in for it, padded to that size, one per GPU.
_CLAIM = {"x-nvidia-device-type": "gpu", "measres": "success", "pad": "x" * 1950}


def test_an_eight_gpu_boot_record_fits_in_one_frame() -> None:
    record = {"result_code": 0, "claims": [_CLAIM] * 8, "detached_eat": ["y" * 3400]}
    bundle = {
        "vendor": "nvidia",
        "format": "nvidia-nvattest-boottime-json-v1",
        "evidence": json.dumps(record).encode().hex(),
    }
    evidence = EvidenceObject(
        report_data="cd" * 32,
        cpu=CpuEvidence(quote="00", event_log=[]),
        boot_gpu_evidence=json.dumps([bundle]),
        gpus=[],
        gpu_inventory=[
            Hardware(
                index=i,
                name="NVIDIA H200",
                uuid=f"GPU-{i:08d}-0000-0000-0000-000000000000",
                memory_mib=143771,
                cc_mode="on",
            )
            for i in range(8)
        ],
        weight_hashes=WeightHashes(),
    )
    dumped = evidence.model_dump(mode="json")
    message = {
        "v": 1,
        "type": "evidence",
        "seq": 2,
        "body": {"nonce": "bm9uY2Utb25l", "evidence": dumped},
    }
    # 1 MiB is the hub's limit on messages the box sends.
    assert len(messages.canonical(message)) < 1024 * 1024


class FakeGpuSetup:
    def __init__(self) -> None:
        self.reads = 0

    async def read(self) -> dict[str, Any]:
        self.reads += 1
        return {"v": 1, "source": "nvml", "read_ms": 40, "gpu_count": 1}


async def test_a_full_proof_carries_the_gpu_setup_self_report_beside_the_signed_evidence() -> None:
    gpu_setup = FakeGpuSetup()
    col, _, _ = setup(gpu_setup=gpu_setup)

    ev = await col.collect(nonce(), expires(), None)

    assert ev["gpu_setup"]["gpu_count"] == 1
    assert ev["boot_gpu_evidence"]  # the self-report sits beside the proof, never replaces it
    assert EvidenceObject.model_validate(ev).gpu_setup == ev["gpu_setup"]


async def test_a_tdx_only_proof_reads_no_gpu_setup() -> None:
    gpu_setup = FakeGpuSetup()
    col, _, _ = setup(gpu_setup=gpu_setup)

    ev = await col.collect(nonce(), expires(), "mr-1", full_gpu=False)

    assert "gpu_setup" not in ev
    assert gpu_setup.reads == 0


async def test_a_box_with_the_gpu_setup_switched_off_sends_no_gpu_setup_key() -> None:
    col, _, _ = setup()

    ev = await col.collect(nonce(), expires(), None)

    assert "gpu_setup" not in ev


# served.tee (box_protocol_v1.md, Receipt v2): the label comes from the evidence the box just
# proved with, never from a constant: `dstack-<platform.kind>`, plus `+nvidia-cc` only when the
# evidence carries dstack's measured boot GPU record.


class V1Dstack(FakeDstack):
    """A dstack answering with a VersionedAttestation of `kind`, with or without a boot record."""

    def __init__(self, kind: str, boot_gpu: bool) -> None:
        super().__init__(n_gpus=1 if boot_gpu else 0)
        self.kind = kind

    async def attest(self, report_data64: bytes) -> dict[str, Any]:
        answer = await super().attest(report_data64)
        answer.pop("quote")
        answer["attestation"] = attestation(self.kind, rd=report_data64).hex()
        return answer


@pytest.mark.parametrize(
    ("kind", "boot_gpu", "label"),
    [
        ("tdx", False, "dstack-tdx"),
        ("gcp-tdx", False, "dstack-gcp-tdx"),
        ("tdx", True, "dstack-tdx+nvidia-cc"),
        ("gcp-tdx", True, "dstack-gcp-tdx+nvidia-cc"),
    ],
)
async def test_the_served_tee_label_is_what_the_evidence_proves(
    kind: str, boot_gpu: bool, label: str
) -> None:
    col, _, _ = setup(expect_gpus=boot_gpu)
    col._dstack = V1Dstack(kind, boot_gpu)

    ev = await col.collect(nonce(), expires(), None)

    assert ev["cpu"]["raw"]["platform_kind"] == kind
    assert ("boot_gpu_evidence" in ev) is boot_gpu
    assert col.served_tee == label


async def test_no_label_before_any_proof() -> None:
    col, _, _ = setup()

    assert col.served_tee is None


async def test_a_legacy_dstack_answer_names_no_platform_so_no_label() -> None:
    class Legacy(FakeDstack):
        async def attest(self, report_data64: bytes) -> dict[str, Any]:
            answer = await super().attest(report_data64)
            answer["quote"] = "04" * 600  # a real-looking quote, no platform kind anywhere
            return answer

    col, _, _ = setup(expect_gpus=False)
    col._dstack = Legacy(n_gpus=0)

    await col.collect(nonce(), expires(), None)

    assert col.served_tee is None


async def test_a_fake_dstack_quote_is_labelled_fake() -> None:
    col, _, _ = setup()

    await col.collect(nonce(), expires(), None)

    assert col.served_tee == "fake"


async def test_a_failed_proof_keeps_the_last_proven_label() -> None:
    col, _, _ = setup(expect_gpus=False)
    col._dstack = V1Dstack("tdx", boot_gpu=False)
    await col.collect(nonce(), expires(), None)
    n = nonce()
    await col.collect(n, expires(), None)

    with pytest.raises(AttestError):
        await col.collect(n, expires(), None)  # reused nonce

    assert col.served_tee == "dstack-tdx"


# ---- binding 2: the engine the launcher runs ---------------------------------------------

SWAPPED = binding.Engine(release_id="c15a", digest="sha256:" + "2" * 64)


async def test_a_binding_2_box_binds_and_names_the_engine_its_launcher_runs() -> None:
    async def engine() -> binding.Engine:
        return SWAPPED

    col, keys, _ = setup(engine=engine)
    n = nonce()

    ev = await col.collect(n, expires(), "mr-1")

    rd = binding.report_data(n, keys.session_pubkey, "mr-1", SWAPPED)
    assert ev["report_data"] == rd.hex()
    assert ev["engine"] == {"release_id": "c15a", "digest": SWAPPED.digest}
    assert fake_quote_report_data(EvidenceObject.model_validate(ev).cpu.quote) == (
        binding.tdx_report_data(rd)
    )


async def test_a_binding_2_box_that_cannot_name_its_engine_does_not_prove() -> None:
    async def engine() -> binding.Engine:
        raise AttestError("engine_unknown")

    col, _, _ = setup(engine=engine)

    with pytest.raises(AttestError) as caught:
        await col.collect(nonce(), expires(), None)

    assert caught.value.code == "engine_unknown"


async def test_a_binding_1_box_sends_no_engine() -> None:
    col, _, _ = setup()

    ev = await col.collect(nonce(), expires(), None)

    assert "engine" not in ev


# ---- binding 2 fallback: a launcher that does not answer in time (23 Dec, option A) ------------


async def test_a_silent_launcher_falls_back_to_a_binding_1_proof_and_says_so(caplog) -> None:  # type: ignore[no-untyped-def]
    """No answer from the launcher in time: today's binding-1 proof instead of none, marked
    `binding_fallback` in the evidence and logged, never silently."""
    from trishool_miner.agent.attest.collector import EngineSilent

    async def engine() -> binding.Engine:
        raise EngineSilent("launcher_timeout")

    col, keys, _ = setup(engine=engine)
    n = nonce()

    with caplog.at_level("WARNING"):
        ev = await col.collect(n, expires(), "mr-1")

    rd = binding.report_data(n, keys.session_pubkey, "mr-1")
    assert ev["report_data"] == rd.hex()
    assert "engine" not in ev
    assert ev["binding_fallback"] == "launcher_timeout"
    fallbacks = [r for r in caplog.records if r.getMessage() == "proof_binding_fallback"]
    assert len(fallbacks) == 1
    assert fallbacks[0].trishool_fields == {"reason": "launcher_timeout"}  # type: ignore[attr-defined]


async def test_a_binding_2_proof_carries_no_fallback_mark() -> None:
    async def engine() -> binding.Engine:
        return SWAPPED

    col, _, _ = setup(engine=engine)

    ev = await col.collect(nonce(), expires(), None)

    assert "binding_fallback" not in ev
