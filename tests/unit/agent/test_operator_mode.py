"""TRISHOOL_TEE_MODE=operator in the runtime: no dstack client at all, the box key made on the data
disk, the operator-attested collector and customer proof chosen, and receipts that say so. The rest
of the runtime (heartbeat, weights, engine) is the one code path every mode shares."""

from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent import __main__ as agent_main
from trishool_miner.agent.attest.gpu_report import GpuReportReader
from trishool_miner.agent.attest.gpu_setup import GpuSetupReader
from trishool_miner.agent.attest.operator_attest import OperatorEvidenceCollector
from trishool_miner.agent.interfaces import ChatRequest, ReceiptContext
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.agent.runtime import AgentRuntime
from trishool_miner.agent.serve import RequestServer
from trishool_miner.agent.serve.receipts import ReceiptBuilder
from trishool_miner.agent.weights.errors import WeightsError
from trishool_miner.protocol import signing
from trishool_miner.protocol.receipt_v2 import signature_ok

from .conftest import make_config
from .line.fakeplat import FakePlatform
from .stubs import StubEngine, StubGateway, StubServer
from .weights.hf_fake import FakeHf


def operator_runtime(plat: FakePlatform, tmp_path: Path, **kw: Any) -> AgentRuntime:
    config = make_config(plat, tmp_path, tee_mode="operator", **kw)
    return AgentRuntime(config, StubEngine(), StubServer(), ssh_gateway=StubGateway())


async def test_operator_mode_never_builds_a_dstack_client(
    plat: FakePlatform, tmp_path: Path
) -> None:
    runtime = operator_runtime(plat, tmp_path, dstack_socket=str(tmp_path / "no-such.sock"))

    assert runtime.dstack is None
    assert isinstance(runtime.collector, OperatorEvidenceCollector)


async def test_operator_mode_sends_no_gpu_self_report_by_default(
    plat: FakePlatform, tmp_path: Path
) -> None:
    """A platform that doesn't know `gpu_report` refuses the whole statement (exact key set), so
    the key stays absent until the image is switched on for a platform that accepts it."""
    runtime = operator_runtime(plat, tmp_path)

    assert runtime.collector._gpu_report is None


async def test_operator_mode_signs_an_nvml_gpu_self_report_when_switched_on(
    plat: FakePlatform, tmp_path: Path
) -> None:
    runtime = operator_runtime(plat, tmp_path, gpu_report=True)

    assert isinstance(runtime.collector._gpu_report, GpuReportReader)


async def test_operator_mode_sends_no_gpu_setup_by_default(
    plat: FakePlatform, tmp_path: Path
) -> None:
    """A platform that doesn't know the statement's `gpu_setup` refuses the whole statement."""
    runtime = operator_runtime(plat, tmp_path)

    assert runtime.collector._gpu_setup is None


async def test_operator_mode_signs_the_gpu_setup_when_switched_on(
    plat: FakePlatform, tmp_path: Path
) -> None:
    runtime = operator_runtime(plat, tmp_path, operator_gpu_setup=True)

    assert isinstance(runtime.collector._gpu_setup, GpuSetupReader)


async def test_operator_mode_makes_the_box_key_on_the_data_disk(
    plat: FakePlatform, tmp_path: Path
) -> None:
    runtime = operator_runtime(plat, tmp_path)

    path = tmp_path / "data" / "operator-attest" / "box_key"
    assert path.stat().st_mode & 0o777 == 0o600
    assert runtime.box_key is not None
    assert operator_runtime(plat, tmp_path).box_key.public_text == runtime.box_key.public_text


async def test_the_customer_proof_of_an_operator_box_is_its_box_key_signature(
    plat: FakePlatform, tmp_path: Path
) -> None:
    runtime = operator_runtime(plat, tmp_path)

    result = await runtime.attestor.run("ab" * 32)

    assert (result["attestation"], result["info"], result["gpu"]) == ("", "", "")
    assert result["operator_attested"]["box_key"] == runtime.box_key.public_text


async def test_dstack_mode_makes_no_box_key(plat: FakePlatform, tmp_path: Path) -> None:
    config = make_config(plat, tmp_path, tee_mode="fake")

    runtime = AgentRuntime(config, StubEngine(), StubServer(), ssh_gateway=StubGateway())

    assert runtime.box_key is None
    assert not (tmp_path / "data" / "operator-attest").exists()


def build_v2(builder: ReceiptBuilder, served_tee: str | None = "dstack-tdx") -> dict[str, Any]:
    ctx = ReceiptContext(
        "s-1", "w-1", "7d" * 32, "box-1", None, "rel-1", "cd" * 32, served_tee=served_tee
    )
    req = ChatRequest("r-1", {"model": "m"}, [], "salt", receipt_context={"receipt_id": "x"})
    return builder.build_v2(
        ctx,
        req,
        model="m",
        answer_sha256="ef" * 32,
        outcome="completed",
        finish_reason="stop",
        tokens=(1, 0, 1),
        times={"received_at": 1, "first_token_at": 2, "finished_at": 3},
    )


def test_an_operator_box_signs_receipts_with_no_tee_and_operator_attested_trust() -> None:
    keys = BoxKeys.generate(0)

    receipt = build_v2(ReceiptBuilder(keys, operator_attested=True))

    assert (receipt["served"]["tee"], receipt["served"]["trust"]) == ("none", "operator_attested")
    assert signature_ok(receipt, keys.session_pubkey)


def test_an_operator_box_ignores_any_tee_label() -> None:
    receipt = build_v2(ReceiptBuilder(BoxKeys.generate(0), operator_attested=True), "dstack-tdx")

    assert (receipt["served"]["tee"], receipt["served"]["trust"]) == ("none", "operator_attested")


@pytest.mark.parametrize("label", ["dstack-tdx", "dstack-gcp-tdx+nvidia-cc"])
def test_a_tee_box_signs_the_label_its_evidence_proved(label: str) -> None:
    receipt = build_v2(ReceiptBuilder(BoxKeys.generate(0)), label)

    assert (receipt["served"]["tee"], receipt["served"]["trust"]) == (label, "hardware")


@pytest.mark.parametrize("label", [None, "", "none"])
def test_a_tee_box_with_no_proven_label_signs_nothing(label: str | None) -> None:
    with pytest.raises(ValueError, match="served_tee_unproven"):
        build_v2(ReceiptBuilder(BoxKeys.generate(0)), label)


async def test_a_tee_box_has_no_receipt_context_until_its_evidence_names_a_label(
    plat: FakePlatform, tmp_path: Path
) -> None:
    runtime = AgentRuntime(
        make_config(plat, tmp_path, tee_mode="fake"),
        StubEngine(),
        StubServer(),
        ssh_gateway=StubGateway(),
    )
    runtime.client.server_id, runtime.client.attestation_id = "s-1", "7d" * 32
    runtime.loaded_release, runtime._weight_report = "rel-1", {"manifest_hash": "cd" * 32}

    assert runtime.collector.served_tee is None
    assert runtime.receipt_context() is None

    runtime.collector.served_tee = "dstack-tdx"  # type: ignore[misc]
    ctx = runtime.receipt_context()

    assert ctx is not None and ctx.served_tee == "dstack-tdx"


async def test_an_operator_box_context_names_no_tee(plat: FakePlatform, tmp_path: Path) -> None:
    runtime = operator_runtime(plat, tmp_path)
    runtime.client.server_id, runtime.client.attestation_id = "s-1", "7d" * 32
    runtime.loaded_release, runtime._weight_report = "rel-1", {"manifest_hash": "cd" * 32}

    ctx = runtime.receipt_context()

    assert ctx is not None and ctx.served_tee == "none"


async def test_the_request_server_of_an_operator_box_writes_operator_attested_receipts(
    plat: FakePlatform, tmp_path: Path
) -> None:
    keys = BoxKeys.generate(0)
    config = make_config(plat, tmp_path, tee_mode="operator")

    server = RequestServer.from_config(config, keys, lambda: None, dict)

    assert build_v2(server._receipts)["served"]["trust"] == "operator_attested"
    assert signing.key_id(keys.session_pubkey) == build_v2(server._receipts)["key_id"]


def test_the_agent_stops_at_start_when_the_box_key_file_is_bad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "operator-attest"
    folder.mkdir(mode=0o700)
    (folder / "box_key").write_bytes(b"short")
    (folder / "box_key").chmod(0o600)
    for name, value in {
        "TRISHOOL_LINE_URL": "wss://platform.invalid/v1/box/connect",
        "TRISHOOL_CONTROL_PUBKEY": signing.to_text(b"\x01" * 32),
        "TRISHOOL_MINER_KEY": "trmk_FAKE_TEST_KEY_0123456789",
        "TRISHOOL_DATA_DIR": str(tmp_path),
        "TRISHOOL_TEE_MODE": "operator",
    }.items():
        monkeypatch.setenv(name, value)

    assert agent_main.main() == 2
    assert (folder / "box_key").read_bytes() == b"short"


# Private models: only a TEE box or an operator-attested box may take a ticket (an allow-list, so
# a mode added later is refused until someone decides it may).


@pytest.mark.parametrize("mode", ["dstack", "operator"])
@pytest.mark.parametrize("source", ["hf_private", "hf_gated"])
def test_tee_and_operator_boxes_may_take_private_model_tickets(
    plat: FakePlatform, tmp_path: Path, mode: str, source: str
) -> None:
    runtime = operator_runtime(plat, tmp_path)
    runtime.config.tee_mode = mode

    runtime._check_weights(FakeHf({"config.json": b"{}"}).spec(source))


@pytest.mark.parametrize("mode", ["fake", "future-mode", ""])
@pytest.mark.parametrize("source", ["hf_private", "hf_gated"])
def test_any_other_mode_refuses_private_model_tickets(
    plat: FakePlatform, tmp_path: Path, mode: str, source: str
) -> None:
    runtime = operator_runtime(plat, tmp_path)
    runtime.config.tee_mode = mode  # past config validation, as a mode added later would be

    with pytest.raises(WeightsError, match="private_needs_tee"):
        runtime._check_weights(FakeHf({"config.json": b"{}"}).spec(source))


def test_a_public_model_needs_no_tee(plat: FakePlatform, tmp_path: Path) -> None:
    runtime = operator_runtime(plat, tmp_path)
    runtime.config.tee_mode = "future-mode"

    runtime._check_weights(FakeHf({"config.json": b"{}"}).spec("hf_public"))
