"""Fresh GPU evidence on a customer attest (BX-27, box_protocol_v1.md "Fresh GPU evidence on
request"): AttestGpu after the quote, under the caller's GPU nonce; one collection at a time on
the box, shared with PPCIe full_gpu rechecks; gpu_busy / gpu_unavailable with the quote still
returned; a 300 s back-off after the box hangs up on dstack."""

from __future__ import annotations

import asyncio
import json

import pytest

from trishool_miner.agent.attest import customer
from trishool_miner.agent.attest.customer import CustomerAttestor
from trishool_miner.agent.attest.dstack import AttestError
from trishool_miner.agent.attest.fake import FakeDstack
from trishool_miner.agent.attest.gpu_gate import BACKOFF_S, GpuBusyError, GpuGate
from trishool_miner.agent.interfaces import NotQuietError
from trishool_miner.agent.keys import BoxKeys
from trishool_miner.protocol import keyset, messages

NONCE = "ab" * 32
OTHER = "cd" * 32
GPU_BODY = (
    '{"bundles":[{"vendor":"nvidia","format":"nvidia-nvattest-collect-evidence-json-v1",'
    '"evidence":"7b7d"}]}'
)


class _GpuDstack(FakeDstack):
    """A dstack with AttestGpu. `hold` keeps the call open until released; `fail` answers an
    HTTP error as dstack would."""

    def __init__(self, *, hold: bool = False, fail: str | None = None) -> None:
        super().__init__()
        self.gpu_calls: list[bytes] = []
        self.hold = hold
        self.fail = fail
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.order: list[str] = []

    async def attest_body(self, report_data64: bytes) -> str:
        self.order.append("attest")
        return await super().attest_body(report_data64)

    async def info_body(self) -> str:
        self.order.append("info")
        return await super().info_body()

    async def attest_gpu_body(self, nonce32: bytes) -> str:
        self.order.append("attest_gpu")
        self.gpu_calls.append(nonce32)
        self.entered.set()
        if self.hold:
            await self.release.wait()
        if self.fail:
            raise AttestError(self.fail)
        return GPU_BODY


def attestor(dstack: FakeDstack, *, gate: GpuGate | None = None, **kw) -> CustomerAttestor:
    now = 1_700_000_000_000
    return CustomerAttestor(
        dstack,
        BoxKeys.generate(now),
        lambda: now,
        lambda: {"replica": "srv-1", "release": "box-1"},
        gpu_gate=gate or GpuGate(),
        **kw,
    )


# ---- the happy path ---------------------------------------------------------------------------


async def test_fresh_gpu_is_attest_gpu_under_the_statements_nonce_after_the_quote() -> None:
    dstack = _GpuDstack()
    box = attestor(dstack)

    result = await box.run(NONCE, gpu_evidence="fresh")

    statement = keyset.statement_bytes(result["keyset_digest"], NONCE)
    assert dstack.gpu_calls == [keyset.gpu_nonce(statement)]
    assert dstack.order == ["attest", "info", "attest_gpu"]
    assert result["gpu"] == GPU_BODY  # AttestGpu's body, exact text
    assert "gpu_error" not in result
    # The customer quote's report_data is unchanged: sha256(statement) || 32 zero bytes.
    assert dstack.attest_calls == [keyset.report_data(statement)]
    messages.check_body("attest_result", result | {"nonce": NONCE})


async def test_without_gpu_evidence_nothing_changes() -> None:
    dstack = _GpuDstack()
    box = attestor(dstack)

    result = await box.run(NONCE)

    assert dstack.gpu_calls == []
    assert result["gpu"] == "" and "gpu_error" not in result


async def test_an_unknown_gpu_evidence_value_never_calls_attest_gpu() -> None:
    dstack = _GpuDstack()
    box = attestor(dstack)

    result = await box.run(NONCE, gpu_evidence="boot")

    assert dstack.gpu_calls == [] and result["gpu"] == "" and "gpu_error" not in result


# ---- gpu_unavailable --------------------------------------------------------------------------


async def test_no_attest_gpu_tool_is_gpu_unavailable_with_the_quote() -> None:
    box = attestor(FakeDstack())  # no attest_gpu_body

    result = await box.run(NONCE, gpu_evidence="fresh")

    assert result["gpu"] == "" and result["gpu_error"] == "gpu_unavailable"
    assert result["attestation"] and result["keyset_digest"].startswith("sha256:")
    messages.check_body("attest_result", result | {"nonce": NONCE})


@pytest.mark.parametrize("code", ["dstack_http_404", "dstack_http_500", "dstack_unavailable"])
async def test_a_dstack_error_is_gpu_unavailable(code: str) -> None:
    box = attestor(_GpuDstack(fail=code))

    result = await box.run(NONCE, gpu_evidence="fresh")

    assert result["gpu"] == "" and result["gpu_error"] == "gpu_unavailable"
    assert "error" not in result


async def test_a_box_that_expects_no_gpus_does_not_call_attest_gpu() -> None:
    dstack = _GpuDstack()
    box = attestor(dstack, expect_gpus=False)

    result = await box.run(NONCE, gpu_evidence="fresh")

    assert dstack.gpu_calls == [] and result["gpu_error"] == "gpu_unavailable"


# ---- gpu_busy: one collection at a time, budget, back-off -------------------------------------


async def test_a_running_collection_makes_a_customer_attest_gpu_busy_at_once() -> None:
    gate = GpuGate()
    dstack = _GpuDstack()
    box = attestor(dstack, gate=gate)

    async with gate.hold():  # a PPCIe full_gpu recheck is collecting
        result = await asyncio.wait_for(box.run(NONCE, gpu_evidence="fresh"), 1)

    assert dstack.gpu_calls == []
    assert result["gpu"] == "" and result["gpu_error"] == "gpu_busy"
    assert result["attestation"]  # the quote is still returned


async def test_over_the_gpu_budget_is_gpu_busy_and_starts_the_back_off() -> None:
    now = [100.0]
    gate = GpuGate(monotonic=lambda: now[0])
    dstack = _GpuDstack(hold=True)
    box = attestor(dstack, gate=gate, gpu_budget_s=0.05)

    result = await asyncio.wait_for(box.run(NONCE, gpu_evidence="fresh"), 2)

    assert result["gpu"] == "" and result["gpu_error"] == "gpu_busy"
    assert result["attestation"]
    # For 300 s nobody calls AttestGpu: the next customer is gpu_busy at once.
    now[0] += BACKOFF_S - 1
    again = await box.run(OTHER, gpu_evidence="fresh")
    assert again["gpu_error"] == "gpu_busy" and len(dstack.gpu_calls) == 1
    # Then it runs again.
    now[0] += 2
    dstack.hold = False
    third = await box.run("ef" * 32, gpu_evidence="fresh")
    assert third["gpu"] == GPU_BODY and len(dstack.gpu_calls) == 2


async def test_a_fresh_attest_whose_whole_budget_runs_out_mid_collection_backs_off() -> None:
    gate = GpuGate()
    dstack = _GpuDstack(hold=True)
    box = attestor(dstack, gate=gate, fresh_budget_s=0.1, gpu_budget_s=5)

    result = await asyncio.wait_for(box.run(NONCE, gpu_evidence="fresh"), 2)

    assert result == {"error": "timeout"}
    assert not gate.open()  # hung up on dstack: back-off


async def test_the_fresh_attest_gets_the_longer_overall_budget() -> None:
    assert customer.GPU_BUDGET_S == 5.0
    assert customer.FRESH_PROOF_BUDGET_S == customer.PROOF_BUDGET_S + customer.GPU_BUDGET_S == 17.0
    assert BACKOFF_S == 300.0


async def test_a_slow_quote_leaves_the_fresh_proof_its_own_gpu_budget() -> None:
    """A quote path that takes longer than 12 s still gets its answer, with fresh GPU evidence,
    inside the 17 s overall budget (scaled down here)."""

    class _SlowQuote(_GpuDstack):
        async def attest_body(self, report_data64: bytes) -> str:
            await asyncio.sleep(0.15)
            return await super().attest_body(report_data64)

    box = attestor(_SlowQuote(), budget_s=0.1, fresh_budget_s=0.4, gpu_budget_s=0.2)

    result = await asyncio.wait_for(box.run(NONCE, gpu_evidence="fresh"), 2)

    assert result["gpu"] == GPU_BODY


# ---- the gate on its own, and the PPCIe recheck side -------------------------------------------


async def test_the_gate_refuses_a_second_holder_and_frees_after() -> None:
    gate = GpuGate()
    async with gate.hold():
        assert not gate.open()
        with pytest.raises(GpuBusyError):
            async with gate.hold():
                pass
    assert gate.open()


async def test_gpu_busy_is_a_not_quiet_error_so_a_recheck_answers_busy() -> None:
    assert issubclass(GpuBusyError, NotQuietError)


async def test_a_cancelled_or_timed_out_hold_backs_off_but_an_error_does_not() -> None:
    now = [0.0]
    gate = GpuGate(monotonic=lambda: now[0])
    with pytest.raises(AttestError):
        async with gate.hold():
            raise AttestError("dstack_http_500")
    assert gate.open()  # dstack answered: nothing left running

    with pytest.raises(TimeoutError):
        async with gate.hold():
            raise TimeoutError
    assert not gate.open()
    now[0] = BACKOFF_S + 0.1
    assert gate.open()

    with pytest.raises(AttestError):
        async with gate.hold():
            raise AttestError("ppcie_collect_timeout")  # PPCIe's own timeout hangs up too
    assert not gate.open()


async def test_a_running_customer_collection_makes_a_ppcie_recheck_busy() -> None:
    """The recheck side of the shared gate: the collector refuses with GpuBusyError, which the
    runtime answers `busy` (spec: the platform retries it and never fails a box for it)."""
    from trishool_miner.agent.attest.collector import EvidenceCollector, GpuPlan

    gate = GpuGate()
    dstack = _GpuDstack(hold=True)
    box = attestor(dstack, gate=gate)
    collector = EvidenceCollector(
        BoxKeys.generate(),
        dstack,
        gpu_runner=None,  # type: ignore[arg-type]
        gpu_proof="ppcie",
        gpu_count=1,
        nvswitch_count=0,
        quiet=_never_quiet,
        gpu_gate=gate,
    )
    running = asyncio.create_task(box.run(NONCE, gpu_evidence="fresh"))
    await dstack.entered.wait()

    with pytest.raises(GpuBusyError):
        await collector._ppcie(b"\x01" * 32, "required", GpuPlan("ppcie", 1, 0))

    dstack.release.set()
    assert (await running)["gpu"] == GPU_BODY


def _never_quiet():  # the quiet gate must not even be asked while the GPU gate is held
    raise AssertionError("quiet moment asked while a GPU collection runs")


async def test_the_answer_logs_the_gpu_code_never_the_nonce(caplog) -> None:
    import logging

    caplog.set_level(logging.INFO, logger="trishool_miner.agent.attest")
    box = attestor(_GpuDstack())

    await box.run(NONCE, gpu_evidence="fresh")

    [answered] = [r for r in caplog.records if r.getMessage() == "attest_answered"]
    assert answered.trishool_fields["gpu_code"] == "ok"
    assert NONCE not in caplog.text
    assert json.dumps(GPU_BODY) not in caplog.text


async def test_customer_gpu_is_supported_only_by_a_dstack_box() -> None:
    from trishool_miner.agent.attest.box_key import BoxKey

    assert attestor(_GpuDstack()).customer_gpu
    assert attestor(FakeDstack()).customer_gpu  # declares; answers gpu_unavailable
    operator = CustomerAttestor(
        None,
        BoxKeys.generate(),
        lambda: 0,
        lambda: {"replica": "x", "release": "r"},
        box_key=BoxKey.from_seed(b"\x01" * 32),
    )
    assert not operator.customer_gpu


# ---- on the line: declared, passed through, answered --------------------------------------------


async def test_the_box_declares_customer_gpu_and_answers_a_fresh_attest(make_box) -> None:
    from ..line.fakeplat import FakePlatform

    plat = FakePlatform(encrypted=True)
    await plat.start()
    dstack = _GpuDstack()
    try:
        make_box(plat, dstack=dstack)
        conn = await plat.wait_admitted()
        [hello] = conn.of("hello")
        assert hello["declared"]["customer_gpu"] == 1

        await plat.send(conn, "attest", {"nonce": NONCE, "gpu_evidence": "fresh"})
        await plat.wait_for(lambda: conn.of("attest_result"))

        [result] = conn.of("attest_result")
        assert result["gpu"] == GPU_BODY and result["nonce"] == NONCE
        assert len(dstack.gpu_calls) == 1
        assert conn.rejected == []
    finally:
        await plat.stop()


async def test_a_plain_attest_on_the_line_never_calls_attest_gpu(make_box) -> None:
    from ..line.fakeplat import FakePlatform

    plat = FakePlatform(encrypted=True)
    await plat.start()
    dstack = _GpuDstack()
    try:
        make_box(plat, dstack=dstack)
        conn = await plat.wait_admitted()

        await plat.send(conn, "attest", {"nonce": NONCE})
        await plat.wait_for(lambda: conn.of("attest_result"))

        [result] = conn.of("attest_result")
        assert result["gpu"] == "" and "gpu_error" not in result
        assert dstack.gpu_calls == []
    finally:
        await plat.stop()
