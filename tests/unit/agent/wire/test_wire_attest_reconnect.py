"""A customer attest after the line drops and comes back (night9, 8 Dec: after a hub restart both
27B boxes stopped answering customer attests while rechecks still worked). The proof gate lives
in the runtime, the line's tasks die with the line: a proof cut off by the drop must not keep the
gate, and the new line's attests must be answered."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from trishool_miner.agent.attest.fake import FakeDstack

from .conftest import MakeBox, Release, active_box
from .hub import StrictHub

NONCE = "0123456789abcdef" * 4
NONCE2 = "fedcba9876543210" * 4


class SlowDstack(FakeDstack):
    """dstack whose next quote waits until the test lets it go (one proof in flight); the
    quotes after it (the rejoin's proof, the next attest) answer as usual."""

    def __init__(self) -> None:
        super().__init__()
        self.gate: asyncio.Event | None = None
        self.started = asyncio.Event()

    async def attest_body(self, report_data64: bytes) -> str:
        gate, self.gate = self.gate, None
        if gate is not None:
            self.started.set()
            await gate.wait()
        return await super().attest_body(report_data64)


def answered(conn: Any) -> list[dict[str, Any]]:
    return conn.of("attest_result")


@pytest.mark.frames("attest", "attest_result")
async def test_a_customer_attest_is_answered_after_the_line_comes_back(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    _, conn = await active_box(hub, make_real_box, release)
    await hub.send(conn, "attest", {"nonce": NONCE})
    await hub.wait_for(lambda: len(answered(conn)) == 1)

    await hub.drop_connections()
    new = await hub.wait_admitted(n=2)
    await hub.send(new, "attest", {"nonce": NONCE2})
    await hub.wait_for(lambda: len(answered(new)) == 1, timeout=10)

    assert "card" in answered(new)[0], answered(new)[0]


@pytest.mark.frames("attest", "attest_result")
async def test_an_attest_cut_off_by_a_line_drop_does_not_block_the_next_line(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    dstack = SlowDstack()
    _, conn = await active_box(hub, make_real_box, release, dstack=dstack)
    dstack.gate = asyncio.Event()
    await hub.send(conn, "attest", {"nonce": NONCE})
    await asyncio.wait_for(dstack.started.wait(), 10)

    await hub.drop_connections()
    new = await hub.wait_admitted(n=2)
    await hub.send(new, "attest", {"nonce": NONCE2})
    await hub.wait_for(lambda: len(answered(new)) == 1, timeout=10)

    assert "card" in answered(new)[0], answered(new)[0]


@pytest.mark.frames("attest", "attest_result")
async def test_answers_out_of_order_each_name_their_own_request(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    """The hub matched answers by order, so one unanswered attest shifted every later answer
    onto the wrong request (night9). Each answer now carries its attest's nonce."""
    dstack = SlowDstack()
    _, conn = await active_box(hub, make_real_box, release, dstack=dstack)
    dstack.gate = asyncio.Event()
    await hub.send(conn, "attest", {"nonce": NONCE})
    await asyncio.wait_for(dstack.started.wait(), 10)
    await hub.send(conn, "attest", {"nonce": "00" * 32})  # answered at once: bad_nonce
    await hub.wait_for(lambda: len(answered(conn)) == 1)

    # The second attest is answered first, while the first proof still runs: by nonce, not order.
    assert answered(conn) == [{"error": "bad_nonce", "nonce": "00" * 32}]


class LockedDstack(FakeDstack):
    """dstack's guest agent as written: every quote behind one global lock, each taking
    `quote_s` (dstack 0.6.6 guest-agent rpc_service.rs, attest_lock + spawn_blocking)."""

    def __init__(self, quote_s: float) -> None:
        super().__init__()
        self.quote_s = quote_s
        self.lock = asyncio.Lock()

    async def attest_body(self, report_data64: bytes) -> str:
        async with self.lock:
            await asyncio.sleep(self.quote_s)
            return await super().attest_body(report_data64)


@pytest.mark.parametrize("quote_s", [0.05, 0.4], ids=["quotes-fit", "quotes-overrun"])
@pytest.mark.frames("order", "attest", "attest_result")
@pytest.mark.orders("recheck")
async def test_the_first_attest_after_a_reconnect_is_answered_within_budget_under_quote_load(
    hub: StrictHub, make_real_box: MakeBox, release: Release, quote_s: float
) -> None:
    """Night9: right after the line comes back, a forced recheck holds dstack's one quote lock;
    the first customer attest still gets an answer within the budget, with its nonce: a proof,
    or a clean busy/timeout, never silence."""
    dstack = LockedDstack(0.01)
    box, _ = await active_box(hub, make_real_box, release, dstack=dstack)
    attestor = box.runtime.attestor
    attestor._budget_s, attestor._queue_wait_s = 0.6, 0.2  # the 12 s / 4 s rule, scaled down
    await hub.drop_connections()
    new = await hub.wait_admitted(n=2)
    dstack.quote_s = quote_s
    loop = asyncio.get_running_loop()

    ch = hub.issue(new)
    await hub.order(new, "recheck", {"nonce": ch.nonce})  # takes the quote lock first
    sent = loop.time()
    await hub.send(new, "attest", {"nonce": NONCE2})
    await hub.wait_for(lambda: len(answered(new)) == 1, timeout=5)
    took = loop.time() - sent

    [answer] = answered(new)
    assert took < 0.6 + 0.2, took  # within the budget, plus the line's own small delays
    assert answer["nonce"] == NONCE2
    assert "card" in answer or answer.get("error") in ("busy", "timeout"), answer


@pytest.mark.parametrize("bad", ["ab", "AB" * 32, "g" * 64, "ab" * 33])
@pytest.mark.frames("attest", "attest_result")
async def test_a_malformed_nonce_is_answered_bad_nonce_without_echoing_it(
    hub: StrictHub, make_real_box: MakeBox, release: Release, bad: str
) -> None:
    """The hub refuses an attest_result whose nonce is not 64 lowercase hex, which would cost
    the line: such an attest is answered bad_nonce with no nonce at all."""
    _, conn = await active_box(hub, make_real_box, release)

    await hub.send(conn, "attest", {"nonce": bad})
    await hub.wait_for(lambda: len(answered(conn)) == 1)

    assert answered(conn) == [{"error": "bad_nonce"}]


@pytest.mark.frames("attest", "attest_result")
async def test_the_zero_nonce_is_refused_but_still_echoed(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    """64 zeroes is well-formed hex (the hub accepts it in an answer) but not a usable nonce."""
    _, conn = await active_box(hub, make_real_box, release)

    await hub.send(conn, "attest", {"nonce": "0" * 64})
    await hub.wait_for(lambda: len(answered(conn)) == 1)

    assert answered(conn) == [{"error": "bad_nonce", "nonce": "0" * 64}]


@pytest.mark.frames("attest", "attest_result", "heartbeat")
async def test_a_frame_that_repeats_a_seq_is_dropped_and_shows_in_the_heartbeat(
    hub: StrictHub, make_real_box: MakeBox, release: Release, caplog: pytest.LogCaptureFixture
) -> None:
    """Night9 root cause, from the box's side: the hub's first frame after `admitted` reused
    `admitted`'s seq, so the box dropped it (spec: strictly increasing) and nobody could see it.
    Now the drop is logged with both numbers and counted in the line's heartbeats."""
    caplog.set_level("WARNING", logger="trishool_miner.agent.line")
    _, conn = await active_box(hub, make_real_box, release)
    repeat = conn.out_seq  # the seq of the platform's last frame on this line

    await hub.send(conn, "attest", {"nonce": NONCE}, seq=repeat)
    await hub.send(conn, "attest", {"nonce": NONCE2})
    await hub.wait_for(lambda: len(answered(conn)) == 1)
    await hub.wait_for(lambda: any(h.get("frames_dropped") == 1 for h in conn.of("heartbeat")))

    assert [a["nonce"] for a in answered(conn)] == [NONCE2]  # the repeated one never ran
    [drop] = [r for r in caplog.records if r.getMessage() == "frame_dropped"]
    fields = drop.trishool_fields  # type: ignore[attr-defined]
    assert fields["reason"] == "out_of_order" and fields["seq"] == repeat
    assert fields["in_seq"] == repeat and fields["type"] == "attest"
