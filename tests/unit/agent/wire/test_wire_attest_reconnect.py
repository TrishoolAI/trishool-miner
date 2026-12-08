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
