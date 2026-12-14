"""The launcher order relay end to end on the line (box_protocol_v1.md "Launcher order relay"):
the order's text reaches the launcher unchanged, and its answer comes back as the result code."""

import pytest

from tests.unit.box_state_overlay import box_state

from ..stubs import StubLauncher
from .conftest import MakeBox
from .hub import StrictHub

ORDER = box_state()["launcher_order"]["signed_orders"]["training_open"]


@pytest.mark.orders("launcher_order")
async def test_a_relayed_order_reaches_the_launcher_unchanged(
    hub: StrictHub, make_real_box: MakeBox
) -> None:
    launcher = StubLauncher()
    make_real_box(hub, launcher=launcher)
    conn = await hub.wait_admitted()

    result = await hub.order_wait(conn, "launcher_order", {"order": ORDER})

    assert (result["ok"], result["code"]) == (True, "ok")
    assert launcher.orders == [ORDER]


@pytest.mark.orders("launcher_order")
async def test_the_launcher_refusal_comes_back_as_the_result(
    hub: StrictHub, make_real_box: MakeBox
) -> None:
    launcher = StubLauncher()
    launcher.order_answer = "bad_signature"
    make_real_box(hub, launcher=launcher)
    conn = await hub.wait_admitted()

    result = await hub.order_wait(conn, "launcher_order", {"order": ORDER})

    assert (result["ok"], result["code"]) == (False, "launcher_bad_signature")


@pytest.mark.orders("launcher_order")
async def test_a_box_without_a_launcher_answers_unavailable(
    hub: StrictHub, make_real_box: MakeBox
) -> None:
    make_real_box(hub)
    conn = await hub.wait_admitted()

    result = await hub.order_wait(conn, "launcher_order", {"order": ORDER})

    assert (result["ok"], result["code"]) == (False, "launcher_unavailable")
