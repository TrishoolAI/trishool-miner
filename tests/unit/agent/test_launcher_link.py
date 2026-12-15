"""The agent's launcher link: state, an engine-only restart, and refusals read as codes."""

import httpx
import pytest

from trishool_miner.agent.launcher_link import ACCEPTED, UNREACHABLE, LauncherLink


def link(handler: object) -> LauncherLink:
    return LauncherLink(
        "http://launcher:8080", httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )  # type: ignore[arg-type]


async def test_reads_the_launcher_state() -> None:
    state = await link(lambda request: httpx.Response(200, json={"phase": "idle"})).state()

    assert state == {"phase": "idle"}


async def test_an_unreachable_launcher_reads_as_none() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    assert await link(refuse).state() is None
    assert await link(refuse).restart_engine() == UNREACHABLE


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (202, {"accepted": "engine_restart"}, ACCEPTED),
        (409, {"error": {"code": "training_open", "message": "x"}}, "training_open"),
        (409, {"error": {"code": "busy", "message": "x"}}, "busy"),
        (500, {}, UNREACHABLE),
    ],
)
async def test_a_restart_answer_becomes_a_code(status: int, body: dict, expected: str) -> None:
    answer = await link(lambda request: httpx.Response(status, json=body)).restart_engine()

    assert answer == expected
