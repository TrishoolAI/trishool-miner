"""The agent's relay of an admin-signed launcher order (box_protocol_v1.md "Launcher order
relay"): the bytes reach the launcher's /order unchanged, and its answer becomes the order's
result code. The agent never checks the signature: the real launcher refuses a forged order."""

import json
from typing import Any

import httpx
import pytest

from tests.unit.launcher.fake_docker import FakeDocker
from tests.unit.launcher.test_server import api, signed
from tests.unit.launcher.test_server import docker as docker  # the fixture
from trishool_miner.agent.launcher_link import UNREACHABLE, LauncherLink, relay_code
from trishool_miner.launcher.server import Api


def link_to(launcher: Api) -> LauncherLink:
    def answer(request: httpx.Request) -> httpx.Response:
        status, body = launcher.handle(request.method, request.url.path, request.content)
        return httpx.Response(status, json=body)

    return LauncherLink(
        "http://launcher:8080", httpx.AsyncClient(transport=httpx.MockTransport(answer))
    )


async def test_the_order_text_reaches_the_launcher_byte_for_byte() -> None:
    seen: list[httpx.Request] = []
    text = '{"kind": "training_open",  "seq": 9, "sig": "unchecked here"}'

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(202, json={"accepted": "training_open", "seq": 9})

    link = LauncherLink(
        "http://launcher:8080", httpx.AsyncClient(transport=httpx.MockTransport(record))
    )
    answer = await link.send_order(text)

    assert answer == "accepted"
    assert [(r.method, r.url.path, r.content) for r in seen] == [("POST", "/order", text.encode())]


async def test_a_signed_training_open_through_the_relay_opens_training(docker: FakeDocker) -> None:
    launcher = api(docker)

    answer = await link_to(launcher).send_order(signed(launcher, "training_open", 1).decode())

    assert answer == "accepted"
    assert launcher.launcher.state()["training"] == "open"


async def test_a_forged_order_is_refused_by_the_launcher_not_by_the_relay(
    docker: FakeDocker,
) -> None:
    launcher = api(docker)
    order = json.loads(signed(launcher, "training_open", 1))
    order["seq"] = 2  # one field changed after the admin signed it

    answer = await link_to(launcher).send_order(json.dumps(order))

    assert answer == "bad_signature"
    assert launcher.launcher.state()["training"] == "closed"
    assert relay_code(answer) == "launcher_bad_signature"


async def test_an_unreachable_launcher_reads_as_unreachable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    link = LauncherLink(
        "http://launcher:8080", httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    )

    assert await link.send_order("{}") == UNREACHABLE


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        ("accepted", "ok"),
        ("bad_signature", "launcher_bad_signature"),
        ("replay", "launcher_replay"),
        ("expired", "launcher_expired"),
        ("busy", "launcher_busy"),
        ("training_open", "launcher_training_open"),
        ("training_not_open", "launcher_training_not_open"),
        ("not_this_launcher", "launcher_not_this_launcher"),
        ("bad_order", "launcher_bad_order"),
        ("permit_expired", "launcher_permit_expired"),
        (UNREACHABLE, "launcher_unavailable"),
        ("something_new", "launcher_error"),
    ],
)
def test_the_launcher_answer_becomes_the_order_result_code(answer: str, code: Any) -> None:
    assert relay_code(answer) == code
