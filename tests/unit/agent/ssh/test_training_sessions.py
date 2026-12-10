"""Training sessions (design §4a): a `trishool-train` certificate is refused unless training access
is open; while it is, its shell runs in the training container through the relay (never in the
agent), and is still recorded. Engineers' `trishool-ops` sessions are unchanged. Closing access
ends every training session and refuses new ones."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import Any

import asyncssh
import pytest

from trishool_miner.training import relay

from .conftest import Bastion, Pki, posix_only

pytestmark = [posix_only]
TRAIN = ["trishool-train"]


@pytest.fixture
async def relay_address() -> AsyncIterator[str]:
    server = await asyncio.start_server(relay._session, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"127.0.0.1:{port}"
    finally:
        server.close()
        with contextlib.suppress(Exception):
            await server.wait_closed()


@pytest.fixture
async def gw(make_bastion: Any) -> AsyncIterator[Bastion]:
    b: Bastion = make_bastion(recording_flush_interval_s=0.2, home="/tmp")  # noqa: S108
    yield b
    assert b.gateway is not None
    await b.gateway.close_all("test_end")


async def run(gw: Bastion, sid: str, cert: Any, pki: Pki, command: str) -> str:
    async with await gw.connect(sid, client_keys=[(pki.user, cert)]) as conn:
        result = await conn.run(command, check=False)
    return str(result.stdout)


async def test_a_training_cert_is_refused_while_access_is_closed(gw: Bastion, pki: Pki) -> None:
    with pytest.raises(asyncssh.PermissionDenied):
        await run(gw, "s1", pki.cert(principals=TRAIN), pki, "true")


async def test_a_training_session_runs_in_the_training_container(
    gw: Bastion, pki: Pki, relay_address: str
) -> None:
    assert gw.gateway is not None
    await gw.gateway.open_training(relay_address)

    out = await run(gw, "s1", pki.cert(principals=TRAIN), pki, "echo $USER")

    assert out.strip() == "trainer"
    await gw.wait_for(lambda: gw.has_final("s1"))
    assert "trainer" in gw.output_text("s1")


async def test_an_engineer_session_still_lands_in_the_agent_shell(
    gw: Bastion, pki: Pki, relay_address: str
) -> None:
    assert gw.gateway is not None
    await gw.gateway.open_training(relay_address)

    out = await run(gw, "s1", pki.cert(), pki, "echo user=$USER")

    assert out.strip() == "user="


async def test_a_cert_with_both_principals_goes_to_the_training_container(
    gw: Bastion, pki: Pki, relay_address: str
) -> None:
    assert gw.gateway is not None
    await gw.gateway.open_training(relay_address)

    out = await run(gw, "s1", pki.cert(principals=["trishool-ops", *TRAIN]), pki, "echo $USER")

    assert out.strip() == "trainer"


async def test_closing_access_ends_training_sessions_and_refuses_new_ones(
    gw: Bastion, pki: Pki, relay_address: str
) -> None:
    assert gw.gateway is not None
    await gw.gateway.open_training(relay_address)
    conn = await gw.connect("s1", client_keys=[(pki.user, pki.cert(principals=TRAIN))])
    ops = await gw.connect("s2", client_keys=[(pki.user, pki.cert())])
    await conn.run("true", check=False)

    await gw.gateway.close_training("training_closed")

    assert {"session_id": "s1", "reason": "training_closed"} in gw.closes()
    assert not any(c["session_id"] == "s2" for c in gw.closes())
    conn.close()
    ops.close()


async def test_after_closing_access_a_training_cert_is_refused_again(
    gw: Bastion, pki: Pki, relay_address: str
) -> None:
    assert gw.gateway is not None
    await gw.gateway.open_training(relay_address)
    await run(gw, "s1", pki.cert(principals=TRAIN), pki, "true")

    await gw.gateway.close_training("training_closed")

    with pytest.raises(asyncssh.PermissionDenied):
        await run(gw, "s2", pki.cert(principals=TRAIN), pki, "true")


async def test_the_training_session_count_is_reported(
    gw: Bastion, pki: Pki, relay_address: str
) -> None:
    assert gw.gateway is not None
    counts: list[int] = []

    async def on_count(count: int) -> None:
        counts.append(count)

    gw.gateway.on_training_sessions = on_count
    await gw.gateway.open_training(relay_address)

    await run(gw, "s1", pki.cert(principals=TRAIN), pki, "true")
    await gw.wait_for(lambda: counts[-1:] == [0])

    assert counts == [1, 0]


async def test_an_unreachable_relay_ends_the_session_without_a_local_shell(
    gw: Bastion, pki: Pki
) -> None:
    assert gw.gateway is not None
    await gw.gateway.open_training("127.0.0.1:9")

    async with await gw.connect("s1", client_keys=[(pki.user, pki.cert(principals=TRAIN))]) as c:
        result = await c.run("echo local-shell-$USER", check=False)

    assert "local-shell" not in str(result.stdout)
    assert result.exit_status != 0
