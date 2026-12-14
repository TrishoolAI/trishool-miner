"""Training access over the line, end to end (box_protocol_v1.md "Training access"): the
allow-list and host certificate arrive signed by the control key, the box sends its host key,
and a training session is refused until the job is open with a list."""

from __future__ import annotations

import asyncio

import pytest

from tests.unit.box_state_overlay import box_state
from trishool_miner.protocol import signing

from .conftest import MakeBox
from .hub import StrictHub

REV2 = box_state()["training"]["rev2"]
HOST_KEY = REV2["ssh_public_keys"]["host_key"]


@pytest.mark.frames(
    "ssh_open", "ssh_close", "training_keys", "training_host_key", "training_host_cert"
)
async def test_training_access(hub: StrictHub, make_real_box: MakeBox) -> None:
    box = make_real_box(hub)
    conn = await hub.wait_admitted()
    me = signing.to_text(box.keys.session_pubkey)

    await hub.send(conn, "ssh_open", {"session_id": "t-0", "to": "training"})
    await hub.wait_for(lambda: len(conn.of("ssh_close")) == 1)
    box.runtime.training.set_job(7, "access_open")
    await hub.send(conn, "ssh_open", {"session_id": "t-1", "to": "training"})
    await hub.wait_for(lambda: len(conn.of("ssh_close")) == 2)
    keys = {"target_gen": 7, "list_seq": 1, "keys": {}, "to": me}
    await hub.send(conn, "training_keys", keys)
    await box.runtime.send_training_host_key(7, HOST_KEY)
    await hub.wait_for(lambda: bool(conn.of("training_host_key")))
    await hub.send(
        conn, "training_host_cert", {"target_gen": 7, "cert": REV2["certs"]["cert"], "to": me}
    )
    await hub.wait_for(lambda: box.runtime.training.host_cert is not None)

    assert conn.of("ssh_close") == [
        {"session_id": "t-0", "reason": "training_closed"},
        {"session_id": "t-1", "reason": "no_access_list"},
    ]
    assert conn.of("training_host_key") == [{"target_gen": 7, "host_key": HOST_KEY}]
    assert box.runtime.training.open_refusal() is None


async def test_a_box_without_a_training_sshd_declares_no_training(
    hub: StrictHub, make_real_box: MakeBox
) -> None:
    make_real_box(hub)

    conn = await hub.wait_admitted()

    assert "training" not in conn.declared


@pytest.mark.frames("ssh_data", "ssh_window")
async def test_a_training_session_passes_bytes_to_the_sshd_within_its_credit(
    hub: StrictHub, make_real_box: MakeBox
) -> None:
    """With a training sshd the box declares training 3; an allowed session is one TCP connection
    to it, bytes pass unread both ways, and ssh_window credit is taken."""
    received = bytearray()
    sshd_side: list[asyncio.StreamWriter] = []

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        sshd_side.append(writer)
        writer.write(b"SSH-2.0-OpenSSH_9.6\r\n")
        while chunk := await reader.read(65536):
            received.extend(chunk)

    sshd = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = sshd.sockets[0].getsockname()[1]
    box = make_real_box(hub, training_sshd=f"127.0.0.1:{port}")
    conn = await hub.wait_admitted()
    me = signing.to_text(box.keys.session_pubkey)
    box.runtime.training.set_job(7, "access_open")
    await hub.send(conn, "training_keys", {"target_gen": 7, "list_seq": 1, "keys": {}, "to": me})
    await hub.wait_for(lambda: box.runtime.training.open_refusal() is None)

    await hub.send(conn, "ssh_open", {"session_id": "t-1", "to": "training"})
    await hub.send(conn, "ssh_data", {"session_id": "t-1", "data": signing.to_text(b"hi")})
    await hub.send(conn, "ssh_window", {"session_id": "t-1", "bytes": 1 << 20})
    await hub.wait_for(lambda: bytes(received) == b"hi" and bool(conn.of("ssh_data")))

    assert conn.declared["training"] == 3
    assert signing.from_text(conn.of("ssh_data")[0]["data"]) == b"SSH-2.0-OpenSSH_9.6\r\n"
    assert box.runtime.training_pipe is not None
    assert box.runtime.training_pipe.session_ids() == ["t-1"]
    await hub.send(conn, "ssh_close", {"session_id": "t-1", "reason": "client_closed"})
    await hub.wait_for(lambda: box.runtime.training_pipe.session_ids() == [])
    sshd.close()


@pytest.mark.frames("ssh_window")
async def test_a_window_grant_is_taken_and_ignored_until_the_box_keeps_windows(
    hub: StrictHub, make_real_box: MakeBox
) -> None:
    """training_rev 3's ssh_window (box_protocol_v1.md "Training flow control") parses on this
    box; it declares training below 3, so the hub sends none, and one arriving changes nothing."""
    make_real_box(hub)
    conn = await hub.wait_admitted()

    await hub.send(conn, "ssh_window", {"session_id": "t-0", "bytes": 1 << 20})
    await hub.send(conn, "ssh_open", {"session_id": "t-0", "to": "training"})
    await hub.wait_for(lambda: len(conn.of("ssh_close")) == 1)

    assert conn.of("ssh_close") == [{"session_id": "t-0", "reason": "training_closed"}]
