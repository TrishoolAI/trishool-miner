"""Training access over the line, end to end (box_protocol_v1.md "Training access"): the
allow-list and host certificate arrive signed by the control key, the box sends its host key,
and a training session is refused until the job is open with a list."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path

import pytest

from tests.unit.box_state_overlay import box_state
from trishool_miner.protocol import signing
from trishool_miner.protocol.training import ssh_fingerprint

from ..stubs import StubLauncher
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
    hub: StrictHub, make_real_box: MakeBox, tmp_path: Path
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
    box = make_real_box(hub, training_sshd=f"127.0.0.1:{port}", training_access_dir=tmp_path)
    conn = await hub.wait_admitted()
    me = signing.to_text(box.keys.session_pubkey)
    box.runtime.training.set_job(7, "access_open")
    await hub.send(conn, "training_keys", {"target_gen": 7, "list_seq": 1, "keys": {}, "to": me})
    await hub.wait_for(lambda: (tmp_path / "authorized_keys").exists())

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


async def test_cutting_a_key_closes_its_sessions_and_keeps_the_others(
    hub: StrictHub, make_real_box: MakeBox, tmp_path: Path
) -> None:
    """Training design §7.1 at the box: the new list lands as sshd's authorized_keys, and every
    open session not shown (by sshd's log) to be on a key still allowed is closed at once."""
    sshd = await asyncio.start_server(_drain, "127.0.0.1", 0)
    files, log = tmp_path / "access", tmp_path / "sshd.log"
    files.mkdir()
    box = make_real_box(
        hub,
        training_sshd=f"127.0.0.1:{sshd.sockets[0].getsockname()[1]}",
        training_access_dir=files,
        training_sshd_log=log,
    )
    conn = await hub.wait_admitted()
    me = signing.to_text(box.keys.session_pubkey)
    ada, bo = REV2["ssh_public_keys"]["ada"], REV2["ssh_public_keys"]["bo"]
    fp_ada, fp_bo = _fingerprint(ada), _fingerprint(bo)
    both = {fp_ada: {"key": ada, "person": "ada"}, fp_bo: {"key": bo, "person": "bo"}}
    await box.runtime.set_training_job(7, "access_open")
    await hub.send(conn, "training_keys", {"target_gen": 7, "list_seq": 1, "keys": both, "to": me})
    await hub.wait_for(lambda: box.runtime.training.open_refusal() is None)
    await hub.send(conn, "ssh_open", {"session_id": "t-ada", "to": "training"})
    await hub.send(conn, "ssh_open", {"session_id": "t-bo", "to": "training"})
    pipe = box.runtime.training_pipe
    await hub.wait_for(lambda: pipe is not None and len(pipe.session_ids()) == 2)
    assert pipe is not None
    log.write_text(
        f"Accepted publickey for t from 172.20.0.3 port {pipe.local_port('t-ada')} ssh2: "
        f"ED25519 {fp_ada}\n"
        f"Accepted publickey for t from 172.20.0.3 port {pipe.local_port('t-bo')} ssh2: "
        f"ED25519 {fp_bo}\n"
    )

    only_bo = {fp_bo: both[fp_bo]}
    await hub.send(
        conn, "training_keys", {"target_gen": 7, "list_seq": 2, "keys": only_bo, "to": me}
    )
    await hub.wait_for(lambda: bool(conn.of("ssh_close")))

    assert conn.of("ssh_close") == [{"session_id": "t-ada", "reason": "access_cut"}]
    assert pipe.session_ids() == ["t-bo"]
    assert (files / "authorized_keys").read_text() == f"restrict,pty,port-forwarding {bo}\n"
    assert conn.of("training_host_key")[0]["target_gen"] == 7
    await pipe.close_all("line_down")
    sshd.close()


def _fingerprint(key: str) -> str:
    return ssh_fingerprint(base64.b64decode(key.split()[1]))


async def _drain(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while await reader.read(65536):
        pass


async def test_closing_the_job_ends_its_sessions_and_a_new_job_gets_a_new_host_key(
    hub: StrictHub, make_real_box: MakeBox, tmp_path: Path
) -> None:
    sshd = await asyncio.start_server(_drain, "127.0.0.1", 0)
    box = make_real_box(
        hub,
        training_sshd=f"127.0.0.1:{sshd.sockets[0].getsockname()[1]}",
        training_access_dir=tmp_path,
    )
    conn = await hub.wait_admitted()
    me = signing.to_text(box.keys.session_pubkey)
    await box.runtime.set_training_job(7, "access_open")
    await hub.send(conn, "training_keys", {"target_gen": 7, "list_seq": 1, "keys": {}, "to": me})
    await hub.wait_for(lambda: box.runtime.training.open_refusal() is None)
    await hub.send(conn, "ssh_open", {"session_id": "t-1", "to": "training"})
    pipe = box.runtime.training_pipe
    assert pipe is not None
    await hub.wait_for(lambda: pipe.session_ids() == ["t-1"])

    await box.runtime.set_training_job(7, "access_closed")
    await box.runtime.set_training_job(8, "access_open")
    await hub.wait_for(lambda: len(conn.of("training_host_key")) == 2)

    assert conn.of("ssh_close") == [{"session_id": "t-1", "reason": "training_closed"}]
    first, second = conn.of("training_host_key")
    assert (first["target_gen"], second["target_gen"]) == (7, 8)
    assert first["host_key"] != second["host_key"]
    assert not (tmp_path / "authorized_keys").exists()
    sshd.close()


@pytest.mark.orders("training")
async def test_the_training_order_opens_the_gate_only_while_the_launcher_has_training_open(
    hub: StrictHub, make_real_box: MakeBox, tmp_path: Path
) -> None:
    """TS4, TS7: claim is taken before the launcher opens training; open is refused until the
    launcher (alone) has opened it, then lets a session through once the allow-list is in; end
    waits for the launcher to close it."""
    launcher = StubLauncher(training="closed")
    sshd = await asyncio.start_server(_drain, "127.0.0.1", 0)
    box = make_real_box(
        hub,
        training_sshd=f"127.0.0.1:{sshd.sockets[0].getsockname()[1]}",
        training_access_dir=tmp_path,
        launcher=launcher,
    )
    conn = await hub.wait_admitted()
    me = signing.to_text(box.keys.session_pubkey)

    claimed = await hub.order_wait(conn, "training", {"target_gen": 3, "step": "claim"})
    refused = await hub.order_wait(conn, "training", {"target_gen": 4, "step": "open"})
    launcher.value["training"] = "open"
    opened = await hub.order_wait(conn, "training", {"target_gen": 4, "step": "open"})
    await hub.send(conn, "training_keys", {"target_gen": 4, "list_seq": 1, "keys": {}, "to": me})
    await hub.wait_for(lambda: box.runtime.training.open_refusal() is None)
    await hub.send(conn, "ssh_open", {"session_id": "t-1", "to": "training"})
    pipe = box.runtime.training_pipe
    assert pipe is not None
    await hub.wait_for(lambda: pipe.session_ids() == ["t-1"])
    ending = await hub.order_wait(conn, "training", {"target_gen": 5, "step": "end"})
    launcher.value["training"] = "closed"
    launcher.event("training_closed", scratch_files=0)
    ended = await hub.order_wait(conn, "training", {"target_gen": 5, "step": "end"})

    codes = [r["code"] for r in (claimed, refused, opened, ending, ended)]
    assert codes == ["ok", "training_unavailable", "ok", "in_progress", "ok"]
    assert pipe.session_ids() == []
    assert ("training", "claimed") in [(s["state"], s["step"]) for s in conn.of("status")]
    assert [h["target_gen"] for h in conn.of("training_host_key")] == [3, 4]
    sshd.close()


@pytest.mark.orders("training")
async def test_a_box_without_a_training_container_refuses_the_training_order(
    hub: StrictHub, make_real_box: MakeBox
) -> None:
    make_real_box(hub)
    conn = await hub.wait_admitted()

    result = await hub.order_wait(conn, "training", {"target_gen": 3, "step": "claim"})

    assert result["code"] == "training_unavailable"


@pytest.mark.frames("ssh_data", "ssh_window")
async def test_a_confidential_box_declares_training_and_opens_only_training_sessions(
    hub: StrictHub, make_real_box: MakeBox, tmp_path: Path
) -> None:
    """TEE training (15 Dec): a confidential box has no engineer shell, but its training container
    is its own sshd, reached through the same pipe as on any box. An ops session is still
    refused; a training session reaches the sshd."""
    received = bytearray()

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        while chunk := await reader.read(65536):
            received.extend(chunk)

    sshd = await asyncio.start_server(serve, "127.0.0.1", 0)
    box = make_real_box(
        hub,
        confidential=True,
        ssh_ca_pubkeys=[],
        training_sshd=f"127.0.0.1:{sshd.sockets[0].getsockname()[1]}",
        training_access_dir=tmp_path,
    )
    conn = await hub.wait_admitted()
    me = signing.to_text(box.keys.session_pubkey)
    box.runtime.training.set_job(7, "access_open")
    await hub.send(conn, "training_keys", {"target_gen": 7, "list_seq": 1, "keys": {}, "to": me})
    await hub.wait_for(lambda: (tmp_path / "authorized_keys").exists())

    await hub.send(conn, "ssh_open", {"session_id": "ops-1"})
    await hub.send(conn, "ssh_open", {"session_id": "t-1", "to": "training"})
    await hub.send(conn, "ssh_data", {"session_id": "t-1", "data": signing.to_text(b"hi")})
    await hub.send(conn, "ssh_window", {"session_id": "t-1", "bytes": 1 << 20})
    await hub.wait_for(lambda: bytes(received) == b"hi")

    assert conn.declared["training"] == 3
    assert conn.of("ssh_close") == [{"session_id": "ops-1", "reason": "ssh_disabled"}]
    assert box.runtime.gateway is None
    assert box.runtime.training_pipe is not None
    assert box.runtime.training_pipe.session_ids() == ["t-1"]
    sshd.close()
