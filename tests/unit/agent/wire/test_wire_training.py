"""Training access over the line, end to end (box_protocol_v1.md "Training access"): the
allow-list and host certificate arrive signed by the control key, the box sends its host key,
and a training session is refused until the job is open with a list."""

from __future__ import annotations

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
