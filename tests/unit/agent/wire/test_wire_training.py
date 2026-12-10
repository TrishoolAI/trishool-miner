"""Training over the real line (training_rev 1): the box answers each `training` step through the
strict hub, reports the training steps in `status`, and hands over its new box key in
`key_rotated`, signed by the old box key and this session. Every frame obeys the spec."""

from __future__ import annotations

from pathlib import Path

import pytest

from trishool_miner.agent.training import netcheck
from trishool_miner.protocol import signing, training

from .conftest import MakeBox
from .hub import StrictHub

RELAY = "training:7022"
HOST = {
    "cpu": {"model": "test cpu", "cores": 4},
    "memory_bytes": 2**34,
    "disk": {"total_bytes": 2**40, "free_bytes": 2**39},
}


@pytest.fixture(autouse=True)
def _closed_network(monkeypatch: pytest.MonkeyPatch) -> None:
    async def closed(relay: str) -> list[str]:
        return []

    monkeypatch.setattr(netcheck, "reachable", closed)


@pytest.mark.frames("order", "order_result", "status", "key_rotated")
@pytest.mark.orders("training")
async def test_a_training_job_end_to_end(
    hub: StrictHub, make_real_box: MakeBox, tmp_path: Path
) -> None:
    boot = tmp_path / "boot_id"
    boot.write_text("boot-1")
    box = make_real_box(
        hub,
        tee_mode="operator",
        expect_gpus=False,  # no GPU here; the GPU proof is not what this test is about
        agent_image_digest="sha256:" + "a" * 64,
        engine_image_digest="sha256:" + "b" * 64,
        training_relay=RELAY,
        reboot_command="true",
        boot_id_file=boot,
        host_facts=lambda: HOST,
    )
    conn = await hub.wait_admitted()
    old = box.runtime.box_key.public_text  # type: ignore[union-attr]

    answers = [
        (await hub.order_wait(conn, "training", {"target_gen": gen, "step": step}))["code"]
        for gen, step in ((5, "claim"), (6, "open"), (7, "close"), (8, "end"), (9, "reboot"))
    ]

    assert answers == ["ok", "ok", "ok", "ok", "ok"]
    steps = [s["step"] for s in conn.of("status") if s["state"] == "training"]
    assert {"claimed", "empty", "access_open", "access_closed", "wiping"} <= set(steps)
    [handover] = conn.of("key_rotated")
    session = signing.to_text(box.runtime.keys.session_pubkey)
    training.verify_key_rotated(old, session, handover)
