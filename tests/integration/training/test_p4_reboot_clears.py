"""P4 (design §10): what a training user leaves behind (a running process, files in scratch) is
gone after the reboot that ends every job. On a real box the host reboots; here the training
container restarts, which is the same for everything the user could touch: no volume, a read-only
root and an in-memory scratch. A host-level reboot is checked on a real box (runbook R-P4)."""

from __future__ import annotations

import pytest

from .conftest import Box

pytestmark = pytest.mark.integration


def test_a_restart_clears_the_users_process_and_files(box: Box) -> None:
    left = box.shell(
        "setsid nohup sleep 100000 >/dev/null 2>&1 & "
        "mkdir -p /scratch/ckpt && head -c 1048576 /dev/zero > /scratch/ckpt/marker; "
        "echo started"
    )
    assert left["out"].strip() == "started"
    assert "sleep 100000" in box.shell("cat /proc/[0-9]*/cmdline | tr '\\0' ' '")["out"]

    box.compose("restart", "training")
    box.wait_for_relay()

    after = box.shell(
        "ls -A /scratch | grep -v '^.tmp$'; cat /proc/[0-9]*/cmdline 2>/dev/null | tr '\\0' ' '"
    )
    assert "ckpt" not in after["out"]
    assert "sleep 100000" not in after["out"]


def test_the_box_key_survives_the_users_restart(box: Box) -> None:
    """The user can't reach it either way; a training-side restart must not touch the agent."""
    before = box.agent_exec("sh", "-c", "sha256sum /data/operator-attest/box_key")

    box.compose("restart", "training")
    box.wait_for_relay()

    assert box.agent_exec("sh", "-c", "sha256sum /data/operator-attest/box_key") == before
