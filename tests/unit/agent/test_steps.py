"""Each status step maps to a heartbeat step the protocol knows, or to none."""

import pytest

from trishool_miner.agent.steps import STATUS_TO_STEP, heartbeat_step
from trishool_miner.protocol.messages import HEARTBEAT_STEPS


def test_every_heartbeat_step_the_box_sends_is_one_the_protocol_knows() -> None:
    assert set(STATUS_TO_STEP.values()) <= HEARTBEAT_STEPS


@pytest.mark.parametrize(
    ("status_step", "expected"),
    [
        ("switching_model", "finishing_requests"),
        ("unloading_old_model", "unloading"),
        ("deleting_old_model", "deleting"),
        ("old_model_deleted", "deleting"),
        ("delete_verified", "deleting"),
        ("delete_verify_failed", "deleting"),
        ("download_resuming", "downloading"),
        ("checking", "checking_files"),
        ("engine_starting", "loading"),
        ("proof", None),
    ],
)
def test_a_status_step_names_its_heartbeat_step(status_step: str, expected: str | None) -> None:
    assert heartbeat_step(status_step) == expected
