"""Every status step is in one table (loud steps): it maps to a heartbeat step the protocol knows,
or to none, and the protocol doc lists it. A step sent but not listed fails here."""

import re
from pathlib import Path

import pytest

from tests.unit.box_state_overlay import renamed_steps, status_steps
from trishool_miner.agent.steps import STATUS_STEPS, heartbeat_step
from trishool_miner.protocol.messages import HEARTBEAT_STEPS


def test_every_heartbeat_step_the_box_sends_is_one_the_protocol_knows() -> None:
    words = {word for word, _meaning in STATUS_STEPS.values() if word is not None}

    assert words <= HEARTBEAT_STEPS


ROOT = Path(__file__).resolve().parents[3]
AGENT = ROOT / "src" / "trishool_miner" / "agent"
SENDERS = [AGENT / "runtime.py", *sorted((AGENT / "weights").glob("*.py"))]


def steps_in_code() -> set[str]:
    """Every quoted word in the `step=` argument of a status or the first `_emit` argument."""
    found: set[str] = set()
    for source in SENDERS:
        for call in re.finditer(r"(?:\bstep=|\._emit\()([^,)\n]*)", source.read_text()):
            found |= set(re.findall(r'"([a-z_]+)"', call.group(1)))
    return found


def steps_in_doc() -> set[str]:
    doc = (ROOT / "docs" / "box_protocol_v1.md").read_text()
    table = doc.split("**Status steps.**", 1)[1].split("\n\n", 2)[1]
    listed = set(re.findall(r"^\| `([a-z_]+)` \|", table, re.MULTILINE))
    return listed - renamed_steps() | set(status_steps())


def test_the_new_steps_name_the_heartbeat_word_the_vectors_give() -> None:
    assert {step: heartbeat_step(step) for step in status_steps()} == status_steps()


def test_every_step_the_agent_sends_is_in_the_one_table() -> None:
    assert steps_in_code() - STATUS_STEPS.keys() == set()


def test_the_protocol_doc_lists_exactly_the_tables_steps() -> None:
    assert steps_in_doc() == STATUS_STEPS.keys()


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
        ("checking_disk", "checking_files"),
        ("making_room", "deleting"),
        ("verifying", "checking_files"),
        ("returning", "loading"),
        ("serving", None),
        ("engine_starting", "loading"),
        ("proof", None),
    ],
)
def test_a_status_step_names_its_heartbeat_step(status_step: str, expected: str | None) -> None:
    assert heartbeat_step(status_step) == expected
