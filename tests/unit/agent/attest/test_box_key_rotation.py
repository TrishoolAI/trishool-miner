"""Box key replacement after training (design §4a step 9, §4b; review B2): the agent makes the next
key beside the current one (0600), signs the hand-over with the OLD key, and swaps it in only after
the platform acknowledged the hand-over AND the host really rebooted (a new boot id). A next key
never acknowledged is deleted at start; a bad next key stops the agent."""

import os
from pathlib import Path

import pytest

from trishool_miner.agent.attest.box_key import BoxKey, BoxKeyError
from trishool_miner.protocol import training

from .test_box_key import SEED, write_key


def next_file(data_dir: Path) -> Path:
    return data_dir / "operator-attest" / "box_key.next"


def ack_file(data_dir: Path) -> Path:
    return data_dir / "operator-attest" / "box_key.next.ack"


def test_make_next_writes_a_new_private_key_beside_the_current(tmp_path: Path) -> None:
    write_key(tmp_path, SEED)
    current = BoxKey.load_or_create(tmp_path)

    upcoming = current.make_next(tmp_path)

    assert upcoming.public_text != current.public_text
    assert next_file(tmp_path).stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "operator-attest" / "box_key").read_bytes() == SEED


def test_make_next_twice_keeps_the_first_next_key(tmp_path: Path) -> None:
    """A re-sent `end` must hand over the same key, never a second one."""
    write_key(tmp_path, SEED)
    current = BoxKey.load_or_create(tmp_path)

    first = current.make_next(tmp_path)
    again = current.make_next(tmp_path)

    assert again.public_text == first.public_text


def test_an_acknowledged_next_key_is_swapped_in_after_a_real_reboot(tmp_path: Path) -> None:
    write_key(tmp_path, SEED)
    current = BoxKey.load_or_create(tmp_path)
    upcoming = current.make_next(tmp_path)
    assert BoxKey.acknowledge_next(tmp_path, upcoming.public_text, "boot-1")

    after_reboot, outcome = BoxKey.load_after_training(tmp_path, "boot-2")

    assert outcome == "swapped"
    assert after_reboot.public_text == upcoming.public_text
    assert not next_file(tmp_path).exists()
    assert not ack_file(tmp_path).exists()
    BoxKey.swap_settled(tmp_path)
    assert BoxKey.load_after_training(tmp_path, "boot-3")[1] == "kept"


def test_an_acknowledged_key_waits_while_the_host_has_not_rebooted(tmp_path: Path) -> None:
    """An agent restart is not a reboot: the user's container may still run, so the old key
    stays until the boot id changes."""
    write_key(tmp_path, SEED)
    current = BoxKey.load_or_create(tmp_path)
    upcoming = current.make_next(tmp_path)
    BoxKey.acknowledge_next(tmp_path, upcoming.public_text, "boot-1")

    same_boot, outcome = BoxKey.load_after_training(tmp_path, "boot-1")
    unknown_boot, outcome2 = BoxKey.load_after_training(tmp_path, None)

    assert (outcome, outcome2) == ("pending_reboot", "pending_reboot")
    assert same_boot.public_text == current.public_text == unknown_boot.public_text
    assert next_file(tmp_path).exists()


def test_a_next_key_never_acknowledged_is_deleted_at_start(tmp_path: Path) -> None:
    write_key(tmp_path, SEED)
    current = BoxKey.load_or_create(tmp_path)
    current.make_next(tmp_path)

    after, outcome = BoxKey.load_after_training(tmp_path, "boot-2")

    assert outcome == "discarded"
    assert after.public_text == current.public_text
    assert not next_file(tmp_path).exists()


def test_an_ack_for_another_key_is_not_an_ack(tmp_path: Path) -> None:
    write_key(tmp_path, SEED)
    current = BoxKey.load_or_create(tmp_path)
    current.make_next(tmp_path)

    assert not BoxKey.acknowledge_next(tmp_path, current.public_text, "boot-1")
    assert BoxKey.load_after_training(tmp_path, "boot-2")[1] == "discarded"


@pytest.mark.parametrize("text", ["{", "[]", '{"new_box_key": 1, "boot_id": "b"}'])
def test_a_garbled_ack_is_not_an_ack(tmp_path: Path, text: str) -> None:
    write_key(tmp_path, SEED)
    BoxKey.load_or_create(tmp_path).make_next(tmp_path)
    ack_file(tmp_path).write_text(text)
    ack_file(tmp_path).chmod(0o600)

    assert BoxKey.load_after_training(tmp_path, "boot-2")[1] == "discarded"


def test_discard_next_removes_the_next_key_and_its_ack(tmp_path: Path) -> None:
    write_key(tmp_path, SEED)
    current = BoxKey.load_or_create(tmp_path)
    upcoming = current.make_next(tmp_path)
    BoxKey.acknowledge_next(tmp_path, upcoming.public_text, "boot-1")

    BoxKey.discard_next(tmp_path)

    assert not next_file(tmp_path).exists()
    assert not ack_file(tmp_path).exists()


def test_without_a_next_key_the_same_key_comes_back(tmp_path: Path) -> None:
    write_key(tmp_path, SEED)
    before = BoxKey.load_or_create(tmp_path).public_text

    assert BoxKey.load_or_create(tmp_path).public_text == before


@pytest.mark.parametrize("mode", [0o640, 0o604, 0o644])
def test_a_next_key_others_can_read_stops_the_agent(tmp_path: Path, mode: int) -> None:
    write_key(tmp_path, SEED)
    path = next_file(tmp_path)
    path.write_bytes(os.urandom(32))
    path.chmod(mode)

    with pytest.raises(BoxKeyError, match="box_key_too_open"):
        BoxKey.load_or_create(tmp_path)


def test_a_next_key_of_the_wrong_size_stops_the_agent(tmp_path: Path) -> None:
    write_key(tmp_path, SEED)
    path = next_file(tmp_path)
    path.write_bytes(b"short")
    path.chmod(0o600)

    with pytest.raises(BoxKeyError, match="box_key_bad_size"):
        BoxKey.load_or_create(tmp_path)


def test_a_symlinked_next_key_stops_the_agent(tmp_path: Path) -> None:
    write_key(tmp_path, SEED)
    target = tmp_path / "elsewhere"
    target.write_bytes(os.urandom(32))
    target.chmod(0o600)
    next_file(tmp_path).symlink_to(target)

    with pytest.raises(BoxKeyError, match="box_key_not_a_file"):
        BoxKey.load_or_create(tmp_path)


def test_a_stale_partial_next_key_is_not_used(tmp_path: Path) -> None:
    write_key(tmp_path, SEED)
    partial = tmp_path / "operator-attest" / "box_key.next.partial"
    partial.write_bytes(os.urandom(32))
    partial.chmod(0o600)

    assert BoxKey.load_or_create(tmp_path).sign_bytes(b"x") == BoxKey.from_seed(SEED).sign_bytes(
        b"x"
    )


def test_the_hand_over_is_signed_by_the_old_key(tmp_path: Path) -> None:
    write_key(tmp_path, SEED)
    current = BoxKey.load_or_create(tmp_path)
    upcoming = current.make_next(tmp_path)

    body = current.key_rotated_body(upcoming.public_text, "c2Vzc2lvbg", 7)

    assert body["new_box_key"] == upcoming.public_text
    assert body["target_gen"] == 7
    training.verify_key_rotated(current.public_text, "c2Vzc2lvbg", body)


def test_a_crash_after_the_swap_still_reports_swapped_until_settled(tmp_path: Path) -> None:
    """The open training job is cleared after the swap; a crash in between must not leave the
    box stuck with a job and no next key to acknowledge."""
    write_key(tmp_path, SEED)
    upcoming = BoxKey.load_or_create(tmp_path).make_next(tmp_path)
    BoxKey.acknowledge_next(tmp_path, upcoming.public_text, "boot-1")
    BoxKey.load_after_training(tmp_path, "boot-2")

    again, outcome = BoxKey.load_after_training(tmp_path, "boot-3")
    BoxKey.swap_settled(tmp_path)
    settled = BoxKey.load_after_training(tmp_path, "boot-3")[1]

    assert (outcome, settled) == ("swapped", "kept")
    assert again.public_text == upcoming.public_text
