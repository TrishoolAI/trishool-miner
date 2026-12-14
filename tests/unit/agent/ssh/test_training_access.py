"""The box's training access rules (box_protocol_v1.md "Training access") against the shared
cases in box_state.training.rev2: which allow-lists and host certificates it takes, and which
training sessions it refuses."""

from typing import Any

import pytest

from tests.unit.box_state_overlay import box_state, raw_vectors
from trishool_miner.agent.ssh.training_access import TrainingAccess

REV2 = box_state()["training"]["rev2"]
SELF = raw_vectors()["public_keys"]["box_session"]
OTHER = raw_vectors()["public_keys"]["control"]


def _box(case: dict[str, Any]) -> TrainingAccess:
    access = TrainingAccess(SELF)
    job = case["job"]
    if job is not None:
        access.set_job(job["target_gen"], job["step"])
        if case["list_seq"] is not None:
            assert access.take_keys(_keys(job["target_gen"], case["list_seq"], "self")) is None
        if case.get("host_key_sent"):
            access.host_key_sent(job["target_gen"], REV2["ssh_public_keys"][case["host_key_sent"]])
    return access


def _keys(target_gen: int, list_seq: int, to: str) -> dict[str, Any]:
    return {
        "target_gen": target_gen,
        "list_seq": list_seq,
        "keys": {},
        "to": SELF if to == "self" else OTHER,
    }


def _cases(message: str) -> list[dict[str, Any]]:
    return [case for case in REV2["cases"] if case["message"] == message]


@pytest.mark.parametrize("case", _cases("training_keys"), ids=lambda case: case["name"])
def test_training_keys(case: dict[str, Any]) -> None:
    access = _box(case)

    why = access.take_keys(_keys(case["target_gen"], case["msg_list_seq"], case["to"]))

    assert why == (None if case["expect"] == "accept" else case["why"])


@pytest.mark.parametrize("case", _cases("ssh_open"), ids=lambda case: case["name"])
def test_ssh_open(case: dict[str, Any]) -> None:
    access = _box(case)
    body = {"session_id": "t-1"} if case["to_word"] is None else {"to": case["to_word"]}

    if case["expect"] == "ops":
        assert not TrainingAccess.wants_training(body)
        return
    assert TrainingAccess.wants_training(body)
    assert access.open_refusal() == (case.get("reason") if case["expect"] == "close" else None)


@pytest.mark.parametrize("case", _cases("training_host_cert"), ids=lambda case: case["name"])
def test_training_host_cert(case: dict[str, Any]) -> None:
    access = _box(case)
    cert = REV2["certs"][case["cert"]]
    body = {"target_gen": case["target_gen"], "cert": cert, "to": SELF}
    if case["to"] == "other":
        body["to"] = OTHER

    why = access.take_cert(body)

    assert why == (None if case["expect"] == "accept" else case["why"])
    assert access.host_cert == (cert if case["expect"] == "accept" else None)


def test_a_newer_list_replaces_the_old_one_whole() -> None:
    access = TrainingAccess(SELF)
    access.set_job(7, "access_open")
    first = {"SHA256:" + "A" * 43: {"key": "k1", "person": "p1"}}
    second = {"SHA256:" + "B" * 43: {"key": "k2", "person": "p2"}}

    access.take_keys({**_keys(7, 1, "self"), "keys": first})
    access.take_keys({**_keys(7, 2, "self"), "keys": second})

    assert access.allowed_keys == second


def test_a_new_job_starts_with_no_list_no_host_key_and_no_cert() -> None:
    access = TrainingAccess(SELF)
    access.set_job(7, "access_open")
    access.take_keys(_keys(7, 5, "self"))
    access.host_key_sent(7, REV2["ssh_public_keys"]["host_key"])
    access.take_cert({"target_gen": 7, "cert": REV2["certs"]["cert"], "to": SELF})

    access.set_job(8, "access_open")

    assert access.open_refusal() == "no_access_list"
    assert access.allowed_keys == {} and access.host_cert is None
    assert access.take_keys(_keys(8, 1, "self")) is None  # seq counts again from the new job


def test_a_step_change_in_the_same_job_keeps_the_list() -> None:
    access = TrainingAccess(SELF)
    access.set_job(7, "empty")
    access.take_keys(_keys(7, 1, "self"))

    access.set_job(7, "access_open")

    assert access.open_refusal() is None


def test_ending_the_job_drops_everything() -> None:
    access = TrainingAccess(SELF)
    access.set_job(7, "access_open")
    access.take_keys(_keys(7, 1, "self"))

    access.clear_job()

    assert access.open_refusal() == "training_closed"
    assert access.allowed_keys == {}
