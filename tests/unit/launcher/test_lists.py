"""The admin list and engine list a launcher keeps: the chain of admin lists, what a new list does
to orders that come after it, and that both survive a restart but not a new root key."""

import json
from typing import Any

import pytest

from tests.unit.launcher.test_box import SELF, P
from tests.unit.launcher.test_order_v2_vectors import VECTORS, WRITER, answer, box_in
from trishool_miner.launcher.counter import Counter
from trishool_miner.launcher.server import Api

ORDER, ENVELOPE, V1 = WRITER["order"], WRITER["envelope"], WRITER["v1"]
PERMIT, ENGINE_PERMIT, ASSERTION = WRITER["training"], WRITER["engine"], WRITER["assertion"]
ADMIN_LIST, BY_ROOT, BY_ADMIN = WRITER["admin_list"], WRITER["by_root"], WRITER["by_admin"]
ENGINE_LIST, CURRENT = WRITER["engine_list"], WRITER["CURRENT"]
IMAGE, UNLISTED, JOB = WRITER["IMAGE"], WRITER["UNLISTED"], WRITER["JOB"]


def send(api: Api, sent: dict[str, Any]) -> str:
    return answer(api, json.dumps(sent))[1]


def new_list(seq: int, signed: dict[str, Any]) -> dict[str, Any]:
    return ENVELOPE(ORDER(signed["kind"], list=signed, seq=seq))  # type: ignore[no-any-return]


def open_job(seq: int, admin: str, list_version: int) -> dict[str, Any]:
    body = PERMIT(admin_id=f"admin-{admin}", list_version=list_version)
    return ENVELOPE(  # type: ignore[no-any-return]
        ORDER("training_open", job_id=JOB, seq=seq), body, ASSERTION(admin, body)
    )


def release(seq: int, image: str) -> dict[str, Any]:
    fields = {"release_id": WRITER["RELEASE"], "image": image}
    return ENVELOPE(  # type: ignore[no-any-return]
        ORDER("engine_release", seq=seq, **fields), ENGINE_PERMIT(image=image)
    )


@pytest.fixture
def api() -> Api:
    return box_in(VECTORS["box"])


@pytest.fixture
def new_box() -> Api:
    return box_in(VECTORS["box"] | {"admin_list": None, "engine_list": None})


def test_an_added_admin_can_approve_at_once(api: Api) -> None:
    added = BY_ADMIN(ADMIN_LIST(4, ["ann", "bob", "cat"], CURRENT), "ann")

    assert send(api, open_job(41, "cat", 4)) == "admin_list_behind"
    assert send(api, new_list(41, added)) == "ok"
    assert send(api, open_job(42, "cat", 4)) == "ok"


def test_a_removed_admins_unspent_permit_stops_working(api: Api) -> None:
    removed = BY_ADMIN(ADMIN_LIST(4, ["bob", "cat"], CURRENT), "bob")

    assert send(api, new_list(41, removed)) == "ok"

    assert send(api, open_job(42, "ann", 3)) == "admin_unknown"


def test_each_list_chains_to_the_one_before(api: Api) -> None:
    fourth = BY_ADMIN(ADMIN_LIST(4, ["ann", "bob", "cat"], CURRENT), "ann")
    fifth = BY_ADMIN(ADMIN_LIST(5, ["bob", "cat"], fourth), "cat")

    assert [send(api, new_list(41, fourth)), send(api, new_list(42, fifth))] == ["ok", "ok"]


def test_a_first_list_signed_by_an_admin_is_refused(new_box: Api) -> None:
    first = BY_ADMIN(ADMIN_LIST(1, ["ann", "bob"]), "ann")

    assert send(new_box, new_list(41, first)) == "admin_list_bad_signature"


def test_a_new_box_refuses_an_admins_later_list(new_box: Api) -> None:
    later = BY_ADMIN(ADMIN_LIST(4, ["ann", "bob"], CURRENT), "ann")

    assert send(new_box, new_list(41, later)) == "admin_list_bad_version"


def test_a_newly_listed_engine_runs_and_a_dropped_one_no_longer_does(api: Api) -> None:
    assert send(api, new_list(41, ENGINE_LIST(8, [UNLISTED]))) == "ok"

    assert send(api, release(42, UNLISTED)) == "ok"
    assert send(api, release(43, IMAGE)) == "engine_not_listed"


def test_a_hand_signed_release_needs_the_list_too(new_box: Api) -> None:
    swap = {"release_id": WRITER["RELEASE"], "image": IMAGE}

    assert send(new_box, V1("engine_release", **swap)) == "engine_list_missing"
    assert send(new_box, new_list(41, ENGINE_LIST(1, [IMAGE]))) == "ok"
    assert send(new_box, V1("engine_release", seq=42, **swap)) == "ok"


def test_a_new_list_is_taken_while_training_is_open_and_touches_no_container(api: Api) -> None:
    send(api, open_job(41, "ann", 3))
    docker: Any = api.launcher.docker
    docker.calls.clear()

    assert send(api, new_list(42, ENGINE_LIST(8, [IMAGE]))) == "ok"

    assert docker.calls == []


def test_the_launcher_says_which_lists_it_holds(api: Api, new_box: Api) -> None:
    def versions(state: dict[str, Any]) -> tuple[int, int]:
        return state["admin_list_version"], state["engine_list_version"]

    assert versions(api.launcher.state()) == (3, 7)
    assert versions(new_box.launcher.state()) == (0, 0)


def test_both_lists_survive_a_launcher_restart(api: Api) -> None:
    send(api, new_list(41, ENGINE_LIST(8, [IMAGE])))

    again = Counter(api.launcher.docker, P, SELF)  # type: ignore[arg-type]
    again.trust_root(VECTORS["box"]["root_keys"][0])

    assert (again.memory.admin_list, again.memory.engine_list) == (
        CURRENT,
        ENGINE_LIST(8, [IMAGE]),
    )


def test_a_new_root_key_drops_the_lists_the_old_one_anchored(api: Api) -> None:
    counter = api.launcher.counter
    send(api, new_list(41, ENGINE_LIST(8, [IMAGE])))

    counter.trust_root("new-root")

    memory = counter.memory
    assert (memory.admin_list, memory.engine_list, memory.seq) == (None, None, 41)


@pytest.mark.parametrize(
    "broken",
    [
        {"admins": "ann"},
        {"admins": [{"id": "x"}]},
        {"version": 0},
        {"version": True},
        {"prev_hash": "0"},
        {"prev_hash": None},
        {"note": "x"},
        {"signed_by": {}},
        {"signed_by": {"root": "x", "admin_id": "admin-ann"}},
        {"signed_by": {"admin_id": 7, "webauthn": {}}},
    ],
)
def test_a_misshapen_admin_list_is_refused(api: Api, broken: dict[str, Any]) -> None:
    signed = BY_ROOT(ADMIN_LIST(4, ["ann", "bob"], CURRENT)) | broken

    assert send(api, new_list(41, signed)) == "bad_order"


@pytest.mark.parametrize(
    "broken",
    [
        {"id": ""},
        {"name": ""},
        {"alg": "RS256"},
        {"public_key": "AAAA"},
        {"public_key": "B" + "A" * 86},
        {"rp_id": ""},
        {"origins": []},
        {"origins": "https://admin.example"},
        {"note": "x"},
    ],
)
def test_a_misshapen_admin_is_refused_even_from_the_root(api: Api, broken: dict[str, Any]) -> None:
    body = ADMIN_LIST(4, ["ann", "bob"], CURRENT)
    body["admins"][0] |= broken

    assert send(api, new_list(41, BY_ROOT(body))) == "bad_order"


@pytest.mark.parametrize(
    "broken",
    [
        {"engines": None},
        {"engines": [{"image": IMAGE}]},
        {"engines": [{"image": IMAGE, "release_id": "bad id"}]},
        {"version": "8"},
        {"note": "x"},
    ],
)
def test_a_misshapen_engine_list_is_refused(api: Api, broken: dict[str, Any]) -> None:
    assert send(api, new_list(41, ENGINE_LIST(8, [IMAGE]) | broken)) == "bad_order"
