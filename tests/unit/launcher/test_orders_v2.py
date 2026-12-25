"""Orders approved with a passkey, over several orders and a launcher restart: one seq counter
for both kinds of order, a finished job that never reopens, an engine permit used once, and which
keys the launcher takes from its compose."""

import json
import threading
import uuid
from typing import Any

import pytest

from tests.unit.launcher.test_box import SELF, P
from tests.unit.launcher.test_order_v2_vectors import VECTORS, WRITER, answer, box_in
from trishool_miner.bootstrap.release import PRODUCTION_ORDER_KEYS
from trishool_miner.launcher.counter import Counter
from trishool_miner.launcher.orders_v2 import KEEP, Pins, after, read_pins
from trishool_miner.launcher.server import Api
from trishool_miner.protocol import signing

ORDER, ENVELOPE, PERMIT = WRITER["order"], WRITER["envelope"], WRITER["training"]
ENGINE_PERMIT, V1, JOB = WRITER["engine"], WRITER["v1"], WRITER["JOB"]


def send(api: Api, sent: dict[str, Any]) -> str:
    return answer(api, json.dumps(sent))[1]


def open_job(seq: int) -> dict[str, Any]:
    return ENVELOPE(ORDER("training_open", job_id=JOB, seq=seq), PERMIT())  # type: ignore[no-any-return]


def close_job(seq: int, final: bool) -> dict[str, Any]:
    ends = {"permit_issued_at": PERMIT()["issued_at"]} if final else {}
    return ENVELOPE(ORDER("training_close", job_id=JOB, final=final, seq=seq, **ends))  # type: ignore[no-any-return]


def end_made_up_job(seq: int) -> dict[str, Any]:
    fields = {"job_id": str(uuid.UUID(int=seq)), "final": True, "permit_issued_at": 1}
    return ENVELOPE(ORDER("training_close", seq=seq, **fields))  # type: ignore[no-any-return]


def restart(seq: int) -> dict[str, Any]:
    return ENVELOPE(ORDER("engine_restart", seq=seq), ENGINE_PERMIT("restart"))  # type: ignore[no-any-return]


@pytest.fixture
def api() -> Api:
    return box_in(VECTORS["box"])


def test_a_finished_job_never_opens_again(api: Api) -> None:
    sent = [open_job(41), close_job(42, final=True), open_job(43)]

    assert [send(api, order) for order in sent] == ["ok", "ok", "job_ended"]


def test_a_job_closed_for_now_opens_again_with_the_same_permit(api: Api) -> None:
    sent = [open_job(41), close_job(42, final=False), open_job(43)]

    assert [send(api, order) for order in sent] == ["ok", "ok", "ok"]
    assert api.launcher.training_open


def test_a_job_cancelled_before_it_opened_never_opens(api: Api) -> None:
    assert send(api, close_job(41, final=True)) == "ok"

    assert send(api, open_job(42)) == "job_ended"


def test_made_up_endings_cannot_make_the_box_forget_an_ended_job(api: Api) -> None:
    """The platform key alone can end jobs, so it could push a real one off the list of 64."""
    send(api, close_job(41, final=True))
    for seq in range(42, 42 + KEEP):
        assert send(api, end_made_up_job(seq)) == "ok"
    api.launcher.counter = Counter(api.launcher.docker, P, SELF)  # type: ignore[arg-type]

    assert JOB not in api.launcher.counter.memory.ended_jobs
    assert send(api, open_job(42 + KEEP)) == "job_ended"


def test_a_job_approved_after_the_last_one_ended_opens(api: Api) -> None:
    send(api, close_job(41, final=True))
    later = PERMIT(issued_at=PERMIT()["issued_at"] + 1, job_id=WRITER["OTHER_JOB"])

    sent = ENVELOPE(ORDER("training_open", job_id=WRITER["OTHER_JOB"], seq=42), later)

    assert send(api, sent) == "ok"


def test_ending_a_job_that_is_not_open_leaves_the_engine_and_training_alone(api: Api) -> None:
    docker: Any = api.launcher.docker
    docker.calls.clear()

    send(api, close_job(41, final=True))

    assert docker.calls == []
    assert api.launcher.events[-1]["event"] == "training_job_ended"


def test_an_engine_permit_is_obeyed_once(api: Api) -> None:
    assert [send(api, restart(41)), send(api, restart(42))] == ["ok", "permit_used"]


def test_both_kinds_of_order_share_one_seq(api: Api) -> None:
    assert send(api, V1("training_open", seq=41)) == "ok"
    assert send(api, close_job(41, final=True)) == "replay"
    assert send(api, close_job(42, final=False)) == "ok"
    assert send(api, V1("engine_restart", seq=42)) == "replay"


def test_ended_jobs_and_used_permits_survive_a_launcher_restart(api: Api) -> None:
    send(api, restart(41))
    send(api, close_job(42, final=True))

    api.launcher.counter = Counter(api.launcher.docker, P, SELF)  # type: ignore[arg-type]

    assert send(api, restart(43)) == "permit_used"
    assert send(api, open_job(43)) == "job_ended"


def test_a_marker_whose_lists_cannot_be_read_is_not_trusted(api: Api) -> None:
    """A new id: every order and permit made for the old one is refused."""
    docker: Any = api.launcher.docker
    [marker] = docker.containers(f"trishool.launcher.state={P}")
    docker._get(marker["Id"])["Config"]["Labels"]["trishool.launcher.ended-jobs"] = "[broken"

    api.launcher.counter = Counter(docker, P, SELF)

    assert send(api, open_job(41)) == "not_this_launcher"


def test_a_marker_from_an_older_launcher_keeps_its_seq(api: Api) -> None:
    docker: Any = api.launcher.docker
    [marker] = docker.containers(f"trishool.launcher.state={P}")
    labels = docker._get(marker["Id"])["Config"]["Labels"]
    for name in ("ended-jobs", "ended-before", "used-permits", "admin-list"):
        del labels[f"trishool.launcher.{name}"]

    memory = Counter(docker, P, SELF).memory

    assert (memory.seq, memory.ended_jobs, memory.ended_before, memory.admin_list) == (
        40,
        (),
        0,
        None,
    )


def test_only_the_newest_ended_jobs_are_kept(api: Api) -> None:
    memory = api.launcher.counter.memory

    for number in range(KEEP + 1):
        memory = after(
            memory,
            {
                "kind": "training_close",
                "seq": 41 + number,
                "job_id": str(number),
                "final": True,
                "permit_issued_at": 1,
            },
        )

    assert memory.ended_jobs == tuple(str(number) for number in range(1, KEEP + 1))


def test_two_orders_sent_together_cannot_use_one_permit(api: Api) -> None:
    """The second order waits outside until the first is stored, or is told the launcher is busy."""
    answers: list[str] = []
    together = threading.Barrier(8)

    def press(seq: int) -> None:
        together.wait()
        answers.append(send(api, restart(seq)))

    threads = [threading.Thread(target=press, args=(41 + n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert answers.count("ok") == 1
    assert set(answers) <= {"ok", "busy", "permit_used", "replay"}


@pytest.mark.parametrize(
    "text",
    [
        '{"v":2}',
        '{"v":2,"order":[],"sig":"x"}',
        '{"v":2,"order":{"kind":["training_open"]},"sig":"x"}',
        '{"v":2,"order":{"kind":"training_close","seq":41,"to":"a","expires_at":NaN,'
        '"job_id":"x","final":true},"sig":"x"}',
    ],
)
def test_text_that_is_not_an_order_is_refused(api: Api, text: str) -> None:
    assert answer(api, text) == (400, "bad_order")


def test_a_permit_with_half_a_character_is_refused(api: Api) -> None:
    sent = open_job(41)
    sent["permit"]["body"]["owner"] = "\ud800"

    assert send(api, sent) == "bad_order"


# ---- the keys a compose pins ----------------------------------------------------------------

ROOT, PLATFORM, NEXT = (signing.public_key_text(signing.new_private_key()) for _ in range(3))
V1_ONLY = {"TRISHOOL_LAUNCHER_ORDER_PUBKEY": ",".join(PRODUCTION_ORDER_KEYS)}
ALL = V1_ONLY | {
    "TRISHOOL_LAUNCHER_ROOT_PUBKEY": ROOT,
    "TRISHOOL_LAUNCHER_PLATFORM_PUBKEY": f"{PLATFORM},{NEXT}",
}


def test_reads_every_pinned_key() -> None:
    assert read_pins(ALL) == Pins(PRODUCTION_ORDER_KEYS, ROOT, (PLATFORM, NEXT))


def test_a_compose_from_before_v2_pins_no_root_and_no_platform_key() -> None:
    assert read_pins(V1_ONLY) == Pins(PRODUCTION_ORDER_KEYS, "", ())


@pytest.mark.parametrize(
    "bad",
    [
        {"TRISHOOL_LAUNCHER_ROOT_PUBKEY": ""},
        {"TRISHOOL_LAUNCHER_ROOT_PUBKEY": f"{ROOT},{NEXT}"},
        {"TRISHOOL_LAUNCHER_ROOT_PUBKEY": PLATFORM},
        {"TRISHOOL_LAUNCHER_ROOT_PUBKEY": PRODUCTION_ORDER_KEYS[0]},
        {"TRISHOOL_LAUNCHER_ROOT_PUBKEY": VECTORS["box"]["root_keys"][0]},
        {"TRISHOOL_LAUNCHER_PLATFORM_PUBKEY": ""},
        {"TRISHOOL_LAUNCHER_PLATFORM_PUBKEY": "not-a-key"},
        {"TRISHOOL_LAUNCHER_PLATFORM_PUBKEY": VECTORS["box"]["platform_keys"][0]},
    ],
)
def test_a_launcher_with_doubtful_keys_does_not_start(bad: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        read_pins(ALL | bad)
