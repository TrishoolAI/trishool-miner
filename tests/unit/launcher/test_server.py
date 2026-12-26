"""The launcher's API: signed orders, the agent's own restart, refusals and one-at-a-time."""

import json
from collections.abc import Callable
from typing import Any

import pytest

from tests.unit.launcher.fake_docker import FakeDocker
from tests.unit.launcher.test_box import NEW, OLD, SELF, P, launcher
from trishool_miner.launcher.orders import make_order
from trishool_miner.launcher.orders_v2 import Pins
from trishool_miner.launcher.server import Api
from trishool_miner.protocol import signing

ADMIN = signing.private_key_from_bytes(bytes(range(32)))
NOW_MS = 1_797_000_000_000


@pytest.fixture
def docker() -> FakeDocker:
    d = FakeDocker()
    for ref in (OLD, SELF):
        d.add_image(ref)
    d.add_container(f"{P}-engine-1", OLD)
    d.add_container(f"{P}-training-1", OLD)
    return d


class Spawner:
    def __init__(self, run_now: bool = True) -> None:
        self.run_now = run_now
        self.pending: list[Callable[[], None]] = []

    def __call__(self, work: Callable[[], None]) -> None:
        if self.run_now:
            work()
        else:
            self.pending.append(work)


def api(
    docker: FakeDocker, spawner: Spawner | None = None, clock: list[float] | None = None
) -> Api:
    t = clock if clock is not None else [0.0]
    return Api(
        launcher(docker),
        Pins((signing.public_key_text(ADMIN),)),
        spawn=spawner or Spawner(),
        now_ms=lambda: NOW_MS,
        monotonic=lambda: t[0],
    )


def signed(a: Api, kind: str, seq: int, **extra: Any) -> bytes:
    body = {
        "kind": kind,
        "seq": seq,
        "to": a.launcher.counter.memory.launcher_id,
        "expires_at": NOW_MS + 60_000,
        **extra,
    }
    return json.dumps(make_order(ADMIN, body)).encode()


def code(answer: tuple[int, dict[str, Any]]) -> tuple[int, str]:
    status, body = answer
    return status, body.get("error", {}).get("code", "")


def test_a_forged_order_is_refused_403(docker: FakeDocker) -> None:
    a = api(docker)
    body = json.loads(signed(a, "engine_restart", 1))
    body["seq"] = 2

    assert code(a.handle("POST", "/order", json.dumps(body).encode())) == (403, "bad_signature")


def test_a_replayed_order_is_refused_409(docker: FakeDocker) -> None:
    a = api(docker)
    order = signed(a, "engine_restart", 1)
    a.handle("POST", "/order", order)

    assert code(a.handle("POST", "/order", order)) == (409, "replay")


def test_the_replay_counter_survives_a_launcher_restart(docker: FakeDocker) -> None:
    a = api(docker)
    order = signed(a, "engine_restart", 1)
    a.handle("POST", "/order", order)

    again = api(docker)

    assert code(again.handle("POST", "/order", order)) == (409, "replay")


def test_d27_refuses_a_swap_while_training_is_open(docker: FakeDocker) -> None:
    a = api(docker)
    a.handle("POST", "/order", signed(a, "training_open", 1))

    swap = signed(a, "engine_release", 2, release_id="c14s", image=NEW)

    assert code(a.handle("POST", "/order", swap)) == (409, "training_open")
    assert code(a.handle("POST", "/engine/restart", b"")) == (409, "training_open")


def test_a_refused_order_does_not_use_up_its_seq(docker: FakeDocker) -> None:
    a = api(docker)
    a.handle("POST", "/order", signed(a, "training_open", 1))
    a.handle("POST", "/order", signed(a, "engine_restart", 2))

    assert a.launcher.counter.memory.seq == 1


def test_one_order_at_a_time(docker: FakeDocker) -> None:
    spawner = Spawner(run_now=False)
    a = api(docker, spawner)
    assert a.handle("POST", "/order", signed(a, "engine_restart", 1))[0] == 202

    assert code(a.handle("POST", "/order", signed(a, "engine_restart", 2))) == (409, "busy")


@pytest.mark.parametrize("running", ["training_wipe", "training_close", "engine_release"])
def test_a_second_order_is_busy_while_a_wipe_close_or_swap_runs(
    docker: FakeDocker, running: str
) -> None:
    a = api(docker, Spawner(run_now=False))
    a._start(lambda: {"kind": running, "seq": 1})

    assert code(a.handle("POST", "/order", signed(a, "training_open", 2))) == (409, "busy")


def test_the_agent_restart_needs_no_signature_but_is_spaced(docker: FakeDocker) -> None:
    clock = [0.0]
    a = api(docker, clock=clock)
    assert a.handle("POST", "/engine/restart", b"")[0] == 202

    clock[0] = 1.0

    assert code(a.handle("POST", "/engine/restart", b"")) == (409, "too_soon")


def test_an_accepted_swap_runs_and_state_shows_the_new_digest(docker: FakeDocker) -> None:
    a = api(docker)

    status, body = a.handle(
        "POST", "/order", signed(a, "engine_release", 1, release_id="c14s", image=NEW)
    )

    assert (status, body) == (202, {"accepted": "engine_release", "seq": 1})
    state = a.handle("GET", "/state", b"")[1]
    assert state["engine"]["digest"] == NEW.partition("@")[2]
    assert state["phase"] == "idle"


def test_a_failing_order_is_logged_and_frees_the_launcher(docker: FakeDocker) -> None:
    a = api(docker)
    docker.remove(f"{P}-engine-1")

    a.handle("POST", "/order", signed(a, "engine_restart", 1))

    assert a.launcher.events[-1]["event"] == "order_failed"
    assert a.handle("POST", "/order", signed(a, "training_open", 2))[0] == 202


def test_unknown_paths_are_404(docker: FakeDocker) -> None:
    assert api(docker).handle("POST", "/shell", b"")[0] == 404
