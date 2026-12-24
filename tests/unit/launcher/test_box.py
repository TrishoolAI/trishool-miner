"""The launcher's container work against an in-memory Docker: swap, rollback, engine-only
restart, training open/close, D27, the durable counter (F3) and recovery after a restart."""

import copy
from dataclasses import replace
from typing import Any

import pytest

from tests.unit.launcher.fake_docker import FakeDocker
from trishool_miner.launcher.box import Launcher, RefusedError, recreate_body, started_epoch
from trishool_miner.launcher.counter import Counter

P = "box"
OLD = "reg/engine@sha256:" + "1" * 64
NEW = "reg/engine@sha256:" + "2" * 64
THIRD = "reg/engine@sha256:" + "4" * 64
SELF = "reg/agent@sha256:" + "3" * 64


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def sleep(self, s: float) -> None:
        self.t += s

    def monotonic(self) -> float:
        return self.t


@pytest.fixture
def docker() -> FakeDocker:
    d = FakeDocker()
    for ref in (OLD, SELF):
        d.add_image(ref)
    d.add_container(f"{P}-engine-1", OLD, {"com.docker.compose.project": P})
    d.add_container(f"{P}-training-1", OLD, {"com.docker.compose.project": P})
    return d


def launcher(docker: FakeDocker) -> Launcher:
    clock = Clock()
    return Launcher(
        docker,
        Counter(docker, P, SELF),
        P,
        SELF,
        ready_timeout_s=60,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        now_ms=lambda: 0,
    )


def release(seq: int = 1, image: str = NEW, release_id: str = "c14s") -> dict[str, Any]:
    return {"kind": "engine_release", "seq": seq, "release_id": release_id, "image": image}


def events(box: Launcher) -> list[str]:
    return [e["event"] for e in box.events]


def engine(docker: FakeDocker) -> dict[str, Any]:
    found = docker.by_name(f"{P}-engine-1")
    assert found is not None
    return found


# ---- refusals first -----------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["engine_release", "engine_restart", "training_open"])
def test_d27_refuses_engine_work_and_a_second_open_while_training_is_open(
    docker: FakeDocker, kind: str
) -> None:
    box = launcher(docker)
    box.run({"kind": "training_open", "seq": 1})

    with pytest.raises(RefusedError) as caught:
        box.check_allowed(kind)

    assert caught.value.code == "training_open"


def test_refuses_to_close_training_that_is_not_open(docker: FakeDocker) -> None:
    with pytest.raises(RefusedError) as caught:
        launcher(docker).check_allowed("training_close")

    assert caught.value.code == "training_not_open"


def test_training_open_survives_a_launcher_restart(docker: FakeDocker) -> None:
    launcher(docker).run({"kind": "training_open", "seq": 1})

    again = launcher(docker)

    with pytest.raises(RefusedError):
        again.check_allowed("engine_release")


def test_the_seq_and_launcher_id_survive_a_launcher_restart(docker: FakeDocker) -> None:
    first = launcher(docker)
    first.counter.remember(replace(first.counter.memory, seq=7))

    again = launcher(docker)

    assert (again.counter.memory.seq, again.counter.memory.launcher_id) == (
        7,
        first.counter.memory.launcher_id,
    )
    assert len(docker.containers("trishool.launcher.state=box")) == 1


def test_the_counter_marker_is_outside_the_compose_project(docker: FakeDocker) -> None:
    launcher(docker)

    (marker,) = docker.containers("trishool.launcher.state=box")

    assert "com.docker.compose.project" not in marker["Labels"]


def test_a_crash_between_marker_writes_keeps_the_highest_seq(docker: FakeDocker) -> None:
    box = launcher(docker)
    box.counter.remember(replace(box.counter.memory, seq=3))
    docker.create(
        "box-launcher-state-old",
        {
            "Image": SELF,
            "Labels": {
                "trishool.launcher.state": P,
                "trishool.launcher.id": box.counter.memory.launcher_id,
                "trishool.launcher.seq": "2",
                "trishool.launcher.training": "closed",
            },
        },
    )

    assert launcher(docker).counter.memory.seq == 3


# ---- swap and rollback --------------------------------------------------------------------


def test_a_swap_serves_the_new_digest_and_keeps_the_old_engine_stopped(
    docker: FakeDocker,
) -> None:
    box = launcher(docker)

    box.run(release())

    assert engine(docker)["Config"]["Image"] == NEW
    assert engine(docker)["HostConfig"]["RestartPolicy"] == {"Name": "always"}
    kept = docker.by_name(f"{P}-engine-1-prev")
    assert kept is not None
    assert (kept["Config"]["Image"], kept["State"]["Status"]) == (OLD, "created")
    assert docker.pulled == [NEW]
    assert box.state()["engine"]["digest"] == "sha256:" + "2" * 64
    assert box.state()["kept_release"] == "compose"
    assert events(box)[-1] == "swap_serving"


def test_the_image_is_pulled_before_the_old_engine_stops(docker: FakeDocker) -> None:
    docker.fail_pull = True
    box = launcher(docker)

    with pytest.raises(Exception, match="pull"):
        box.run(release())

    assert engine(docker)["State"]["Status"] == "running"
    assert ("stop", f"{P}-engine-1") not in docker.calls


def test_a_new_release_that_never_answers_rolls_back_to_the_kept_engine(
    docker: FakeDocker,
) -> None:
    docker.engine_health[NEW] = False
    box = launcher(docker)

    box.run(release())

    assert engine(docker)["Config"]["Image"] == OLD
    assert engine(docker)["State"]["Status"] == "running"
    assert engine(docker)["HostConfig"]["RestartPolicy"] == {"Name": "always"}
    assert docker.names() == sorted([f"{P}-engine-1", f"{P}-training-1", *marker_names(docker)])
    assert events(box)[-2:] == ["swap_failed", "rolled_back"]


def test_a_new_release_that_exits_rolls_back_at_once(docker: FakeDocker) -> None:
    docker.engine_health[NEW] = "exit"
    box = launcher(docker)

    box.run(release())

    assert next(e for e in box.events if e["event"] == "swap_failed")["why"] == "engine_exited"
    assert events(box)[-1] == "rolled_back"


def test_the_new_engine_has_no_restart_policy_until_it_answered(docker: FakeDocker) -> None:
    docker.engine_health[NEW] = "exit"
    box = launcher(docker)

    box.run(release())

    (body,) = [b for b in docker.created if b["Image"] == NEW]
    assert body["HostConfig"]["RestartPolicy"] == {"Name": "no"}


def test_the_kept_engine_is_outside_the_compose_so_a_dstack_boot_keeps_the_new_one(
    docker: FakeDocker,
) -> None:
    """dstack runs `docker compose up` at every boot: a kept engine with the compose's labels is
    a second `engine` container, and Compose keeps the older one (measured, 15 Dec)."""
    launcher(docker).run(release())

    kept = docker.by_name(f"{P}-engine-1-prev")
    assert kept is not None
    assert not [k for k in kept["Config"]["Labels"] if k.startswith("com.docker.compose.")]
    assert kept["HostConfig"]["RestartPolicy"] == {"Name": "no"}
    assert engine(docker)["Config"]["Labels"]["com.docker.compose.project"] == P


def test_swapping_back_needs_no_download(docker: FakeDocker) -> None:
    box = launcher(docker)
    box.run(release(1))

    box.run(release(2, image=OLD, release_id="compose"))

    assert engine(docker)["Config"]["Image"] == OLD
    assert engine(docker)["Config"]["Labels"]["com.docker.compose.project"] == P
    assert docker.pulled == [NEW]
    assert box.state()["kept_release"] == "c14s"
    assert box.events[-1]["event"] == "swap_serving"


def test_the_composes_own_engine_stays_kept_so_a_boot_never_downloads_it(
    docker: FakeDocker,
) -> None:
    """Compose pulls a missing service image at boot, before anything serves."""
    box = launcher(docker)
    box.run(release(1))

    box.run(release(2, image=THIRD, release_id="c15a"))

    kept = docker.by_name(f"{P}-engine-1-prev")
    base = docker.by_name(f"{P}-engine-1-base")
    assert kept is not None and base is not None
    assert (kept["Config"]["Image"], base["Config"]["Image"]) == (NEW, OLD)
    assert base["State"]["Status"] == "created"


def test_recreate_keeps_compose_settings_and_takes_the_new_images_env() -> None:
    attrs = {
        "Config": {
            "Image": OLD,
            "Env": ["FROM_COMPOSE=1", "FROM_OLD_IMAGE=1", "SHARED=compose"],
            "Labels": {"com.docker.compose.project": P, "image.label": "x"},
            "Cmd": ["old"],
            "User": "10001",
            "Hostname": "abc",
        },
        "HostConfig": {"ReadonlyRootfs": True, "CapDrop": ["ALL"]},
        "NetworkSettings": {"Networks": {"box": {"Aliases": ["engine"]}, "x": {"Aliases": ["e"]}}},
    }
    old_image = {
        "Config": {"Env": ["FROM_OLD_IMAGE=1"], "Cmd": ["old"], "Labels": {"image.label": "x"}}
    }
    new_image = {"Config": {"Env": ["FROM_NEW_IMAGE=1", "SHARED=image"]}}

    body, extra = recreate_body(attrs, old_image, new_image, NEW)

    assert body["Env"] == ["FROM_COMPOSE=1", "SHARED=compose", "FROM_NEW_IMAGE=1"]
    assert "Cmd" not in body and body["User"] == "10001" and "Hostname" not in body
    assert body["Labels"] == {"com.docker.compose.project": P}
    assert body["HostConfig"] == {"ReadonlyRootfs": True, "CapDrop": ["ALL"]}
    assert body["NetworkingConfig"] == {"EndpointsConfig": {"box": {"Aliases": ["engine"]}}}
    assert extra == {"x": ["e"]}
    assert body["Image"] == NEW


# ---- restart and training -----------------------------------------------------------------


def test_engine_restart_restarts_only_the_engine_container(docker: FakeDocker) -> None:
    box = launcher(docker)

    box.run({"kind": "engine_restart", "seq": 1})

    assert [c for c in docker.calls if c[0] in ("restart", "stop", "start")] == [
        ("restart", f"{P}-engine-1")
    ]
    assert events(box)[-1] == "engine_restarted"


def test_training_open_stops_the_engine_so_it_stays_stopped(docker: FakeDocker) -> None:
    box = launcher(docker)

    box.run({"kind": "training_open", "seq": 1})

    assert engine(docker)["State"]["Status"] == "exited"
    assert engine(docker)["HostConfig"]["RestartPolicy"] == {"Name": "no"}
    assert box.state()["training"] == "open"


def test_training_close_recreates_training_wipes_scratch_and_brings_the_engine_back(
    docker: FakeDocker,
) -> None:
    box = launcher(docker)
    box.run({"kind": "training_open", "seq": 1})
    old_training = docker.by_name(f"{P}-training-1")
    assert old_training is not None
    old_id = old_training["Id"]
    docker.scratch_files = 2

    box.run({"kind": "training_close", "seq": 2})

    fresh = docker.by_name(f"{P}-training-1")
    assert fresh is not None and fresh["Id"] != old_id
    assert docker.volumes[f"{P}_training-scratch"]["Labels"]["com.docker.compose.project"] == P
    assert next(e for e in box.events if e["event"] == "training_closed")["scratch_files"] == 0
    assert engine(docker)["State"]["Status"] == "running"
    assert engine(docker)["HostConfig"]["RestartPolicy"] == {"Name": "always"}
    assert box.state()["training"] == "closed"
    assert events(box)[-1] == "engine_back"


def train(box: Launcher, seq: int, **close: Any) -> None:
    box.run({"kind": "training_open", "seq": seq})
    box.run({"kind": "training_close", "seq": seq + 1, **close})


def test_a_failed_wipe_is_still_known_after_a_launcher_restart(docker: FakeDocker) -> None:
    docker.left_after_wipe = 3
    train(launcher(docker), 1, job_id="job-1")

    again = launcher(docker)

    assert again.state()["events"] == []
    assert again.state()["training"] == "closed"
    assert again.state()["wipe_failed"] == {"job_id": "job-1", "scratch_files": 3}


def test_a_failed_wipe_after_a_hand_signed_close_names_no_job(docker: FakeDocker) -> None:
    docker.left_after_wipe = 3
    train(launcher(docker), 1)

    assert launcher(docker).state()["wipe_failed"] == {"job_id": "", "scratch_files": 3}


def test_opening_training_again_does_not_clear_a_failed_wipe(docker: FakeDocker) -> None:
    docker.left_after_wipe = 3
    box = launcher(docker)
    train(box, 1, job_id="job-1")

    box.run({"kind": "training_open", "seq": 3})

    assert launcher(docker).state()["wipe_failed"] == {"job_id": "job-1", "scratch_files": 3}


def test_ending_a_job_that_is_not_open_does_not_clear_a_failed_wipe(docker: FakeDocker) -> None:
    docker.left_after_wipe = 3
    box = launcher(docker)
    train(box, 1, job_id="job-1")

    box.run({"kind": "training_close", "seq": 3, "job_id": "job-1", "final": True})

    assert launcher(docker).state()["wipe_failed"] == {"job_id": "job-1", "scratch_files": 3}


def test_the_next_successful_wipe_clears_a_failed_one(docker: FakeDocker) -> None:
    docker.left_after_wipe = 3
    box = launcher(docker)
    train(box, 1, job_id="job-1")
    docker.left_after_wipe = 0

    train(box, 3, job_id="job-2")

    assert box.state()["wipe_failed"] is None
    assert launcher(docker).state()["wipe_failed"] is None


def test_wiping_again_empties_scratch_and_clears_the_failure(docker: FakeDocker) -> None:
    docker.left_after_wipe = 3
    train(launcher(docker), 1, job_id="job-1")
    docker.left_after_wipe = 0
    box = launcher(docker)
    old_training = docker.by_name(f"{P}-training-1")
    assert old_training is not None

    box.run({"kind": "training_wipe", "seq": 3})

    fresh = docker.by_name(f"{P}-training-1")
    assert fresh is not None and fresh["Id"] != old_training["Id"]
    assert fresh["State"]["Status"] == "running"
    assert docker.scratch_files == 0
    assert launcher(docker).state()["wipe_failed"] is None
    [said] = box.events
    assert (said["event"], said["scratch_files"], said["again"]) == ("training_closed", 0, True)


def test_wiping_again_that_fails_keeps_the_failure_and_its_job(docker: FakeDocker) -> None:
    docker.left_after_wipe = 3
    box = launcher(docker)
    train(box, 1, job_id="job-1")
    docker.left_after_wipe = 2

    box.run({"kind": "training_wipe", "seq": 3})

    assert launcher(docker).state()["wipe_failed"] == {"job_id": "job-1", "scratch_files": 2}
    said = box.events[-1]
    assert (said["event"], said["scratch_files"]) == ("training_wipe_failed", 2)


def test_wiping_again_wipes_a_box_that_holds_no_failure(docker: FakeDocker) -> None:
    """Its wipe may have failed on a release that kept no mark, or its report was lost."""
    docker.scratch_files = 3
    box = launcher(docker)

    box.run({"kind": "training_wipe", "seq": 1})

    assert docker.scratch_files == 0
    assert events(box) == ["training_closed"]


class Died(BaseException):
    """The launcher process ended here: none of its own handling runs."""


UNKNOWN = {"job_id": "job-1", "scratch_files": -1}
# Once the old training container is gone, no user process can be left on the box.
AFTER_USERS_ARE_GONE = [
    ("remove_volume", ""),
    ("create_volume", ""),
    ("run_once", ""),
    ("create", f"{P}-training-1"),
    ("connect", f"{P}-training-1"),
    ("start", f"{P}-training-1"),
]
BEFORE_USERS_ARE_GONE = [
    ("create", f"{P}-launcher-state"),
    ("create", f"{P}-training-spec"),
    ("stop", f"{P}-training-1"),
    ("remove", f"{P}-training-1"),
]


def marked(docker: FakeDocker) -> Launcher:
    """A closed box holding job-1's failed wipe, its training container on two networks."""
    training = docker.by_name(f"{P}-training-1")
    assert training is not None
    training["NetworkSettings"]["Networks"]["egress"] = {"Aliases": ["training"]}
    docker.left_after_wipe = 3
    box = launcher(docker)
    train(box, 1, job_id="job-1")
    docker.left_after_wipe = 0
    return box


def is_whole(docker: FakeDocker) -> bool:
    """The training container runs as the compose made it, with nothing of a wipe left over."""
    training = docker.by_name(f"{P}-training-1")
    return (
        training is not None
        and training["State"]["Status"] == "running"
        and set(training["NetworkSettings"]["Networks"]) == {"box", "egress"}
        and training["Config"]["Labels"] == {"com.docker.compose.project": P}
        and docker.by_name(f"{P}-training-spec") is None
    )


@pytest.mark.parametrize("point", BEFORE_USERS_ARE_GONE + AFTER_USERS_ARE_GONE)
def test_a_wipe_that_breaks_is_said_failed_and_the_next_one_works(
    docker: FakeDocker, point: tuple[str, str]
) -> None:
    box = marked(docker)
    docker.breaks_at = point

    box.run({"kind": "training_wipe", "seq": 3})

    said = box.events[-1]
    assert (said["event"], said["scratch_files"], said["again"], said["why"]) == (
        "training_wipe_failed",
        -1,
        True,
        "broken",
    )
    assert box.state()["wipe_failed"] == UNKNOWN
    assert launcher(docker).state()["wipe_failed"] is not None

    docker.breaks_at = None
    box.run({"kind": "training_wipe", "seq": 4})

    assert box.events[-1]["event"] == "training_closed"
    assert launcher(docker).state()["wipe_failed"] is None
    assert is_whole(docker)


@pytest.mark.parametrize("point", BEFORE_USERS_ARE_GONE[2:] + AFTER_USERS_ARE_GONE)
def test_a_launcher_that_died_mid_wipe_says_it_failed_and_can_wipe_again(
    docker: FakeDocker, point: tuple[str, str]
) -> None:
    box = marked(docker)
    docker.breaks_at, docker.error = point, Died()
    with pytest.raises(Died):
        box.run({"kind": "training_wipe", "seq": 3})
    docker.breaks_at = None

    again = launcher(docker)
    again.recover()

    said = [e for e in again.events if e["event"] == "training_wipe_failed"]
    assert [(e["scratch_files"], e["again"]) for e in said] == [(-1, True)]
    assert again.state()["wipe_failed"] == UNKNOWN
    assert is_whole(docker)

    again.run({"kind": "training_wipe", "seq": 4})

    assert again.state()["wipe_failed"] is None
    assert is_whole(docker)


@pytest.mark.parametrize("point", AFTER_USERS_ARE_GONE)
def test_a_close_that_breaks_once_the_users_are_gone_closes_as_a_failed_wipe(
    docker: FakeDocker, point: tuple[str, str]
) -> None:
    box = launcher(docker)
    training = docker.by_name(f"{P}-training-1")
    assert training is not None
    training["NetworkSettings"]["Networks"]["egress"] = {"Aliases": ["training"]}
    box.run({"kind": "training_open", "seq": 1})
    docker.breaks_at = point

    box.run({"kind": "training_close", "seq": 2, "job_id": "job-1"})

    said = next(e for e in box.events if e["event"] == "training_wipe_failed")
    assert "still_open" not in said
    assert launcher(docker).state()["training"] == "closed"
    assert launcher(docker).state()["wipe_failed"] == UNKNOWN
    assert engine(docker)["State"]["Status"] == "running"


@pytest.mark.parametrize("point", BEFORE_USERS_ARE_GONE)
def test_a_close_that_breaks_while_users_may_be_inside_keeps_the_engine_stopped(
    docker: FakeDocker, point: tuple[str, str]
) -> None:
    box = launcher(docker)
    box.run({"kind": "training_open", "seq": 1})
    docker.breaks_at = point

    box.run({"kind": "training_close", "seq": 2, "job_id": "job-1"})

    said = box.events[-1]
    assert (said["event"], said["still_open"]) == ("training_wipe_failed", True)
    assert box.state()["training"] == "open"
    assert engine(docker)["State"]["Status"] == "exited"

    docker.breaks_at = None
    box.run({"kind": "training_close", "seq": 3, "job_id": "job-1"})

    assert (box.state()["training"], box.state()["wipe_failed"]) == ("closed", None)


def test_a_launcher_that_died_mid_close_keeps_training_open_and_says_so(
    docker: FakeDocker,
) -> None:
    box = launcher(docker)
    box.run({"kind": "training_open", "seq": 1})
    docker.breaks_at, docker.error = ("remove_volume", ""), Died()
    with pytest.raises(Died):
        box.run({"kind": "training_close", "seq": 2, "job_id": "job-1"})
    docker.breaks_at = None

    again = launcher(docker)
    again.recover()

    [said] = [e for e in again.events if e["event"] == "training_wipe_failed"]
    assert said["still_open"] is True
    assert engine(docker)["State"]["Status"] == "exited"

    again.run({"kind": "training_close", "seq": 3, "job_id": "job-1"})

    assert (again.state()["training"], again.state()["wipe_failed"]) == ("closed", None)


def test_recover_survives_a_training_container_it_cannot_restore(docker: FakeDocker) -> None:
    box = marked(docker)
    docker.breaks_at = ("create", f"{P}-training-1")
    box.run({"kind": "training_wipe", "seq": 3})

    again = launcher(docker)
    again.recover()

    assert "training_restore_failed" in events(again)
    assert again.state()["wipe_failed"] == UNKNOWN


def test_a_check_container_left_by_a_crash_does_not_block_the_next_wipe(
    docker: FakeDocker,
) -> None:
    """Docker refuses to delete a volume that any container still names."""
    box = marked(docker)
    docker.add_container(f"{P}-scratch-check", SELF, status="exited")

    box.run({"kind": "training_wipe", "seq": 3})

    assert box.state()["wipe_failed"] is None


@pytest.mark.parametrize("left", [0, 3])
@pytest.mark.parametrize("kind", ["training_wipe", "training_close"])
def test_no_view_during_a_wipe_ever_calls_a_failed_one_clean_or_a_clean_one_failed(
    docker: FakeDocker, kind: str, left: int
) -> None:
    """The agent reads /state from another thread, at any moment of the wipe."""
    box = launcher(docker)
    if kind == "training_close":
        box.run({"kind": "training_open", "seq": 1})
    docker.left_after_wipe = left
    views: list[dict[str, Any]] = []
    in_view = False

    def look() -> None:
        nonlocal in_view
        if not in_view:
            in_view = True
            views.append(box.state())
            in_view = False

    docker.on_call = look
    box.run({"kind": kind, "seq": 2, "job_id": "job-1"})
    look()

    for view in views:
        said = [e["event"] for e in view["events"] if e["event"].startswith("training_")]
        if left:
            assert "training_wipe_failed" not in said or view["wipe_failed"]
            assert view["training"] == "open" or view["wipe_failed"] or kind == "training_wipe"
        else:
            assert view["wipe_failed"] is None


def test_state_reads_its_events_before_the_failure_they_belong_to(docker: FakeDocker) -> None:
    """A wipe that fails between the two reads must not look like a clean one."""

    class Events(list[dict[str, Any]]):
        def __getitem__(self, at: Any) -> Any:
            shown = list(self)[at]
            box.events = list(self)
            docker.left_after_wipe = 3
            box.run({"kind": "training_wipe", "seq": 1})
            return shown

    box = launcher(docker)
    box.events = Events(box.events)

    view = box.state()

    assert view["wipe_failed"] == {"job_id": "", "scratch_files": 3}


def test_wiping_again_leaves_the_engine_running(docker: FakeDocker) -> None:
    box = launcher(docker)
    before = dict(engine(docker)["State"])

    box.run({"kind": "training_wipe", "seq": 1})

    assert engine(docker)["State"] == before
    assert f"{P}-engine-1" not in [name for _, name in docker.calls]


def test_a_marker_from_before_the_wipe_mark_reads_as_no_failure(docker: FakeDocker) -> None:
    launcher(docker)
    [marker] = docker.containers("trishool.launcher.state=box")
    del marker["Labels"]["trishool.launcher.wipe-failed"]

    assert launcher(docker).state()["wipe_failed"] is None


def test_recover_starts_a_stopped_engine_when_training_is_closed(docker: FakeDocker) -> None:
    engine(docker)["State"]["Status"] = "exited"

    launcher(docker).recover()

    assert engine(docker)["State"]["Status"] == "running"


def test_recover_leaves_the_engine_stopped_while_training_is_open(docker: FakeDocker) -> None:
    launcher(docker).run({"kind": "training_open", "seq": 1})

    launcher(docker).recover()

    assert engine(docker)["State"]["Status"] == "exited"


@pytest.mark.parametrize("new_engine_created", [True, False])
def test_recover_rolls_back_a_swap_cut_off_by_a_restart(
    docker: FakeDocker, new_engine_created: bool
) -> None:
    """Fix B/C: an engine that never answered must not come back with restart `always`."""
    docker.add_image(NEW)
    old = engine(docker)
    old["State"]["Status"] = "exited"
    old["HostConfig"]["RestartPolicy"]["Name"] = "no"
    docker.rename(old["Id"], f"{P}-engine-1-swap")
    if new_engine_created:
        docker.add_container(f"{P}-engine-1", NEW, status="exited")

    box = launcher(docker)
    box.recover()

    back = engine(docker)
    assert (back["Id"], back["State"]["Status"]) == (old["Id"], "running")
    assert back["HostConfig"]["RestartPolicy"]["Name"] == "always"
    assert docker.by_name(f"{P}-engine-1-swap") is None
    assert NEW not in [c["Config"]["Image"] for c in docker.containers_by_id.values()]
    assert "rolled_back" in events(box)


def test_takes_back_the_engine_compose_restarted_under_the_kept_name(docker: FakeDocker) -> None:
    """#202: `docker compose up` after a swap removes the launcher's engine and starts the kept
    one, which still carries the compose labels, under its `-prev` name."""
    docker.rename(engine(docker)["Id"], f"{P}-engine-1-prev")
    box = launcher(docker)

    view = box.state()["engine"]
    box.run({"kind": "engine_restart", "seq": 1})

    assert view is not None
    assert docker.by_name(f"{P}-engine-1-prev") is None
    assert engine(docker)["State"]["Status"] == "running"
    assert "engine_adopted" in events(box)


def test_leaves_a_stopped_kept_engine_alone(docker: FakeDocker) -> None:
    docker.rename(engine(docker)["Id"], f"{P}-engine-1-prev")
    docker.by_name(f"{P}-engine-1-prev")["State"]["Status"] = "exited"  # type: ignore[index]

    assert launcher(docker).state()["engine"] is None
    assert docker.by_name(f"{P}-engine-1-prev") is not None


def marker_names(docker: FakeDocker) -> list[str]:
    return [m["Names"][0][1:] for m in docker.containers("trishool.launcher.state=box")]


@pytest.mark.parametrize(
    ("text", "epoch"),
    [
        ("2026-12-14T16:40:01.5Z", 1797266401.5),
        ("2026-12-14T16:40:01Z", 1797266401.0),
        ("0001-01-01T00:00:00Z", None),
        ("", None),
    ],
)
def test_docker_start_times_become_unix_seconds(text: str, epoch: float | None) -> None:
    assert started_epoch(text) == epoch


# ---- a dstack boot -------------------------------------------------------------------------


def test_recover_stops_an_engine_the_boot_started_while_training_is_open(
    docker: FakeDocker,
) -> None:
    # dstack runs `docker compose up` at every boot, which starts the stopped engine again.
    launcher(docker).run({"kind": "training_open", "seq": 1})
    engine(docker)["State"]["Status"] = "running"

    box = launcher(docker)
    box.recover()

    assert engine(docker)["State"]["Status"] == "exited"
    assert engine(docker)["HostConfig"]["RestartPolicy"]["Name"] == "no"
    assert "engine_held_for_training" in events(box)


def test_an_engine_the_boot_starts_after_recover_is_held_again(docker: FakeDocker) -> None:
    """Rehearsal E: the launcher's recover() runs before dstack's `compose up`, which then starts
    the stopped engine beside an open training. The hold stops it again, every time."""
    launcher(docker).run({"kind": "training_open", "seq": 1})
    box = launcher(docker)
    box.recover()
    engine(docker)["State"]["Status"] = "running"  # compose up, after recover

    held = box.hold_engine_for_training()

    assert held
    assert engine(docker)["State"]["Status"] == "exited"
    assert engine(docker)["HostConfig"]["RestartPolicy"]["Name"] == "no"
    assert [e["count"] for e in box.events if e["event"] == "engine_held_for_training"] == [1]


def test_each_hold_is_counted(docker: FakeDocker) -> None:
    box = launcher(docker)
    box.run({"kind": "training_open", "seq": 1})
    engine(docker)["State"]["Status"] = "running"
    box.hold_engine_for_training()
    engine(docker)["State"]["Status"] = "running"

    box.hold_engine_for_training()

    assert [e["count"] for e in box.events if e["event"] == "engine_held_for_training"] == [1, 2]


@pytest.mark.parametrize("training", [False, True])
def test_the_hold_leaves_alone_an_engine_it_must_not_stop(
    docker: FakeDocker, training: bool
) -> None:
    box = launcher(docker)
    if training:
        box.run({"kind": "training_open", "seq": 1})  # engine stopped: nothing to hold
    before = copy.deepcopy(engine(docker))

    held = box.hold_engine_for_training()

    assert not held
    assert engine(docker) == before
    assert "engine_held_for_training" not in events(box)


def test_the_training_hold_gives_the_engine_a_short_grace_before_it_is_killed(
    docker: FakeDocker,
) -> None:
    """An engine compose started beside open training runs at most this long more."""
    box = launcher(docker)
    box.run({"kind": "training_open", "seq": 1})
    engine(docker)["State"]["Status"] = "running"
    docker.stop_grace_s.clear()

    box.hold_engine_for_training()

    assert docker.stop_grace_s == [5]


def test_opening_training_still_stops_the_engine_gracefully(docker: FakeDocker) -> None:
    box = launcher(docker)

    box.run({"kind": "training_open", "seq": 1})

    assert docker.stop_grace_s == [30]


def closed_after_training(docker: FakeDocker, engine_model: str | None) -> Launcher:
    """A training window on a box whose engine never answers a request (no model loaded)."""
    box = launcher(docker)
    box.run({"kind": "training_open", "seq": 1})
    docker.engine_health[OLD] = False
    docker.engine_model = engine_model
    box.run({"kind": "training_close", "seq": 2})
    return box


def test_close_on_an_emptied_box_does_not_wait_for_an_engine_with_no_model(
    docker: FakeDocker,
) -> None:
    """F10: the next job's training_open was refused launcher_busy for ~30 min."""
    box = closed_after_training(docker, "none")

    back = next(e for e in box.events if e["event"].startswith("engine_back"))
    assert back["event"] == "engine_back" and back["model"] == "none"
    assert box.phase == "idle"
    assert engine(docker)["State"]["Status"] == "running"
    assert engine(docker)["HostConfig"]["RestartPolicy"] == {"Name": "always"}
    box.run({"kind": "training_open", "seq": 3})  # the next job's window opens
    assert box.state()["training"] == "open"


@pytest.mark.parametrize("engine_model", ["model", None], ids=["model-assigned", "unreadable"])
def test_close_waits_for_the_engine_when_a_model_is_assigned_or_unknown(
    docker: FakeDocker, engine_model: str | None
) -> None:
    box = closed_after_training(docker, engine_model)

    assert events(box)[-1] == "engine_back_failed"
    assert box.events[-1]["why"] == "ready_timeout"


def test_launcher_up_names_the_launcher_and_its_last_seq(docker: FakeDocker) -> None:
    """Staff read the id and seq they address an order with from the start-up line, too."""
    box = launcher(docker)

    box.recover()

    up = next(e for e in box.events if e["event"] == "launcher_up")
    assert (up["launcher_id"], up["seq"]) == (box.counter.memory.launcher_id, 0)
