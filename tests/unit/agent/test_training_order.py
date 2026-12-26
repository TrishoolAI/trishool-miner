"""The box's `training` order (box_protocol_v1.md "Training", training_rev 1; TS4): it records the
job's gen and step, opens and closes the session gate, and checks claim and end against the
launcher, which alone starts and stops the training container. No wipe and no reboot here.
TS7 (15 Dec): a claim never waits for the launcher; open does. A restarted agent carries on."""

from __future__ import annotations

from typing import Any

import pytest

from trishool_miner.agent.training_order import TrainingOrders
from trishool_miner.protocol.objects import TrainingArgs


class Box:
    """What the order handler drives: the launcher's /state, the session gate, the status."""

    def __init__(self, training: str | None = "open", events: list[dict[str, Any]] | None = None):
        self.launcher: dict[str, Any] | None = (
            None if training is None else {"training": training, "events": events or []}
        )
        self.jobs: list[tuple[int, str]] = []
        self.ended = 0
        self.steps: list[str] = []
        self.orders = TrainingOrders(
            launcher_state=self._state,
            set_job=self._set_job,
            end_job=self._end,
            report=self._report,
        )

    async def _state(self) -> dict[str, Any] | None:
        return self.launcher

    async def _set_job(self, target_gen: int, step: str) -> None:
        self.jobs.append((target_gen, step))

    async def _end(self) -> None:
        self.ended += 1

    async def _report(self, step: str) -> None:
        self.steps.append(step)

    async def order(self, target_gen: int, step: str) -> str:
        return await self.orders.run(TrainingArgs(target_gen=target_gen, step=step))  # type: ignore[arg-type]


@pytest.mark.parametrize("training", ["closed", None])
async def test_a_claim_is_taken_before_the_launcher_opens_training(training: str | None) -> None:
    """TS7 F1: staff claim first, then the launcher opens training; a claim never waits for it."""
    box = Box(training=training)

    answer = await box.order(5, "claim")

    assert answer == "ok"
    assert box.jobs == [(5, "claimed")]
    assert box.steps == ["claimed"]


async def test_a_claim_with_training_open_records_the_job() -> None:
    box = Box()

    answer = await box.order(5, "claim")

    assert answer == "ok"
    assert box.jobs == [(5, "claimed")]
    assert box.steps == ["claimed"]


async def test_open_lets_sessions_in_and_close_shuts_them() -> None:
    box = Box()
    await box.order(5, "claim")

    opened = await box.order(6, "open")
    closed = await box.order(7, "close")

    assert (opened, closed) == ("ok", "ok")
    assert box.jobs[1:] == [(6, "access_open"), (7, "access_closed")]
    assert box.steps == ["claimed", "access_open", "access_closed"]


async def test_open_is_refused_cleanly_until_the_launcher_opens_training() -> None:
    box = Box(training="closed")
    await box.order(5, "claim")

    refused = await box.order(6, "open")
    box.launcher = {"training": "open", "events": []}
    opened = await box.order(6, "open")

    assert (refused, opened) == ("training_unavailable", "ok")
    assert box.jobs == [(5, "claimed"), (6, "access_open")]
    assert box.steps == ["claimed", "access_open"]


async def test_access_can_open_again_after_a_close() -> None:
    box = Box()
    await box.order(5, "claim")
    await box.order(6, "open")
    await box.order(7, "close")

    assert await box.order(8, "open") == "ok"


@pytest.mark.parametrize(
    ("step", "box_step"), [("open", "access_open"), ("close", "access_closed")]
)
async def test_a_restarted_agent_takes_its_live_job_back_from_the_next_step(
    step: str, box_step: str
) -> None:
    """TS7 F3: an agent restart forgets the job; the platform's next step (re-sent on rejoin)
    carries on with it, as a box back from a restart carries on as usual."""
    box = Box()

    answer = await box.order(6, step)

    assert answer == "ok"
    assert box.jobs == [(6, box_step)]
    assert box.steps == [box_step]


async def test_a_restarted_agent_can_end_its_live_job() -> None:
    box = Box()

    waiting = await box.order(7, "end")
    box.launcher = {"training": "closed", "events": [{"n": 3, "event": "training_closed"}]}
    done = await box.order(7, "end")

    assert (waiting, done) == ("in_progress", "ok")
    assert box.ended == 1


async def test_a_restarted_agent_still_needs_the_launcher_open_to_open_access() -> None:
    box = Box(training="closed")

    assert await box.order(6, "open") == "training_unavailable"
    assert box.jobs == []


async def test_reboot_is_refused_a_job_ends_without_one() -> None:
    box = Box()
    await box.order(5, "claim")

    assert await box.order(6, "reboot") == "refused"


async def test_a_lower_gen_is_stale() -> None:
    box = Box()
    await box.order(5, "claim")

    assert await box.order(4, "open") == "stale"
    assert box.jobs == [(5, "claimed")]


async def test_a_re_sent_step_is_answered_at_once() -> None:
    box = Box()
    await box.order(5, "claim")

    answer = await box.order(5, "claim")

    assert answer == "ok"
    assert box.jobs == [(5, "claimed")]


async def test_end_closes_access_and_waits_for_the_launcher_to_close_training() -> None:
    box = Box()
    await box.order(5, "claim")
    await box.order(6, "open")

    waiting = await box.order(7, "end")
    box.launcher = {"training": "closed", "events": [{"n": 3, "event": "training_closed"}]}
    done = await box.order(7, "end")

    assert (waiting, done) == ("in_progress", "ok")
    assert box.ended == 1
    assert await box.order(8, "open") == "refused"


async def test_end_reports_a_scratch_the_launcher_could_not_empty() -> None:
    box = Box()
    await box.order(5, "claim")
    box.launcher = {
        "training": "closed",
        "events": [{"n": 2, "event": "training_closed"}, {"n": 3, "event": "training_wipe_failed"}],
    }

    assert await box.order(6, "end") == "training_wipe_failed"


async def test_a_re_sent_end_still_reports_a_failed_wipe() -> None:
    """The platform re-sends the last step when a box rejoins; "ok" would call the box clean."""
    box = Box()
    await box.order(5, "claim")
    box.launcher = {"training": "closed", "events": [{"n": 3, "event": "training_wipe_failed"}]}
    await box.order(6, "end")
    box.launcher = {"training": "closed", "events": []}  # the launcher shows only its last few

    assert await box.order(6, "end") == "training_wipe_failed"
    assert box.ended == 1


async def test_a_failed_wipe_is_reported_after_the_agent_and_launcher_restart() -> None:
    """Neither saw it happen: the launcher's kept mark is all that is left."""
    box = Box()
    box.launcher = {
        "training": "closed",
        "events": [],
        "wipe_failed": {"job_id": "job-1", "scratch_files": 3},
    }

    assert await box.order(6, "end") == "training_wipe_failed"
    assert await box.order(6, "end") == "training_wipe_failed"


async def test_a_later_successful_wipe_ends_ok() -> None:
    box = Box()
    await box.order(5, "claim")
    box.launcher = {
        "training": "closed",
        "events": [{"n": 2, "event": "training_wipe_failed"}, {"n": 5, "event": "training_closed"}],
        "wipe_failed": None,
    }

    assert await box.order(6, "end") == "ok"


async def test_a_re_sent_end_is_ok_once_the_box_was_wiped_again() -> None:
    box = Box()
    await box.order(5, "claim")
    failed = {"job_id": "job-1", "scratch_files": 3}
    box.launcher = {"training": "closed", "events": [], "wipe_failed": failed}
    before = await box.order(6, "end")
    box.launcher = {"training": "closed", "events": [], "wipe_failed": None}

    assert (before, await box.order(6, "end")) == ("training_wipe_failed", "ok")


async def test_a_re_sent_end_stays_failed_while_the_launcher_does_not_answer() -> None:
    box = Box()
    await box.order(5, "claim")
    failed = {"job_id": "job-1", "scratch_files": 3}
    box.launcher = {"training": "closed", "events": [], "wipe_failed": failed}
    await box.order(6, "end")
    box.launcher = None

    assert await box.order(6, "end") == "training_wipe_failed"


async def test_an_end_whose_close_broke_with_training_still_open_says_the_wipe_failed() -> None:
    """Without this it would answer in_progress for ever. A close ordered again can still end it."""
    box = Box()
    await box.order(5, "claim")
    broken = {"n": 3, "event": "training_wipe_failed", "still_open": True}
    failed = {"job_id": "job-1", "scratch_files": -1}
    box.launcher = {"training": "open", "phase": "idle", "events": [broken], "wipe_failed": failed}
    first = await box.order(6, "end")
    box.launcher["phase"] = "training_close"
    closing = await box.order(6, "end")
    box.launcher = {"training": "closed", "phase": "idle", "events": [], "wipe_failed": None}

    assert (first, closing) == ("training_wipe_failed", "in_progress")
    assert await box.order(6, "end") == "ok"
    assert box.ended == 1


async def test_an_end_waits_for_its_own_close_despite_an_older_jobs_failure() -> None:
    box = Box()
    await box.order(5, "claim")
    failed = {"job_id": "job-0", "scratch_files": 3}
    old = {"n": 1, "event": "training_wipe_failed"}
    box.launcher = {"training": "open", "phase": "idle", "events": [old], "wipe_failed": failed}

    assert await box.order(6, "end") == "in_progress"
