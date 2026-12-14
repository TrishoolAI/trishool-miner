"""The box's `training` order (box_protocol_v1.md "Training", training_rev 1; TS4): it records the
job's gen and step, opens and closes the session gate, and checks claim and end against the
launcher, which alone starts and stops the training container. No wipe and no reboot here."""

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


async def test_a_claim_is_refused_when_the_launcher_says_training_is_not_open() -> None:
    box = Box(training="closed")

    answer = await box.order(5, "claim")

    assert answer == "training_unavailable"
    assert (box.jobs, box.steps) == ([], [])


async def test_a_claim_is_refused_when_the_launcher_does_not_answer() -> None:
    box = Box(training=None)

    assert await box.order(5, "claim") == "training_unavailable"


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


async def test_open_is_refused_when_the_launcher_has_closed_training() -> None:
    box = Box()
    await box.order(5, "claim")
    box.launcher = {"training": "closed", "events": []}

    assert await box.order(6, "open") == "training_unavailable"


async def test_access_can_open_again_after_a_close() -> None:
    box = Box()
    await box.order(5, "claim")
    await box.order(6, "open")
    await box.order(7, "close")

    assert await box.order(8, "open") == "ok"


@pytest.mark.parametrize("step", ["open", "close", "end"])
async def test_a_step_without_a_claimed_job_is_refused(step: str) -> None:
    box = Box()

    assert await box.order(5, step) == "refused"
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
