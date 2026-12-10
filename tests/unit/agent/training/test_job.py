"""The training job's steps on the box (design §4a, training_rev 1): claim empties the box, open
lets `trishool-train` sessions in, close ends them, end closes, hands over a new box key signed by
the old one and asks for a reboot. Steps out of order are refused, a lower gen is stale, the same
order again only reports, and a box without the training service refuses every step."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import pytest

from trishool_miner.agent.training.job import TrainingJob
from trishool_miner.protocol.objects import TrainingArgs

RELAY = "training:7022"


@dataclass
class Fakes:
    reports: list[tuple[str, str, str]] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    empty_answer: str = "ok"
    rotate_answer: bool = True
    reboot_answer: bool = True

    async def empty_box(self) -> str:
        self.calls.append("empty_box")
        return self.empty_answer

    async def report(self, state: str, step: str, error_code: str = "") -> None:
        self.reports.append((state, step, error_code))

    async def open_access(self, relay: str) -> None:
        self.calls.append(f"open:{relay}")

    async def close_access(self, reason: str) -> None:
        self.calls.append(f"close:{reason}")

    async def rotate_key(self, gen: int) -> bool:
        self.calls.append(f"rotate:{gen}")
        return self.rotate_answer

    def reboot(self) -> bool:
        self.calls.append("reboot")
        return self.reboot_answer


def make(fakes: Fakes, relay: str | None = RELAY) -> TrainingJob:
    return TrainingJob(
        relay=relay,
        empty_box=fakes.empty_box,
        report=fakes.report,
        open_access=fakes.open_access,
        close_access=fakes.close_access,
        rotate_key=fakes.rotate_key,
        reboot=fakes.reboot,
    )


def order(job: TrainingJob, gen: int, step: str) -> str:
    return asyncio.run(job.order(TrainingArgs(target_gen=gen, step=step)))  # type: ignore[arg-type]


def run_all(job: TrainingJob, steps: list[tuple[int, str]]) -> list[str]:
    async def go() -> list[str]:
        return [
            await job.order(TrainingArgs(target_gen=gen, step=step))  # type: ignore[arg-type]
            for gen, step in steps
        ]

    return asyncio.run(go())


def test_claim_empties_the_box_and_reports_each_step() -> None:
    fakes = Fakes()
    job = make(fakes)

    assert order(job, 5, "claim") == "ok"

    assert fakes.calls == ["empty_box"]
    assert fakes.reports == [
        ("training", "claimed", ""),
        ("training", "emptying", ""),
        ("training", "empty", ""),
    ]
    assert job.step == "empty"


def test_the_whole_job_in_order() -> None:
    fakes = Fakes()
    job = make(fakes)

    answers = run_all(job, [(5, "claim"), (6, "open"), (7, "close"), (8, "end")])

    assert answers == ["ok", "ok", "ok", "ok"]
    assert fakes.calls == [
        "empty_box",
        f"open:{RELAY}",
        "close:training_closed",
        "close:training_ended",
        "rotate:8",
        "reboot",
    ]
    assert [step for _, step, _ in fakes.reports][-1] == "wiping"


def test_end_straight_after_open_closes_every_session_first() -> None:
    fakes = Fakes()
    job = make(fakes)

    run_all(job, [(5, "claim"), (6, "open"), (7, "end")])

    assert fakes.calls.index("close:training_ended") < fakes.calls.index("rotate:7")


@pytest.mark.parametrize(
    ("before", "step"),
    [
        ([], "open"),
        ([], "close"),
        ([], "end"),
        ([(5, "claim")], "close"),
        ([(5, "claim"), (6, "open")], "claim"),
        ([(5, "claim"), (6, "open"), (7, "end")], "open"),
    ],
)
def test_a_step_out_of_order_is_refused_and_does_nothing(
    before: list[tuple[int, str]], step: str
) -> None:
    fakes = Fakes()
    job = make(fakes)
    run_all(job, before)
    calls = list(fakes.calls)

    assert order(job, 20, step) == "refused"
    assert fakes.calls == calls


def test_a_lower_gen_is_stale() -> None:
    fakes = Fakes()
    job = make(fakes)
    run_all(job, [(5, "claim")])

    assert order(job, 4, "open") == "stale"
    assert job.step == "empty"


def test_the_same_order_again_only_reports() -> None:
    fakes = Fakes()
    job = make(fakes)
    run_all(job, [(5, "claim")])
    fakes.reports.clear()

    assert order(job, 5, "claim") == "ok"
    assert fakes.calls == ["empty_box"]
    assert fakes.reports == [("training", "empty", "")]


def test_a_box_without_the_training_service_refuses_every_step() -> None:
    fakes = Fakes()
    job = make(fakes, relay=None)

    assert order(job, 5, "claim") == "refused"
    assert fakes.calls == []
    assert fakes.reports == [("hardware_verified", "idle", "training_unavailable")]


def test_a_failed_empty_answers_its_code_and_is_not_claimed() -> None:
    fakes = Fakes(empty_answer="engine_error")
    job = make(fakes)

    assert order(job, 5, "claim") == "engine_error"
    assert job.step is None


def test_a_failed_key_rotation_never_reboots() -> None:
    """Without the hand-over the new key would only reach a person; keep the box where it is
    (wiping, sessions closed) and say why."""
    fakes = Fakes(rotate_answer=False)
    job = make(fakes)

    answers = run_all(job, [(5, "claim"), (6, "end")])

    assert answers == ["ok", "engine_error"]
    assert "reboot" not in fakes.calls
    assert fakes.reports[-1] == ("training", "wiping", "key_rotation_failed")


def test_sessions_move_the_step_between_access_open_and_in_use() -> None:
    fakes = Fakes()
    job = make(fakes)
    run_all(job, [(5, "claim"), (6, "open")])

    asyncio.run(job.sessions_changed(1))
    asyncio.run(job.sessions_changed(2))
    asyncio.run(job.sessions_changed(0))

    steps = [step for _, step, _ in fakes.reports]
    assert steps[-2:] == ["in_use", "access_open"]
    assert steps.count("in_use") == 1


def test_session_counts_outside_access_change_nothing() -> None:
    fakes = Fakes()
    job = make(fakes)
    run_all(job, [(5, "claim")])
    before: list[Any] = list(fakes.reports)

    asyncio.run(job.sessions_changed(1))

    assert fakes.reports == before
