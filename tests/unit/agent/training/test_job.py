"""The training job's steps on the box (design §4a, training_rev 1; review B1 to B3): claim checks
the training network is closed then empties the box, open lets `trishool-train` sessions in, close
ends them, end hands over a new box key signed by the old one and waits, reboot (the platform's
acknowledgement) records it and reboots. Steps out of order are refused, a lower gen is stale, the
same order again only reports, and the job survives an agent restart with access closed."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.training.job import TrainingJob
from trishool_miner.agent.training.store import JobStore
from trishool_miner.protocol.objects import TrainingArgs

RELAY = "training:7022"


@dataclass
class Fakes:
    reports: list[tuple[str, str, str]] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    empty_answer: str = "ok"
    rotate_answer: bool = True
    ack_answer: bool = True
    reboot_answer: bool = True
    reachable: list[str] = field(default_factory=list)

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

    async def check_network(self) -> list[str]:
        self.calls.append("check_network")
        return self.reachable

    def discard_key(self) -> None:
        self.calls.append("discard_key")

    def acknowledge_key(self) -> bool:
        self.calls.append("ack")
        return self.ack_answer


STORE = Path()


@pytest.fixture(autouse=True)
def _store(tmp_path: Path) -> None:
    global STORE
    STORE = tmp_path


def make(fakes: Fakes, relay: str | None = RELAY) -> TrainingJob:
    return TrainingJob(
        relay=relay,
        store=JobStore(STORE),
        empty_box=fakes.empty_box,
        report=fakes.report,
        check_network=fakes.check_network,
        open_access=fakes.open_access,
        close_access=fakes.close_access,
        rotate_key=fakes.rotate_key,
        discard_key=fakes.discard_key,
        acknowledge_key=fakes.acknowledge_key,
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

    assert fakes.calls == ["check_network", "empty_box"]
    assert fakes.reports == [
        ("training", "claimed", ""),
        ("training", "emptying", ""),
        ("training", "empty", ""),
    ]
    assert job.step == "empty"


def test_the_whole_job_in_order() -> None:
    fakes = Fakes()
    job = make(fakes)

    answers = run_all(job, [(5, "claim"), (6, "open"), (7, "close"), (8, "end"), (9, "reboot")])

    assert answers == ["ok", "ok", "ok", "ok", "ok"]
    assert fakes.calls == [
        "check_network",
        "empty_box",
        "check_network",
        f"open:{RELAY}",
        "close:training_closed",
        "close:training_ended",
        "rotate:8",
        "ack",
        "reboot",
    ]
    assert [step for _, step, _ in fakes.reports][-1] == "wiping"


def test_end_never_reboots_before_the_platform_acknowledges() -> None:
    fakes = Fakes()
    job = make(fakes)

    run_all(job, [(5, "claim"), (6, "end")])

    assert "reboot" not in fakes.calls
    assert job.step == "wiping"


def test_a_failed_acknowledgement_never_reboots() -> None:
    fakes = Fakes(ack_answer=False)
    job = make(fakes)

    answers = run_all(job, [(5, "claim"), (6, "end"), (7, "reboot")])

    assert answers[-1] == "key_rotation_failed"
    assert "reboot" not in fakes.calls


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
        ([(5, "claim")], "reboot"),
        ([(5, "claim"), (6, "open")], "reboot"),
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
    assert fakes.calls == ["check_network", "empty_box"]
    assert fakes.reports == [("training", "empty", "")]


def test_a_box_without_the_training_service_refuses_every_step() -> None:
    fakes = Fakes()
    job = make(fakes, relay=None)

    assert order(job, 5, "claim") == "training_unavailable"
    assert fakes.calls == []
    assert fakes.reports == [("hardware_verified", "idle", "training_unavailable")]


def test_a_failed_empty_answers_its_code_and_is_not_claimed() -> None:
    fakes = Fakes(empty_answer="engine_error")
    job = make(fakes)

    assert order(job, 5, "claim") == "engine_error"
    assert job.step is None


def test_a_failed_key_rotation_discards_the_next_key_and_never_reboots() -> None:
    """Without the hand-over the new key would only reach a person; keep the box where it is
    (wiping, sessions closed), forget the next key and say why."""
    fakes = Fakes(rotate_answer=False)
    job = make(fakes)

    answers = run_all(job, [(5, "claim"), (6, "end")])

    assert answers == ["ok", "key_rotation_failed"]
    assert "discard_key" in fakes.calls
    assert "reboot" not in fakes.calls
    assert fakes.reports[-1] == ("training", "wiping", "key_rotation_failed")


@pytest.mark.parametrize("reachable", [["169.254.169.254:80"], ["host:22", "host:2375"]])
def test_a_claim_is_refused_when_the_training_network_is_open(reachable: list[str]) -> None:
    fakes = Fakes(reachable=reachable)
    job = make(fakes)

    assert order(job, 5, "claim") == "training_network_open"
    assert "empty_box" not in fakes.calls
    assert job.step is None
    assert fakes.reports == [("hardware_verified", "idle", "training_network_open")]


def test_open_is_refused_when_the_training_network_opened_since_the_claim() -> None:
    fakes = Fakes()
    job = make(fakes)
    run_all(job, [(5, "claim")])
    fakes.reachable = ["host:22"]

    assert order(job, 6, "open") == "training_network_open"
    assert f"open:{RELAY}" not in fakes.calls
    assert fakes.reports[-1] == ("training", "empty", "training_network_open")


def test_a_failed_network_check_counts_as_open() -> None:
    fakes = Fakes()

    async def broken() -> list[str]:
        raise TimeoutError

    job = make(fakes)
    job._check_network = broken

    assert order(job, 5, "claim") == "training_network_open"


@pytest.mark.parametrize(
    ("steps", "restored"),
    [
        ([(5, "claim")], "empty"),
        ([(5, "claim"), (6, "open")], "access_closed"),
        ([(5, "claim"), (6, "open"), (7, "close")], "access_closed"),
        ([(5, "claim"), (6, "end")], "wiping"),
    ],
)
def test_an_agent_restart_keeps_the_job_open_with_access_closed(
    steps: list[tuple[int, str]], restored: str
) -> None:
    run_all(make(Fakes()), steps)

    again = make(Fakes(), relay=RELAY)

    assert again.active
    assert again.step == restored
    assert order(again, 99, "claim") == "refused"


def test_a_restarted_job_can_still_be_ended() -> None:
    run_all(make(Fakes()), [(5, "claim"), (6, "open")])
    fakes = Fakes()
    again = make(fakes)

    assert run_all(again, [(7, "end"), (8, "reboot")]) == ["ok", "ok"]
    assert fakes.calls[-1] == "reboot"


def test_an_unreadable_job_file_keeps_the_job_open(tmp_path: Path) -> None:
    (STORE / ".trishool").mkdir(parents=True, exist_ok=True)
    (STORE / ".trishool" / "training.json").write_text("{garbled")

    assert make(Fakes()).active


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
