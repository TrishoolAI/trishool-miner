"""TS7 (15 Dec): the staff order of a training job, end to end on the box, with the real launcher
(fake Docker) behind the real link: claim, launcher training_open, open, close, launcher
training_close, end. Once straight through, and once with the agent restarted mid-job."""

from __future__ import annotations

from typing import Any

from tests.unit.agent.test_launcher_relay import link_to
from tests.unit.launcher.fake_docker import FakeDocker
from tests.unit.launcher.test_server import api, signed
from tests.unit.launcher.test_server import docker as docker  # the fixture
from trishool_miner.agent.launcher_link import LauncherLink
from trishool_miner.agent.training_order import TrainingOrders
from trishool_miner.launcher.server import Api
from trishool_miner.protocol.objects import TrainingArgs


class Agent:
    """One agent process: its training order handler on the launcher link. A restart is a new
    Agent on the same launcher (the job lives only in the process's memory)."""

    def __init__(self, link: LauncherLink) -> None:
        self.steps: list[str] = []
        self.ended = 0
        self.orders = TrainingOrders(
            launcher_state=link.state,
            set_job=self._set_job,
            end_job=self._end_job,
            report=self._report,
        )

    async def _set_job(self, target_gen: int, step: str) -> None:
        return None

    async def _end_job(self) -> None:
        self.ended += 1

    async def _report(self, step: str) -> None:
        self.steps.append(step)

    async def order(self, target_gen: int, step: str) -> str:
        return await self.orders.run(TrainingArgs(target_gen=target_gen, step=step))  # type: ignore[arg-type]


async def relay(link: LauncherLink, launcher: Api, kind: str, seq: int) -> str:
    return await link.send_order(signed(launcher, kind, seq).decode())


async def test_the_staff_order_runs_claim_to_end(docker: FakeDocker) -> None:
    launcher = api(docker)
    link = link_to(launcher)
    agent = Agent(link)

    answers: list[Any] = [await agent.order(5, "claim")]
    answers.append(await relay(link, launcher, "training_open", 1))
    answers.append(await agent.order(6, "open"))
    answers.append(await agent.order(7, "close"))
    answers.append(await relay(link, launcher, "training_close", 2))
    answers.append(await agent.order(8, "end"))

    assert answers == ["ok", "accepted", "ok", "ok", "accepted", "ok"]
    assert agent.steps == ["claimed", "access_open", "access_closed"]
    assert agent.ended == 1
    assert launcher.launcher.state()["training"] == "closed"


async def test_open_before_the_launcher_opens_is_refused_and_the_job_goes_on(
    docker: FakeDocker,
) -> None:
    launcher = api(docker)
    link = link_to(launcher)
    agent = Agent(link)
    await agent.order(5, "claim")

    early = await agent.order(6, "open")
    await relay(link, launcher, "training_open", 1)
    again = await agent.order(6, "open")

    assert (early, again) == ("training_unavailable", "ok")
    assert agent.steps == ["claimed", "access_open"]


async def test_an_agent_restarted_mid_job_carries_on_to_the_end(docker: FakeDocker) -> None:
    launcher = api(docker)
    link = link_to(launcher)
    before = Agent(link)
    await before.order(5, "claim")
    await relay(link, launcher, "training_open", 1)
    await before.order(6, "open")

    after = Agent(link)  # the agent restarted: a new process, the same launcher
    resent = await after.order(6, "open")  # the platform re-sends the current step on rejoin
    closed = await after.order(7, "close")
    await relay(link, launcher, "training_close", 2)
    ended = await after.order(8, "end")

    assert (resent, closed, ended) == ("ok", "ok", "ok")
    assert after.steps == ["access_open", "access_closed"]
    assert after.ended == 1
