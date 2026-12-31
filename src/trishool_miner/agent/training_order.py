"""The box's `training` order (box_protocol_v1.md "Training", training_rev 1). It records the
job's gen and step and opens or closes the session gate. It never starts or stops a container:
the launcher alone does that, on an admin-signed order. Staff order (TS7, 15 Dec): claim (never
waits for the launcher), the launcher opens training, open (needs the launcher open), close, the
launcher closes training, end (done once the launcher says it closed: container recreated, scratch
erased and checked). The job lives in this process only: a restarted agent takes it back from the
platform's next step, which it re-sends on rejoin. No reboot (D14, D26)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from trishool_miner.protocol.objects import TrainingArgs

LauncherState = Callable[[], Awaitable[dict[str, Any] | None]]
# The status step each order step leaves the box at.
BOX_STEP = {"claim": "claimed", "open": "access_open", "close": "access_closed"}
JOB_STEPS = frozenset(BOX_STEP)
WIPE_EVENTS = ("training_closed", "training_wipe_failed")


class TrainingOrders:
    def __init__(
        self,
        *,
        launcher_state: LauncherState,
        set_job: Callable[[int, str], Awaitable[None]],
        end_job: Callable[[], Awaitable[None]],
        report: Callable[[str], Awaitable[None]],
    ) -> None:
        self._launcher_state = launcher_state
        self._set_job = set_job
        self._end_job = end_job
        self._report = report
        self._gen = 0
        self._step = ""  # the last order step done: claim, open, close, ending, end
        self._end_code = "ok"  # how the last end went; see _ended_again

    async def run(self, args: TrainingArgs) -> str:
        """The order_result code."""
        gen, step = args.target_gen, args.step
        if gen < self._gen:
            return "stale"
        if step == "reboot":
            return "refused"
        if gen == self._gen and step == self._step:
            return await self._ended_again() if step == "end" else "ok"
        if step == "claim":
            return await self._claim(gen)
        if step == "end" and self._step == "ending" and gen == self._gen:
            return await self._ended()
        if self._step not in JOB_STEPS and not self._is_fresh():
            return "refused"
        if step == "open" and not await self._training_open():
            return "training_unavailable"
        if step == "end":
            return await self._end(gen)
        await self._enter(gen, step)
        return "ok"

    async def _claim(self, gen: int) -> str:
        await self._enter(gen, "claim")
        return "ok"

    def _is_fresh(self) -> bool:
        """This process has seen no job: a restarted agent, whose live job the platform's
        orders carry on (a job that ended here stays ended until a new claim)."""
        return self._gen == 0 and self._step == ""

    async def _enter(self, gen: int, step: str) -> None:
        await self._set_job(gen, BOX_STEP[step])
        self._gen, self._step = gen, step
        await self._report(BOX_STEP[step])

    async def _end(self, gen: int) -> str:
        await self._end_job()
        self._gen, self._step = gen, "ending"
        return await self._ended()

    async def _ended(self) -> str:
        """Done once the launcher has closed training. It keeps a failed wipe until one succeeds,
        across restarts; one from before it did so has only its last wipe event."""
        state = await self._launcher_state()
        if state is None:
            return "in_progress"
        wipes = [e for e in state.get("events") or [] if e.get("event") in WIPE_EVENTS]
        if state.get("training") != "closed":
            # The close broke with training still open. Not ended: a close ordered again can be.
            is_broken = bool(wipes) and wipes[-1].get("still_open") and state.get("phase") == "idle"
            return "training_wipe_failed" if is_broken else "in_progress"
        self._step = "end"
        is_failed = bool(state.get("wipe_failed")) or (
            bool(wipes) and wipes[-1]["event"] == "training_wipe_failed"
        )
        self._end_code = "training_wipe_failed" if is_failed else "ok"
        return self._end_code

    async def _ended_again(self) -> str:
        """The same answer, unless the box was wiped again since: only the launcher's own word
        that it holds no failure turns a failed end into a clean one."""
        if self._end_code != "ok":
            state = await self._launcher_state() or {}
            if state.get("training") == "closed" and state.get("wipe_failed", "") is None:
                self._end_code = "ok"
        return self._end_code

    async def _training_open(self) -> bool:
        state = await self._launcher_state()
        return state is not None and state.get("training") == "open"
