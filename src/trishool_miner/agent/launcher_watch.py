"""The agent's hand-off with the v1 box launcher. Polled each
second, the launcher's state drives the agent:
- an engine container (re)start (swap, rollback, restart, end of training, host reboot): once
  the engine's supervisor has booted, the agent re-sends its start at once (F4; the supervisor
  ignores a start written before it booted) and reports ready with the running digest (F5);
- swap, rollback and training events become the box's status steps;
- while training is open the box is `training`: no engine checks, no self-heal (D27);
- the launcher's id, last order seq, phase and list versions go out in every status, and a change
  sends one: an order must be addressed with them, and a sealed box has no other way to say them.
The agent's own self-heal restarts the engine container through the launcher (one owner)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from trishool_miner.agent.attest.collector import EngineSilent
from trishool_miner.agent.attest.dstack import AttestError
from trishool_miner.agent.launcher_link import ACCEPTED, LauncherLink
from trishool_miner.agent.logs import log_event
from trishool_miner.agent.training_order import WIPE_EVENTS
from trishool_miner.protocol import binding

if TYPE_CHECKING:
    from trishool_miner.agent.runtime import AgentRuntime

log = logging.getLogger(__name__)
TRAINING = "training"
POLL_S = 1.0
# How long a restarted container may take before its supervisor writes "idle" (image start).
BOOT_WAIT_S = 120.0
# The step the agent's re-sent start reports, by what started the container.
SWAP_STEP = "engine_swap"
TRAINING_CLOSED_STEP = "training_closed"
RESTART_STEP = "engine_restart"
TRAINING_REFUSED = "training_open"
RELEASE_FAILED = "engine_release_failed"
# Binding 2: how long a proof waits for the launcher to name its engine before it falls back to
# binding 1 (23 Dec, option A). Under the link's own call timeout.
PROOF_WAIT_S = 3.0
# Dev drill (TRISHOOL_BINDING_FALLBACK_DRILL_AFTER_S): how long the launcher counts as silent.
BINDING_FALLBACK_DRILL_S = 900.0


class LauncherWatch:
    def __init__(
        self,
        runtime: AgentRuntime,
        link: LauncherLink,
        poll_s: float = POLL_S,
        proof_wait_s: float = PROOF_WAIT_S,
        fallback_drill: tuple[float, float] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.rt = runtime
        self.link = link
        self.poll_s = poll_s
        self.proof_wait_s = proof_wait_s
        self._clock = clock
        # Dev only: (after_s, window_s) from now, during which the launcher counts as silent for
        # proofs, to show the binding-1 fallback live on a box with no shell.
        self._drill: tuple[float, float] | None = None
        if fallback_drill is not None:
            start = clock() + fallback_drill[0]
            self._drill = (start, start + fallback_drill[1])
        self.digest = ""  # the running engine's digest, as the launcher reads it (F5)
        self._engine_running = False  # at the last look; training or an emptied box: False
        self._release_id = ""  # the engine container's release at the last look
        self._boot = ""
        self._event_n = 0
        self._started: float | None = None  # the engine container start already acted on
        self._next_step = RESTART_STEP
        self._phase = "idle"
        self._said_restart = False  # "starting" sent for a launcher restart not yet seen through
        self._own_restart = False  # the self-heal asked for this restart and re-sends itself
        self._resend: asyncio.Task[None] | None = None
        self.wipe_failed: dict[str, Any] | None = None  # as the launcher last said
        self._told_wipe: dict[str, Any] | None = None  # the failed wipe the platform was told of
        self._wiped_again: dict[str, Any] | None = None  # that wipe's event, until it is told
        self.info: dict[str, Any] | None = None  # as the launcher last said

    # ---- what the rest of the agent asks ------------------------------------------------------

    def busy(self) -> bool:
        """The launcher is working on the engine (swap, restart, training): an engine exit now is
        its work, not a crash for the agent to fail and heal."""
        return self._phase != "idle"

    def wipe_code(self, step: str, code: str) -> str:
        """The code a status goes out with. The platform reads the step training_closed with no
        code as a clean wipe, so it never goes out so while the launcher holds a failed one: the
        engine's start after the close repeats that step."""
        if step == TRAINING_CLOSED_STEP and not code and self.wipe_failed:
            return "training_wipe_failed"
        return code

    def running_digest(self) -> str:
        """The digest every status names: the engine's when it runs, "" when none does."""
        return self.digest if self._engine_running else ""

    def last_engine(self) -> dict[str, str] | None:
        """The engine at the last look, for the customer card (proof data, not a label)."""
        if not self._release_id or binding.ENGINE_DIGEST.fullmatch(self.digest) is None:
            return None
        return {"release_id": self._release_id, "digest": self.digest}

    async def bound_engine(self) -> binding.Engine:
        """Binding 2: the engine container the launcher holds, read afresh for each proof so the
        quote names the engine of that moment. No answer in time: EngineSilent (the proof falls
        back to binding 1). An answer that names no engine: no proof (engine_unknown)."""
        if self._drill is not None and self._drill[0] <= self._clock() < self._drill[1]:
            raise EngineSilent("fallback_drill")
        try:
            state = await asyncio.wait_for(self.link.state(), self.proof_wait_s)
        except TimeoutError:
            raise EngineSilent("launcher_timeout") from None
        if state is None:
            raise EngineSilent("launcher_no_answer")
        engine = state.get("engine") or {}
        release_id, digest = engine.get("release_id"), engine.get("digest")
        if (
            not isinstance(release_id, str)
            or not release_id
            or not isinstance(digest, str)
            or binding.ENGINE_DIGEST.fullmatch(digest) is None
        ):
            raise AttestError("engine_unknown")
        return binding.Engine(release_id=release_id, digest=digest)

    async def heal_restart(self, reason: str) -> str:
        """Self-heal: restart the engine container through the launcher, then re-send the start.
        `training_open` when the launcher refuses because training is open (stop healing)."""
        before = self._started
        self._own_restart = True
        try:
            answer = await self.link.restart_engine()
            if answer == TRAINING_REFUSED:
                return TRAINING_REFUSED
            if answer != ACCEPTED:
                log_event(log, "launcher_restart_refused", level=logging.WARNING, code=answer)
                return str(await self.rt._restart_engine(reason))
            started = await self._until_container_start(before)
            if started is None:
                return "engine_error"
            self._started = started
            if not await self._supervisor_booted(started):
                return "engine_error"
            return str(await self.rt._restart_engine(reason, gone=lambda: self._gone(started)))
        finally:
            self._own_restart = False

    # ---- the poll loop ----------------------------------------------------------------------

    async def run(self) -> None:
        first = True
        while not self.rt._stop.is_set():
            state = await self.link.state()
            if state is not None:
                await self._look(state, first)
                first = False
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.rt._stop.wait(), self.poll_s)

    async def _look(self, state: dict[str, Any], first: bool) -> None:
        was = self._phase
        self._phase = str(state.get("phase") or "idle")
        self.wipe_failed = state.get("wipe_failed")  # before any status this look sends
        info = {
            "id": str(state.get("launcher_id") or ""),
            "seq": int(state.get("seq") or 0),
            "phase": self._phase,
            "admin_list_version": int(state.get("admin_list_version") or 0),
            "engine_list_version": int(state.get("engine_list_version") or 0),
        }
        if info != self.info:
            self.info = info
            await self.rt.report_launcher()
        engine = state.get("engine") or {}
        self._engine_running = engine.get("status") == "running"
        self._release_id = str(engine.get("release_id") or "")
        self._note_digest(str(engine.get("digest") or ""))
        if state.get("boot") != self._boot:
            self._boot, self._event_n = str(state.get("boot") or ""), 0
        events = [e for e in state.get("events") or [] if int(e.get("n", 0)) > self._event_n]
        if first:
            self._event_n = max([self._event_n, *(int(e["n"]) for e in events)])
            self._started = engine.get("started_epoch")
            if state.get("training") == "open":
                await self._enter_training()
            await self._tell_wipe(state)
            return
        if was != RESTART_STEP and self._phase == RESTART_STEP:
            await self._say_restarting()
        for event in events:
            self._event_n = int(event["n"])
            if event.get("event") in WIPE_EVENTS and event.get("again"):
                self._wiped_again = event
                continue
            if event.get("still_open"):
                continue  # training goes on; the answer to `end` says that its close failed
            await self._on_event(event)
            if event.get("event") in WIPE_EVENTS:
                self._wiped_again, self._told_wipe = None, self.wipe_failed
        await self._tell_wipe(state)
        started = engine.get("started_epoch")
        if (
            started is not None
            and started != self._started
            and engine.get("status") == "running"
            and state.get("training") != "open"
            and not self._own_restart
            and (self._resend is None or self._resend.done())
        ):
            self._started = started
            self._resend = asyncio.create_task(self._resend_start(started, self._next_step))
            self._next_step = RESTART_STEP
            self._said_restart = False
        elif self._said_restart and self._phase == "idle":
            await self._restart_came_to_nothing()

    async def _on_event(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        rt = self.rt
        if kind == "swap_started":
            self._next_step = SWAP_STEP
            if rt.state != TRAINING:
                rt.state = "starting"
            detail = {"release_id": event.get("release_id"), "engine_digest": event.get("digest")}
            await rt._status("starting", step=SWAP_STEP, detail=detail)
        elif kind == "rolled_back":
            self._note_digest(str(event.get("digest") or self.digest))
            detail = {"release_id": event.get("release_id"), "engine_digest": self.digest}
            await rt._status(step="engine_rolled_back", error_code=RELEASE_FAILED, detail=detail)
        elif kind == "rollback_failed":
            rt.state = "failed"
            detail = {"release_id": event.get("release_id")}
            await rt._status(
                "failed", step="engine_rollback_failed", error_code=RELEASE_FAILED, detail=detail
            )
        elif kind == "training_opened":
            await self._enter_training()
        elif kind in WIPE_EVENTS:
            self._next_step = TRAINING_CLOSED_STEP
            rt.state = "starting" if rt.loaded_release is not None else "hardware_verified"
            code = "" if kind == "training_closed" else "training_wipe_failed"
            detail = {"scratch_files": event.get("scratch_files")}
            await rt._status(step=TRAINING_CLOSED_STEP, error_code=code, detail=detail)

    async def _say_restarting(self) -> None:
        """A staff engine restart: stop taking requests now, while the engine goes down, so the
        platform waits for the box instead of booking a request it must refuse. A heal says this
        itself once the new engine boots."""
        if self._own_restart or self.rt.state != "active":
            return
        self.rt.state = "starting"
        self._said_restart = True
        await self.rt._status("starting", step=RESTART_STEP)

    async def _restart_came_to_nothing(self) -> None:
        """The launcher ended the restart without starting a new engine: the old one serves on."""
        self._said_restart = False
        if self.rt.state == "starting":
            self.rt.state = "active"
            await self.rt._status("active", step="engine_ready")

    async def _tell_wipe(self, state: dict[str, Any]) -> None:
        """A wipe the box's own steps do not say: one ordered again (no engine start follows it),
        or a failure the launcher still holds whose event came while the agent was down. Waits
        while another state's step must stand. What the launcher holds now is the result, so a
        clean one that waited is never said after a newer failure."""
        rt, failure, again = self.rt, self.wipe_failed, self._wiped_again
        if again and again["event"] == "training_wipe_failed":
            failure = failure or again  # never clean on the word of the mark alone
        if not again and (not failure or failure == self._told_wipe):
            return
        if state.get("training") == "open" or rt.state in ("starting", "draining", TRAINING):
            return
        code = "training_wipe_failed" if failure else ""
        if rt.state == "failed":
            if failure:
                return  # it would replace the box's own failure
            code = rt._failure
        detail = {"scratch_files": failure.get("scratch_files") if failure else 0}
        if await rt._status(step=TRAINING_CLOSED_STEP, error_code=code, detail=detail):
            self._wiped_again, self._told_wipe = None, self.wipe_failed
            # Its usual step again: a last step of training_closed says the launcher is at work.
            await rt.report_launcher()

    async def _enter_training(self) -> None:
        if self.rt.state == TRAINING:
            return
        self.rt.state = TRAINING
        await self.rt._status(TRAINING, step="training_open")

    def _note_digest(self, digest: str) -> None:
        if digest and digest != self.digest:
            self.digest = digest
            self.rt.note_engine_digest(digest)

    # ---- re-sending the start (F4) ----------------------------------------------------------

    async def _resend_start(self, started: float, step: str) -> None:
        if self.rt.engine.model_release_id is None:
            return  # nothing was loaded: the next model order starts the engine
        if not await self._supervisor_booted(started):
            return
        # A rollback starts a second container while this one waits: the start below is for
        # whichever container runs now, so a later start already seen must not send another.
        now = ((await self.link.state()) or {}).get("engine") or {}
        self._started = now.get("started_epoch", self._started)
        result = await self.rt._restart_engine(step, step=step)
        if result != "ok":
            log_event(log, "engine_resend_failed", level=logging.WARNING, result=result)
            if result == "busy":
                self._started = None  # look again on the next poll

    async def _supervisor_booted(self, started: float) -> bool:
        booted_since = getattr(self.rt.engine, "booted_since", None)
        if booted_since is None:
            return True
        deadline = time.monotonic() + BOOT_WAIT_S
        while not booted_since(started):
            if time.monotonic() >= deadline:
                log_event(log, "engine_supervisor_not_booted", level=logging.WARNING)
                return False
            await asyncio.sleep(min(self.poll_s, 0.2))
        return True

    async def _gone(self, started: float) -> None:
        """Returns once the engine container started at `started` no longer runs: it exited, or
        another container replaced it. A launcher that does not answer proves nothing."""
        while True:
            state = await self.link.state()
            engine = (state or {}).get("engine") or {}
            if state is not None and (
                engine.get("started_epoch") != started or engine.get("status") != "running"
            ):
                log_event(log, "engine_container_gone", level=logging.WARNING)
                return
            await asyncio.sleep(self.poll_s)

    async def _until_container_start(self, before: float | None) -> float | None:
        deadline = time.monotonic() + BOOT_WAIT_S
        while time.monotonic() < deadline:
            state = await self.link.state()
            engine = (state or {}).get("engine") or {}
            started = engine.get("started_epoch")
            if started is not None and started != before and engine.get("status") == "running":
                return float(started)
            await asyncio.sleep(min(self.poll_s, 0.2))
        log_event(log, "launcher_restart_not_seen", level=logging.WARNING)
        return None
