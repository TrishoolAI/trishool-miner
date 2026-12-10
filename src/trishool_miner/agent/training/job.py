"""One training job on the box (design §4a, training_rev 1): the `training` order's steps.

claim → the box is emptied (the "Empty this box" path) and reports `empty`; open → SSH certificates
with principal `trishool-train` are let in, each into the training container; close → every
training session ends; end → sessions end, the agent (never the user) makes the new box key and
hands it over signed by the old one, then asks for a reboot, which clears everything the user
left (P4). Only a staff action sends these; nothing here runs on its own. Fails closed: a step out
of order is refused, a failed hand-over never reboots into a key nobody announced.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from trishool_miner.protocol.objects import TrainingArgs

TRAINING = "training"
OK = "ok"
# What each step needs the job to be at already (None = no job yet).
ALLOWED_FROM: dict[str, frozenset[str | None]] = {
    "claim": frozenset({None}),
    "open": frozenset({"empty", "access_closed"}),
    "close": frozenset({"access_open", "in_use"}),
    "end": frozenset({"empty", "access_open", "in_use", "access_closed"}),
}
# The step a finished order leaves the job at; a same-gen re-send reports it.
REACHES = {"claim": "empty", "open": "access_open", "close": "access_closed", "end": "wiping"}


class TrainingJob:
    def __init__(
        self,
        *,
        relay: str | None,
        empty_box: Callable[[], Awaitable[str]],
        report: Callable[..., Awaitable[None]],
        open_access: Callable[[str], Awaitable[None]],
        close_access: Callable[[str], Awaitable[None]],
        rotate_key: Callable[[int], Awaitable[bool]],
        reboot: Callable[[], bool],
    ) -> None:
        self._relay = relay
        self._empty_box = empty_box
        self._report = report
        self._open_access = open_access
        self._close_access = close_access
        self._rotate_key = rotate_key
        self._reboot = reboot
        self.gen = 0
        self.step: str | None = None
        self._last: tuple[int, str] | None = None
        self._sessions = 0

    @property
    def active(self) -> bool:
        return self.step is not None

    async def order(self, args: TrainingArgs) -> str:
        if self._relay is None:
            await self._report("hardware_verified", "idle", "training_unavailable")
            return "refused"
        if args.target_gen < self.gen:
            return "stale"
        if self._last == (args.target_gen, args.step):
            await self._say(self.step or "")
            return OK
        if self.step not in ALLOWED_FROM[args.step]:
            return "refused"
        self.gen = args.target_gen
        answer = await getattr(self, f"_{args.step}")()
        if answer == OK:
            self._last = (args.target_gen, args.step)
        return answer  # type: ignore[no-any-return]

    async def sessions_changed(self, count: int) -> None:
        """The gateway's training session count: `in_use` while anyone is connected."""
        before, self._sessions = self._sessions, count
        if self.step == "access_open" and before == 0 and count > 0:
            await self._at("in_use")
        elif self.step == "in_use" and count == 0:
            await self._at("access_open")

    async def _claim(self) -> str:
        await self._say("claimed")
        await self._say("emptying")
        answer = await self._empty_box()
        if answer != OK:
            return answer
        await self._at("empty")
        return OK

    async def _open(self) -> str:
        assert self._relay is not None  # noqa: S101  (checked in order)
        await self._open_access(self._relay)
        await self._at("in_use" if self._sessions else "access_open")
        return OK

    async def _close(self) -> str:
        await self._close_access("training_closed")
        await self._at("access_closed")
        return OK

    async def _end(self) -> str:
        await self._close_access("training_ended")
        await self._at("wiping")
        if not await self._rotate_key(self.gen):
            await self._say("wiping", "key_rotation_failed")
            return "engine_error"
        if not self._reboot():
            await self._say("wiping", "training_wipe_failed")
            return "engine_error"
        return OK

    async def _at(self, step: str) -> None:
        self.step = step
        await self._say(step)

    async def _say(self, step: str, error_code: str = "") -> None:
        await self._report(TRAINING, step, error_code)
