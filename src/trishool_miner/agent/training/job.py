"""One training job on the box (design §4a, training_rev 1): the `training` order's steps.

claim → the training container must prove it cannot reach cloud metadata or the host (else
refused, nothing emptied), then the box is emptied ("Empty this box") and reports `empty`;
open → the same network check, then `trishool-train` certificates are let in, each into the
training container; close → every training session ends; end → sessions end, the agent (never the
user) makes the next box key and hands it over signed by the old one, and waits in `wiping`;
reboot → the platform's signed acknowledgement of that hand-over: recorded, then the reboot that
clears everything the user left (P4). The new key is swapped in only after that reboot.

Only a staff action sends these; nothing here runs on its own. The job is kept on the data disk
(review B3): after an agent restart it is still open, with access closed, until its reboot.
Fails closed: a step out of order is refused; a failed hand-over discards the next key and never
reboots into a key nobody announced.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from trishool_miner.agent.logs import log_event
from trishool_miner.agent.training.relay_client import RelayError
from trishool_miner.agent.training.store import JobStore, OpenJob
from trishool_miner.protocol.objects import TrainingArgs

log = logging.getLogger("trishool_miner.agent.training")

TRAINING = "training"
OK = "ok"
# The box's training refusals (training_rev 1): the order_result code AND the status error_code,
# so the platform hands the job to a person with the reason (review B1 on hub #411).
NETWORK_OPEN = "training_network_open"
UNAVAILABLE = "training_unavailable"
ROTATION_FAILED = "key_rotation_failed"
WIPE_FAILED = "training_wipe_failed"
# What each step needs the job to be at already (None = no job yet).
ALLOWED_FROM: dict[str, frozenset[str | None]] = {
    "claim": frozenset({None}),
    "open": frozenset({"empty", "access_closed"}),
    "close": frozenset({"access_open", "in_use"}),
    "end": frozenset({"empty", "access_open", "in_use", "access_closed"}),
    "reboot": frozenset({"wiping"}),
}
# After an agent restart, access is never re-opened by itself.
RESTORED = {"access_open": "access_closed", "in_use": "access_closed"}


class TrainingJob:
    def __init__(
        self,
        *,
        relay: str | None,
        store: JobStore,
        empty_box: Callable[[], Awaitable[str]],
        report: Callable[..., Awaitable[None]],
        check_network: Callable[[], Awaitable[list[str]]],
        open_access: Callable[[str], Awaitable[None]],
        close_access: Callable[[str], Awaitable[None]],
        rotate_key: Callable[[int], Awaitable[bool]],
        discard_key: Callable[[], None],
        acknowledge_key: Callable[[], bool],
        reboot: Callable[[], bool],
    ) -> None:
        self._relay = relay
        self._store = store
        self._empty_box = empty_box
        self._report = report
        self._check_network = check_network
        self._open_access = open_access
        self._close_access = close_access
        self._rotate_key = rotate_key
        self._discard_key = discard_key
        self._acknowledge_key = acknowledge_key
        self._reboot = reboot
        self.gen = 0
        self.step: str | None = None
        self._last: tuple[int, str] | None = None
        self._sessions = 0
        found = store.load()
        if found is not None:
            self.gen, self.step = found.gen, RESTORED.get(found.step, found.step)
            store.save(OpenJob(self.gen, self.step))

    @property
    def active(self) -> bool:
        return self.step is not None

    async def order(self, args: TrainingArgs) -> str:
        if self._relay is None and self.step is None:
            await self._report("hardware_verified", "idle", UNAVAILABLE)
            return UNAVAILABLE
        if args.target_gen < self.gen:
            return "stale"
        if self._last == (args.target_gen, args.step):
            await self._say(self.step or "")
            return OK
        if self.step not in ALLOWED_FROM[args.step]:
            return "refused"
        self.gen = args.target_gen
        steps = {
            "claim": self._claim,
            "open": self._open,
            "close": self._close,
            "end": self._end,
            "reboot": self._reboot_after_ack,
        }
        answer = await steps[args.step]()
        if answer == OK:
            self._last = (args.target_gen, args.step)
        return answer

    async def sessions_changed(self, count: int) -> None:
        """The gateway's training session count: `in_use` while anyone is connected."""
        before, self._sessions = self._sessions, count
        if self.step == "access_open" and before == 0 and count > 0:
            await self._at("in_use")
        elif self.step == "in_use" and count == 0:
            await self._at("access_open")

    async def _network_is_closed(self, step: str) -> bool:
        """The training container must not reach cloud metadata or the host (review B1). The
        check runs inside it before any user is let in; an error counts as open."""
        try:
            reachable = await self._check_network()
        except (RelayError, OSError, TimeoutError, ValueError) as exc:
            log_event(log, "training_network_check_failed", reason=type(exc).__name__)
            reachable = ["check_failed"]
        if not reachable:
            return True
        log_event(log, NETWORK_OPEN, step=step, reachable=",".join(reachable))
        if self.step is None:
            await self._report("hardware_verified", "idle", NETWORK_OPEN)
        else:
            await self._say(self.step, NETWORK_OPEN)
        return False

    async def _claim(self) -> str:
        if not await self._network_is_closed("claim"):
            return NETWORK_OPEN
        await self._at("claimed")
        await self._say("emptying")
        answer = await self._empty_box()
        if answer != OK:
            self.step = None
            self._store.clear()
            return answer
        await self._at("empty")
        return OK

    async def _open(self) -> str:
        assert self._relay is not None  # noqa: S101  (a restored job has no relay only if unset)
        if not await self._network_is_closed("open"):
            return NETWORK_OPEN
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
            self._discard_key()
            await self._say("wiping", ROTATION_FAILED)
            return ROTATION_FAILED
        return OK

    async def _reboot_after_ack(self) -> str:
        if not self._acknowledge_key():
            await self._say("wiping", ROTATION_FAILED)
            return ROTATION_FAILED
        if not self._reboot():
            await self._say("wiping", WIPE_FAILED)
            return WIPE_FAILED
        return OK

    async def _at(self, step: str) -> None:
        self.step = step
        self._store.save(OpenJob(self.gen, step))
        await self._say(step)

    async def _say(self, step: str, error_code: str = "") -> None:
        await self._report(TRAINING, step, error_code)
