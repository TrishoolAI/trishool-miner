from __future__ import annotations

import asyncio

from trishool_miner.agent.interfaces import LineDownError
from trishool_miner.agent.serve.bundle import ChunkBundler


class Clock:
    def __init__(self) -> None:
        self.now = 100.0
        self.wakeups: list[asyncio.Event] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        wake = asyncio.Event()
        self.wakeups.append(wake)
        await wake.wait()
        self.now += seconds


def event(n: int) -> str:
    return f'data: {{"n":{n}}}\n\n'


async def test_first_event_goes_out_at_once() -> None:
    sent: list[tuple[int, str]] = []

    async def send(index: int, data: str) -> None:
        sent.append((index, data))

    bundler = ChunkBundler(send, lambda: None, clock=Clock())

    await bundler.add(event(0))

    assert sent == [(0, event(0))]


async def test_events_inside_the_interval_wait_and_leave_in_one_chunk_on_close() -> None:
    sent: list[tuple[int, str]] = []

    async def send(index: int, data: str) -> None:
        sent.append((index, data))

    clock = Clock()
    bundler = ChunkBundler(send, lambda: None, clock=clock, sleep=clock.sleep)
    await bundler.add(event(0))

    clock.now += 0.01
    await bundler.add(event(1))
    clock.now += 0.01
    await bundler.add(event(2))
    assert len(sent) == 1
    await bundler.close()

    assert sent == [(0, event(0)), (1, event(1) + event(2))]


async def test_an_event_after_the_interval_goes_out_with_everything_waiting() -> None:
    sent: list[tuple[int, str]] = []

    async def send(index: int, data: str) -> None:
        sent.append((index, data))

    clock = Clock()
    bundler = ChunkBundler(send, lambda: None, clock=clock, sleep=clock.sleep)
    await bundler.add(event(0))
    clock.now += 0.02
    await bundler.add(event(1))

    clock.now += 0.05
    await bundler.add(event(2))
    await bundler.close()

    assert sent == [(0, event(0)), (1, event(1) + event(2))]


async def test_a_quiet_stream_is_flushed_by_the_timer_not_held_until_the_end() -> None:
    sent: list[tuple[int, str]] = []

    async def send(index: int, data: str) -> None:
        sent.append((index, data))

    clock = Clock()
    bundler = ChunkBundler(send, lambda: None, clock=clock, sleep=clock.sleep)
    await bundler.add(event(0))
    clock.now += 0.01
    await bundler.add(event(1))

    await asyncio.sleep(0)
    clock.wakeups[0].set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    assert sent == [(0, event(0)), (1, event(1))]
    await bundler.close()
    assert len(sent) == 2


async def test_chunk_indexes_count_up_without_gaps() -> None:
    indexes: list[int] = []

    async def send(index: int, data: str) -> None:
        indexes.append(index)

    clock = Clock()
    bundler = ChunkBundler(send, lambda: None, clock=clock, sleep=clock.sleep)
    for n in range(4):
        await bundler.add(event(n))
        clock.now += 0.06
    await bundler.close()

    assert indexes == [0, 1, 2, 3]


async def test_close_with_nothing_waiting_sends_nothing() -> None:
    sent: list[tuple[int, str]] = []

    async def send(index: int, data: str) -> None:
        sent.append((index, data))

    bundler = ChunkBundler(send, lambda: None, clock=Clock())
    await bundler.add(event(0))

    await bundler.close()

    assert len(sent) == 1


async def test_discard_drops_what_is_waiting() -> None:
    sent: list[tuple[int, str]] = []

    async def send(index: int, data: str) -> None:
        sent.append((index, data))

    clock = Clock()
    bundler = ChunkBundler(send, lambda: None, clock=clock, sleep=clock.sleep)
    await bundler.add(event(0))
    clock.now += 0.01
    await bundler.add(event(1))

    bundler.discard()
    await bundler.close()

    assert sent == [(0, event(0))]


async def test_a_failed_timer_send_tells_the_owner_the_line_is_down() -> None:
    told: list[str] = []

    async def send(index: int, data: str) -> None:
        if index == 1:
            raise LineDownError

    clock = Clock()
    bundler = ChunkBundler(send, lambda: told.append("down"), clock=clock, sleep=clock.sleep)
    await bundler.add(event(0))
    clock.now += 0.01
    await bundler.add(event(1))

    await asyncio.sleep(0)
    clock.wakeups[0].set()
    for _ in range(10):
        await asyncio.sleep(0)

    assert told == ["down"]
