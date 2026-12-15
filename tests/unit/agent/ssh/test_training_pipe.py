"""The training pass-through (box_protocol_v1.md "Training access" and "Training flow control"): a
training session's sealed SSH bytes go to the training container's sshd and back, unread, and the
box sends them to the platform only within the session's credit (box_state.training.rev3)."""

import asyncio
import time
from typing import Any

import pytest

from tests.unit.box_state_overlay import box_state
from trishool_miner.agent.interfaces import LineDownError
from trishool_miner.agent.ssh.training_pipe import TrainingPipe
from trishool_miner.protocol import signing

REV3 = box_state()["training"]["rev3"]
MIB = 1 << 20


async def until(check: Any) -> None:
    """Wait for the pipe's tasks to make `check` true (the repo's wait_for pattern)."""
    end = time.monotonic() + 5
    while time.monotonic() < end:
        if check():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("timeout waiting for condition")


class FakeSshd:
    """A local TCP server standing in for the training sshd: it records what reaches it and
    sends what the test asks it to."""

    def __init__(self) -> None:
        self.received = bytearray()
        self.writers: list[asyncio.StreamWriter] = []
        self.closed = asyncio.Event()
        self.server: asyncio.Server | None = None

    async def start(self) -> int:
        self.server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        return self.server.sockets[0].getsockname()[1]

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.writers.append(writer)
        while chunk := await reader.read(65536):
            self.received += chunk
        self.closed.set()

    async def connected(self, count: int = 1) -> None:
        await until(lambda: len(self.writers) >= count)  # the server accepts in its own task

    async def send(self, data: bytes) -> None:
        await self.connected()
        self.writers[0].write(data)
        await self.writers[0].drain()

    async def hang_up(self) -> None:
        await self.connected()
        self.writers[0].close()
        await self.writers[0].wait_closed()

    async def stop(self) -> None:
        assert self.server is not None
        self.server.close()


class Line:
    """What the box sends the platform."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, dict[str, Any]]] = []

    async def send(self, type: str, body: dict[str, Any]) -> None:
        self.sent.append((type, body))

    def data_bytes(self, session_id: str = "s1") -> bytes:
        return b"".join(
            signing.from_text(body["data"])
            for type, body in self.sent
            if type == "ssh_data" and body["session_id"] == session_id
        )

    def closes(self) -> list[dict[str, Any]]:
        return [body for type, body in self.sent if type == "ssh_close"]

    async def wait_for(self, check: Any) -> None:
        await until(check)


@pytest.fixture
async def sshd() -> Any:
    server = FakeSshd()
    port = await server.start()
    server.port = port  # type: ignore[attr-defined]
    yield server
    await server.stop()


def _pipe(line: Line, port: int, windowed: bool = True) -> TrainingPipe:
    return TrainingPipe(
        line.send, lambda: asyncio.open_connection("127.0.0.1", port), windowed=windowed
    )


@pytest.mark.parametrize("case", REV3["cases"], ids=lambda case: case["name"])
def test_the_credit_rule_matches_the_shared_cases(case: dict[str, Any]) -> None:
    credit = REV3["window"]["initial_bytes"] + sum(case["grants"]) - case["sent"]

    assert TrainingPipe.may_send(credit, case["want"]) == case["may_send"]


async def test_bytes_from_the_platform_reach_the_sshd_unchanged(sshd: Any) -> None:
    line = Line()
    pipe = _pipe(line, sshd.port)
    await pipe.open("s1")

    await pipe.on_data("s1", b"SSH-2.0-laptop\r\n")
    await pipe.on_close("s1", "client_closed")

    async with asyncio.timeout(5):
        await sshd.closed.wait()
    assert bytes(sshd.received) == b"SSH-2.0-laptop\r\n"


async def test_bytes_from_the_sshd_go_to_the_platform_as_ssh_data(sshd: Any) -> None:
    line = Line()
    pipe = _pipe(line, sshd.port)
    await pipe.open("s1")

    await sshd.send(b"SSH-2.0-OpenSSH_9.6\r\n")

    await line.wait_for(lambda: line.data_bytes() == b"SSH-2.0-OpenSSH_9.6\r\n")
    await pipe.close_all("line_down")


async def test_the_sshd_hanging_up_closes_the_session_on_the_line(sshd: Any) -> None:
    line = Line()
    pipe = _pipe(line, sshd.port)
    await pipe.open("s1")

    await sshd.hang_up()

    await line.wait_for(lambda: line.closes() == [{"session_id": "s1", "reason": "closed"}])
    assert pipe.session_ids() == []


async def test_an_sshd_that_cannot_be_reached_closes_the_session(sshd: Any) -> None:
    line = Line()
    await sshd.stop()
    pipe = _pipe(line, sshd.port)

    await pipe.open("s1")

    assert line.closes() == [{"session_id": "s1", "reason": "training_unavailable"}]
    assert pipe.session_ids() == []


async def test_a_close_from_the_platform_is_not_answered(sshd: Any) -> None:
    line = Line()
    pipe = _pipe(line, sshd.port)
    await pipe.open("s1")

    await pipe.on_close("s1", "client_closed")

    async with asyncio.timeout(5):
        await sshd.closed.wait()
    assert line.closes() == []
    assert pipe.session_ids() == []


async def test_the_box_closing_a_session_tells_the_platform_and_the_sshd(sshd: Any) -> None:
    line = Line()
    pipe = _pipe(line, sshd.port)
    await pipe.open("s1")

    await pipe.close("s1", "access_cut")

    async with asyncio.timeout(5):
        await sshd.closed.wait()
    assert line.closes() == [{"session_id": "s1", "reason": "access_cut"}]


async def test_a_repeated_session_id_is_ignored(sshd: Any) -> None:
    line = Line()
    pipe = _pipe(line, sshd.port)
    await pipe.open("s1")

    await pipe.open("s1")

    await sshd.connected()
    assert pipe.session_ids() == ["s1"]
    assert len(sshd.writers) == 1
    await pipe.close_all("line_down")


async def test_messages_for_an_unknown_session_are_ignored(sshd: Any) -> None:
    line = Line()
    pipe = _pipe(line, sshd.port)

    await pipe.on_data("nope", b"x")
    pipe.on_window("nope", MIB)
    await pipe.on_close("nope", "client_closed")

    assert line.sent == []


async def test_the_box_sends_no_more_than_the_initial_credit_until_a_window_comes(
    sshd: Any,
) -> None:
    line = Line()
    pipe = _pipe(line, sshd.port)
    await pipe.open("s1")
    initial = REV3["window"]["initial_bytes"]

    await sshd.send(b"x" * (initial + MIB))
    await line.wait_for(lambda: pipe.is_waiting_for_credit("s1"))

    assert len(line.data_bytes()) == initial
    pipe.on_window("s1", MIB)
    await line.wait_for(lambda: len(line.data_bytes()) == initial + MIB)
    await pipe.close_all("line_down")


async def test_a_box_without_the_window_sends_everything_it_reads(sshd: Any) -> None:
    line = Line()
    pipe = _pipe(line, sshd.port, windowed=False)
    await pipe.open("s1")
    initial = REV3["window"]["initial_bytes"]

    await sshd.send(b"x" * (initial + MIB))

    await line.wait_for(lambda: len(line.data_bytes()) == initial + MIB)
    await pipe.close_all("line_down")


async def test_close_all_ends_every_session_without_answering(sshd: Any) -> None:
    line = Line()
    pipe = _pipe(line, sshd.port)
    await pipe.open("s1")
    await pipe.open("s2")

    await pipe.close_all("line_down")

    assert pipe.session_ids() == []
    assert line.closes() == []


async def test_each_session_knows_its_own_local_port(sshd: Any) -> None:
    line = Line()
    pipe = _pipe(line, sshd.port)
    await pipe.open("s1")
    await pipe.open("s2")

    ports = {pipe.local_port("s1"), pipe.local_port("s2")}

    await sshd.connected(2)
    peer_ports = {writer.get_extra_info("peername")[1] for writer in sshd.writers}
    assert ports == peer_ports
    await pipe.close_all("line_down")


async def test_a_line_drop_while_sending_ends_the_session_quietly(sshd: Any) -> None:
    async def line_down(type: str, body: dict[str, Any]) -> None:
        raise LineDownError

    pipe = TrainingPipe(
        line_down, lambda: asyncio.open_connection("127.0.0.1", sshd.port), windowed=True
    )
    await pipe.open("s1")
    await sshd.send(b"x")

    async with asyncio.timeout(5):
        await sshd.closed.wait()

    assert pipe.session_ids() == []
