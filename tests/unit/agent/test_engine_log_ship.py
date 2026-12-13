"""The agent sends the guarded engine log as `engine_log`, in order, holding it while the line is
down (Brewhall #97)."""

from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.engine.engine_log import SpoolWriter
from trishool_miner.agent.engine_log_ship import EngineLogShipper
from trishool_miner.agent.interfaces import LineDownError
from trishool_miner.protocol import messages


class Line:
    def __init__(self) -> None:
        self.up = True
        self.sent: list[dict[str, Any]] = []

    async def send(self, type: str, body: dict[str, Any]) -> None:
        if not self.up:
            raise LineDownError("down")
        messages.check_body(type, body)  # the box never sends a body it would refuse
        self.sent.append(body)


@pytest.fixture
def line() -> Line:
    return Line()


def shipper(tmp_path: Path, line: Line) -> EngineLogShipper:
    return EngineLogShipper(tmp_path, line.send, lambda: line.up)


async def test_every_line_is_sent_with_its_time_and_seq(tmp_path: Path, line: Line) -> None:
    writer = SpoolWriter(tmp_path, "0a1b2c3d")
    writer.write(1734000000123, "INFO loading")
    writer.write(1734000000456, "[trishool] engine_state=ready generation=1")

    await shipper(tmp_path, line).ship_once()

    assert line.sent == [
        {
            "run": "0a1b2c3d",
            "seq": 1,
            "lines": [
                "1734000000123 INFO loading",
                "1734000000456 [trishool] engine_state=ready generation=1",
            ],
        }
    ]


async def test_lines_written_while_the_line_is_down_are_sent_once_it_is_up(
    tmp_path: Path, line: Line
) -> None:
    writer = SpoolWriter(tmp_path, "0a1b2c3d")
    ship = shipper(tmp_path, line)
    line.up = False
    writer.write(1, "a")
    await ship.ship_once()
    writer.write(2, "b")
    line.up = True

    await ship.ship_once()

    assert line.sent == [
        {"run": "0a1b2c3d", "seq": 1, "lines": ["0000000000001 a", "0000000000002 b"]}
    ]


async def test_a_send_that_fails_keeps_its_batch(tmp_path: Path, line: Line) -> None:
    SpoolWriter(tmp_path, "0a1b2c3d").write(1, "a")
    ship = shipper(tmp_path, line)

    async def drop(_type: str, _body: dict[str, Any]) -> None:
        raise LineDownError("closed")

    ship._send = drop
    await ship.ship_once()
    ship._send = line.send
    await ship.ship_once()

    assert [body["lines"] for body in line.sent] == [["0000000000001 a"]]


async def test_batches_stay_within_the_message_cap_and_split_at_a_new_run(
    tmp_path: Path, line: Line
) -> None:
    first = SpoolWriter(tmp_path, "0a1b2c3d", max_bytes=10**9)
    for n in range(messages.MAX_ENGINE_LOG_LINES + 5):
        first.write(n, f"line {n}")
    second = SpoolWriter(tmp_path, "ffff0000", max_bytes=10**9)
    second.write(9, "restarted")

    await shipper(tmp_path, line).ship_once()

    assert [(b["run"], b["seq"], len(b["lines"])) for b in line.sent] == [
        ("0a1b2c3d", 1, messages.MAX_ENGINE_LOG_LINES),
        ("0a1b2c3d", messages.MAX_ENGINE_LOG_LINES + 1, 5),
        ("ffff0000", 1, 1),
    ]


@pytest.mark.parametrize(
    "body",
    [
        {"run": "NOTHEX!!", "seq": 1, "lines": ["0000000000001 a"]},
        {"run": "0a1b2c3d", "seq": 0, "lines": ["0000000000001 a"]},
        {"run": "0a1b2c3d", "seq": 1, "lines": []},
        {"run": "0a1b2c3d", "seq": 1, "lines": ["no time here"]},
        {"run": "0a1b2c3d", "seq": 1, "lines": ["0000000000001 " + "x" * 2100]},
        {"run": "0a1b2c3d", "seq": 1, "lines": ["0000000000001 a"] * 201},
    ],
)
def test_an_engine_log_body_out_of_shape_is_refused(body: dict[str, Any]) -> None:
    with pytest.raises(messages.ProtocolError):
        messages.check_body("engine_log", body)
