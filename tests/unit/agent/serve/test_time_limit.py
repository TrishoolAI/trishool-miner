"""The answer time limit (box_protocol_v1.md "Answer time limit"): the box ends an answer at the
platform's `time_limit_s`, never past 3600 seconds, and keeps its own limit when none is sent."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import pytest

from trishool_miner.protocol.receipt import verify_receipt

from .conftest import ROLE, Engine, Rig, Sink, delta, make_req, sse

RigFactory = Callable[..., Rig]


async def test_the_box_ends_an_answer_at_the_platforms_time_limit(rig: RigFactory) -> None:
    engine = Engine(parts=[*sse(ROLE, delta("a"), done=False), 30.0])
    box = rig(engine, request_timeout_s=30.0)
    sink = Sink()

    await box.server.handle(dataclasses.replace(make_req(), time_limit_s=1), sink)

    receipt = sink.of("done")[0]["receipt"]
    assert verify_receipt(receipt, box.keys.session_pubkey).ok
    assert receipt["outcome"] == "interrupted" and receipt["tokens"]["output"] == 1
    assert engine.closed == 1


@pytest.mark.parametrize(
    ("time_limit_s", "expected"),
    [
        (None, 600.0),
        (0, 600.0),
        (-5, 600.0),
        (1, 1.0),
        (3600, 3600.0),
        (7200, 3600.0),
    ],
)
def test_the_time_limit_is_the_platforms_at_most_an_hour(
    rig: RigFactory, time_limit_s: int | None, expected: float
) -> None:
    box = rig(Engine(parts=[]), request_timeout_s=600.0)

    limit = box.server.time_limit_of(dataclasses.replace(make_req(), time_limit_s=time_limit_s))

    assert limit == expected
