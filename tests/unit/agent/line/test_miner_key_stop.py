"""A Miner Key rotated or revoked on the platform stops the box for good (night13 X3, 9 Dec).

The key is read only at start and can never become valid again, so the box neither redials
nor re-checks: it logs one plain line saying what to do, holds the watchdog and stays idle
(its container restarts on exit, which would only redial)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

import pytest

from trishool_miner.agent.line.client import (
    KEY_STOP_REASONS,
    PERMANENT_REASONS,
    RETRY_REASONS,
)

from ..conftest import Box
from .fakeplat import FakePlatform

MakeBox = Callable[..., Box]
NO_WAIT = {"standdown_recheck_s": 0.02, "standdown_recheck_cap_s": 0.02}


def stop_lines(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if getattr(r, "trishool_event", None) == "miner_key_stopped"]


def test_key_stop_reasons_are_neither_retried_nor_rechecked() -> None:
    assert {"miner_key_rotated", "miner_key_revoked"} == KEY_STOP_REASONS
    assert not KEY_STOP_REASONS & (PERMANENT_REASONS | RETRY_REASONS)


@pytest.mark.parametrize(
    ("code", "says"),
    [
        ("miner_key_rotated", "Miner Key was rotated: set the new key in TRISHOOL_MINER_KEY"),
        ("miner_key_revoked", "Miner Key revoked"),
    ],
)
async def test_a_key_refused_at_join_stops_the_box_with_one_plain_line(
    plat: FakePlatform, make_box: MakeBox, caplog: pytest.LogCaptureFixture, code: str, says: str
) -> None:
    caplog.set_level(logging.INFO)
    plat.refuse_with = code
    box = make_box(plat, **NO_WAIT)

    await plat.wait_for(lambda: box.runtime.client.key_stopped == code)
    await asyncio.sleep(0.4)  # stand-down re-checks are 0.02 s here: a redial would show

    assert len(plat.conns) == 1
    assert box.runtime.watchdog.held == code
    [line] = stop_lines(caplog)
    assert line.levelno == logging.ERROR
    assert says in line.trishool_fields["reason"]  # type: ignore[attr-defined]


async def test_a_live_line_cut_for_a_revoked_key_stops_the_box(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    box = make_box(plat, **NO_WAIT)
    conn = await plat.wait_admitted()

    await plat._refuse(conn, "miner_key_revoked")

    await plat.wait_for(lambda: box.runtime.client.key_stopped == "miner_key_revoked")
    await asyncio.sleep(0.4)
    assert len(plat.conns) == 1
    assert not box.runtime.client.connected


async def test_a_stopped_box_still_stops_cleanly_on_sigterm(
    plat: FakePlatform, make_box: MakeBox
) -> None:
    plat.refuse_with = "miner_key_rotated"
    box = make_box(plat, **NO_WAIT)
    await plat.wait_for(lambda: box.runtime.client.key_stopped is not None)

    box.runtime.request_stop()  # what SIGTERM does

    await asyncio.wait_for(box.task, 5)
