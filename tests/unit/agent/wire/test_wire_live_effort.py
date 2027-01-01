"""Effort settings change live (1 Jan 2027): `reasoning_effort_map`, `reasoning_effort_default` and
`can_disable_thinking` are read per request by the box, never by the engine, so the hub's
served_name_update carries a change to them and a serving box takes it with no engine restart,
exactly as it takes the admission table. Sealed requests then map by the new values at once."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from .conftest import SERVED, MakeBox, Release, active_box
from .hub import StrictHub
from .test_wire_field_refusals import sealed
from .test_wire_name_update import update, update_args

RULES = {"v": 1, "can_disable_thinking": False, "efforts": ["low", "medium", "high"]}
STARTED = {
    "served_model_name": SERVED,
    "reasoning_effort_map": {"low": "low", "medium": "high", "high": "max"},
    "reasoning_effort_default": "medium",
    "can_disable_thinking": False,
}


@pytest.fixture
def effort_release(release: Release) -> Release:
    release.manifest["engine_settings"] = {**release.manifest["engine_settings"], **STARTED}
    return release


def with_settings(release: Release, **settings: Any) -> dict[str, Any]:
    manifest = copy.deepcopy(release.manifest)
    manifest["engine_settings"] = {**manifest["engine_settings"], **settings}
    return manifest


async def engine_effort(
    hub: StrictHub, conn: Any, box: Any, rid: str, rules: dict[str, Any], **fields: Any
) -> Any:
    """The reasoning_effort a sealed request reached the engine with (absent: None)."""
    body = {"model": SERVED, "messages": [{"role": "user", "content": "hi"}], **fields}
    seen = len(box.llm.seen)
    await hub.send(conn, "e2e_request", sealed(conn, rid, body, rules))
    mtype, ending = await hub.wait_ending(conn, rid)
    assert mtype == "done", ending
    return box.llm.seen[seen].get("reasoning_effort")


async def test_a_new_effort_map_is_taken_live_with_no_engine_restart(
    hub: StrictHub, make_real_box: MakeBox, effort_release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, effort_release)
    starts = len(box.engine.started)
    before = await engine_effort(hub, conn, box, "s1", RULES, reasoning_effort="medium")
    manifest = with_settings(
        effort_release, reasoning_effort_map={"low": "low", "medium": "low", "high": "high"}
    )

    assert await update(conn, hub, update_args(effort_release, manifest)) == (True, "ok")
    after = await engine_effort(hub, conn, box, "s2", RULES, reasoning_effort="medium")

    assert (before, after) == ("high", "low")
    assert len(box.engine.started) == starts and box.engine.restarts == []


async def test_a_new_default_effort_is_taken_live(
    hub: StrictHub, make_real_box: MakeBox, effort_release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, effort_release)
    before = await engine_effort(hub, conn, box, "s1", RULES)

    manifest = with_settings(effort_release, reasoning_effort_default="high")
    assert await update(conn, hub, update_args(effort_release, manifest)) == (True, "ok")
    after = await engine_effort(hub, conn, box, "s2", RULES)

    assert (before, after) == ("high", "max")


async def test_letting_thinking_be_turned_off_is_taken_live(
    hub: StrictHub, make_real_box: MakeBox, effort_release: Release
) -> None:
    _box, conn = await active_box(hub, make_real_box, effort_release)
    await hub.send(
        conn,
        "e2e_request",
        sealed(
            conn,
            "s1",
            {
                "model": SERVED,
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "none",
            },
            RULES,
        ),
    )
    refused = await hub.wait_ending(conn, "s1")

    manifest = with_settings(effort_release, can_disable_thinking=True)
    assert await update(conn, hub, update_args(effort_release, manifest)) == (True, "ok")
    open_rules = RULES | {
        "can_disable_thinking": True,
        "efforts": ["none", "low", "medium", "high"],
    }
    await hub.send(
        conn,
        "e2e_request",
        sealed(
            conn,
            "s2",
            {
                "model": SERVED,
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "none",
            },
            open_rules,
        ),
    )
    served = await hub.wait_ending(conn, "s2")

    assert (refused[0], refused[1].get("rule")) == ("failed", "thinking_always_on")
    assert served[0] == "done", served


async def test_the_engine_is_still_asked_under_its_own_name_after_an_effort_change(
    hub: StrictHub, make_real_box: MakeBox, effort_release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, effort_release)
    manifest = with_settings(effort_release, reasoning_effort_default="low")

    assert await update(conn, hub, update_args(effort_release, manifest)) == (True, "ok")
    await engine_effort(hub, conn, box, "s1", RULES)

    assert box.llm.seen[-1]["model"] == SERVED
