"""A plain request's effort is mapped by the box too (2 Jan 2027), when the platform sends the
customer's own level as `rules.customer_effort`: the release's `reasoning_effort_map` then reaches
the engine exactly as for a sealed request, engine-only levels such as `max` included, and a live
change to the map reaches plain requests with no engine restart. Without the key the box keeps
the gateway's word, as an older platform expects."""

from __future__ import annotations

from typing import Any

import pytest

from trishool_miner.protocol.request_rules import BadRulesError, read_rules

from .conftest import SERVED, MakeBox, Release, active_box
from .hub import StrictHub
from .test_wire_field_refusals import plain, sealed
from .test_wire_live_effort import STARTED, with_settings
from .test_wire_name_update import update, update_args

RULES = {"v": 1, "can_disable_thinking": False, "efforts": ["low", "medium", "high"]}


@pytest.fixture
def effort_release(release: Release) -> Release:
    release.manifest["engine_settings"] = {**release.manifest["engine_settings"], **STARTED}
    return release


def body(**fields: Any) -> dict[str, Any]:
    return {"model": SERVED, "messages": [{"role": "user", "content": "hi"}], **fields}


async def plain_effort(
    hub: StrictHub, conn: Any, box: Any, rid: str, rules: dict[str, Any] | None, **fields: Any
) -> Any:
    """The reasoning_effort a plain request reached the engine with (absent: None)."""
    seen = len(box.llm.seen)
    await hub.send(conn, "request", plain(rid, body(**fields), rules))
    mtype, ending = await hub.wait_ending(conn, rid)
    assert mtype == "done", ending
    return box.llm.seen[seen].get("reasoning_effort")


async def sealed_effort(
    hub: StrictHub, conn: Any, box: Any, rid: str, rules: dict[str, Any], **fields: Any
) -> Any:
    seen = len(box.llm.seen)
    await hub.send(conn, "e2e_request", sealed(conn, rid, body(**fields), rules))
    mtype, ending = await hub.wait_ending(conn, rid)
    assert mtype == "done", ending
    return box.llm.seen[seen].get("reasoning_effort")


async def test_a_plain_level_goes_through_the_release_map_to_an_engine_only_level(
    hub: StrictHub, make_real_box: MakeBox, effort_release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, effort_release)

    # The gateway sent its own word ("high"); the customer asked for high, which the map makes max.
    mapped = await plain_effort(
        hub, conn, box, "p1", RULES | {"customer_effort": "high"}, reasoning_effort="high"
    )

    assert mapped == "max"


async def test_plain_and_sealed_reach_the_engine_with_the_same_level(
    hub: StrictHub, make_real_box: MakeBox, effort_release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, effort_release)

    levels = [
        (
            await plain_effort(
                hub, conn, box, f"p{i}", RULES | {"customer_effort": level}, reasoning_effort="high"
            ),
            await sealed_effort(hub, conn, box, f"s{i}", RULES, reasoning_effort=level),
        )
        for i, level in enumerate(["low", "medium", "high"])
    ]

    assert levels == [("low", "low"), ("high", "high"), ("max", "max")]


async def test_no_level_named_is_served_at_the_releases_default(
    hub: StrictHub, make_real_box: MakeBox, effort_release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, effort_release)

    mapped = await plain_effort(
        hub, conn, box, "p1", RULES | {"customer_effort": None}, reasoning_effort="low"
    )

    assert mapped == "high"  # the default medium, mapped to high; not the gateway's "low"


async def test_a_live_map_change_reaches_plain_requests_with_no_engine_restart(
    hub: StrictHub, make_real_box: MakeBox, effort_release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, effort_release)
    starts = len(box.engine.started)
    rules = RULES | {"customer_effort": "high"}
    before = await plain_effort(hub, conn, box, "p1", rules, reasoning_effort="high")
    manifest = with_settings(
        effort_release, reasoning_effort_map={"low": "low", "medium": "medium", "high": "high"}
    )

    assert await update(conn, hub, update_args(effort_release, manifest)) == (True, "ok")
    after = await plain_effort(hub, conn, box, "p2", rules, reasoning_effort="high")

    assert (before, after) == ("max", "high")
    assert len(box.engine.started) == starts and box.engine.restarts == []


async def test_without_the_key_a_plain_request_keeps_the_gateways_word(
    hub: StrictHub, make_real_box: MakeBox, effort_release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, effort_release)

    kept = await plain_effort(hub, conn, box, "p1", RULES, reasoning_effort="high")

    assert kept == "high"


async def test_a_release_that_sets_no_effort_keeps_the_gateways_word(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, release)

    kept = await plain_effort(
        hub, conn, box, "p1", RULES | {"customer_effort": "high"}, reasoning_effort="medium"
    )

    assert kept == "medium"


@pytest.mark.parametrize("level", ["none", "minimal", "low", "medium", "high", "xhigh", None])
def test_the_customers_level_is_read_from_the_rules(level: str | None) -> None:
    rules = read_rules({"v": 1, "customer_effort": level})

    assert rules is not None and rules.carries_effort and rules.customer_effort == level


def test_rules_without_the_key_carry_no_level() -> None:
    rules = read_rules({"v": 1})

    assert rules is not None and not rules.carries_effort


@pytest.mark.parametrize("bad", ["max", "ultra", "", 3, True, ["high"]])
def test_a_level_off_the_list_is_the_platforms_fault(bad: Any) -> None:
    with pytest.raises(BadRulesError):
        read_rules({"v": 1, "customer_effort": bad})
