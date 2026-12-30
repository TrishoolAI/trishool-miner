"""Served name update end to end: a renamed model's new public name reaches a serving box with
no engine restart (box_protocol_v1.md "Served name update"). The engine is still asked under
its own name; sealed bodies, answer frames, receipts, the card and the settings digest follow
the public name."""

from __future__ import annotations

import copy
import json
import time
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from trishool_miner.agent.engine.features import settings_digest
from trishool_miner.agent.runtime import RECHECK_SWITCH_MS
from trishool_miner.agent.weights import manifest_hash, sign_manifest

from ..serve.conftest import ROLE, delta, finish, sse, usage
from ..weights.conftest import RID
from .conftest import LLM, SERVED, MakeBox, Release, active_box
from .hub import StrictHub
from .test_wire_requests import RECEIPT_ID, renamed, request, sealed

NEW = "model-new"
OLD = "model-old"
# Engine events that name the model, as vLLM's do.
NAMED = [
    *sse(
        {**ROLE, "model": SERVED},
        {**delta("Hel"), "model": SERVED},
        {**delta("lo"), "model": SERVED},
        {**finish("stop"), "model": SERVED},
        {**usage(), "model": SERVED},
    )
]


def renamed_manifest(release: Release, name: str = NEW, **settings: Any) -> dict[str, Any]:
    manifest = copy.deepcopy(release.manifest)
    manifest["engine_settings"] = {**manifest["engine_settings"], "served_model_name": name}
    manifest["engine_settings"].update(settings)
    return manifest


def update_args(
    release: Release, manifest: dict[str, Any] | None = None, key: Any = None, **extra: Any
) -> dict[str, Any]:
    manifest = manifest or renamed_manifest(release)
    return {
        "model_release_id": RID,
        "manifest": manifest,
        "manifest_sig": sign_manifest(manifest, key or release.hub.control_key),
        **extra,
    }


async def update(conn: Any, hub: StrictHub, args: dict[str, Any]) -> tuple[bool, str]:
    result = await hub.order_wait(conn, "served_name_update", args)
    return result["ok"], result["code"]


def card_subject(box: Any) -> dict[str, Any]:
    return json.loads(box.runtime.attestor.card())["subject"]


def now_ms() -> int:
    return time.time_ns() // 1_000_000


@pytest.mark.frames("hello", "order", "order_result", "keys", "e2e_request", "done", "failed")
@pytest.mark.orders("served_name_update")
async def test_a_rename_reaches_a_serving_box_with_no_engine_restart(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, release)
    assert conn.hello["declared"]["served_name_update"] == 1
    starts, keys_before = len(box.engine.started), len(conn.of("keys"))

    args = update_args(release, served_aliases=[OLD, SERVED], aliases_until=now_ms() + 3_600_000)
    assert await update(conn, hub, args) == (True, "ok")
    await hub.wait_for(lambda: len(conn.of("keys")) > keys_before)

    assert len(box.engine.started) == starts and box.engine.restarts == []
    assert box.runtime.state == "active"
    for rid, name in (("r-new", NEW), ("r-old", OLD), ("r-engine", SERVED), ("r-x", "other")):
        await hub.send(conn, "e2e_request", renamed(conn, rid, name))
    assert (await hub.wait_ending(conn, "r-new"))[0] == "done"
    assert (await hub.wait_ending(conn, "r-old"))[0] == "done"
    assert (await hub.wait_ending(conn, "r-engine"))[0] == "done"
    assert (await hub.wait_ending(conn, "r-x"))[1]["code"] == "e2e_model_mismatch"
    assert {seen["model"] for seen in box.llm.seen} == {SERVED}  # the engine keeps its name
    assert await update(conn, hub, args) == (True, "ok")  # the same order again


@pytest.mark.frames("e2e_request", "failed")
async def test_aliases_end_at_aliases_until_and_are_replaced_by_the_next_update(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    _box, conn = await active_box(hub, make_real_box, release)

    ended = update_args(release, served_aliases=[OLD], aliases_until=now_ms() - 1)
    assert await update(conn, hub, ended) == (True, "ok")
    await hub.send(conn, "e2e_request", renamed(conn, "r-ended", OLD))
    await hub.send(conn, "e2e_request", renamed(conn, "r-engine", SERVED))
    assert (await hub.wait_ending(conn, "r-ended"))[1]["code"] == "e2e_model_mismatch"
    assert (await hub.wait_ending(conn, "r-engine"))[1]["code"] == "e2e_model_mismatch"

    assert await update(conn, hub, update_args(release, served_aliases=[OLD])) == (True, "ok")
    await hub.send(conn, "e2e_request", renamed(conn, "r-open", OLD))
    assert (await hub.wait_ending(conn, "r-open"))[0] == "done"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.frames("request", "e2e_request", "chunk", "done")
async def test_answers_and_receipts_name_the_public_name(
    hub: StrictHub, make_real_box: MakeBox, release: Release, stream: bool
) -> None:
    box, conn = await active_box(hub, make_real_box, release, llm=LLM(parts=list(NAMED)))
    assert await update(conn, hub, update_args(release)) == (True, "ok")
    await hub.wait_for(lambda: len(conn.of("keys")) >= 2)

    await hub.send(conn, "request", request("r-plain", aci=False))
    opener, msg = sealed(conn, "r-sealed", stream=stream, receipt={"receipt_id": RECEIPT_ID})
    body = {"model": NEW, "messages": [{"role": "user", "content": "hi"}], "stream": stream}
    msg["blob"], msg["headers"]["body_bytes"] = opener.seal_blob(body)
    msg["headers"]["model"] = NEW
    await hub.send(conn, "e2e_request", msg)
    _, plain_done = await hub.wait_ending(conn, "r-plain")
    _, sealed_done = await hub.wait_ending(conn, "r-sealed")

    assert {event["model"] for event in hub.events(conn, "r-plain")} == {NEW}
    assert plain_done["receipt"]["model"] == NEW and sealed_done["receipt"]["model"] == NEW
    if not stream:
        [piece] = [json.loads(b["data"]) for t, b in hub.answer(conn, "r-sealed") if t == "chunk"]
        assert opener.open_answer(piece)["model"] == NEW
    assert {seen["model"] for seen in box.llm.seen} == {SERVED}


@pytest.mark.frames("request", "done", "evidence")
@pytest.mark.orders("recheck")
async def test_the_card_and_digest_move_at_once_and_receipts_after_the_next_check(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, release)
    old_hash = manifest_hash(release.manifest)
    manifest = renamed_manifest(release)

    assert await update(conn, hub, update_args(release, manifest)) == (True, "ok")

    new_hash = manifest_hash(manifest)
    assert card_subject(box)["manifest_hash"] == new_hash
    assert box.runtime.current_settings_digest() == settings_digest(manifest["engine_settings"])
    assert box.runtime.receipt_context().weights_manifest_hash == old_hash  # type: ignore[union-attr]
    ch = hub.issue(conn)
    assert (await hub.order_wait(conn, "recheck", {"nonce": ch.nonce}))["ok"] is True
    assert conn.of("evidence")[-1]["evidence"]["weight_hashes"]["manifest_hash"] == new_hash
    assert box.runtime.receipt_context().weights_manifest_hash == old_hash  # type: ignore[union-attr]
    real_clock = box.runtime._clock_ms
    box.runtime._clock_ms = lambda: real_clock() + RECHECK_SWITCH_MS
    assert box.runtime.receipt_context().weights_manifest_hash == new_hash  # type: ignore[union-attr]
    await hub.send(conn, "request", request("r1", aci=False))
    _, done = await hub.wait_ending(conn, "r1")
    assert done["receipt"]["weights_manifest_hash"] == "sha256:" + new_hash


@pytest.mark.frames("order_result")
async def test_refusals_change_nothing(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, release)
    card = box.runtime.attestor.card()

    stranger = Ed25519PrivateKey.generate()
    assert await update(conn, hub, update_args(release, key=stranger)) == (False, "refused")
    other = {**update_args(release), "model_release_id": "rel-other"}
    assert await update(conn, hub, other) == (False, "refused")
    changed = renamed_manifest(release, toploc_layer=32)
    assert await update(conn, hub, update_args(release, changed)) == (
        False,
        "name_update_mismatch",
    )
    extra = {**update_args(release), "nonce": "bm9uY2U"}
    assert await update(conn, hub, extra) == (False, "refused")  # strict args

    assert box.runtime.attestor.card() == card and box.runtime._public_name is None
    await hub.send(conn, "e2e_request", renamed(conn, "r-new", NEW))
    assert (await hub.wait_ending(conn, "r-new"))[1]["code"] == "e2e_model_mismatch"


@pytest.mark.frames("order_result")
async def test_a_box_not_serving_the_release_answers_not_serving(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    make_real_box(hub)
    conn = await hub.wait_admitted()

    assert await update(conn, hub, update_args(release)) == (False, "not_serving")


@pytest.mark.orders("load_model")
async def test_a_load_that_only_renames_takes_the_name_layer(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, release)
    starts = len(box.engine.started)
    manifest = renamed_manifest(release)
    args = {
        **release.load_args(conn),
        "manifest": manifest,
        "manifest_sig": sign_manifest(manifest, hub.control_key),
        "served_aliases": [OLD],
    }

    result = await hub.order_wait(conn, "load_model", args)

    assert (result["ok"], result["code"]) == (True, "ok")
    assert len(box.engine.started) == starts and box.engine.restarts == []
    assert "switching_model" not in [s["step"] for s in conn.of("status")]
    assert card_subject(box)["manifest_hash"] == manifest_hash(manifest)
    await hub.send(conn, "e2e_request", renamed(conn, "r-new", NEW))
    assert (await hub.wait_ending(conn, "r-new"))[0] == "done"
    again = {**args, **release.load_args(conn), "manifest": manifest}
    again["manifest_sig"] = args["manifest_sig"]
    assert (await hub.order_wait(conn, "load_model", again))["code"] == "ok"
    assert len(box.engine.started) == starts  # the renamed manifest is what it serves now


@pytest.mark.orders("load_model")
async def test_a_load_with_other_new_settings_still_restarts_and_ends_the_layer(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    box, conn = await active_box(hub, make_real_box, release)
    assert await update(conn, hub, update_args(release)) == (True, "ok")
    starts = len(box.engine.started)
    manifest = renamed_manifest(release, toploc_layer=32)
    args = {
        **release.load_args(conn),
        "manifest": manifest,
        "manifest_sig": sign_manifest(manifest, hub.control_key),
    }

    assert (await hub.order_wait(conn, "load_model", args))["code"] == "ok"

    assert len(box.engine.started) == starts + 1
    assert box.runtime._public_name is None and box.server.public_name is None
    assert box.runtime.current_settings_digest() == settings_digest(manifest["engine_settings"])


@pytest.mark.frames("order_result")
async def test_an_admission_change_is_taken_live_by_the_name_update(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    """30 Dec: the hub sends an approved release's admission change as served_name_update; the
    box switches the manifest it reads (the admission table follows), with no engine restart
    and no drain."""
    box, conn = await active_box(hub, make_real_box, release)
    starts = len(box.engine.started)
    manifest = copy.deepcopy(release.manifest)
    manifest["engine_settings"] = {
        **manifest["engine_settings"],
        "admission": {"engine_queue": {"mode": "enforce", "limit": 2}},
    }

    assert await update(conn, hub, update_args(release, manifest)) == (True, "ok")

    assert len(box.engine.started) == starts and box.engine.restarts == []
    assert "switching_model" not in [s["step"] for s in conn.of("status")]
    assert box.runtime.current_settings_digest() == settings_digest(manifest["engine_settings"])
    current = box.server.admission.current()
    assert (current.mode("engine_queue"), current.engine_queue_limit) == ("enforce", 2)
