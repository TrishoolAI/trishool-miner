"""Field refusals end to end (request_gate_v1.json "field_refusals"): every body the allow-list
refuses, sent once as `request` and once as `e2e_request` to a real box, gets the same `failed`.
With `rules` sent (a platform that words the refusal) it is request_refused naming every failing
field, or the first content part the engine can't take; with none (an older platform) it stays
`invalid_input`, as before the gate. Nothing reaches the engine.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.protocol import signing
from trishool_miner.protocol.e2e import Opener

from .conftest import SERVED, MakeBox, Release, active_box
from .hub import StrictHub

VECTOR = json.loads((Path(__file__).parents[3] / "vectors" / "request_gate_v1.json").read_text())
TRISHOOL = {"client_nonce": "n-1", "cache_salt": "salt-1"}
# A sealed body must name the served model; the vector's "m" stands for it.
SERVED_CASES = [c for c in VECTOR["field_refusals"] if c["body"].get("model") == "m"]
REFUSED = [c for c in SERVED_CASES if "pass" not in c["box"]]
PASSED = [c for c in SERVED_CASES if "pass" in c["box"]]


def served(body: dict[str, Any]) -> dict[str, Any]:
    return body | {"model": SERVED}


def plain(rid: str, body: dict[str, Any], rules: dict[str, Any] | None) -> dict[str, Any]:
    msg: dict[str, Any] = {"request_id": rid, "payload": json.dumps(body | {"trishool": TRISHOOL})}
    return msg | ({"rules": rules} if rules is not None else {})


def sealed(
    conn: Any, rid: str, body: dict[str, Any], rules: dict[str, Any] | None
) -> dict[str, Any]:
    blob, nbytes = Opener(signing.from_text(conn.of("keys")[-1]["e2e_key"])).seal_blob(body)
    headers = {
        "model": SERVED,
        "max_tokens": 131072,
        "body_bytes": nbytes,
        "stream": False,
        "path": "/v1/chat/completions",
    }
    msg = {"request_id": rid, "blob": blob, "headers": headers, "trishool": TRISHOOL}
    return msg | ({"rules": rules} if rules is not None else {})


async def endings(
    hub: StrictHub, conn: Any, cases: list[dict[str, Any]], rules: dict[str, Any] | None
) -> dict[str, dict[str, Any]]:
    """Each case sent plain and sealed: the case's name to both answers, request ids dropped."""
    got: dict[str, dict[str, Any]] = {}
    for index, case in enumerate(cases):
        body = served(case["body"])
        await hub.send(conn, "request", plain(f"p{index}", body, rules))
        await hub.send(conn, "e2e_request", sealed(conn, f"s{index}", body, rules))
        answers = {}
        for kind in ("p", "s"):
            mtype, ending = await hub.wait_ending(conn, f"{kind}{index}")
            answers[kind] = {
                "type": mtype,
                **{k: v for k, v in ending.items() if k == "code" or mtype == "failed"},
            }
            answers[kind].pop("request_id", None)
        got[case["name"]] = answers
    return got


def wanted(box: dict[str, Any]) -> dict[str, Any]:
    if box["rule"] in ("content_part", "image_not_data"):
        box = box | {"param": "messages"}
    return {"type": "failed", "code": "request_refused", **box}


@pytest.mark.frames("request", "e2e_request", "failed")
async def test_plain_and_sealed_name_the_same_fields(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    _box, conn = await active_box(hub, make_real_box, release)

    got = await endings(hub, conn, REFUSED, {"v": 1})

    assert got == {c["name"]: {"p": wanted(c["box"]), "s": wanted(c["box"])} for c in REFUSED}


@pytest.mark.frames("request", "e2e_request", "failed")
async def test_with_no_rules_both_stay_invalid_input(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    _box, conn = await active_box(hub, make_real_box, release)

    got = await endings(hub, conn, REFUSED, None)

    old = {"type": "failed", "code": "invalid_input"}
    assert got == {c["name"]: {"p": old, "s": old} for c in REFUSED}


@pytest.mark.frames("request", "e2e_request", "done")
async def test_what_plain_serves_is_served_sealed_too(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    _box, conn = await active_box(hub, make_real_box, release)

    got = await endings(hub, conn, PASSED, {"v": 1})

    assert got == {c["name"]: {"p": {"type": "done"}, "s": {"type": "done"}} for c in PASSED}


LAST = 100_000  # an entry of this number has six digits; a path in the protocol has five at most
TEXT = {"type": "text", "text": "a"}
HI = {"role": "user", "content": "hi"}
LONG_LISTS = [
    {
        "name": "tools",
        "body": {"messages": [HI], "tools": [{}] * LAST + [1]},
        "box": {"problems": [{"param": "tools"}]},
    },
    {
        "name": "tools, once, beside an entry that has a path",
        "body": {"messages": [HI], "tools": [1] + [{}] * (LAST - 1) + [1, 1]},
        "box": {"problems": [{"param": "tools"}, {"param": "tools[0]"}]},
    },
    {
        "name": "a message's content",
        "body": {"messages": [{"role": "user", "content": [TEXT] * LAST + [1]}]},
        "box": {"problems": [{"param": "messages[0].content"}]},
    },
    {
        "name": "messages, whose own refusal keeps the number sent",
        "body": {"messages": [HI] * LAST + [{"role": "nobody", "content": "hi"}]},
        "box": {"problems": [{"param": "messages", "got": LAST + 1}]},
    },
]


@pytest.mark.frames("request", "e2e_request", "failed")
async def test_an_entry_too_far_for_a_path_is_named_by_its_list(
    hub: StrictHub, make_real_box: MakeBox, release: Release
) -> None:
    """The customer hears what is wrong, not `engine_error` from a refusal the line can't carry."""
    _box, conn = await active_box(hub, make_real_box, release)

    got = await endings(hub, conn, LONG_LISTS, {"v": 1})

    refused = {c["name"]: wanted({"rule": "invalid_param", **c["box"]}) for c in LONG_LISTS}
    assert got == {name: {"p": answer, "s": answer} for name, answer in refused.items()}
