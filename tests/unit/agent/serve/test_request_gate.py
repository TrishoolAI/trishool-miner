"""The request gate in the serve path: every case of tests/vectors/request_gate_v1.json sent
once plain and once sealed through RequestServer.handle gives the same result, a `failed`
request_refused with the same fields and nothing reaching the engine, or the same engine body.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.interfaces import ChatRequest
from trishool_miner.agent.serve import gate
from trishool_miner.agent.serve.gate import OUTPUT_FIELDS
from trishool_miner.agent.serve.policy import parse_request
from trishool_miner.agent.serve.sealed import accept_e2e
from trishool_miner.protocol import signing
from trishool_miner.protocol.e2e import Opener, open_request

from .conftest import Engine, Rig, Sink
from .test_allow_list import BASE, GOOD, TRISHOOL

VECTOR = json.loads((Path(__file__).parents[3] / "vectors" / "request_gate_v1.json").read_text())
CASES = VECTOR["cases"]
# The vector's always-thinking cases are judged by the rules' can_disable_thinking alone: the
# release here leaves effort to the gateway, so box_effort adds nothing of its own.
SETTINGS = {"served_model_name": "served-m"}


def plain(r: Rig, body: dict[str, Any]) -> ChatRequest:
    return parse_request("r1", json.dumps(BASE | body | {"trishool": TRISHOOL}))


def sealed(r: Rig, body: dict[str, Any]) -> ChatRequest:
    opener = Opener(signing.from_text(r.keys.e2e_key))
    blob, nbytes = opener.seal_blob(BASE | {"model": "served-m"} | body)
    # The proxy's header names the largest limit the body asks for, never less (sealed.py).
    asked = [body.get(name, 0) for name in OUTPUT_FIELDS]
    headers = {
        "model": "served-m",
        "max_tokens": max(131072, *asked),
        "body_bytes": nbytes,
        "stream": False,
        "path": "/v1/chat/completions",
    }
    return accept_e2e("r1", open_request(r.keys, blob, 0), headers, TRISHOOL, "served-m")


async def outcome(rig: Any, case: dict[str, Any], build: Any) -> dict[str, Any]:
    r: Rig = rig(Engine(parts=GOOD), settings=SETTINGS)
    req = build(r, case["body"])
    req.rules = gate.read_rules(case["rules"])
    sink = Sink()
    await r.server.handle(req, sink)
    failed = sink.of("failed")
    if failed:
        assert r.engine.seen == []
        return {"failed": failed}
    # Only the limits the customer named: an unnamed one is the gateway's own default (plain) or
    # the header's (sealed), set before the gate.
    named = [name for name in OUTPUT_FIELDS if name in case["body"]]
    return {"engine": {name: r.engine.seen[0].get(name) for name in named}}


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
async def test_plain_and_sealed_get_the_same_result(rig: Any, case: dict[str, Any]) -> None:
    from_sealed = await outcome(rig, case, sealed)
    from_plain = await outcome(rig, case, plain)

    assert from_sealed == from_plain


REFUSED = [c for c in CASES if "refuse" in c["box"]]


@pytest.mark.parametrize("case", REFUSED, ids=[c["name"] for c in REFUSED])
async def test_a_refusal_is_failed_request_refused(rig: Any, case: dict[str, Any]) -> None:
    got = await outcome(rig, case, sealed)

    assert got == {
        "failed": [{"request_id": "r1", "code": "request_refused", **case["box"]["refuse"]}]
    }


REWRITTEN = [c for c in CASES if "rewrite" in c["box"]]


@pytest.mark.parametrize("case", REWRITTEN, ids=[c["name"] for c in REWRITTEN])
async def test_a_lowered_limit_reaches_the_engine(rig: Any, case: dict[str, Any]) -> None:
    got = await outcome(rig, case, sealed)

    for name, value in case["box"]["rewrite"].items():
        assert got["engine"][name] == value


async def test_a_sealed_max_tokens_past_the_cap_is_lowered_with_no_rules(rig: Any) -> None:
    case = {"rules": None, "body": {"max_tokens": 200_000}}

    got = await outcome(rig, case, sealed)

    assert got["engine"]["max_tokens"] == 131072


EFFORTS = VECTOR["sealed_efforts"]


async def sealed_effort(rig: Any, case: dict[str, Any], rules: dict[str, Any] | None) -> Any:
    r: Rig = rig(Engine(parts=GOOD), settings=SETTINGS | case["settings"])
    req = sealed(r, case["body"] | {"model": "served-m"})
    req.rules = gate.read_rules(rules)
    sink = Sink()
    await r.server.handle(req, sink)
    if sink.of("failed"):
        assert r.engine.seen == []
        return {
            "refuse": {
                k: v for k, v in sink.of("failed")[0].items() if k not in ("request_id", "code")
            }
        }
    return {"engine": r.engine.seen[0].get("reasoning_effort")}


@pytest.mark.parametrize("case", EFFORTS, ids=[c["name"] for c in EFFORTS])
async def test_a_sealed_level_is_served_as_plain_serves_it(rig: Any, case: dict[str, Any]) -> None:
    assert await sealed_effort(rig, case, {"v": 1}) == case["box"]


OLD_REFUSED = [c for c in EFFORTS if "refuse" in c["box"] or c["box"]["engine"] is None]


@pytest.mark.parametrize("case", OLD_REFUSED, ids=[c["name"] for c in OLD_REFUSED])
async def test_with_no_rules_a_sealed_level_is_refused_as_before(
    rig: Any, case: dict[str, Any]
) -> None:
    r: Rig = rig(Engine(parts=GOOD), settings=SETTINGS | case["settings"])
    req = sealed(r, case["body"] | {"model": "served-m"})
    sink = Sink()

    await r.server.handle(req, sink)

    assert sink.of("failed") == [{"request_id": "r1", "code": "invalid_input"}]


ENGINE_LIMIT = VECTOR["engine_image_limit"]


@pytest.mark.parametrize("case", ENGINE_LIMIT, ids=[c["name"] for c in ENGINE_LIMIT])
async def test_the_engines_image_limit_is_refused_in_the_gates_words(
    rig: Any, case: dict[str, Any]
) -> None:
    async def run(build: Any) -> Any:
        r: Rig = rig(Engine(parts=GOOD), settings=SETTINGS | case["settings"])
        req = build(r, case["body"])
        req.rules = gate.read_rules(case["rules"])
        sink = Sink()
        await r.server.handle(req, sink)
        failed = sink.of("failed")
        if failed:
            assert r.engine.seen == []
            return {
                "refuse": {k: v for k, v in failed[0].items() if k not in ("request_id", "code")}
            }
        return {"pass": {}}

    from_sealed = await run(sealed)
    from_plain = await run(plain)

    assert from_sealed == from_plain == case["box"]
