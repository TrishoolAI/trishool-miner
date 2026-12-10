"""The harness against the spec: every message type and order action in
docs/box_protocol_v1.md has an end-to-end case, the hub's checks agree with the shared test
vectors, and the spec's message table agrees with `protocol/messages.py`."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Any, ClassVar

import pytest

from tests.unit.box_state_overlay import bad_order_args
from trishool_miner.protocol import messages, orders, signing
from trishool_miner.protocol.errors import ProtocolError

from . import __name__ as package
from .hub import _answer_rules
from .spec import doc_messages, doc_violations, order_actions, vectors

_CODE_TYPE = {
    "str": "str",
    "int": "int",
    "bool": "bool",
    "object": "object",
    "str_list": "list of str",
}


def _code_fields(mtype: str) -> dict[str, str]:
    return {name: _CODE_TYPE[t] for name, t in messages.MESSAGES[mtype].fields.items()}


def table_gaps() -> dict[str, set[str]]:
    """Hub -> box types whose spec row is narrower than what the box accepts: the fields the
    code takes as optional that the row lists as required or does not list. Derived from the
    files each run, so it follows the spec as it changes (empty for a type once they agree)."""
    gaps: dict[str, set[str]] = {}
    for mtype, doc in doc_messages().items():
        code = messages.MESSAGES[mtype]
        if doc.sender != "platform":
            continue
        loose = (set(code.optional) - set(doc.optional)) | (set(code.fields) - set(doc.fields))
        if loose:
            gaps[mtype] = loose
    return gaps


def _declared() -> tuple[set[str], set[str]]:
    """Every type / action named by a `frames` / `orders` mark in this package's tests."""
    frames: set[str] = set()
    actions: set[str] = set()
    pkg = importlib.import_module(package)
    for info in pkgutil.iter_modules(pkg.__path__):
        if not info.name.startswith("test_"):
            continue
        module = importlib.import_module(f"{package}.{info.name}")
        for _, fn in inspect.getmembers(module, inspect.isfunction):
            for mark in getattr(fn, "pytestmark", []):
                if mark.name == "frames":
                    frames.update(mark.args)
                elif mark.name == "orders":
                    actions.update(mark.args)
    return frames, actions


@pytest.mark.xfail(
    strict=True, reason="waits on bsr-platform: rev 13 spec text lists training and key_rotated"
)
def test_every_spec_message_and_order_has_an_end_to_end_case() -> None:
    frames, actions = _declared()
    assert not set(doc_messages()) - frames, "spec message types with no harness case"
    assert not frames - set(doc_messages()), "harness marks a type the spec does not have"
    assert order_actions() == orders.ACTIONS
    assert not order_actions() - actions, "order actions with no harness case"


@pytest.mark.xfail(
    strict=True, reason="waits on bsr-platform: rev 13 spec text lists training and key_rotated"
)
def test_box_messages_in_the_spec_table_match_the_code() -> None:
    """The class of Bug A: a field one side allows and the other refuses. What the box sends
    must match the spec row exactly; what it receives may be more lenient than the row (an
    optional field the row omits or calls required), never stricter."""
    assert set(doc_messages()) == set(messages.MESSAGES)
    for mtype, doc in doc_messages().items():
        code = messages.MESSAGES[mtype]
        fields = _code_fields(mtype)
        assert code.sender == doc.sender, mtype
        if doc.sender == "platform":
            assert set(doc.fields) <= set(fields), mtype
            assert set(fields) - set(doc.fields) <= code.optional, mtype
            assert all(fields[n] == t for n, t in doc.fields.items()), mtype
            continue
        assert fields == doc.fields, mtype
        assert set(code.optional) == set(doc.optional) or mtype == "attest_result", mtype


def test_the_vectors_message_table_matches_the_spec() -> None:
    """Once the shared vectors carry the table as data (`messages`), it equals the spec's."""
    table = vectors().get("messages")
    if table is None:
        pytest.skip("these vectors have no `messages` table yet")
    assert set(table) == set(doc_messages())
    for mtype, row in table.items():
        doc = doc_messages()[mtype]
        assert row["from"] == doc.sender, mtype
        assert {n: _CODE_TYPE[t] for n, t in row["fields"].items()} == doc.fields, mtype
        if mtype not in table_gaps() and mtype != "attest_result":
            assert set(row["optional"]) == set(doc.optional), mtype


def _check(entry: dict[str, Any]) -> messages.Envelope:
    """What the hub does with a frame: parse, then verify with the key the vector names."""
    env = messages.parse(entry["frame"], sender=entry["sender"])
    signing.verify(vectors()["public_keys"][entry["signed_by"]], env.raw)
    return env


@pytest.mark.parametrize("entry", vectors()["valid"], ids=lambda e: e["name"])
def test_the_hub_accepts_every_valid_vector(entry: dict[str, Any]) -> None:
    env = _check(entry)
    # The spec's own table agrees with the shared vectors (codes and states only for the box).
    if entry["sender"] == "platform" and env.type in table_gaps():
        return  # the code takes more than the row says (see table_gaps); parse passed above
    assert doc_violations(env.type, env.body, entry["sender"], legacy=True) == []


@pytest.mark.parametrize(
    "entry",
    [e for e in vectors()["invalid"] if e not in bad_order_args()],
    ids=lambda e: e["name"],
)
def test_the_hub_refuses_every_invalid_vector(entry: dict[str, Any]) -> None:
    with pytest.raises(ProtocolError) as refused:
        _check(entry)
    assert refused.value.code == entry["code"]


def test_the_hub_flags_what_a_box_must_never_send() -> None:
    receipt: dict[str, Any] = {"v": 2}
    assert doc_violations("done", {"request_id": "r", "receipt": receipt, "x": {}}, "box")
    assert doc_violations("done", {"request_id": "r"}, "box")
    assert doc_violations("ssh_open", {"session_id": "s"}, "box")
    assert doc_violations("failed", {"request_id": "r", "code": "box_error"}, "box")
    assert doc_violations(
        "status", {"state": "busy", "step": "", "error_code": "", "detail": {}}, "box"
    )
    assert doc_violations("attest_result", {"error": "x", "card": "c"}, "box")
    assert (
        doc_violations("done", {"request_id": "r", "receipt": receipt, "aci_receipt": {}}, "box")
        == []
    )

    class Conn:
        received: ClassVar = [
            ("chunk", {"request_id": "r", "index": 0, "data": ""}),
            ("chunk", {"request_id": "r", "index": 2, "data": ""}),
            ("done", {"request_id": "r", "receipt": receipt}),
            ("failed", {"request_id": "r", "code": "cancelled"}),
        ]

    assert _answer_rules(Conn()) == [  # type: ignore[arg-type]
        "chunk 2 for r, expected 1",
        "failed for r after its done/failed",
    ]
