"""The message list as docs/box_protocol_v1.md writes it, read from the document itself.

The hub in these tests checks every frame against this table, not only against
`protocol/messages.py`: the two are kept by hand, so a field one has and the other lacks shows
up here before it shows up on a live box."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from tests.unit.box_state_overlay import box_state, overlaid

ROOT = Path(__file__).resolve().parents[4]
DOC = ROOT / "docs" / "box_protocol_v1.md"
VECTORS = ROOT / "tests" / "vectors" / "box_protocol_v1.json"

_TYPE_WORDS = {"str": "str", "int": "int", "bool": "bool", "object": "object"}
_ROW = re.compile(r"^\| `(\w+)`†? \| (box|platform|both ways) \| (.*) \|$")
_FIELD = re.compile(r"`(\w+)(\?)?: ([^`]+)`([^`,]*)")
# `attest_result` is one of two shapes, written as prose in its row.
_ATTEST_OK = frozenset({"attestation", "info", "gpu", "keyset_digest", "card"})


@dataclass(frozen=True)
class DocMessage:
    type: str
    sender: str  # "box", "platform" or "both"
    fields: dict[str, str]  # name -> "str" | "int" | "bool" | "object" | "list of str"
    optional: frozenset[str]

    def sent_by(self, who: str) -> bool:
        return self.sender in (who, "both")


@cache
def doc_text() -> str:
    return DOC.read_text()


@cache
def doc_messages() -> dict[str, DocMessage]:
    """Every row of the `## Messages` table."""
    section = doc_text().split("\n## Messages\n", 1)[1].split("\n## ", 1)[0]
    out: dict[str, DocMessage] = {}
    for line in section.splitlines():
        row = _ROW.match(line.strip())
        if row is None:
            continue
        mtype, sender, body = row.groups()
        fields: dict[str, str] = {}
        optional: set[str] = set()
        for name, mark, ftype, note in _FIELD.findall(body):
            fields[name] = ftype.strip()
            if mark == "?" or "optional" in note or "required only when" in note:
                optional.add(name)
        if mtype == "attest_result":  # either the proof or `error` alone
            optional = set(fields)
        out[mtype] = DocMessage(
            mtype, "both" if sender == "both ways" else sender, fields, frozenset(optional)
        )
    # Box state (stage 1): the spec's own section adds optional fields to existing types.
    for mtype, row in box_state()["messages"].items():
        added = {name: _TYPE_WORDS[t] for name, t in row["fields"].items()}
        out[mtype] = DocMessage(
            mtype, out[mtype].sender, added, frozenset(row["optional"]) | out[mtype].optional
        )
    # Training: key_rotated stays an overlay (box_state.training.messages) until the training
    # build; it is checked as if it were a row of the table.
    for mtype, row in box_state().get("training", {}).get("messages", {}).items():
        out[mtype] = DocMessage(
            mtype, row["from"], dict(row["fields"]), frozenset(row.get("optional", []))
        )
    return out


def _bullet_codes(label: str) -> frozenset[str]:
    text = doc_text().split("\n## Codes a box may send\n", 1)[1].split("\n## ", 1)[0]
    item = text.split(f"- `{label}`:", 1)[1].split("\n- ", 1)[0]
    item = item.split("Any other value", 1)[0]
    return frozenset(re.findall(r"`(\w+)`", item))


@cache
def failed_codes() -> frozenset[str]:
    return _bullet_codes("failed.code")


def training_rev1() -> dict[str, Any]:
    """The training layer (box_state.training.rev1): laid over the spec like box_state."""
    return box_state().get("training", {}).get("rev1", {})


@cache
def order_result_codes() -> frozenset[str]:
    return (
        _bullet_codes("order_result.code")
        | set(box_state()["order_result_codes_added"])
        | set(training_rev1().get("order_result_codes", []))
    )


@cache
def status_states() -> frozenset[str]:
    text = doc_text().split("`status.state` is one of", 1)[1].split(":", 1)[0]
    found = frozenset(re.findall(r"`(\w+)`", text))
    return found | ({training_rev1()["status_state"]} if training_rev1() else set())


@cache
def order_actions() -> frozenset[str]:
    found = re.search(r"`action` is one of ([^.]*)\.", doc_text())
    assert found is not None, "the spec no longer lists the order actions"
    listed = frozenset(re.findall(r"`(\w+)`", found.group(1)))
    return listed | set(box_state()["order_args"]) | set(training_rev1().get("order_args", {}))


@cache
def vectors() -> dict[str, Any]:
    return overlaid(json.loads(VECTORS.read_text()))


def _has_type(value: Any, ftype: str) -> bool:
    if ftype == "str":
        return isinstance(value, str)
    if ftype == "int":
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0
    if ftype == "bool":
        return isinstance(value, bool)
    if ftype == "object":
        return isinstance(value, dict)
    if ftype == "list of str":
        return isinstance(value, list) and all(isinstance(x, str) for x in value)
    raise AssertionError(f"type {ftype!r} in the spec table is not one the harness knows")


def doc_violations(mtype: str, body: Any, sender: str, *, legacy: bool = False) -> list[str]:
    """What is wrong with this body by the spec's own table (empty when nothing is).

    `legacy` also takes an `attest_result` without `card` (boxes from before it; the oldest
    shared vector). A box built now is always held to the full row."""
    spec = doc_messages().get(mtype)
    if spec is None:
        return [f"{mtype}: not a message in the spec"]
    if not spec.sent_by(sender):
        return [f"{mtype}: the spec does not let the {sender} send it"]
    if not isinstance(body, dict):
        return [f"{mtype}: body is not an object"]
    problems: list[str] = []
    keys = set(body)
    required = set(spec.fields) - spec.optional
    if missing := required - keys:
        problems.append(f"{mtype}: missing {sorted(missing)}")
    if extra := keys - set(spec.fields):
        problems.append(f"{mtype}: fields the spec does not list {sorted(extra)}")
    for name in keys & set(spec.fields):
        if not _has_type(body[name], spec.fields[name]):
            problems.append(f"{mtype}.{name}: not a {spec.fields[name]}")
    # An operator-attested box adds `operator_attested` to the proof (9 Dec).
    shapes = [{"error"}, set(_ATTEST_OK), set(_ATTEST_OK) | {"operator_attested"}]
    shapes += [set(_ATTEST_OK - {"card"})] if legacy else []
    # Either shape may carry the echoed `nonce` (8 Dec).
    if mtype == "attest_result" and keys - {"nonce"} not in shapes:
        problems.append(f"attest_result: neither the proof nor `error` alone: {sorted(keys)}")
    if problems or sender != "box":
        return problems
    if mtype == "failed" and body["code"] not in failed_codes():
        problems.append(f"failed.code {body['code']!r} is not a code the spec lets a box send")
    if mtype == "order_result" and body["code"] not in order_result_codes():
        problems.append(f"order_result.code {body['code']!r} is not in the spec")
    if mtype == "status" and body["state"] not in status_states():
        problems.append(f"status.state {body['state']!r} is not in the spec")
    return problems
