"""The shared vectors as this box reads them from stage 1: the main lists with the `box_state`
object laid over them (its message fields added to `messages`, its frames appended to `valid`
and `invalid`). The file itself stays byte for byte the platform's copy."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

VECTORS_FILE = Path(__file__).resolve().parents[1] / "vectors" / "box_protocol_v1.json"


def raw_vectors() -> dict[str, Any]:
    return json.loads(VECTORS_FILE.read_text())


def overlaid(vectors: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(vectors)
    box_state = out.get("box_state", {})
    for name, row in box_state.get("messages", {}).items():
        out["messages"][name] = {**row, "optional": sorted(row["optional"])}
    for kind in ("valid", "invalid"):
        out[kind] = [*out[kind], *box_state.get(kind, [])]
    # Training (training_rev 1): key_rotated joins the table with the training build; its frames
    # and the rev1 frames join the lists. Of `training.invalid` only the shape refusals: the old
    # box key's signature is the platform's check (tests/unit/protocol/test_training.py), the
    # envelope signature the line's.
    training = box_state.get("training", {})
    rev1 = training.get("rev1", {})
    for name, row in training.get("messages", {}).items():
        out["messages"][name] = {**row, "optional": sorted(row["optional"])}
    out["valid"] = [*out["valid"], *training.get("valid", []), *rev1.get("valid", [])]
    shape_refusals = [v for v in training.get("invalid", []) if v["code"] == "bad_field"]
    out["invalid"] = [*out["invalid"], *shape_refusals, *rev1.get("invalid", [])]
    return out


def bad_order_args() -> list[dict[str, Any]]:
    """Box-state order frames whose args break their shape. The hub drops them (bad_field); the
    box, which checks args by each order's strict shape, answers them `refused`."""
    rev1 = box_state().get("training", {}).get("rev1", {})
    frames = [*box_state()["invalid"], *rev1.get("invalid", [])]
    return [v for v in frames if json.loads(v["frame"])["type"] == "order"]


def box_state() -> dict[str, Any]:
    return raw_vectors()["box_state"]


def status_steps() -> dict[str, str | None]:
    """{new status step: its heartbeat word}. Rows that name a group rather than one step
    (a name with a space, e.g. "engine_starting (side paths)") are left out."""
    return {
        row["step"]: row["heartbeat"]
        for row in box_state()["steps"]["new"]
        if " " not in row["step"]
    }


def added_words() -> set[str]:
    return set(box_state()["steps"].get("heartbeat_words_added", []))


def retired_words() -> set[str]:
    return set(box_state()["steps"].get("heartbeat_words_retired", []))


def renamed_steps() -> set[str]:
    return {row["rename_of"] for row in box_state()["steps"]["new"] if "rename_of" in row}
