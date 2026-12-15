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
    return out


def bad_order_args() -> list[dict[str, Any]]:
    """Box-state order frames whose args break their shape. The hub drops them (bad_field); the
    box, which checks args by each order's strict shape, answers them `refused`."""
    return [v for v in box_state()["invalid"] if json.loads(v["frame"])["type"] == "order"]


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
