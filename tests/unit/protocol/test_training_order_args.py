"""The `training` order's args (box_protocol_v1.md "Training", training_rev 1) against the shared
`box_state.training.rev1` order frames: the steps the box knows, a gen of 1 or more, no other
field."""

import json
from typing import Any

import pytest
from pydantic import ValidationError

from tests.unit.box_state_overlay import box_state
from trishool_miner.protocol.objects import ARGS
from trishool_miner.protocol.orders import ACTIONS

REV1 = box_state()["training"]["rev1"]


def _orders(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [frame for frame in frames if json.loads(frame["frame"])["type"] == "order"]


def _args(frame: dict[str, Any]) -> dict[str, Any]:
    return json.loads(frame["frame"])["body"]["args"]  # type: ignore[no-any-return]


def test_training_is_an_order_the_box_knows() -> None:
    assert "training" in ACTIONS


@pytest.mark.parametrize("frame", _orders(REV1["valid"]), ids=lambda frame: frame["name"])
def test_the_shared_order_args_parse(frame: dict[str, Any]) -> None:
    args = ARGS["training"].model_validate(_args(frame))

    assert args.model_dump() == _args(frame)


@pytest.mark.parametrize("frame", _orders(REV1["invalid"]), ids=lambda frame: frame["name"])
def test_the_shared_bad_order_args_are_refused(frame: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ARGS["training"].model_validate(_args(frame))
