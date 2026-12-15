"""The `launcher_order` order (box_protocol_v1.md "Launcher order relay") against the shared
`box_state.launcher_order` vectors: its one arg, and the admin-signed orders it carries, which the
launcher itself accepts, and refuses once a byte is changed."""

import json
from typing import Any

import pytest
from pydantic import ValidationError

from tests.unit.box_state_overlay import box_state
from trishool_miner.launcher.orders import OrderError, check_order
from trishool_miner.protocol.objects import ARGS
from trishool_miner.protocol.orders import ACTIONS

RELAY = box_state()["launcher_order"]
NOW_MS = 1_800_000_000_000


def _args(frame: dict[str, Any]) -> dict[str, Any]:
    return json.loads(frame["frame"])["body"]["args"]  # type: ignore[no-any-return]


def _check(text: str) -> dict[str, Any]:
    return check_order(
        json.loads(text),
        (RELAY["admin_public_key"],),
        RELAY["launcher_id"],
        last_seq=0,
        now_ms=NOW_MS,
    )


def test_launcher_order_is_an_order_the_box_knows() -> None:
    assert "launcher_order" in ACTIONS


@pytest.mark.parametrize("frame", RELAY["valid"], ids=lambda frame: frame["name"])
def test_the_shared_relay_args_parse(frame: dict[str, Any]) -> None:
    args = ARGS["launcher_order"].model_validate(_args(frame))

    assert args.model_dump() == _args(frame)


@pytest.mark.parametrize("frame", RELAY["invalid"], ids=lambda frame: frame["name"])
def test_the_shared_bad_relay_args_are_refused(frame: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ARGS["launcher_order"].model_validate(_args(frame))


@pytest.mark.parametrize("kind", ["training_open", "training_close"])
def test_the_carried_orders_are_ones_the_launcher_obeys(kind: str) -> None:
    assert _check(RELAY["signed_orders"][kind])["kind"] == kind


def test_a_carried_order_with_one_field_changed_is_refused_by_the_launcher() -> None:
    altered = RELAY["signed_orders"]["training_open"].replace('"seq": 7', '"seq": 70')

    with pytest.raises(OrderError) as refused:
        _check(altered)

    assert refused.value.code == "bad_signature"
