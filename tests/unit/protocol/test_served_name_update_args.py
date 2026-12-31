"""The `served_name_update` order and `hello.declared.served_name_update` (box_protocol_v1.md
"Served name update") against the shared `box_state` frames: strict args, at most 4 aliases,
`aliases_until` a whole number of unix ms, also on `load_model`."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from tests.unit.box_state_overlay import box_state
from trishool_miner.protocol import messages
from trishool_miner.protocol.errors import ProtocolError
from trishool_miner.protocol.objects import ARGS, Declared, LoadModelArgs, ServedNameUpdateArgs
from trishool_miner.protocol.orders import ACTIONS

from .test_load_model_disk import MANIFEST
from .test_load_model_disk import args as load_args


def _frames(kind: str) -> list[dict[str, Any]]:
    return [f for f in box_state()[kind] if f["name"].startswith("bs_order_served_name_update")]


def _args(frame: dict[str, Any]) -> dict[str, Any]:
    return json.loads(frame["frame"])["body"]["args"]  # type: ignore[no-any-return]


def update(**extra: Any) -> dict[str, Any]:
    return {"model_release_id": "rel-2", "manifest": MANIFEST, "manifest_sig": "c2ln", **extra}


def test_served_name_update_is_an_order_the_box_knows() -> None:
    assert "served_name_update" in ACTIONS and ARGS["served_name_update"] is ServedNameUpdateArgs


def test_the_vectors_describe_every_arg() -> None:
    described = {name.rstrip("?") for name in box_state()["order_args"]["served_name_update"]}

    assert described == set(ServedNameUpdateArgs.model_fields)


@pytest.mark.parametrize("frame", _frames("valid"), ids=lambda frame: frame["name"])
def test_the_shared_order_args_parse(frame: dict[str, Any]) -> None:
    parsed = ServedNameUpdateArgs.model_validate(_args(frame))

    assert parsed.model_dump(mode="json", exclude_unset=True) == _args(frame)


@pytest.mark.parametrize("frame", _frames("invalid"), ids=lambda frame: frame["name"])
def test_the_shared_bad_order_args_are_refused(frame: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ServedNameUpdateArgs.model_validate(_args(frame))


def test_an_update_without_aliases_has_none_and_no_end() -> None:
    parsed = ServedNameUpdateArgs.model_validate(update())

    assert parsed.served_aliases == [] and parsed.aliases_until is None


@pytest.mark.parametrize(
    "extra",
    [
        {"aliases_until": -1},
        {"aliases_until": "1800000000000"},
        {"aliases_until": True},
        {"served_aliases": ["a", "b", "c", "d", "e"]},
        {"served_aliases": ["bad name"]},
        {"nonce": "n"},
    ],
)
def test_bad_update_args_are_refused(extra: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ServedNameUpdateArgs.model_validate(update(**extra))


def test_load_model_takes_aliases_until() -> None:
    assert LoadModelArgs.model_validate(load_args()).aliases_until is None
    assert LoadModelArgs.model_validate(load_args(aliases_until=5)).aliases_until == 5
    with pytest.raises(ValidationError):
        LoadModelArgs.model_validate(load_args(aliases_until=-5))


def test_the_vectors_describe_load_models_aliases_until() -> None:
    assert "aliases_until?" in box_state()["order_args"]["load_model"]
    assert "served_name_update?" in box_state()["declared_added"]


def test_declared_served_name_update_is_sent_only_when_set() -> None:
    base = Declared.model_validate(
        {
            "max_in_flight": 1,
            "kex_key": "k",
            "e2e_key": "A" * 1579,
            "receipt_key": "A" * 43,
            "hardware": [],
            "agent_version": "v",
        }
    )

    assert "served_name_update" not in base.model_dump(mode="json")
    assert (
        base.model_copy(update={"served_name_update": 1}).model_dump(mode="json")[
            "served_name_update"
        ]
        == 1
    )


@pytest.mark.parametrize("value", ["1", 1.5, None])
def test_a_declared_served_name_update_that_is_not_a_whole_number_is_refused(value: Any) -> None:
    with pytest.raises(ProtocolError):
        messages._check_declared_box_state({"served_name_update": value})
