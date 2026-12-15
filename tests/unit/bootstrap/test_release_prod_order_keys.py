"""A release that names no admin order keys pins the production list: the four admin keys, in
order, for the sealed and the operator compose alike. Dev values keep the dev key."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from .test_release import rel, values
from .test_release_operator import operator_values

PRODUCTION_KEYS = (
    "Zc9hP1bdvJX6pdu-IPHiYihmxtjo2sniRtsUiDQJWNY,"
    "ty_dRccWXE12IRP-tUcmkToW5ROweYYgRAmMtgRDtvg,"
    "EEzU79YYTaRrRAvEMFXb4yeZP16jHHkzAFJfCAF2cYo,"
    "AvU8wQQh1oXk2XOtAe-jTDBUuI7tvDVKPHIZepudZzg"
)
IMAGE_DIR = Path(__file__).resolve().parents[3] / "image"


def without_key(given: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in given.items() if k != "LAUNCHER_ORDER_PUBKEY"}


def launcher_env(compose: dict[str, Any]) -> dict[str, Any]:
    return compose["services"][rel.LAUNCHER]["environment"]


def test_the_sealed_release_pins_exactly_the_four_production_admin_keys() -> None:
    compose = rel.build_compose(without_key(values()))

    assert launcher_env(compose) == {"TRISHOOL_LAUNCHER_ORDER_PUBKEY": PRODUCTION_KEYS}


def test_the_operator_release_pins_exactly_the_four_production_admin_keys() -> None:
    compose = rel.build_operator_compose(without_key(operator_values()))

    assert launcher_env(compose)["TRISHOOL_LAUNCHER_ORDER_PUBKEY"] == PRODUCTION_KEYS


@pytest.mark.parametrize("name", ["values.dev.json", "values.dev-cpu.json"])
def test_dev_values_keep_the_dev_key(name: str) -> None:
    dev_key = json.loads((IMAGE_DIR / name).read_text())["LAUNCHER_ORDER_PUBKEY"]

    assert dev_key not in PRODUCTION_KEYS.split(",")
    compose = rel.build_compose(values(LAUNCHER_ORDER_PUBKEY=dev_key))
    assert launcher_env(compose) == {"TRISHOOL_LAUNCHER_ORDER_PUBKEY": dev_key}
