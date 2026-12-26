"""The root and platform keys a release may pin for orders approved with a passkey: both or
neither, on the sealed and the operator compose alike. A release that names neither renders the
same compose as before, so its measurement does not change."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.launcher.orders_v2 import read_pins
from trishool_miner.protocol import signing

from .test_release import ORDER_KEY, rel, values
from .test_release_operator import operator_values

ROOT, PLATFORM, NEXT = (signing.public_key_text(signing.new_private_key()) for _ in range(3))
V2 = {
    "LAUNCHER_ORDER_PUBKEY": rel.PRODUCTION_ORDER_KEYS[0],
    "LAUNCHER_ROOT_PUBKEY": ROOT,
    "LAUNCHER_PLATFORM_PUBKEY": f"{PLATFORM},{NEXT}",
}
DEV_ROOT = "W3-is1PMzrljRRcnOQdnqwvAtXcyDKWSzbxCl6H1EwY"
DEV_PLATFORM = "VeRnIVcLUPvOh0CJoTxTPlFJYTwbSu5pTAnbKwkLvIA"
DEV_ORDER = "pmGvfDpkRpOavi7vk6R4DIIm1-7GBWTqeua_BIaz3_0"
DEV_FILES = pytest.mark.parametrize("name", ["values.dev.json", "values.dev-cpu.json"])
IMAGE_DIR = Path(__file__).resolve().parents[3] / "image"
Render = Callable[..., dict[str, Any]]


def sealed(**over: Any) -> dict[str, Any]:
    return rel.build_compose(values(**over))  # type: ignore[no-any-return]


def operator(**over: Any) -> dict[str, Any]:
    return rel.build_operator_compose(operator_values(**over))  # type: ignore[no-any-return]


LINTS = {sealed: rel.lint_compose, operator: rel.lint_operator_compose}
both = pytest.mark.parametrize("render", [sealed, operator])


def environment(compose: dict[str, Any]) -> dict[str, str]:
    return compose["services"]["launcher"]["environment"]  # type: ignore[no-any-return]


@both
def test_a_release_with_both_keys_pins_them_and_the_launcher_reads_them(render: Render) -> None:
    compose = render(**V2)

    LINTS[render](compose)  # type: ignore[index]
    pins = read_pins(environment(compose))
    assert (pins.root_key, pins.platform_keys) == (ROOT, (PLATFORM, NEXT))


@both
def test_a_release_with_neither_key_pins_neither(render: Render) -> None:
    names = set(environment(render()))

    assert not names & {"TRISHOOL_LAUNCHER_ROOT_PUBKEY", "TRISHOOL_LAUNCHER_PLATFORM_PUBKEY"}


@both
@pytest.mark.parametrize(
    "over",
    [
        {"LAUNCHER_ROOT_PUBKEY": None},
        {"LAUNCHER_PLATFORM_PUBKEY": None},
        {"LAUNCHER_ROOT_PUBKEY": ""},
        {"LAUNCHER_ROOT_PUBKEY": f"{ROOT},{NEXT}"},
        {"LAUNCHER_ROOT_PUBKEY": PLATFORM},
        {"LAUNCHER_PLATFORM_PUBKEY": "not-a-key"},
        {"LAUNCHER_PLATFORM_PUBKEY": rel.PRODUCTION_ORDER_KEYS[0]},
        {"LAUNCHER_ROOT_PUBKEY": ORDER_KEY},
    ],
)
def test_rendering_refuses_one_key_alone_or_a_doubtful_one(
    render: Render, over: dict[str, Any]
) -> None:
    with pytest.raises(rel.ReleaseError, match="LAUNCHER_ROOT_PUBKEY"):
        render(**V2 | over)


@both
@pytest.mark.parametrize(
    "name", ["TRISHOOL_LAUNCHER_ROOT_PUBKEY", "TRISHOOL_LAUNCHER_PLATFORM_PUBKEY"]
)
def test_the_lint_refuses_a_compose_that_lost_one_key(render: Render, name: str) -> None:
    compose = copy.deepcopy(render(**V2))
    del environment(compose)[name]

    with pytest.raises(rel.ReleaseError, match="launcher: environment"):
        LINTS[render](compose)  # type: ignore[index]


def dev_pins(name: str) -> dict[str, str]:
    given = json.loads((IMAGE_DIR / name).read_text())
    return {key: text for key, text in given.items() if key.startswith("LAUNCHER_")}


@both
@pytest.mark.parametrize("name", ["LAUNCHER_ROOT_PUBKEY", "LAUNCHER_PLATFORM_PUBKEY"])
def test_a_key_still_to_be_filled_in_stops_the_render_by_name(render: Render, name: str) -> None:
    with pytest.raises(rel.ReleaseError, match=f"{name} is still a placeholder"):
        render(**V2 | {name: "REPLACE_WITH_DEV_PLATFORM_ORDER_PUBKEY"})


@both
@DEV_FILES
def test_a_dev_release_pins_exactly_the_dev_keys(render: Render, name: str) -> None:
    given = render(**dev_pins(name))

    pins = read_pins(environment(given))
    assert (pins.root_key, pins.platform_keys) == (DEV_ROOT, (DEV_PLATFORM,))
    assert pins.order_keys == (DEV_ORDER,)  # hand-signed dev orders still work
    assert not [key for key in rel.PRODUCTION_ORDER_KEYS if key in json.dumps(given)]


@both
def test_a_production_release_pins_no_dev_key(render: Render) -> None:
    given = render(LAUNCHER_ORDER_PUBKEY=None)

    assert environment(given)["TRISHOOL_LAUNCHER_ORDER_PUBKEY"] == ",".join(
        rel.PRODUCTION_ORDER_KEYS
    )
    assert not [key for key in (DEV_ROOT, DEV_PLATFORM, DEV_ORDER) if key in json.dumps(given)]
