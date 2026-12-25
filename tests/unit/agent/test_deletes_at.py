"""A leased test box says when it will be deleted (`status.detail.deletes_at`, unix ms), so nobody
starts a training job that would outlive it. Every other box leaves the field out."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from tests.unit.agent.conftest import Box
from tests.unit.agent.line.fakeplat import FakePlatform
from tests.unit.agent.test_launcher_handoff import statuses
from tests.unit.bootstrap.test_release import rel, values
from tests.unit.bootstrap.test_release_operator import operator_values
from trishool_miner.agent.config import AgentConfig
from trishool_miner.protocol import signing

ENDS_AT_MS = 1_798_090_800_000


async def test_a_leased_box_says_its_end_in_every_status(
    plat: FakePlatform, make_box: Callable[..., Box]
) -> None:
    make_box(plat, deletes_at_ms=ENDS_AT_MS)
    conn = await plat.wait_admitted()

    await plat.wait_for(lambda: len(statuses(conn)) > 0, timeout=2)

    assert {status["detail"].get("deletes_at") for status in statuses(conn)} == {ENDS_AT_MS}


async def test_a_box_that_knows_no_end_leaves_it_out(
    plat: FakePlatform, make_box: Callable[..., Box]
) -> None:
    make_box(plat)
    conn = await plat.wait_admitted()

    await plat.wait_for(lambda: len(statuses(conn)) > 0, timeout=2)

    assert all("deletes_at" not in status["detail"] for status in statuses(conn))


@pytest.mark.parametrize("render", ["sealed", "operator"])
def test_a_rendered_lease_end_reaches_the_agent(render: str) -> None:
    given = {"DELETES_AT_MS": str(ENDS_AT_MS)}
    build: dict[str, Callable[[], dict[str, Any]]] = {
        "sealed": lambda: rel.build_compose(values(**given)),
        "operator": lambda: rel.build_operator_compose(operator_values(**given)),
    }

    environment = build[render]()["services"]["trishool-agent"]["environment"]

    assert environment["TRISHOOL_DELETES_AT_MS"] == str(ENDS_AT_MS)
    held = {name: text for name, text in environment.items() if "MINER_KEY" not in name}
    real = {
        "TRISHOOL_MINER_KEY": "test-miner-key",
        "TRISHOOL_CONTROL_PUBKEY": signing.public_key_text(signing.new_private_key()),
    }
    config = AgentConfig.from_env(held | real)
    assert config.deletes_at_ms == ENDS_AT_MS


def test_a_release_with_no_lease_end_names_none() -> None:
    environment = rel.build_compose(values())["services"]["trishool-agent"]["environment"]

    assert "TRISHOOL_DELETES_AT_MS" not in environment


@pytest.mark.parametrize("bad", ["soon", "1798090800", "1798090800000.5", "-1798090800000"])
def test_rendering_refuses_an_end_that_is_not_unix_milliseconds(bad: str) -> None:
    with pytest.raises(rel.ReleaseError, match="DELETES_AT_MS"):
        rel.build_compose(values(DELETES_AT_MS=bad))
