"""MAX_IN_FLIGHT, a dev-only render option: the number of chats the agent declares and takes at
once (TRISHOOL_MAX_IN_FLIGHT, agent default 64, at most 256). A 4-GPU dev box was still scaling
at 64, so a test box declares more and the engine's own limit becomes the real knob. A release
never carries it."""

from __future__ import annotations

from typing import Any

import pytest

from .test_release import rel, values

ENV = "TRISHOOL_MAX_IN_FLIGHT"


def agent_env(compose: dict[str, Any]) -> dict[str, Any]:
    return compose["services"][rel.AGENT]["environment"]  # type: ignore[no-any-return]


def test_max_in_flight_is_dev_only() -> None:
    with pytest.raises(rel.ReleaseError, match="MAX_IN_FLIGHT is dev only"):
        rel.build_compose(values(MAX_IN_FLIGHT="256"))


@pytest.mark.parametrize("given", ["0", "257", "64.5", "abc", "-1"])
def test_max_in_flight_outside_one_to_256_is_refused(given: str) -> None:
    with pytest.raises(rel.ReleaseError, match="MAX_IN_FLIGHT must be a whole number from 1 to"):
        rel.build_compose(values(MAX_IN_FLIGHT=given), allow_tags=True)


def test_no_max_in_flight_by_default_on_a_gpu_box() -> None:
    assert ENV not in agent_env(rel.build_compose(values(), allow_tags=True))


def test_max_in_flight_reaches_the_agent() -> None:
    compose = rel.build_compose(values(MAX_IN_FLIGHT="256"), allow_tags=True)

    assert agent_env(compose)[ENV] == "256"


def test_max_in_flight_replaces_a_cpu_box_default() -> None:
    compose = rel.build_compose(values(GPU=False, MAX_IN_FLIGHT="8"), allow_tags=True)

    assert agent_env(compose)[ENV] == "8"


def test_a_dev_render_with_max_in_flight_passes_its_lint() -> None:
    compose = rel.build_compose(values(MAX_IN_FLIGHT="256"), allow_tags=True)

    rel.lint_compose(compose, allow_tags=True)


def test_the_release_record_names_max_in_flight() -> None:
    built = rel.build_release(values(MAX_IN_FLIGHT="256"), allow_tags=True)

    assert built["record"]["max_in_flight"] == "256"
