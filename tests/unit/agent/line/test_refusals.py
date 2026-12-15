"""Every refusal code the box can receive is classified on purpose: stand down or retry."""

from __future__ import annotations

import pytest

from trishool_miner.agent.line.client import (
    PERMANENT_REASONS,
    RETRY_REASONS,
    refusal_is_permanent,
)


def test_no_code_is_both_permanent_and_retried() -> None:
    assert not PERMANENT_REASONS & RETRY_REASONS


@pytest.mark.parametrize("reason", sorted(PERMANENT_REASONS))
def test_a_permanent_reason_stands_down(reason: str) -> None:
    assert refusal_is_permanent(reason, close_code=4403)


@pytest.mark.parametrize("reason", sorted(RETRY_REASONS))
def test_a_reason_that_may_clear_is_retried(reason: str) -> None:
    assert not refusal_is_permanent(reason, close_code=4403)


@pytest.mark.parametrize("reason", ["", "4403", "brand_new_check", "x_unavailable"])
def test_an_unknown_reason_is_retried(reason: str) -> None:
    assert not refusal_is_permanent(reason, close_code=4403)


def test_a_refused_key_close_stands_down_whatever_the_reason() -> None:
    assert refusal_is_permanent("anything", close_code=4401)
