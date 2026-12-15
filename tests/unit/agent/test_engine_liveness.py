"""A serving engine is stuck only when work waits and nothing moves (slow vs stuck S1, D1).
Readings are given; no engine, no clock."""

from __future__ import annotations

from trishool_miner.agent.engine_liveness import (
    HEALTH_FAILED,
    NO_PROGRESS,
    EngineLook,
    ServingWatch,
)


def ok(tokens: int | None) -> EngineLook:
    return EngineLook(healthy=True, tokens=tokens)


def test_work_in_flight_and_no_token_moved_for_30_s_is_stuck() -> None:
    watch = ServingWatch(now=0.0)
    watch.observe(ok(500), in_flight=2, now=0.0)

    assert watch.observe(ok(500), in_flight=2, now=29.0) is None
    assert watch.observe(ok(500), in_flight=2, now=30.0) == NO_PROGRESS


def test_a_slow_engine_that_moves_any_counter_is_never_stuck() -> None:
    """A long prefill moves only the prompt counter; one token every 20 s is slow, not stuck."""
    watch = ServingWatch(now=0.0)
    tokens = 500
    for second in range(0, 600, 20):
        tokens += 1
        assert watch.observe(ok(tokens), in_flight=1, now=float(second)) is None


def test_an_idle_engine_is_never_stuck() -> None:
    """No requests: the counters have no reason to move (the idle check, S4, covers it)."""
    watch = ServingWatch(now=0.0)

    for second in range(0, 3600, 10):
        assert watch.observe(ok(500), in_flight=0, now=float(second)) is None


def test_the_clock_starts_when_work_arrives_not_when_the_counters_last_moved() -> None:
    watch = ServingWatch(now=0.0)
    watch.observe(ok(500), in_flight=0, now=0.0)
    watch.observe(ok(500), in_flight=0, now=600.0)

    assert watch.observe(ok(500), in_flight=1, now=610.0) is None
    assert watch.observe(ok(500), in_flight=1, now=640.0) == NO_PROGRESS


def test_unreadable_metrics_are_no_progress() -> None:
    """A frozen engine answers nothing: a missing counter must not count as fine."""
    watch = ServingWatch(now=0.0)
    watch.observe(ok(500), in_flight=1, now=0.0)

    assert watch.observe(ok(None), in_flight=1, now=20.0) is None
    assert watch.observe(ok(None), in_flight=1, now=30.0) == NO_PROGRESS


def test_three_health_failures_in_a_row_is_stuck() -> None:
    watch = ServingWatch(now=0.0)
    bad = EngineLook(healthy=False, tokens=None)

    assert watch.observe(bad, in_flight=0, now=0.0) is None
    assert watch.observe(bad, in_flight=0, now=10.0) is None
    assert watch.observe(bad, in_flight=0, now=20.0) == HEALTH_FAILED


def test_a_good_health_check_resets_the_count() -> None:
    watch = ServingWatch(now=0.0)
    bad = EngineLook(healthy=False, tokens=None)
    watch.observe(bad, in_flight=0, now=0.0)
    watch.observe(bad, in_flight=0, now=10.0)
    watch.observe(ok(1), in_flight=0, now=20.0)

    assert watch.observe(bad, in_flight=0, now=30.0) is None
    assert watch.observe(bad, in_flight=0, now=40.0) is None


def test_idle_s_counts_from_the_last_move() -> None:
    watch = ServingWatch(now=0.0)
    watch.observe(ok(5), in_flight=1, now=0.0)

    watch.observe(ok(5), in_flight=1, now=25.0)

    assert watch.idle_s(25.0) == 25
