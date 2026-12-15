from __future__ import annotations

from trishool_miner.agent.line.backoff import Backoff


def test_longest_wait_doubles_then_stops_at_ten_seconds() -> None:
    b = Backoff(rng=lambda: 1.0)

    assert [b.failure() for _ in range(7)] == [1, 2, 4, 8, 10, 10, 10]


def test_shortest_wait_is_always_one_second() -> None:
    b = Backoff(rng=lambda: 0.0)

    assert [b.failure() for _ in range(6)] == [1, 1, 1, 1, 1, 1]


def test_wait_is_random_between_one_second_and_the_ceiling() -> None:
    b = Backoff(rng=lambda: 0.5)

    assert [b.failure() for _ in range(5)] == [1, 1.5, 2.5, 4.5, 5.5]


def test_retry_after_from_the_platform_is_a_floor() -> None:
    b = Backoff(rng=lambda: 0.0)

    assert b.failure(retry_after_s=30) == 30
    assert b.failure(retry_after_s=0) == 1


def test_backup_switching() -> None:
    b = Backoff(main_url="wss://main", backup_url="wss://backup", rng=lambda: 0.5)
    urls = []
    for _ in range(7):
        urls.append(b.next_url())
        b.failure()
    # 3 on main, 3 on backup, back to main
    assert urls == ["wss://main"] * 3 + ["wss://backup"] * 3 + ["wss://main"]


def test_reset_on_success() -> None:
    b = Backoff(main_url="m", backup_url="b", rng=lambda: 1.0)
    for _ in range(4):
        b.failure()
    assert b.next_url() == "b"
    b.reset()
    assert b.failure() == 1.0
    b.reset()
    b.failure()
    b.failure()
    assert b.next_url() == "b"  # stays on the URL that worked; counters restarted
    b.failure()
    b.failure()
    b.failure()
    assert b.next_url() == "m"


def test_no_backup_url_stays_on_main() -> None:
    b = Backoff(main_url="m")
    for _ in range(10):
        b.failure()
    assert b.next_url() == "m"


def test_dropped_resets_and_returns_base() -> None:
    b = Backoff(main_url="m", rng=lambda: 1.0)
    for _ in range(5):
        b.failure()
    assert b.dropped() == 1.0
    assert b.failures == 0


def test_after_a_refusal_the_longest_waits_double_from_30_s_to_a_15_minute_cap() -> None:
    b = Backoff(rng=lambda: 1.0)

    assert [b.refused() for _ in range(8)] == [30, 60, 120, 240, 480, 900, 900, 900]


def test_a_refusal_wait_is_jittered_down_to_half_and_never_a_tight_loop() -> None:
    b = Backoff(rng=lambda: 0.0)

    assert [b.refused() for _ in range(3)] == [15, 30, 60]


def test_refusal_waits_follow_their_own_first_wait_and_cap() -> None:
    b = Backoff(refused_first=2.0, refused_cap=5.0, rng=lambda: 1.0)

    assert [b.refused() for _ in range(4)] == [2.0, 4.0, 5.0, 5.0]


def test_admission_resets_the_refusal_waits() -> None:
    b = Backoff(rng=lambda: 1.0)
    b.refused()
    b.refused()

    b.reset()

    assert b.refused() == 30


def test_a_stood_down_box_rechecks_at_1_2_and_5_minutes_then_every_15() -> None:
    """G8 option A (12 Dec): a refusal fixed by a settings change is picked up within
    minutes, and a box that stays refused settles at one re-check every 15 minutes."""
    b = Backoff(rng=lambda: 1.0)

    assert [b.stood_down() for _ in range(6)] == [60, 120, 300, 900, 900, 900]


def test_a_stood_down_recheck_is_jittered_down_to_four_fifths_never_past_the_cap() -> None:
    low = Backoff(rng=lambda: 0.0)
    high = Backoff(rng=lambda: 0.999999)

    assert [low.stood_down() for _ in range(5)] == [48, 96, 240, 720, 720]
    assert all(w <= 900 for w in (high.stood_down() for _ in range(10)))


def test_stood_down_rechecks_follow_their_own_first_wait_and_cap() -> None:
    b = Backoff(standdown_first=2.0, standdown_cap=7.0, rng=lambda: 1.0)

    assert [b.stood_down() for _ in range(5)] == [2.0, 4.0, 7.0, 7.0, 7.0]


def test_admission_resets_the_stood_down_rechecks() -> None:
    b = Backoff(rng=lambda: 1.0)
    b.stood_down()
    b.stood_down()

    b.reset()

    assert b.stood_down() == 60
