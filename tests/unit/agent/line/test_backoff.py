from __future__ import annotations

from trishool_miner.agent.line.backoff import Backoff


def test_delay_sequence_capped() -> None:
    b = Backoff(1, 60, jitter=0.0, rng=lambda: 0.5)
    assert [b.failure() for _ in range(9)] == [1, 2, 4, 8, 16, 32, 60, 60, 60]


def test_jitter_bounds() -> None:
    lo = Backoff(1, 60, jitter=0.2, rng=lambda: 0.0)
    hi = Backoff(1, 60, jitter=0.2, rng=lambda: 1.0)
    for n in range(8):
        base = min(2**n, 60)
        assert abs(lo.failure() - base * 0.8) < 1e-9 or base * 0.8 < 0.5
        assert abs(hi.failure() - base * 1.2) < 1e-9


def test_never_below_half_base() -> None:
    b = Backoff(1, 60, jitter=0.9, rng=lambda: 0.0)
    assert b.failure() == 0.5


def test_backup_switching() -> None:
    b = Backoff(main_url="wss://main", backup_url="wss://backup", rng=lambda: 0.5)
    urls = []
    for _ in range(7):
        urls.append(b.next_url())
        b.failure()
    # 3 on main, 3 on backup, back to main
    assert urls == ["wss://main"] * 3 + ["wss://backup"] * 3 + ["wss://main"]


def test_reset_on_success() -> None:
    b = Backoff(main_url="m", backup_url="b", jitter=0.0)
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
    b = Backoff(1, 60, jitter=0.0, main_url="m")
    for _ in range(5):
        b.failure()
    assert b.dropped() == 1.0
    assert b.failures == 0
