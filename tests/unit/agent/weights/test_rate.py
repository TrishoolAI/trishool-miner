"""Download speed over the last ~30 s: golden numbers, a stall falls to 0, a reset clears it."""

from __future__ import annotations

from trishool_miner.agent.weights.rate import DownloadRate


def test_no_speed_until_two_readings() -> None:
    rate = DownloadRate()

    assert rate.bytes_per_s() is None
    rate.note(0.0, 0)
    assert rate.bytes_per_s() is None


def test_speed_is_bytes_over_seconds_across_the_last_30_seconds() -> None:
    rate = DownloadRate()
    for at, done in ((0.0, 0), (10.0, 1_000), (40.0, 4_000), (50.0, 6_000)):
        rate.note(at, done)

    # The reading at 10 s is the last one at or before 50 - 30 = 20 s: (6000 - 1000) / 40.
    assert rate.bytes_per_s() == 125


def test_a_stall_brings_the_speed_down_to_zero() -> None:
    rate = DownloadRate()
    rate.note(0.0, 0)
    rate.note(30.0, 3_000)
    rate.note(60.0, 3_000)

    assert rate.bytes_per_s() == 0


def test_a_restarted_file_never_gives_a_negative_speed() -> None:
    rate = DownloadRate()
    rate.note(0.0, 5_000)
    rate.note(5.0, 1_000)

    assert rate.bytes_per_s() == 0


def test_reset_forgets_every_reading() -> None:
    rate = DownloadRate()
    rate.note(0.0, 0)
    rate.note(1.0, 100)

    rate.reset()

    assert rate.bytes_per_s() is None
