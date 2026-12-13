"""Engine start progress (out-of-step N2, N3, N5): what the box says while the engine starts, and
how long nothing has moved. Readings are given; no GPU, no engine, no clock."""

from __future__ import annotations

from typing import Any

import pytest

from trishool_miner.agent.engine_progress import EngineStartWatch

MIB = 1024 * 1024
GPU = {"gpu_mem_used_mib": 1000, "gpu_mem_total_mib": 80_000, "gpu_util_pct": 0, "gpu_power_w": 70}


def test_gpu_memory_loaded_counts_from_where_the_start_began() -> None:
    watch = EngineStartWatch(now=0.0)
    watch.observe(GPU, {}, now=0.0)

    fields = watch.observe({**GPU, "gpu_mem_used_mib": 21_000}, {}, now=30.0)

    assert fields["gpu_mem_loaded_bytes"] == 20_000 * MIB
    assert fields["gpu_mem_total_bytes"] == 80_000 * MIB


def test_memory_that_falls_below_the_start_is_zero_loaded_not_negative() -> None:
    watch = EngineStartWatch(now=0.0)
    watch.observe(GPU, {}, now=0.0)

    fields = watch.observe({**GPU, "gpu_mem_used_mib": 500}, {}, now=30.0)

    assert fields["gpu_mem_loaded_bytes"] == 0


def test_the_engine_phase_and_its_counter_are_passed_on() -> None:
    watch = EngineStartWatch(now=0.0)

    fields = watch.observe(GPU, {"phase": "loading_weights", "done": 9, "total": 20}, now=0.0)

    assert (fields["engine_phase"], fields["engine_phase_done"], fields["engine_phase_total"]) == (
        "loading_weights",
        9,
        20,
    )


def test_a_phase_word_off_the_fixed_list_is_never_sent() -> None:
    watch = EngineStartWatch(now=0.0)

    fields = watch.observe(GPU, {"phase": "Loading model from /weights"}, now=0.0)

    assert "engine_phase" not in fields


def test_idle_counts_from_the_last_sign_of_life() -> None:
    watch = EngineStartWatch(now=0.0)
    watch.observe(GPU, {"cpu_ticks": 100}, now=0.0)
    watch.observe(GPU, {"cpu_ticks": 100}, now=200.0)

    fields = watch.observe(GPU, {"cpu_ticks": 100}, now=650.0)

    assert fields["idle_s"] == 650


@pytest.mark.parametrize(
    ("gpu", "engine"),
    [
        ({**GPU, "gpu_mem_used_mib": 1001}, {"cpu_ticks": 100}),
        ({**GPU, "gpu_util_pct": 5}, {"cpu_ticks": 100}),
        ({**GPU, "gpu_power_w": 80}, {"cpu_ticks": 100}),
        (GPU, {"cpu_ticks": 100 + 400}),
        (GPU, {"cpu_ticks": 100, "phase": "loading_weights"}),
    ],
    ids=["gpu_memory", "gpu_use", "gpu_power", "cpu_time", "phase"],
)
def test_any_one_sign_of_life_resets_idle(gpu: dict[str, int], engine: dict[str, Any]) -> None:
    watch = EngineStartWatch(now=0.0)
    watch.observe(GPU, {"cpu_ticks": 100}, now=0.0)

    fields = watch.observe(gpu, engine, now=400.0)

    assert fields["idle_s"] == 0


@pytest.mark.parametrize(
    ("gpu", "engine"),
    [
        ({**GPU, "gpu_util_pct": 4}, {"cpu_ticks": 100}),
        ({**GPU, "gpu_power_w": 79}, {"cpu_ticks": 100}),
        (GPU, {"cpu_ticks": 100 + 399}),
    ],
    ids=["gpu_use_jitter", "gpu_power_jitter", "background_cpu_ticks"],
)
def test_sensor_noise_and_background_ticks_are_not_life(
    gpu: dict[str, int], engine: dict[str, Any]
) -> None:
    """Slow vs stuck U1: a hung engine still jitters its power reading and ticks its threads
    now and then; less than 1 % of one core, or a few watts, is not work."""
    watch = EngineStartWatch(now=0.0)
    watch.observe(GPU, {"cpu_ticks": 100}, now=0.0)

    fields = watch.observe(gpu, engine, now=400.0)

    assert fields["idle_s"] == 400


def test_a_cold_cpu_start_is_never_idle() -> None:
    """Phala CPU box, 13 Dec: no GPU, one quiet phase, but whole cores busy for minutes."""
    watch = EngineStartWatch(now=0.0, window_s=600.0)
    ticks = 0
    for second in range(0, 3600, 5):
        ticks += 5 * 100 * 4  # four cores busy
        watch.observe({}, {"phase": "compiling", "cpu_ticks": ticks}, now=float(second))

    assert not watch.would_give_up(now=3600.0)


def test_a_restart_starts_the_window_again() -> None:
    watch = EngineStartWatch(now=0.0, window_s=600.0)
    watch.observe(GPU, {}, now=0.0)
    watch.observe(GPU, {}, now=600.0)
    assert watch.would_give_up(now=600.0)

    watch.restarted(now=600.0)

    assert not watch.would_give_up(now=1199.0)
    assert watch.would_give_up(now=1200.0)


def test_with_no_reading_at_all_nothing_is_said_about_idle() -> None:
    """An absent signal is no progress information, never stuck (out-of-step §1b-3)."""
    watch = EngineStartWatch(now=0.0)

    fields = watch.observe({}, {}, now=900.0)

    assert fields == {}


def test_would_give_up_says_so_once_the_window_passes() -> None:
    watch = EngineStartWatch(now=0.0, window_s=600.0)
    watch.observe(GPU, {}, now=0.0)

    assert not watch.would_give_up(now=599.0)
    assert watch.would_give_up(now=600.0)


def test_a_skipped_gpu_read_is_not_a_sign_of_life() -> None:
    """NVML misses its deadline now and then and answers {}: the last values carry forward."""
    watch = EngineStartWatch(now=0.0)
    watch.observe(GPU, {"cpu_ticks": 100}, now=0.0)
    watch.observe({}, {"cpu_ticks": 100}, now=300.0)

    fields = watch.observe(GPU, {"cpu_ticks": 100}, now=650.0)

    assert fields["idle_s"] == 650


def test_a_missing_engine_report_is_not_a_sign_of_life() -> None:
    watch = EngineStartWatch(now=0.0)
    watch.observe(GPU, {"cpu_ticks": 100, "phase": "loading_weights"}, now=0.0)
    watch.observe(GPU, {}, now=300.0)

    fields = watch.observe(GPU, {"cpu_ticks": 100, "phase": "loading_weights"}, now=650.0)

    assert fields["idle_s"] == 650


def test_a_reading_with_no_sign_at_all_says_nothing_about_idle() -> None:
    """Absent = no information, never stuck: values carried forward must not age into idle."""
    watch = EngineStartWatch(now=0.0, window_s=600.0)
    watch.observe(GPU, {"cpu_ticks": 100}, now=0.0)

    fields = watch.observe({}, {}, now=900.0)

    assert "idle_s" not in fields
    assert not watch.would_give_up(now=900.0)
