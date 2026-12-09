"""The engine's start-up crash reason: allow-listed lines only, numbers only, start-up only."""

from __future__ import annotations

import json
from typing import Any

import pytest

from trishool_miner.agent.engine.crash_reason import StartupWatch, clean, exit_of


def watch_of(*lines: str) -> StartupWatch:
    watch = StartupWatch()
    for line in lines:
        watch.feed(line)
    return watch


@pytest.mark.parametrize(
    ("line", "reason", "numbers"),
    [
        (
            "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a "
            "total capacity of 79.19 GiB of which 1.05 GiB is free. Process 7 has 78 GiB in use.",
            "gpu_out_of_memory",
            {"tried_mib": 2048, "gpu_total_mib": 81091, "gpu_free_mib": 1075},
        ),
        (
            "torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 512.00 MiB",
            "gpu_out_of_memory",
            {"tried_mib": 512},
        ),
        (
            "ValueError: To serve at least one request with the models's max seq len (32768), "
            "(4.00 GiB KV cache is needed, which is larger than the available KV cache memory "
            "(2.10 GiB). Based on the available memory, the estimated maximum model length is "
            "17200. Try increasing `gpu_memory_utilization`",
            "kv_cache_too_small",
            {
                "max_model_len": 32768,
                "kv_needed_mib": 4096,
                "kv_available_mib": 2150,
                "estimated_max_len": 17200,
            },
        ),
        (
            "ValueError: The model's max seq len (32768) is larger than the maximum number of "
            "tokens that can be stored in KV cache (12000). Try increasing",
            "kv_cache_too_small",
            {"max_model_len": 32768, "kv_tokens": 12000},
        ),
        (
            "ValueError: No available memory for the cache blocks. Try increasing "
            "`gpu_memory_utilization` when initializing the engine.",
            "kv_cache_too_small",
            {},
        ),
        ("RuntimeError: not enough KV cache for this request", "kv_cache_too_small", {}),
        (
            "ValueError: User-specified max_model_len (131072) is greater than the derived "
            "max_model_len (max_position_embeddings=32768 or model_max_length=None in model's "
            "config.json).",
            "max_model_len_too_large",
            {"max_model_len": 131072, "derived_max_len": 32768},
        ),
        (
            "pydantic ValidationError: max_model_len (65536) is larger than what the model allows",
            "max_model_len_too_large",
            {"max_model_len": 65536},
        ),
        (
            "ValueError: Model architectures ['SecretArchForCausalLM'] are not supported for now.",
            "unsupported_architecture",
            {},
        ),
        (
            "ValueError: Model architectures ['X'] failed to be inspected. Please check the logs",
            "unsupported_architecture",
            {},
        ),
        (
            "vllm serve: error: unrecognized arguments: --secret-flag",
            "unknown_setting",
            {},
        ),
        (
            "TypeError: EngineArgs.__init__() got an unexpected keyword argument 'x'",
            "unknown_setting",
            {},
        ),
        (
            "vllm serve: error: argument --dtype: invalid choice: 'x'",
            "bad_setting_value",
            {},
        ),
        (
            "RuntimeError: Cannot find any model weights with `/weights/rel`",
            "weights_missing",
            {},
        ),
        (
            "FileNotFoundError: [Errno 2] No such file or directory: "
            "'/weights/rel/model-00001-of-00004.safetensors'",
            "weights_missing",
            {},
        ),
    ],
)
def test_each_known_line_gives_its_reason_and_numbers_only(
    line: str, reason: str, numbers: dict[str, Any]
) -> None:
    report = watch_of("INFO starting", line).result(1)

    assert report["reason"] == reason
    assert report["exit_code"] == 1
    assert report.get("numbers", {}) == numbers
    sent = json.dumps(report)
    assert "Secret" not in sent and "secret" not in sent and "/weights" not in sent


def test_unknown_line_gives_unknown_and_the_exit_code_only() -> None:
    report = watch_of("Traceback (most recent call last):", "SomeNewError: boom 12.0 GiB").result(3)

    assert report == {"reason": "unknown", "exit_code": 3}


def test_no_output_at_all_is_unknown() -> None:
    assert StartupWatch().result(1) == {"reason": "unknown", "exit_code": 1}


def test_nothing_after_ready_is_read() -> None:
    watch = watch_of("INFO Model loading took 51.2 GiB and 120 seconds")
    watch.ready()
    watch.feed("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")

    assert watch.result(1) == {"reason": "unknown", "exit_code": 1}


def test_last_known_line_wins_over_the_generic_wrapper() -> None:
    report = watch_of(
        "ValueError: No available memory for the cache blocks.",
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.00 GiB",
        "RuntimeError: Engine core initialization failed. See root cause above.",
    ).result(1)

    assert report["reason"] == "gpu_out_of_memory"


def test_startup_memory_facts_ride_along_with_a_known_reason() -> None:
    report = watch_of(
        "INFO Model loading took 51.24 GiB and 120.5 seconds",
        "INFO Available KV cache memory: 3.21 GiB",
        "ValueError: No available memory for the cache blocks.",
    ).result(1, host_mem_peak_mib=40960)

    assert report["numbers"] == {
        "host_mem_peak_mib": 40960,
        "kv_cache_mib": 3287,
        "weights_mib": 52470,
    }


@pytest.mark.parametrize(
    ("returncode", "expected"),
    [
        (-9, {"exit_code": 137, "signal": "sigkill"}),
        (137, {"exit_code": 137, "signal": "sigkill"}),
        (-11, {"exit_code": 139, "signal": "sigsegv"}),
        (1, {"exit_code": 1}),
        (None, {"exit_code": 0}),
    ],
)
def test_exit_code_is_shell_style_with_the_signal_name(
    returncode: int | None, expected: dict[str, Any]
) -> None:
    assert exit_of(returncode) == expected


@pytest.mark.parametrize(
    "report",
    [
        None,
        "gpu_out_of_memory",
        {"reason": "free text from the engine", "exit_code": 1},
        {"reason": "unknown", "exit_code": "1"},
        {"reason": "unknown", "exit_code": True},
        {"reason": "unknown", "exit_code": 999},
    ],
)
def test_clean_refuses_anything_that_is_not_a_report(report: Any) -> None:
    assert clean(report) is None


def test_clean_drops_unknown_slots_signals_floats_and_bad_numbers() -> None:
    report = {
        "reason": "gpu_out_of_memory",
        "exit_code": 137,
        "signal": "prompt text",
        "text": "leak",
        "numbers": {"tried_mib": 2048, "prompt": 1, "gpu_free_mib": 1.5, "kv_tokens": -1},
    }

    assert clean(report) == {
        "reason": "gpu_out_of_memory",
        "exit_code": 137,
        "numbers": {"tried_mib": 2048},
    }
