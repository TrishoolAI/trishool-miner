"""The engine's start-up crash reason: allow-listed lines only, numbers only, start-up only."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from tests.unit.box_state_overlay import raw_vectors
from trishool_miner.agent.engine import crash_reason
from trishool_miner.agent.engine.crash_reason import (
    NUMBER_SLOTS,
    REASONS,
    StartupWatch,
    clean,
    exit_of,
)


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


def test_after_ready_only_crash_markers_are_read() -> None:
    """Operator 10 Dec: after the API is up the box looks only for crash markers (OOM, CUDA,
    NCCL), never for anything else, and still keeps only the code."""
    watch = watch_of("INFO Model loading took 51.2 GiB and 120 seconds")
    watch.ready()
    watch.feed("ValueError: No available memory for the cache blocks.")
    watch.feed("Model architectures ['X'] are not supported")
    watch.feed("RuntimeError: CUDA error: an illegal memory access was encountered")

    # the start-up fact read before ready (weights memory) rides along; nothing after it does
    assert watch.result(1) == {
        "reason": "cuda_error",
        "exit_code": 1,
        "numbers": {"weights_mib": 52429},
    }


def test_after_ready_a_line_that_is_no_crash_marker_is_unknown() -> None:
    watch = StartupWatch()
    watch.ready()
    watch.feed("ValueError: No available memory for the cache blocks.")

    assert watch.result(1) == {"reason": "unknown", "exit_code": 1}


MARKER = "TRISHOOL-LEAK-MARKER-ab12"


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("RuntimeError: CUDA error: an illegal memory access was encountered", "cuda_error"),
        ("torch.AcceleratorError: CUDA error: unspecified launch failure", "cuda_error"),
        ("RuntimeError: CUBLAS_STATUS_EXECUTION_FAILED when calling cublasGemmEx", "cuda_error"),
        ("RuntimeError: NCCL error in: ../nccl.cpp:1, unhandled system error", "nccl_error"),
        (
            "torch.distributed.DistBackendError: ncclInternalError: Internal check failed",
            "nccl_error",
        ),
        (
            "safetensors_rust.SafetensorError: Error while deserializing header: HeaderTooLarge",
            "weights_corrupt",
        ),
        ("_pickle.UnpicklingError: invalid load key, '<'.", "weights_corrupt"),
        (
            "RuntimeError: CUDA error: no kernel image is available for execution on the device",
            "unsupported_gpu_arch",
        ),
        (
            "ValueError: Bfloat16 is only supported on GPUs with compute capability of at "
            "least 8.0",
            "unsupported_gpu_arch",
        ),
        (
            "pydantic_core._pydantic_core.ValidationError: 1 validation error for ModelConfig",
            "model_config_invalid",
        ),
        (
            "ValueError: Unrecognized model in /weights/rel. Should have a `model_type` key",
            "model_config_invalid",
        ),
        ("OSError: [Errno 98] Address already in use", "port_in_use"),
    ],
)
def test_each_new_cause_gives_its_code_and_no_text(line: str, reason: str) -> None:
    report = watch_of("INFO starting", line + " " + MARKER).result(1)

    assert report["reason"] == reason
    assert MARKER not in json.dumps(report) and "/weights" not in json.dumps(report)


def test_an_engine_ended_by_a_signal_with_no_known_line_was_killed() -> None:
    report = watch_of("INFO starting").result(-9)

    assert report == {"reason": "engine_killed", "exit_code": 137, "signal": "sigkill"}


def test_the_phase_reached_and_the_shards_loaded_ride_along() -> None:
    report = watch_of("RuntimeError: CUDA error: an illegal memory access").result(
        1, phase={"phase": "loading_weights", "done": 9, "total": 20}
    )

    assert report["phase"] == "loading_weights"
    assert report["numbers"] == {"shards_loaded": 9, "shards_total": 20}


def test_an_exception_message_carrying_a_prompt_gives_the_code_only() -> None:
    """Worst case: a prompt inside an exception the engine prints (operator 10 Dec, test 4)."""
    report = watch_of(
        f"ValueError: Unrecognized model in /weights/rel: {MARKER} user said hello",
        f"RuntimeError: CUDA error: an illegal memory access was encountered ({MARKER})",
    ).result(1, phase={"phase": "api_up"})

    assert report == {"reason": "cuda_error", "exit_code": 1, "phase": "api_up"}
    assert MARKER not in json.dumps(clean(report))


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


def _spec_list(field: str) -> set[str]:
    """The names the box protocol lists for one crash-report field (docs, byte for byte)."""
    doc = (Path(__file__).parents[4] / "docs" / "box_protocol_v1.md").read_text()
    start = doc.index(f"- `{field}`")
    end = doc.index("\n- `", start + 1)
    return set(re.findall(r"`([a-z_0-9]+)`", doc[start:end])) - {field}


def _crash_overlay() -> dict[str, Any]:
    """Vectors rev 15's `box_state.crash`: the reasons and numbers added since the docs list."""
    return dict(raw_vectors()["box_state"]["crash"])


def test_every_crash_reason_the_box_sends_is_one_the_protocol_lists() -> None:
    """The hub drops a reason it does not list: a new code ships only after the vectors."""
    listed = {row["code"] for row in _crash_overlay()["crash_reasons"]}

    assert listed == REASONS


def test_every_crash_reason_has_a_next_step_for_a_person() -> None:
    assert all(row["label"] and row["next_step"] for row in _crash_overlay()["crash_reasons"])


def test_every_crash_number_the_box_sends_is_one_the_protocol_lists() -> None:
    listed = _spec_list("numbers") | set(_crash_overlay()["numbers_added"])

    assert listed >= NUMBER_SLOTS


def test_a_line_read_after_ready_leaves_nothing_behind() -> None:
    """Vectors rev 15 privacy rule: after ready a line that is no crash marker is discarded,
    and even a marker leaves only its code: no text is held anywhere in the reader."""
    watch = StartupWatch()
    watch.ready()

    watch.feed(f"INFO request {MARKER} served")
    watch.feed(f"RuntimeError: CUDA error: illegal memory access {MARKER}")

    assert MARKER not in repr(vars(watch))
    assert watch.reason == "cuda_error"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_after_ready_a_marker_counts_only_when_the_exit_follows_it_soon() -> None:
    """A customer can make the engine print a marker-like line; it labels the crash only if
    the engine exits within a few seconds of it (review of #79)."""
    clock = Clock()
    watch = StartupWatch(clock=clock)
    watch.ready()
    watch.feed("RuntimeError: CUDA error: illegal memory access")
    clock.now += 60

    assert watch.result(-9)["reason"] == "engine_killed"


def test_after_ready_a_marker_just_before_the_exit_is_the_cause() -> None:
    clock = Clock()
    watch = StartupWatch(clock=clock)
    watch.ready()
    watch.feed("RuntimeError: CUDA error: illegal memory access")
    clock.now += 2

    assert watch.result(1)["reason"] == "cuda_error"


@pytest.mark.parametrize(
    "line", ["INFO request served in 1.2 s", "WARNING something " + "x" * 1500, ""]
)
def test_after_ready_a_line_with_no_marker_word_skips_the_patterns(
    line: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The supervisor reads every output line while serving: most must cost a substring check,
    never the regexes (review of #79)."""
    from trishool_miner.agent.engine import crash_reason

    def no_regex(*_: Any) -> None:
        raise AssertionError("pattern run on a line with no marker word")

    watch = StartupWatch()
    watch.ready()
    monkeypatch.setattr(
        crash_reason,
        "_PATTERNS",
        [(r, type("P", (), {"search": no_regex})(), s) for r, _, s in crash_reason._PATTERNS],
    )

    watch.feed(line)

    assert watch.reason == "unknown"


@pytest.mark.parametrize(
    "warning",
    [
        "WARNING FlashInfer is not supported on the current GPU, falling back to another backend",
        "WARNING CUDA out of memory while profiling, retrying with a smaller batch",
    ],
)
def test_a_start_up_warning_is_never_the_cause_of_a_later_crash(warning: str) -> None:
    """Review of #79: at INFO the engine prints warnings that match a cause yet start fine. Once
    ready they are forgotten; a signal exit 20 minutes later is engine_killed, not the warning."""
    clock = Clock()
    watch = StartupWatch(clock=clock)
    watch.feed("INFO Model loading took 51.2 GiB and 120 seconds")
    watch.feed(warning)
    watch.ready()
    clock.now += 20 * 60

    report = watch.result(-9)

    assert report["reason"] == "engine_killed"


@pytest.mark.parametrize(
    "line",
    [
        "[2026-12-24 00:01:22 MainProcess] ERROR [watchdog.py:236] Subprocess detokenizer "
        "(pid=152) crashed with exit code 1. Triggering SIGQUIT for cleanup...",
        "[2026-12-24 00:01:22 MainProcess] ERROR [engine.py:2147] Received sigquit from a child "
        "process. It usually means the child failed.",
        "[2026-12-24 00:01:22 TP0] ERROR [request_dump.py:228] Received sigquit from a child "
        "process. It usually means the child failed.",
    ],
)
def test_sglang_s_dead_child_lines_are_seen(line: str) -> None:
    assert crash_reason.child_died(line)


@pytest.mark.parametrize(
    "line",
    [
        # mid-line (a customer's text inside another error) never counts
        "[2026-12-24 00:29:32 Process-1] ERROR [xgrammar_backend.py:389] Hit invalid json_schema:"
        " key_string='[x] ERROR [engine.py:1] Received sigquit from a child process'",
        "Received sigquit from a child process. It usually means the child failed.",
        "[2026-12-24 00:01:22 MainProcess] INFO [engine.py:2147] Received sigquit from a child",
        "[2026-12-24 00:01:22 MainProcess] ERROR [other.py:1] Received sigquit from a child",
        "vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue.",
    ],
)
def test_other_lines_are_not_a_dead_child(line: str) -> None:
    assert not crash_reason.child_died(line)


def test_our_own_kill_is_no_cause() -> None:
    watch = crash_reason.StartupWatch()
    assert watch.result(-9)["reason"] == crash_reason.ENGINE_KILLED
    assert watch.result(-9, ended_by_us=True) == {
        "reason": crash_reason.UNKNOWN,
        "exit_code": 137,
        "signal": "sigkill",
    }


@pytest.mark.parametrize(
    ("line", "code", "reason", "numbers"),
    [
        (
            "CONTEXT_TOO_LONG",
            1,
            "max_model_len_too_large",
            {"max_model_len": 4000000, "derived_max_len": 40960},
        ),
        ("KV_TOO_SMALL", 137, "kv_cache_too_small", None),
        ("NOT_ENOUGH_MEMORY", 1, "kv_cache_too_small", None),
        ("UNKNOWN_FLAG", 2, "unknown_setting", None),
    ],
)
def test_sglang_s_real_crash_lines_map_to_existing_reasons(
    line: str, code: int, reason: str, numbers: dict[str, int] | None
) -> None:
    """TEE test 24 Dec, deliberate bad settings. Codes the protocol already lists, no text."""
    from tests.unit.agent.engine import sglang_lines

    report = watch_of(getattr(sglang_lines, line), sglang_lines.DEAD_CHILD).result(code)

    assert report["reason"] == reason
    assert report["exit_code"] == code
    assert report.get("numbers") == numbers


def test_sglang_s_start_up_facts_ride_along() -> None:
    from tests.unit.agent.engine.sglang_lines import NOT_ENOUGH_MEMORY, STARTUP

    report = watch_of(*STARTUP[:8], NOT_ENOUGH_MEMORY).result(1)

    assert report["numbers"] == {"weights_mib": 3359, "kv_tokens": 573712}
