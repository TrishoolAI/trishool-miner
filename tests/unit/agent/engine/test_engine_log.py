"""The guarded engine log: what of vLLM's output leaves the box, its caps and
markers, and the spool between the supervisor and the agent. The canaries: a request-bearing
line never comes out, and a unique prompt fed every way the audit found never appears."""

import json
import os
from pathlib import Path

import pytest

from trishool_miner.agent.engine import engine_log
from trishool_miner.agent.engine.engine_log import (
    BURST_BYTES,
    MARK,
    MAX_LINE,
    RATE_BYTES,
    REDRAW_EVERY_S,
    EngineLog,
    LogGuard,
    SpoolReader,
    SpoolWriter,
    installed_vllm_version,
    split_output,
)
from trishool_miner.agent.engine.engine_log_rules import RULESETS, ruleset_for

CANARY = "CANARY-7f3e-do-not-ship"
RULES = RULESETS["0.35.0"]


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def feed_all(guard: LogGuard, lines: list[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        out += guard.feed(line)
    return out + guard.tick()


# Lines that carry request or answer text, in the shapes vLLM v0.35.0 prints them (audit).
HEAD = "(APIServer pid=7) {level} 12-13 10:00:00 [{file}] "
CORE = "(EngineCore_DP0 pid=9) ERROR 12-13 10:00:00 [dump_input.py:69] "
REQUEST_BEARING = [
    HEAD.format(level="ERROR", file="dump_input.py:69")
    + f"Dumping scheduler output for model execution: SchedulerOutput(stop=['{CANARY}'])",
    CORE + f"NewRequestData(req_id=1, sampling_params=SamplingParams(stop=['{CANARY}']))",
    HEAD.format(level="ERROR", file="scheduler.py:1")
    + f"Unexpected: grammar rejected tokens [{CANARY}]",
    HEAD.format(level="WARNING", file="backend_guidance.py:1") + f"LLMatcher error: {CANARY}",
    HEAD.format(level="WARNING", file="chat_message.py:1") + f"Skipping multimodal part '{CANARY}'",
    HEAD.format(level="WARNING", file="connections.py:1") + f"HTTP fetch failed for {CANARY}",
    HEAD.format(level="INFO", file="s3_transport.py:1") + f"Could not load s3://{CANARY}",
    HEAD.format(level="WARNING", file="hf.py:1") + f"Chat template rejected the request: {CANARY}",
    HEAD.format(level="WARNING", file="harmony.py:1")
    + f"Invalid JSON in browser tool call {CANARY}",
    HEAD.format(level="ERROR", file="api_router.py:1") + f"Error in create_messages: {CANARY}",
    "(EngineCore_DP0 pid=9) INFO 12-13 10:00:00 [core.py:1] "
    f"Request r1 failed validation: value={CANARY}",
    HEAD.format(level="WARNING", file="utils.py:1") + f"Tool call arguments '{CANARY}' are bad",
    HEAD.format(level="WARNING", file="hermes_tool_parser.py:120") + f"bad call {CANARY}",
    HEAD.format(level="WARNING", file="qwen3_reasoning_parser.py:9") + f"odd text {CANARY}",
    HEAD.format(level="INFO", file="request_logger.py:41")
    + f"Received request chatcmpl-1: prompt: '{CANARY}'",
    HEAD.format(level="INFO", file="logger.py:77") + f"Generated response chatcmpl-1: '{CANARY}'",
    f"/opt/venv/pydantic/main.py:1: UserWarning: Pydantic serializer warnings: {CANARY}",
    HEAD.format(level="ERROR", file="serving_chat.py:300") + f"bad input_value='{CANARY}'",
    f"\x1b[1;31mWARNING 12-13 10:00:00 [connections.py:1] HTTP fetch failed for {CANARY}\x1b[0m",
    f"WARNING 12-13 10:00:00 [x.py:1] could not fetch https://example.com/{CANARY}.png",
    f'DEBUG Request body: {{"model": "m", "messages": [{{"content": "{CANARY}"}}]}}',
    f'{{"prompt": "{CANARY}"}}',
]


@pytest.mark.parametrize("line", REQUEST_BEARING)
def test_a_request_bearing_line_is_withheld_and_counted(line: str) -> None:
    guard = LogGuard(RULES, Clock())

    out = feed_all(guard, [line])

    assert all(CANARY not in kept for kept in out)
    assert out == [f"{MARK} 1 lines withheld by the privacy guard"]


def test_a_withheld_record_goes_whole_with_its_continued_lines() -> None:
    """vLLM repeats the header on each line of a multi-line record and ends all but the last
    with `\r\n`: the crash dump spans many such lines."""
    guard = LogGuard(RULES, Clock())
    first = CORE + "Dumping scheduler output for model execution: SchedulerOutput("
    metrics = "INFO 12-13 10:00:02 [loggers.py:1] Engine 000: Avg prompt throughput: 1.0 tokens/s"

    out = guard.feed(first, "\r\n")
    out += guard.feed(CORE + f"  scheduled_new_reqs=[{CANARY}],", "\r\n")
    out += guard.feed(CORE + ")")
    out += guard.feed(metrics)

    assert out == [f"{MARK} 3 lines withheld by the privacy guard", metrics]


def test_a_withheld_line_s_headerless_continuation_goes_with_it() -> None:
    guard = LogGuard(RULES, Clock())
    metrics = "INFO 12-13 10:00:02 [loggers.py:1] Engine 000: Avg prompt throughput: 1.0 tokens/s"

    out = feed_all(
        guard,
        [
            "/opt/venv/pydantic/main.py:1: UserWarning: Pydantic serializer warnings:",
            f"  Expected `str` but got `int` - serialized value may not be as expected "
            f"[input_value={CANARY}]",
            metrics,
        ],
    )

    assert out == [f"{MARK} 2 lines withheld by the privacy guard", metrics]


def test_a_logged_traceback_keeps_frames_and_type_never_its_message() -> None:
    """`logger.exception(...)`: every traceback line carries the record's header."""
    head = HEAD.format(level="ERROR", file="serving_chat.py:300")
    guard = LogGuard(RULES, Clock())
    lines = [
        head + "Error in chat completion stream generator.",
        head + "Traceback (most recent call last):",
        head + '  File "/opt/venv/vllm/entrypoints/serving_chat.py", line 12, in run',
        head + f"    render(messages=['{CANARY}'])",
        head + f"pydantic_core._pydantic_core.ValidationError: 1 validation error {CANARY}",
        head + f"  Input should be a valid string [input_value='{CANARY}']",
    ]

    out = [
        kept
        for n, line in enumerate(lines)
        for kept in guard.feed(line, "\r\n" if n < len(lines) - 1 else "\n")
    ]
    out += guard.tick()

    assert all(CANARY not in kept for kept in out)
    assert out == [
        head + "Error in chat completion stream generator.",
        head + "Traceback (most recent call last):",
        head + '  File "/opt/venv/vllm/entrypoints/serving_chat.py", line 12, in run',
        f"{MARK} 1 lines withheld by the privacy guard",
        head + f"pydantic_core._pydantic_core.ValidationError: {MARK} message withheld",
        f"{MARK} 1 lines withheld by the privacy guard",
    ]


def test_a_cuda_out_of_memory_message_is_kept_whole() -> None:
    line = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has 3 MiB"

    assert feed_all(LogGuard(RULES, Clock()), [line]) == [line]


def test_a_cuda_error_with_more_than_its_fixed_words_is_withheld() -> None:
    out = feed_all(
        LogGuard(RULES, Clock()), [f"RuntimeError: CUDA error: illegal memory access {CANARY}"]
    )

    assert out == [f"RuntimeError: {MARK} message withheld"]


# The crash reasons the guard once hid. Each is a fixed text
# from vLLM or torch (quoted from their source), so it is kept whole; anything more is withheld.
API = "(APIServer pid=466) ERROR 12-13 21:54:34 [serving.py:982] "
SITE = "/opt/venv/lib/python3.14/site-packages/vllm"


def test_the_engine_dead_crash_shows_its_reason() -> None:
    """The c13d run: the API server's logged traceback when its engine core died."""
    lines = [
        API + "Error in chat completion stream generator.",
        API + "Traceback (most recent call last):",
        API + f'  File "{SITE}/v1/engine/core_client.py", line 1320, in get_output_async',
        API + "    raise self._format_exception(outputs) from None",
        API + "vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue. "
        "See stack trace (above) for the root cause.",
    ]
    guard = LogGuard(RULES, Clock())

    out = [
        kept
        for n, line in enumerate(lines)
        for kept in guard.feed(line, "\r\n" if n < len(lines) - 1 else "\n")
    ]

    assert out[-1] == lines[-1]


def test_the_pin_memory_crash_on_a_cpu_box_shows_its_reason() -> None:
    """torch's check (aten EmptyTensor.cpp) that killed every TOPLOC CPU box."""
    line = (
        "(EngineCore_DP0 pid=9) RuntimeError: pin_memory=True requires a CUDA or other "
        "accelerator backend; no pinned memory allocator is available on this system."
    )

    assert feed_all(LogGuard(RULES, Clock()), [line]) == [line]


@pytest.mark.parametrize("method", ["execute_model", "sample_tokens"])
def test_the_step_timeout_shows_which_call_timed_out(method: str) -> None:
    """vLLM's multiproc executor when a step passes VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS."""
    line = f"TimeoutError: RPC call to {method} timed out."

    assert feed_all(LogGuard(RULES, Clock()), [line]) == [line]


@pytest.mark.parametrize(
    "line",
    [
        "RuntimeError: Executor failed.",
        "RuntimeError: One or more workers failed",
        "RuntimeError: Worker failed with KV connector output",
        "TimeoutError",
        "concurrent.futures._base.TimeoutError",
    ],
)
def test_vllm_s_other_fixed_crash_messages_are_kept(line: str) -> None:
    assert feed_all(LogGuard(RULES, Clock()), [line]) == [line]


@pytest.mark.parametrize(
    "line",
    [
        f"ValueError: The decoder prompt (length 9000) is longer than the maximum: {CANARY}",
        f"TimeoutError: RPC call to execute_model timed out. {CANARY}",
        f"TimeoutError: RPC call to {CANARY} timed out.",
        f"vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue. {CANARY}",
        f"RuntimeError: Worker failed with error '{CANARY}', please check the stack trace above "
        "for the root cause",
        f"RuntimeError: pin_memory=True requires a CUDA or other accelerator backend; {CANARY}",
    ],
)
def test_a_crash_message_carrying_request_text_keeps_only_its_type(line: str) -> None:
    out = feed_all(LogGuard(RULES, Clock()), [line])

    assert out == [f"{line.split(':')[0]}: {MARK} message withheld"]


# What staff need to see why a box is stuck: kept as printed.
USEFUL = [
    "(APIServer pid=7) INFO 12-13 10:00:00 [utils.py:1] non-default args: {'model': '/weights/m', "
    "'tool_call_parser': 'hermes', 'enable_auto_tool_choice': True}",
    "(EngineCore_DP0 pid=9) INFO 12-13 10:00:00 [core.py:2] Initializing a V1 LLM engine (v0.35.0)"
    " with config: model='/weights/m', structured_outputs_config=StructuredOutputsConfig("
    "backend='auto'), enable_prefix_caching=True",
    "INFO 12-13 10:00:00 [gpu_model_runner.py:2] Model loading took 51.24 GiB and 120.5 seconds",
    "INFO 12-13 10:00:00 [kv_cache_utils.py:3] GPU KV cache size: 1,234,567 tokens",
    "(APIServer pid=7) INFO 12-13 10:00:00 [api_server.py:4] Starting vLLM server on "
    "http://0.0.0.0:8000",
    "(APIServer pid=7) INFO 12-13 10:00:00 [launcher.py:5] Route: /v1/chat/completions, "
    "Methods: POST",
    "INFO 12-13 10:00:00 [loggers.py:5] Engine 000: Avg prompt throughput: 12.0 tokens/s, "
    "Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 3.1%",
    "(EngineCore_DP0 pid=9) ERROR 12-13 10:00:00 [dump_input.py:60] Dumping input data for "
    "V1 LLM engine (v0.35.0) with config: model='/weights/m'",
    "(EngineCore_DP0 pid=9) ERROR 12-13 10:00:00 [core.py:9] EngineCore encountered a fatal error.",
    "WARNING 12-13 10:00:00 [cpu_worker.py:6] Pin memory is not available on CPU.",
    "Loading safetensors checkpoint shards: 100% Completed | 4/4 [00:12<00:00,  3.10s/it]",
    "INFO:     Application startup complete.",
    "terminate called after throwing an instance of 'c10::Error'",
]


@pytest.mark.parametrize("line", USEFUL)
def test_a_diagnostic_line_is_kept_as_printed(line: str) -> None:
    assert feed_all(LogGuard(RULES, Clock()), [line]) == [line]


def test_a_unique_prompt_fed_every_way_never_comes_out() -> None:
    """The canary: the whole stream, request-bearing lines among useful ones, in any order."""
    guard = LogGuard(RULES, Clock())
    stream = [*USEFUL[:3], *REQUEST_BEARING, *USEFUL[3:], *REQUEST_BEARING[::-1]]

    out = feed_all(guard, stream)

    assert not [kept for kept in out if CANARY in kept]
    assert set(USEFUL) <= set(out)


def test_a_long_line_is_cut_with_a_marker() -> None:
    out = feed_all(LogGuard(RULES, Clock()), ["x" * (MAX_LINE + 500)])

    assert out == ["x" * MAX_LINE + f" {MARK} cut 500 chars"]


def test_past_the_rate_cap_lines_are_dropped_and_then_counted() -> None:
    clock = Clock()
    guard = LogGuard(RULES, clock)
    line = "y" * 999  # 1000 bytes with its line break
    burst = BURST_BYTES // 1000

    kept = feed_all(guard, [line] * (burst + 7))
    clock.now += 60
    after = guard.feed("INFO 12-13 10:00:00 [x.py:1] next")

    assert kept == [line] * burst
    assert after == [
        f"{MARK} 7 lines dropped (rate cap {RATE_BYTES // 1024} KiB/min)",
        "INFO 12-13 10:00:00 [x.py:1] next",
    ]


def test_a_progress_bar_redraw_is_kept_at_most_every_few_seconds() -> None:
    clock = Clock()
    guard = LogGuard(RULES, clock)

    first = guard.feed("shards:  10%|#", "\r")
    held = guard.feed("shards:  20%|##", "\r")
    clock.now += REDRAW_EVERY_S
    later = guard.tick()
    final = guard.feed("shards: 100%|##########")

    assert (first, held, later, final) == (
        ["shards:  10%|#"],
        [],
        ["shards:  20%|##"],
        ["shards: 100%|##########"],
    )


def test_output_splits_into_lines_with_what_ended_each() -> None:
    lines, rest = split_output(b"a\r\nbar 1\rbar 2\rdone\npart")

    assert lines == [(b"a", "\r\n"), (b"bar 1", "\r"), (b"bar 2", "\r"), (b"done", "\n")]
    assert rest == b"part"


def test_a_full_queue_never_blocks_and_is_counted(tmp_path: Path) -> None:
    log = EngineLog(SpoolWriter(tmp_path, "r1"), LogGuard(RULES, Clock()), wall_ms=lambda: 5)
    for n in range(engine_log.QUEUE_MAX + 3):
        log.take(f"line {n}")

    log.drain()
    log.take("after")
    log.drain()

    records = SpoolReader(tmp_path).read(limit=engine_log.QUEUE_MAX + 10)
    assert [r["line"] for r in records[-3:]] == [
        f"line {engine_log.QUEUE_MAX - 1}",
        f"{MARK} 3 lines dropped (engine output outran the log)",
        "after",
    ]


def test_our_own_notes_skip_the_guard(tmp_path: Path) -> None:
    log = EngineLog(SpoolWriter(tmp_path, "r1"), LogGuard(RULES, Clock()), wall_ms=lambda: 9)

    log.note("engine_exit code=-9 signal=SIGKILL")
    log.drain()

    assert [r["line"] for r in SpoolReader(tmp_path).read()] == [
        f"{MARK} engine_exit code=-9 signal=SIGKILL"
    ]


def test_the_reader_follows_the_spool_across_a_rotation(tmp_path: Path) -> None:
    writer = SpoolWriter(tmp_path, "r1", max_bytes=200)
    reader = SpoolReader(tmp_path)
    writer.write(1, "one")
    first = reader.read()
    for n in range(2, 8):
        writer.write(n, f"line {n}")

    second = reader.read()

    assert [r["seq"] for r in first] == [1]
    assert [r["seq"] for r in second] == [2, 3, 4, 5, 6, 7]
    assert (tmp_path / "engine_log" / "previous.jsonl").exists()


def test_a_first_read_takes_the_previous_file_too(tmp_path: Path) -> None:
    writer = SpoolWriter(tmp_path, "r1", max_bytes=120)  # about 55 bytes a record: one rotation
    for n in range(1, 6):
        writer.write(n, f"line {n}")

    assert [r["seq"] for r in SpoolReader(tmp_path).read()] == [1, 2, 3, 4, 5]


def test_a_record_still_being_written_waits_for_its_line_break(tmp_path: Path) -> None:
    writer = SpoolWriter(tmp_path, "r1")
    reader = SpoolReader(tmp_path)
    writer.write(1, "whole")
    current = tmp_path / "engine_log" / "current.jsonl"
    with open(current, "a") as handle:
        handle.write('{"run": "r1", "seq": 2, ')

    first = reader.read()
    with open(current, "a") as handle:
        handle.write('"ts": 2, "line": "late"}\n')
    second = reader.read()

    assert [r["line"] for r in first] == ["whole"]
    assert [r["line"] for r in second] == ["late"]


def test_the_spool_is_readable_by_the_non_root_agent(tmp_path: Path) -> None:
    SpoolWriter(tmp_path, "r1").write(1, "x")

    assert os.stat(tmp_path / "engine_log").st_mode & 0o005 == 0o005
    assert os.stat(tmp_path / "engine_log" / "current.jsonl").st_mode & 0o004
    assert json.loads((tmp_path / "engine_log" / "current.jsonl").read_text())["line"] == "x"


# Rules per vLLM version, picked by the engine's own version.


def test_an_unaudited_vllm_version_has_no_ruleset() -> None:
    assert ruleset_for("0.36.0") is None
    assert ruleset_for(None) is None
    assert ruleset_for("0.35.0") is RULES


def test_with_no_ruleset_every_line_is_withheld_and_counted() -> None:
    """Belt and braces behind the image build's refusal: an unaudited vLLM shows nothing."""
    harmless = "INFO 12-13 10:00:00 [api_server.py:4] Starting vLLM server on http://0.0.0.0:8000"

    out = feed_all(LogGuard(None, Clock()), [harmless, "TimeoutError", f"{CANARY}"])

    assert out == [f"{MARK} 3 lines withheld by the privacy guard"]


def test_a_progress_redraw_with_no_ruleset_is_withheld_too() -> None:
    guard = LogGuard(None, Clock())

    out = guard.feed("Loading: 50% Completed | 1/2", "\r") + guard.tick()

    assert out == [f"{MARK} 1 lines withheld by the privacy guard"]


def test_the_installed_vllm_version_comes_from_package_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_log.importlib.metadata, "version", lambda name: "0.35.0")

    assert installed_vllm_version() == "0.35.0"


def test_a_build_label_on_the_installed_version_is_not_a_new_vllm_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The CPU engine's wheel says "0.35.0+cpu" in its metadata, while its `_version.py` (what the
    # image build check gates on) says "0.35.0". Unstripped, every CPU engine line was withheld as
    # "no audited log ruleset", hiding its flags and crash reasons.
    monkeypatch.setattr(engine_log.importlib.metadata, "version", lambda name: "0.35.0+cpu")

    assert installed_vllm_version() == "0.35.0"
    assert ruleset_for(installed_vllm_version()) is RULESETS["0.35.0"]


def test_an_audited_version_with_a_local_label_is_kept_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A source build's commit label ("0.1.dev26450+g3f71d086c") is part of its audited version:
    # the image build check gates on the whole string, so the box must look up the same one.
    monkeypatch.setattr(
        engine_log.importlib.metadata, "version", lambda name: "0.1.dev26450+g3f71d086c"
    )

    assert installed_vllm_version() == "0.1.dev26450+g3f71d086c"
    assert ruleset_for(installed_vllm_version()) is RULESETS["0.1.dev26450+g3f71d086c"]


def test_no_installed_vllm_reads_as_no_version(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> str:
        raise engine_log.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(engine_log.importlib.metadata, "version", missing)

    assert installed_vllm_version() is None


# The Rust front end (vllm-rs) prints its own lines: a version serves through it only with an
# audited Rust ruleset.

GLM54_VLLM = "0.1.dev26450+g3f71d086c"


def test_a_version_with_no_rust_audit_has_no_rust_ruleset() -> None:
    assert ruleset_for("0.35.0", rust_frontend=True) is None
    assert ruleset_for(None, rust_frontend=True) is None


def test_the_rust_ruleset_keeps_every_python_rule_for_the_engine_core() -> None:
    rust = ruleset_for(GLM54_VLLM, rust_frontend=True)
    python = ruleset_for(GLM54_VLLM)

    assert rust is not None and python is not None
    assert set(python.drop) <= set(rust.drop)
    assert set(python.safe_messages) <= set(rust.safe_messages)


# The Rust front end's own lines: an allow-list (audit of vllm-rs, 26 Dec). Only fixed start-up,
# progress and shutdown messages pass; anything else it prints is withheld, as is every
# unprefixed plain line (panics and multi-line values spill onto lines with no prefix).

RUST = "(RustFrontend pid=11) {level} 12-26 10:00:00 [{file}] "
RUST_KEPT = [
    RUST.format(level="INFO", file="hf/mod.rs:88")
    + 'loaded text backend with Hugging Face model files model_id="/weights/rel"',
    RUST.format(level="INFO", file="parsers.rs:41") + 'using tool parser parser_name="glm47"',
    RUST.format(level="INFO", file="hf.rs:120")
    + 'loaded chat backend with Hugging Face model files model_type="glm_loop"',
    RUST.format(level="INFO", file="transport.rs:301") + "waiting for engines to connect",
    RUST.format(level="INFO", file="transport.rs:330") + "engines connected engine_count=1",
    RUST.format(level="INFO", file="server/src/lib.rs:210") + "starting vLLM server",
    RUST.format(level="INFO", file="server/src/lib.rs:240")
    + "OpenAI server is ready to accept requests bind_address=0.0.0.0:8000 scheme=http",
    RUST.format(level="INFO", file="log_stats.rs:77")
    + "Avg prompt tput: 1200.5 toks/s, Avg generation tput: 310.2 toks/s, Reqs Running: 3, "
    "Waiting: 0, Finished: 12 reqs, GPU KV cache used: 4.1%, Prefix cache hit rate: 52.0%",
    RUST.format(level="ERROR", file="on_failure.rs:93")
    + "response failed classification=Status code: 500 Internal Server Error latency=12 ms",
    RUST.format(level="INFO", file="cmd/src/main.rs:60")
    + "received shutdown signal (SIGTERM), shutting down...",
]
RUST_WITHHELD = [
    # R1/R2: parser errors quote generated text.
    RUST.format(level="WARNING", file="unified.rs:69")
    + f"chat_completions{{request_id=chatcmpl-1}}: unified parser failed; error={CANARY}",
    # R3: the engine's validation message quotes a schema.
    RUST.format(level="ERROR", file="chat_completions.rs:651")
    + f"chat_completions{{request_id=x}}: invalid terminal finish reason error=Grammar {CANARY}",
    RUST.format(level="ERROR", file="chat_completions.rs:683") + f"chat stream failed {CANARY}",
    # R7, R8: ids the client chose.
    RUST.format(level="WARNING", file="convert.rs:619")
    + f'Using summary text as reasoning content; use content instead item_id="{CANARY}"',
    RUST.format(level="INFO", file="imp.rs:530")
    + f'auto-aborting request due to dropped stream request_id="{CANARY}-1a2b3c4d"',
    # A kept message inside a request span (the span's request_id is the client's).
    RUST.format(level="INFO", file="server/src/lib.rs:240")
    + f"chat_completions{{request_id={CANARY}}}: starting vLLM server",
    # Off by our flags, withheld if ever on.
    RUST.format(level="INFO", file="output_log.rs:52") + f'generated response output="{CANARY}"',
    RUST.format(level="INFO", file="access_log.rs:47") + f"HTTP response uri=/v1/x?q={CANARY}",
    # A `log`-crate line has no location.
    f"(RustFrontend pid=11) WARNING 12-26 10:00:00  fetch failed for {CANARY}",
]


def _rust_guard() -> LogGuard:
    rules = ruleset_for(GLM54_VLLM, rust_frontend=True)
    assert rules is not None
    return LogGuard(rules, Clock())


@pytest.mark.parametrize("line", RUST_KEPT)
def test_the_rust_front_end_s_start_up_and_progress_lines_are_kept(line: str) -> None:
    assert feed_all(_rust_guard(), [line]) == [line]


@pytest.mark.parametrize("line", RUST_WITHHELD)
def test_any_other_rust_front_end_line_is_withheld(line: str) -> None:
    out = feed_all(_rust_guard(), [line])

    assert out == [f"{MARK} 1 lines withheld by the privacy guard"]


# As vllm-rs prints them on a terminal-less pipe (26 Dec, H100 test VM): colour codes around the
# prefix, the level, the time, the location and each field name.
RUST_COLOURED = (
    "\x1b[0;36m(RustFrontend pid=151)\x1b[0m {level} \x1b[90m12-26 02:56:51\x1b[0m "
    "\x1b[90m[{file}]\x1b[0m "
)


@pytest.mark.parametrize(
    ("line", "shipped"),
    [
        (
            RUST_COLOURED.format(level="\x1b[33mWARNING\x1b[0m", file="unsupported.rs:64")
            + "argument 'enable_auto_tool_choice' currently has no effect in Rust frontend, "
            "ignoring",
            "(RustFrontend pid=151) WARNING 12-26 02:56:51 [unsupported.rs:64] argument "
            "'enable_auto_tool_choice' currently has no effect in Rust frontend, ignoring",
        ),
        (
            RUST_COLOURED.format(level="\x1b[32mINFO\x1b[0m", file="hf.rs:274")
            + "loading tokenizer with fastokens \x1b[3mpath\x1b[0m\x1b[2m=\x1b[0m/weights/t.json",
            "(RustFrontend pid=151) INFO 12-26 02:56:51 [hf.rs:274] loading tokenizer with "
            "fastokens path=/weights/t.json",
        ),
    ],
)
def test_a_coloured_rust_line_is_judged_and_shipped_without_its_colours(
    line: str, shipped: str
) -> None:
    assert feed_all(_rust_guard(), [line]) == [shipped]


def test_a_coloured_rust_line_off_the_allow_list_is_withheld() -> None:
    line = (
        RUST_COLOURED.format(level="\x1b[33mWARNING\x1b[0m", file="unified.rs:69")
        + f"unified parser failed; falling back error={CANARY}"
    )

    assert feed_all(_rust_guard(), [line]) == [f"{MARK} 1 lines withheld by the privacy guard"]


@pytest.mark.parametrize(
    "message",
    [
        # 26 Dec, H100 test VM: the engine did not connect within VLLM_ENGINE_READY_TIMEOUT_S.
        "process failed with error: failed to connect to engine core",
        # 26 Dec: a model the Rust front end cannot serve images for.
        "process failed with error: failed to create chat/text backends",
    ],
)
def test_the_rust_front_end_s_fixed_start_up_failure_is_kept(message: str) -> None:
    line = RUST.format(level="ERROR", file="cmd/src/main.rs:154") + message

    assert feed_all(_rust_guard(), [line]) == [line]


def test_a_rust_start_up_failure_with_more_text_is_withheld() -> None:
    line = (
        RUST.format(level="ERROR", file="cmd/src/main.rs:154")
        + f"process failed with error: failed to connect to engine core {CANARY}"
    )

    assert feed_all(_rust_guard(), [line]) == [f"{MARK} 1 lines withheld by the privacy guard"]


def test_unprefixed_lines_after_a_rust_record_are_withheld() -> None:
    """A Display value with a newline, or a Rust panic, prints lines with no prefix at all."""
    lines = [
        RUST.format(level="ERROR", file="cmd/src/main.rs:154") + "process failed with error: Err(",
        f"    {CANARY}",
        "thread 'tokio-runtime-worker' panicked at src/text/src/lib.rs:10:5:",
        f"byte index 3 is not a char boundary; it is inside 'x' of `{CANARY}`",
    ]

    out = feed_all(_rust_guard(), lines)

    assert CANARY not in "\n".join(out)


def test_the_python_engine_core_lines_keep_their_own_rules_under_rust() -> None:
    core = (
        "(EngineCore_DP0 pid=9) INFO 12-26 10:00:00 [gpu_model_runner.py:3000] "
        "Model loading took 99 GiB"
    )
    request = CORE + f"Dumping scheduler output {CANARY}"

    out = feed_all(_rust_guard(), [core, request])

    assert out == [core, f"{MARK} 1 lines withheld by the privacy guard"]


def test_the_rust_rules_leave_the_python_front_end_s_guard_unchanged() -> None:
    python = ruleset_for(GLM54_VLLM)
    assert python is not None and python.rust_keep == () and not python.strict_plain
