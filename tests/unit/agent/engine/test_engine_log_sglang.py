"""The guarded engine log on SGLang 1.0.1: real lines from a sealed-box test run pass, the canary
markers (a prompt, a JSON schema) never do, access lines keep only SGLang's own routes, and an
unaudited SGLang version or unknown engine shows nothing."""

import pytest

from trishool_miner.agent.engine import engine_log
from trishool_miner.agent.engine.engine_log import (
    MARK,
    REDRAW_EVERY_S,
    LogGuard,
    installed_engine_version,
)
from trishool_miner.agent.engine.engine_log_rules import (
    RULESETS,
    SGLANG_RULESETS,
    ruleset_for,
    ruleset_for_engine,
)

RULES = SGLANG_RULESETS["1.0.1"]
CANARIES = ("CANARY_PROMPT_7f3", "CANARY_SCHEMA_7f3", "nonsense_type")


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


def withheld(count: int) -> str:
    return f"{MARK} {count} lines withheld by the privacy guard"


# Start-up and serving lines as a sealed box printed them under our logging config (SGLang 1.0.0
# run, the same shapes as 1.0.1; the container runtime's timestamps removed, server_args cut).
REAL_STARTUP = [
    "[2026-12-24 00:27:45] Warning: You are sending unauthenticated requests to the HF Hub. "
    "Please set a HF_TOKEN to enable higher rate limits and faster downloads.",
    "[2026-12-24 00:27:46] Attention backend not specified. Use fa3 backend by default.",
    "[2026-12-24 00:27:50 MainProcess] INFO [engine.py:1256] server_args={'model_path': "
    "'Qwen/Qwen3-1.7B', 'tokenizer_path': 'Qwen/Qwen3-1.7B', 'tokenizer_mode': 'auto', "
    "'context_length': 8192, 'api_key': None, 'admin_api_key': None}",
    "[2026-12-24 00:27:53 MainProcess] INFO [template_manager.py:201] Using default HuggingFace "
    "chat template with detected content format: string",
    "[2026-12-24 00:27:53 MainProcess] INFO [template_manager.py:226] Auto-detected template "
    "features: reasoning_config=ReasoningToggleConfig(toggle_param='enable_thinking', "
    "default_enabled=True, special_case=None, effort_kwarg=None), reasoning_parser=qwen3, "
    "tool_call_parser=qwen",
    "[2026-12-24 00:28:00 Process-1] INFO [bootstrap.py:114] Init parallel begin.",
    "[2026-12-24 00:28:00 Process-1] INFO [bootstrap.py:202] Init parallel ends. elapsed=0.75 s",
    "[2026-12-24 00:28:05 Process-1] INFO [model_runner.py:1375] Load weight begin. "
    "avail mem=77.79 GB",
    "[2026-12-24 00:28:06 Process-1] INFO [log_utils.py:285] Using model weights format "
    "['*.safetensors']",
    "[2026-12-24 00:28:29 Process-1] WARNING [qwen3.py:955] Parameter lm_head.weight not found "
    "in params_dict",
    "Multi-thread loading shards: 100% Completed | 2/2 [00:00<00:00,  3.71it/s]",
    "[2026-12-24 00:28:29 Process-1] INFO [model_runner.py:1483] Load weight end. elapsed=23.30 s,"
    " type=Qwen3ForCausalLM, avail mem=74.52 GB, mem usage=3.28 GB.",
    "[2026-12-24 00:28:30 Process-1] INFO [memory_pool.py:2052] KV Cache is allocated. dtype: "
    "torch.bfloat16, #tokens: 573712, K size: 30.64 GB, V size: 30.64 GB",
    "[2026-12-24 00:29:01 Process-1] INFO [cuda_graph_setup.py:738] Capture target prefill CUDA "
    "graph end. elapsed=30.77 s, mem usage=0.89 GB, avail mem=12.07 GB.",
    "[2026-12-24 00:29:05 Process-1] INFO [scheduler.py:1346] max_total_num_tokens=573712, "
    "chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=4096, "
    "context_len=8192, available_gpu_mem=12.02 GB",
    "[2026-12-24 00:29:05 Process-1] INFO [kv_events.py:459] Starting ZMQ publisher thread",
    "[2026-12-24 00:29:05 MainProcess] INFO [engine.py:1176] Engine startup timings (s): "
    "load_weight=23.30, kv_cache_allocation=0.48, scheduler_e2e=65.70",
    "[2026-12-24 00:29:05] INFO:     Uvicorn running on http://127.0.0.1:30000 "
    "(Press CTRL+C to quit)",
    "[2026-12-24 00:29:05] INFO:     Started server process [1]",
    "[2026-12-24 00:29:05] INFO:     Waiting for application startup.",
    "[2026-12-24 00:29:05 MainProcess] INFO [serving_chat.py:432] Using default chat sampling "
    "params from model generation config: {'temperature': 0.6, 'top_k': 20, 'top_p': 0.95}",
    "[2026-12-24 00:29:05] INFO:     Application startup complete.",
    '[2026-12-24 00:29:08] INFO:     127.0.0.1:42818 - "GET /health HTTP/1.1" 503 Service '
    "Unavailable",
    "[2026-12-24 00:29:19 MainProcess] INFO [http_server.py:2621] The server is fired up and "
    "ready to roll!",
]
REAL_SERVING = [
    "[2026-12-24 00:29:24 Process-1] INFO [metrics_reporter.py:809] Prefill batch, #new-seq: 1, "
    "#new-token: 5361, #cached-token: 0, token usage: 0.01, #running-req: 0, #queue-req: 0",
    '[2026-12-24 00:29:24] INFO:     127.0.0.1:52574 - "POST /v1/chat/completions HTTP/1.1" 200 OK',
    "[2026-12-24 00:29:25 Process-1] INFO [metrics_reporter.py:1065] Decode batch, "
    "#running-req: 1, #token: 48, token usage: 0.00, cuda graph: True, "
    "gen throughput (token/s): 2.02, #queue-req: 0",
    '[2026-12-24 00:29:31] INFO:     127.0.0.1:43778 - "POST /tokenize HTTP/1.1" 400 Bad Request',
    "[2026-12-24 00:29:31 MainProcess] WARNING [http_server.py:891] Endpoint '/get_server_info' "
    "is deprecated and will be removed in a future version. Please use '/server_info' instead.",
    '[2026-12-24 00:29:32] INFO:     127.0.0.1:43860 - "GET /metrics HTTP/1.1" 200 OK',
]
# The live canary: a bad JSON schema. SGLang printed it whole, then the grammar error that quotes
# the schema's values, its continuation on a line of its own. 1.0.0 logged that error from
# schedule_batch.py:1662; 1.0.1 logs the same text from req.py:1698, so it is shown there.
REAL_CANARY = [
    "[2026-12-24 00:29:32 Process-1] ERROR [xgrammar_backend.py:389] Hit invalid json_schema: "
    'key_string=\'{"type": "object", "properties": {"CANARY_SCHEMA_7f3": {"type": '
    "\"nonsense_type\"}}}', e=RuntimeError('[00:29:32] /project/cpp/json_schema_converter.cc:4175:"
    ' Unsupported type "nonsense_type"',
    "[2026-12-24 00:29:32 Process-1] ERROR [req.py:1698] Failed to compile json "
    "grammar: [00:29:32] /project/cpp/json_schema_converter.cc:4175: Unsupported type "
    '"nonsense_type"',
    ", self.rid='e3fdcc9ffc0c475d87b2a8d4a865fbbd'",
]

# Lines in the shapes the SGLang 1.0.1 audit found can carry request text
# (docs/sglang_log_audit.md).
H = "[2026-12-24 00:29:32 Process-1] {level} [{file}] "
REQUEST_BEARING = [
    H.format(level="ERROR", file="xgrammar_backend.py:411")
    + "Hit invalid json_schema: key_string='{\"CANARY_SCHEMA_7f3\": 1}', e=None",
    H.format(level="ERROR", file="xgrammar_backend.py:440")
    + "Hit invalid regex: key_string='^CANARY_PROMPT_7f3 [a-z]+$', e=None",
    H.format(level="ERROR", file="llguidance_backend.py:275")
    + "Hit invalid json_schema: key_string='CANARY_SCHEMA_7f3', e=None",
    H.format(level="ERROR", file="req.py:1698")
    + "Failed to compile json grammar: CANARY_SCHEMA_7f3, self.rid='r1'",
    H.format(level="ERROR", file="scheduler.py:4621")
    + "Failed to compile regex grammar: CANARY_PROMPT_7f3, req.rid='r1'",
    "[2026-12-24 00:27:50 MainProcess] INFO [engine.py:1256] server_args={'model_path': 'm', "
    "'api_key': 'fake key CANARY_PROMPT_7f3'}",
    H.format(level="WARNING", file="serving_chat.py:1")
    + "bad request input_value='CANARY_PROMPT_7f3'",
    H.format(level="WARNING", file="x.py:1") + "fetch https://example.com/CANARY_PROMPT_7f3.png",
    '{"messages": [{"role": "user", "content": "CANARY_PROMPT_7f3"}]}',
    H.format(level="WARNING", file="req.py:1399")
    + "req r1: invalid stop_regex 'CANARY_PROMPT_7f3' (bad escape); aborting the request",
    H.format(level="ERROR", file="batch_result_processor.py:971")
    + "Grammar accept_token failed for req r1 with token 5: Key string: CANARY_SCHEMA_7f3",
    H.format(level="ERROR", file="watchdog.py:162")
    + "Scheduler watchdog debug info: reqs=[Req(rid=r1, input_ids=[1, 2], output_ids=[3])]",
    H.format(level="ERROR", file="grammar_manager.py:123")
    + "Grammar compilation raised an exception: ('json', 'CANARY_SCHEMA_7f3')",
    H.format(level="WARNING", file="qwen3_coder_detector.py:140")
    + "Parsed value 'CANARY_PROMPT_7f3' of parameter 'city' is not valid JSON",
    H.format(level="INFO", file="internlm_detector.py:114")
    + "[InternLM Tool Call] Parsed tool call #1: get_weather {'city': 'CANARY_PROMPT_7f3'}",
    H.format(level="ERROR", file="serving_chat.py:4013")
    + "Tool call parsing error: invalid boolean: CANARY_PROMPT_7f3",
    H.format(level="INFO", file="serving_base.py:160")
    + "DS32EncodingError: Invalid message for role user: CANARY_PROMPT_7f3",
    H.format(level="ERROR", file="http_server.py:1065")
    + "[http_server] Error: stop string CANARY_PROMPT_7f3 is too long",
    "[2026-12-24 00:29:32] Receive: obj=GenerateReqInput(text='CANARY_PROMPT_7f3')",
    '[2026-12-24 00:29:32] {"timestamp": "t", "event": "request.finished", "out": "CANARY"}',
]


def test_sglang_start_up_lines_pass_as_printed() -> None:
    assert feed_all(LogGuard(RULES, Clock()), REAL_STARTUP) == REAL_STARTUP


def test_sglang_serving_lines_pass_as_printed() -> None:
    assert feed_all(LogGuard(RULES, Clock()), REAL_SERVING) == REAL_SERVING


def test_the_live_bad_schema_canary_never_passes() -> None:
    guard = LogGuard(RULES, Clock())

    out = feed_all(guard, [*REAL_CANARY, REAL_SERVING[0]])

    assert out == [withheld(3), REAL_SERVING[0]]


@pytest.mark.parametrize("line", REQUEST_BEARING)
def test_a_request_bearing_sglang_line_is_withheld_and_counted(line: str) -> None:
    out = feed_all(LogGuard(RULES, Clock()), [line])

    assert out == [withheld(1)]


def test_the_canary_markers_never_pass_in_a_whole_stream() -> None:
    """The canary: the real run, request-bearing lines among useful ones, in any order."""
    stream = [
        *REAL_STARTUP,
        *REAL_CANARY,
        *REAL_SERVING,
        *REQUEST_BEARING,
        *REAL_SERVING,
        *REQUEST_BEARING[::-1],
    ]

    out = feed_all(LogGuard(RULES, Clock()), stream)

    assert not [kept for kept in out if any(canary in kept for canary in CANARIES)]
    assert set(REAL_STARTUP + REAL_SERVING) <= set(out)


@pytest.mark.parametrize(
    "path",
    [
        "/v1/responses/CANARY_PROMPT_7f3",
        "/v1/models/CANARY_PROMPT_7f3",
        "/health?q=CANARY_PROMPT_7f3",
        "/CANARY_PROMPT_7f3",
    ],
)
def test_an_access_line_keeps_only_sglang_s_own_fixed_routes(path: str) -> None:
    line = f'[2026-12-24 00:29:32] INFO:     127.0.0.1:43862 - "GET {path} HTTP/1.1" 404 Not Found'

    out = feed_all(LogGuard(RULES, Clock()), [line])

    assert out == [
        f'[2026-12-24 00:29:32] INFO:     127.0.0.1:43862 - "GET {MARK} path withheld HTTP/1.1"'
        " 404 Not Found"
    ]


def test_a_cuda_graph_progress_bar_is_kept_at_most_every_few_seconds() -> None:
    """tqdm redraws with `\r`: no header, never request text (SGLang's bars count shapes)."""
    clock = Clock()
    guard = LogGuard(RULES, clock)
    bar = "Capturing batches (bs={bs} avail_mem=12.07 GB):  {pct}%|#  | {n}/36 [00:00<00:20]"

    first = guard.feed(bar.format(bs=256, pct=0, n=0), "\r")
    held = guard.feed(bar.format(bs=248, pct=3, n=1), "\r")
    clock.now += REDRAW_EVERY_S
    later = guard.tick()

    assert (first, held, later) == (
        [bar.format(bs=256, pct=0, n=0)],
        [],
        [bar.format(bs=248, pct=3, n=1)],
    )


def test_a_scheduler_crash_keeps_frames_and_type_never_its_message() -> None:
    """SGLang logs a whole traceback as one record: only its first line has the header."""
    guard = LogGuard(RULES, Clock())
    lines = [
        "[2026-12-24 00:30:00 Process-1] ERROR [scheduler.py:3301] Scheduler hit an exception: "
        "Traceback (most recent call last):",
        '  File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 3296, in run',
        "    scheduler.event_loop_overlap()",
        "    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^",
        "ValueError: 1 validation error for ChatCompletionRequest",
        "  Input should be a valid string [input_value='CANARY_PROMPT_7f3']",
        REAL_SERVING[0],
    ]

    out = feed_all(guard, lines)

    assert out == [
        lines[0],
        lines[1],
        f"{withheld(2)}",
        f"ValueError: {MARK} message withheld",
        withheld(1),
        REAL_SERVING[0],
    ]


def test_a_cuda_out_of_memory_crash_shows_its_reason() -> None:
    line = (
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a "
        "total capacity of 79.19 GiB of which 1.12 GiB is free."
    )

    assert feed_all(LogGuard(RULES, Clock()), [line]) == [line]


# Rules per engine and version, picked by the engine's own name and version.


@pytest.mark.parametrize(
    ("engine", "version", "expected"),
    [
        ("sglang", "1.0.1", RULES),
        ("vllm", "0.35.0", RULESETS["0.35.0"]),
        ("sglang", "1.0.0", None),
        ("sglang", "0.35.0", None),
        ("vllm", "1.0.1", None),
        ("sglang", None, None),
        ("other", "1.0.1", None),
    ],
)
def test_a_ruleset_is_picked_by_engine_and_exact_version(
    engine: str, version: str | None, expected: object
) -> None:
    assert ruleset_for_engine(engine, version) is expected


def test_the_vllm_only_lookup_still_answers_for_vllm() -> None:
    assert ruleset_for("0.35.0") is RULESETS["0.35.0"]
    assert ruleset_for("1.0.1") is None


def test_an_unaudited_sglang_version_shows_nothing() -> None:
    guard = LogGuard(ruleset_for_engine("sglang", "1.0.2"), Clock())

    out = feed_all(guard, REAL_STARTUP[:3])

    assert out == [withheld(3)]


def test_the_installed_sglang_version_comes_from_package_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []
    monkeypatch.setattr(
        engine_log.importlib.metadata, "version", lambda name: asked.append(name) or "1.0.1"
    )

    assert installed_engine_version("sglang") == "1.0.1"
    assert asked == ["sglang"]
