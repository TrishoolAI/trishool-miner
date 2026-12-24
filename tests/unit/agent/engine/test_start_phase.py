"""The engine's start-up phase from its progress bars (out-of-step N2): a word from a fixed list and
two numbers, never engine text. Lines are vLLM's as printed at WARNING level (tqdm bars)."""

from __future__ import annotations

from pathlib import Path

import pytest

from trishool_miner.agent.engine.start_phase import StartPhase, engine_cpu_ticks

SHARDS = "Loading safetensors checkpoint shards:  45% Completed | 9/20 [00:12<00:15,  1.40s/it]"
GRAPHS = (
    "Capturing CUDA graphs (mixed prefill-decode, PIECEWISE):  67%|######6   | 45/67 [00:10<00:05]"
)


def test_a_new_start_is_process_started() -> None:
    assert StartPhase().report() == {"phase": "process_started"}


@pytest.mark.parametrize(
    ("line", "report"),
    [
        (SHARDS, {"phase": "loading_weights", "done": 9, "total": 20}),
        (SHARDS.replace("9/20", "20/20"), {"phase": "weights_loaded", "done": 20, "total": 20}),
        (GRAPHS, {"phase": "capturing_graphs", "done": 45, "total": 67}),
        (
            "Capturing CUDA graph shapes:  10%|#   | 7/67",
            {"phase": "capturing_graphs", "done": 7, "total": 67},
        ),
        ("INFO torch.compile takes 12.3 s in total", {"phase": "compiling"}),
        ("INFO GPU KV cache size: 1,234,567 tokens", {"phase": "kv_cache_ready"}),
        # vLLM 0.34.0's own INFO wording (read in its source at the tag)
        (
            "INFO [gpu_model_runner.py] Model loading took 51.24 GiB and 120.5 seconds",
            {"phase": "weights_loaded"},
        ),
        (
            "INFO [default_loader.py] Loading weights took 98.10 seconds",
            {"phase": "weights_loaded"},
        ),
        ("INFO [backends.py] Dynamo bytecode transform time: 12.31 s", {"phase": "compiling"}),
        (
            "INFO [backends.py] Compiling a graph for compile range (1, 8192) takes 20.1 s",
            {"phase": "compiling"},
        ),
        ("INFO [monitor.py] torch.compile took 41.20 s in total", {"phase": "compiling"}),
        (
            "INFO [kv_cache_utils.py] CUDA KV cache size: 1,234,567 tokens, "
            "Maximum concurrency for 4,096 tokens per request: 301.41x",
            {"phase": "kv_cache_ready"},
        ),
    ],
)
def test_a_progress_line_sets_the_phase_and_its_counter(line: str, report: dict) -> None:
    phase = StartPhase()

    phase.feed(line)

    assert phase.report() == report


def test_an_unknown_line_keeps_the_last_phase() -> None:
    phase = StartPhase()
    phase.feed(SHARDS)

    phase.feed("WARNING something the engine said about /weights/secret-name")

    assert phase.report() == {"phase": "loading_weights", "done": 9, "total": 20}


def test_api_up_is_said_by_the_supervisor_once_ready() -> None:
    phase = StartPhase()
    phase.feed(GRAPHS)

    phase.ready()

    assert phase.report() == {"phase": "api_up"}


def test_lines_after_ready_are_never_read() -> None:
    phase = StartPhase()
    phase.ready()

    phase.feed(SHARDS)

    assert phase.report() == {"phase": "api_up"}


@pytest.mark.parametrize("counter", ["99999999999/2", "3/0", "5/4"])
def test_a_counter_out_of_range_is_left_out(counter: str) -> None:
    phase = StartPhase()

    phase.feed(f"Loading safetensors checkpoint shards: 1% Completed | {counter}")

    assert phase.report() == {"phase": "loading_weights"}


# ---- the engine's CPU time: a sign of life that needs no engine line ----------------------------


def stat(pid: int, session: int, utime: int, stime: int, cutime: int = 0, cstime: int = 0) -> str:
    rest = [0] * 30
    return (
        f"{pid} (python3 a b) S 1 {session} {session} 0 -1 4194560 1 0 0 0 "
        f"{utime} {stime} {cutime} {cstime} " + " ".join(map(str, rest))
    )


def test_cpu_ticks_add_up_the_engine_session_only(tmp_path: Path) -> None:
    """The supervisor polls all the time: its own ticks would hide an engine that hung."""
    for pid, session, ticks in [(1, 1, (500, 500)), (40, 40, (100, 20)), (41, 40, (7, 3))]:
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(stat(pid, session, *ticks))
    (tmp_path / "self").mkdir()
    (tmp_path / "self" / "stat").write_text("not a pid")

    assert engine_cpu_ticks(40, tmp_path) == 130


def test_a_process_that_ends_while_it_is_read_is_skipped(tmp_path: Path) -> None:
    (tmp_path / "40").mkdir()
    (tmp_path / "40" / "stat").write_text(stat(40, 40, 10, 0))
    (tmp_path / "41").mkdir()  # gone: no stat file

    assert engine_cpu_ticks(40, tmp_path) == 10


def test_the_phase_lists_agree_everywhere() -> None:
    """The supervisor's phases, the crash report's and the protocol's are one list."""
    from trishool_miner.agent.engine import crash_reason
    from trishool_miner.agent.engine.start_phase import _PATTERNS
    from trishool_miner.protocol.messages import ENGINE_PHASES

    said = {phase for phase, _, _ in _PATTERNS} | {"process_started", "weights_loaded", "api_up"}

    assert said == set(ENGINE_PHASES) == set(crash_reason.PHASES)


def sglang_phases(lines: list[str]) -> list[dict[str, object]]:
    phase = StartPhase(engine="sglang")
    seen: list[dict[str, object]] = []
    for line in lines:
        phase.feed(line)
        if not seen or seen[-1] != phase.report():
            seen.append(phase.report())
    return seen


def test_sglang_s_real_start_up_gives_its_phases_and_shard_counter() -> None:
    """TEE test 24 Dec: weights (n/N), KV pool, two counted graph bars, then the API."""
    from tests.unit.agent.engine.sglang_lines import STARTUP

    assert sglang_phases(STARTUP) == [
        {"phase": "process_started"},
        {"phase": "loading_weights"},
        {"phase": "loading_weights", "done": 0, "total": 2},
        {"phase": "loading_weights", "done": 1, "total": 2},
        {"phase": "weights_loaded", "done": 2, "total": 2},
        {"phase": "weights_loaded"},
        {"phase": "kv_cache_ready"},
        {"phase": "capturing_graphs"},
        {"phase": "capturing_graphs", "done": 0, "total": 58},
        {"phase": "capturing_graphs", "done": 21, "total": 58},
        {"phase": "capturing_graphs"},
        {"phase": "capturing_graphs", "done": 1, "total": 36},
        {"phase": "api_up"},
    ]


def test_vllm_does_not_read_sglang_s_lines() -> None:
    """vLLM's phases stay exactly as they were: SGLang's wording is read only for SGLang."""
    phase = StartPhase()

    phase.feed("[2026-12-24 00:29:05] INFO:     Uvicorn running on http://0.0.0.0:8000")
    phase.feed("Multi-thread loading shards:  50% Completed | 1/2")

    assert phase.report() == {"phase": "process_started"}
