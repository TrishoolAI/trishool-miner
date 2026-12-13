from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from trishool_miner.agent.engine import EngineController, EngineError
from trishool_miner.agent.engine import controlfile as cf

SETTINGS = {"served_model_name": "m", "max_model_len": 4096}


def engine_http(healthy: bool = True, model_id: str = "m") -> httpx.AsyncClient:
    def handler(req: httpx.Request) -> httpx.Response:
        if not healthy:
            raise httpx.ConnectError("down")
        if req.url.path == "/health":
            return httpx.Response(200)
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": model_id}]})
        if req.url.path == "/v1/completions":
            return httpx.Response(200, json={"choices": [{"text": "x"}]})
        return httpx.Response(404)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://engine:8000")


def make(
    tmp_path: Path, healthy: bool = True, model_id: str = "m", **kw: float
) -> EngineController:
    return EngineController(
        tmp_path / "data" / "engine" / "control",
        "http://engine:8000",
        tmp_path / "data",
        http=engine_http(healthy, model_id),
        poll_interval_s=0.01,
        **kw,
    )


async def test_start_writes_start_file(tmp_path: Path) -> None:
    c = make(tmp_path)
    md = tmp_path / "data" / "models" / "rel"
    await c.start(md, "rel", SETTINGS)
    start = cf.read_start(c.control_dir)
    assert start is not None
    assert start["generation"] == 1 and start["model_release_id"] == "rel"
    assert start["settings"] == SETTINGS and "argv" not in start
    assert c.model_release_id == "rel" and c.engine_settings == SETTINGS
    assert cf.validate_start(start, tmp_path / "data") is None


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
async def test_start_unwritable_control_dir(tmp_path: Path) -> None:
    c = make(tmp_path)
    c.control_dir.mkdir(parents=True)
    c.control_dir.chmod(0o500)
    try:
        with pytest.raises(EngineError) as ei:
            await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    finally:
        c.control_dir.chmod(0o700)
    assert ei.value.code == "engine_control_unwritable"
    assert isinstance(ei.value.__cause__, OSError)


async def test_start_rejects_bad_settings_and_foreign_dir(tmp_path: Path) -> None:
    c = make(tmp_path)
    md = tmp_path / "data" / "models" / "rel"
    with pytest.raises(EngineError) as ei:
        await c.start(md, "rel", {"trust_remote_code": False})
    assert ei.value.code == "engine_setting_not_allowed"
    with pytest.raises(EngineError):
        await c.start(tmp_path / "elsewhere", "rel", SETTINGS)
    assert cf.read_start(c.control_dir) is None


async def test_wait_ready_flow(tmp_path: Path) -> None:
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    assert not await c.is_ready()
    cf.write_state(c.control_dir, 1, cf.STARTING)
    cf.write_state(c.control_dir, 1, cf.READY, pid=5)
    await c.wait_ready(1)
    assert await c.is_ready()
    assert await c.served_model() == "m"


async def test_restart_bumps_generation_and_old_ready_does_not_count(tmp_path: Path) -> None:
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.READY)
    await c.restart("ops")
    start = cf.read_start(c.control_dir)
    assert start is not None and start["generation"] == 2
    assert not await c.is_ready()
    with pytest.raises(EngineError) as ei:
        await c.wait_ready(0.1)
    assert ei.value.code == "engine_start_timeout"
    cf.write_state(c.control_dir, 2, cf.READY)
    await c.wait_ready(1)


async def test_restart_before_start_fails(tmp_path: Path) -> None:
    with pytest.raises(EngineError):
        await make(tmp_path).restart("x")


async def test_crash_and_unhealthy(tmp_path: Path) -> None:
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.EXITED, exit_code=1)
    with pytest.raises(EngineError) as ei:
        await c.wait_ready(1)
    assert ei.value.code == "engine_crash"
    cf.write_state(c.control_dir, 1, cf.READY)
    sick = make(tmp_path, healthy=False)
    sick._generation = 1
    assert not await sick.is_ready()
    assert await sick.served_model() is None


async def test_startup_crash_reason_is_cleaned_and_carried_on_the_error(tmp_path: Path) -> None:
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    crash = {"reason": "kv_cache_too_small", "exit_code": 1, "text": "x", "numbers": {"p": 1}}
    cf.write_state(c.control_dir, 1, cf.EXITED, exit_code=1, crash=crash)

    with pytest.raises(EngineError) as ei:
        await c.wait_ready(1)

    assert ei.value.code == "engine_crash"
    assert ei.value.crash == {"reason": "kv_cache_too_small", "exit_code": 1}


async def test_a_crash_report_of_the_wrong_shape_is_dropped(tmp_path: Path) -> None:
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.EXITED, exit_code=1, crash={"reason": "free text"})

    with pytest.raises(EngineError) as ei:
        await c.wait_ready(1)

    assert ei.value.crash is None


async def test_unacknowledged_start_is_reissued_once(tmp_path: Path) -> None:
    c = make(tmp_path, ack_timeout_s=0.05)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    with pytest.raises(EngineError):
        await c.wait_ready(0.3)  # supervisor never answers
    start = cf.read_start(c.control_dir)
    assert start is not None and start["generation"] == 2


async def test_models_id_mismatch_is_not_ready(tmp_path: Path) -> None:
    c = make(tmp_path, model_id="other")
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.READY)
    assert await c.served_model() is None
    assert not await c.is_ready()
    with pytest.raises(EngineError) as ei:
        await c.wait_ready(0.1)
    assert ei.value.code == "engine_start_timeout"


# Model resume (D62): an engine an earlier agent process started.


async def started_and_ready(tmp_path: Path) -> Path:
    """What an earlier agent left: generation 3 of this load, ready."""
    earlier = make(tmp_path)
    md = tmp_path / "data" / "models" / "rel"
    await earlier.start(md, "rel", SETTINGS)
    for _ in range(2):
        await earlier.restart("test")
    cf.write_state(earlier.control_dir, 3, cf.READY, pid=5)
    return md


async def test_a_new_agent_adopts_the_engine_serving_the_same_load(tmp_path: Path) -> None:
    md = await started_and_ready(tmp_path)
    c = make(tmp_path)

    assert await c.adopt(md, "rel", SETTINGS) is True

    assert await c.is_ready() and c.model_release_id == "rel" and c.engine_settings == SETTINGS
    assert cf.read_start(c.control_dir)["generation"] == 3  # nothing restarted
    assert c.exit_error() is None


@pytest.mark.parametrize(
    "load",
    [
        ("rel", {"served_model_name": "m", "max_model_len": 8192}),  # other settings
        ("other", SETTINGS),  # another release
    ],
)
async def test_another_load_is_not_adopted(tmp_path: Path, load: tuple) -> None:
    md = await started_and_ready(tmp_path)
    c = make(tmp_path)

    assert await c.adopt(md, *load) is False
    assert not await c.is_ready()


async def test_after_a_reboot_nothing_is_adopted(tmp_path: Path) -> None:
    """The supervisor reports a stale start.json as idle at boot."""
    md = await started_and_ready(tmp_path)
    cf.write_state(tmp_path / "data" / "engine" / "control", 3, cf.IDLE)

    assert await make(tmp_path).adopt(md, "rel", SETTINGS) is False


async def test_an_engine_that_does_not_answer_is_not_adopted(tmp_path: Path) -> None:
    md = await started_and_ready(tmp_path)
    c = make(tmp_path, healthy=False)

    assert await c.adopt(md, "rel", SETTINGS) is False
    assert c.exit_error() is None and c.model_release_id is None


async def test_nothing_to_adopt_before_any_start(tmp_path: Path) -> None:
    c = make(tmp_path)

    assert await c.adopt(tmp_path / "data" / "models" / "rel", "rel", SETTINGS) is False


async def test_stop_asks_the_supervisor_to_end_the_engine_and_waits_for_it(
    tmp_path: Path,
) -> None:
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 2, cf.IDLE)  # how the supervisor answers generation 2

    await c.stop(timeout_s=5)

    start = cf.read_start(c.control_dir)
    assert start is not None and start["generation"] == 2 and start["stop"] is True
    assert start["model_dir"] is None
    assert c.exit_error() is None and await c.is_ready() is False
    assert c.model_release_id is None


async def test_an_older_supervisor_refusing_the_stop_still_counts_as_stopped(
    tmp_path: Path,
) -> None:
    """Supervisors from before the stop request refuse it as bad_model_dir, after ending the
    running engine (the generation changed): stopped either way."""
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 2, cf.EXITED, error="bad_model_dir")

    await c.stop(timeout_s=5)

    start = cf.read_start(c.control_dir)
    assert start is not None and cf.validate_start(start, tmp_path / "data") == "bad_model_dir"
    assert c.exit_error() is None


async def test_a_supervisor_that_never_answers_the_stop_times_out(tmp_path: Path) -> None:
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)

    with pytest.raises(EngineError) as err:
        await c.stop(timeout_s=0.05)

    assert err.value.code == "engine_stop_timeout"


async def test_the_running_model_folder_is_the_one_the_last_start_names(tmp_path: Path) -> None:
    """After an agent restart the box still knows which model folder the engine has open."""
    c = make(tmp_path)
    md = tmp_path / "data" / "models" / "rel"
    await c.start(md, "rel", SETTINGS)

    fresh = make(tmp_path)

    assert fresh.running_model_dir() == md
    cf.write_stop(c.control_dir, 2)
    assert fresh.running_model_dir() is None


@pytest.mark.parametrize("error", ["spawn_failed", "engine_file_failed"])
async def test_a_start_the_supervisor_refused_fails_with_its_reason_not_a_bare_crash(
    tmp_path: Path, error: str
) -> None:
    """Loud steps: the supervisor's own reason reaches the platform, never a bare engine_crash."""
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.EXITED, error=error)

    with pytest.raises(EngineError) as ei:
        await c.wait_ready(1)

    assert ei.value.code == error


# Box state: what the engine serves, read from the engine, never this process's memory.


async def test_a_new_agent_reads_the_release_the_engine_serves(tmp_path: Path) -> None:
    await started_and_ready(tmp_path)

    assert await make(tmp_path).serving_release() == "rel"


@pytest.mark.parametrize(
    ("state", "healthy", "listed"),
    [
        (cf.IDLE, True, "m"),  # a reboot: the supervisor reports idle
        (cf.STARTING, True, "m"),
        (cf.EXITED, True, "m"),
        (cf.READY, False, "m"),  # does not answer
        (cf.READY, True, "other"),  # /v1/models lists another name
    ],
)
async def test_an_engine_not_serving_its_last_start_serves_nothing(
    tmp_path: Path, state: str, healthy: bool, listed: str
) -> None:
    await started_and_ready(tmp_path)
    cf.write_state(tmp_path / "data" / "engine" / "control", 3, state)

    assert await make(tmp_path, healthy=healthy, model_id=listed).serving_release() == ""


async def test_a_stopped_engine_serves_nothing(tmp_path: Path) -> None:
    await started_and_ready(tmp_path)
    control = tmp_path / "data" / "engine" / "control"
    cf.write_stop(control, 4)
    cf.write_state(control, 4, cf.IDLE)

    assert await make(tmp_path).serving_release() == ""


async def test_a_ready_state_of_an_older_generation_serves_nothing(tmp_path: Path) -> None:
    """A restart was asked (generation 4) but the supervisor still reports generation 3."""
    await started_and_ready(tmp_path)
    cf.bump_generation(tmp_path / "data" / "engine" / "control")

    assert await make(tmp_path).serving_release() == ""


async def test_nothing_is_served_before_any_start(tmp_path: Path) -> None:
    assert await make(tmp_path).serving_release() == ""


async def test_start_progress_is_the_supervisor_s_report_for_this_start(tmp_path: Path) -> None:
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    report = {"phase": "loading_weights", "done": 3, "total": 8, "cpu_ticks": 40}
    cf.write_state(c.control_dir, 1, cf.STARTING, progress=report)

    assert await c.start_progress() == report


async def test_start_progress_of_an_older_start_or_none_is_empty(tmp_path: Path) -> None:
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    before = await c.start_progress()
    await c.restart("settings")
    cf.write_state(c.control_dir, 1, cf.STARTING, progress={"phase": "compiling"})

    assert before == {} and await c.start_progress() == {}


async def test_crash_report_is_the_supervisor_s_cleaned_report_for_this_start(
    tmp_path: Path,
) -> None:
    """A crash the engine was restarted from while serving (last_crash), or the one it exited
    with: codes and numbers only, whatever the file held."""
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    serving = {"reason": "nccl_error", "exit_code": 1, "phase": "api_up", "text": "x"}
    cf.write_state(c.control_dir, 1, cf.STARTING, last_crash=serving)

    first = c.crash_report()
    cf.write_state(c.control_dir, 1, cf.EXITED, crash={"reason": "cuda_error", "exit_code": 1})

    assert first == {"reason": "nccl_error", "exit_code": 1, "phase": "api_up"}
    assert c.crash_report() == {"reason": "cuda_error", "exit_code": 1}


async def test_crash_report_of_another_start_is_none(tmp_path: Path) -> None:
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    await c.restart("settings")
    cf.write_state(c.control_dir, 1, cf.EXITED, crash={"reason": "cuda_error", "exit_code": 1})

    assert c.crash_report() is None


@pytest.mark.parametrize("state", [cf.READY, cf.EXITED])
async def test_an_old_crash_is_never_shown_as_the_cause_of_a_later_one(
    tmp_path: Path, state: str
) -> None:
    """Review of #79: the crash an automatic restart came from belongs to that restart only."""
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    old = {"reason": "nccl_error", "exit_code": 1, "phase": "api_up"}
    cf.write_state(c.control_dir, 1, state, last_crash=old)

    assert c.crash_report() is None


async def test_restart_report_is_this_start_s_count_and_last_crash_cleaned(tmp_path: Path) -> None:
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    crash = {"reason": "cuda_error", "exit_code": 1, "phase": "api_up", "text": "x"}
    cf.write_state(c.control_dir, 1, cf.READY, restarts={"run": "a1", "count": 2, "crash": crash})

    assert c.restart_report() == (
        "1:a1",
        2,
        {"reason": "cuda_error", "exit_code": 1, "phase": "api_up"},
    )


@pytest.mark.parametrize(
    "restarts",
    [
        None,
        {"run": "a1", "count": "2", "crash": {}},
        {"run": "a1", "count": 1},
        {"count": 1, "crash": {"reason": "cuda_error", "exit_code": 1}},
        {"run": "not hex!", "count": 1, "crash": {"reason": "cuda_error", "exit_code": 1}},
        {"run": "a" * 40, "count": 1, "crash": {"reason": "cuda_error", "exit_code": 1}},
    ],
)
async def test_restart_report_of_none_or_a_bad_record_is_none(
    tmp_path: Path, restarts: Any
) -> None:
    c = make(tmp_path)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.READY, restarts=restarts)

    assert c.restart_report() is None


# Warm-up (12 Dec 2026, Phala CPU run): a fresh engine's first answers can take longer than the
# platform waits for one (about 20 s on a 4-vCPU CPU box), so customers saw `model_unavailable`
# for minutes after the box said it served. The box counts its engine ready only once it has
# answered one short warm-up request of its own: a fixed prompt, never a customer's.


def warm_up_http(answers: list[int], seen: list[dict[str, Any]]) -> httpx.AsyncClient:
    """Healthy engine whose warm-up answers come from `answers` in order (the last repeats)."""

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200)
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        if req.url.path == "/v1/completions":
            import json as _json

            seen.append(_json.loads(req.content))
            code = answers[min(len(seen), len(answers)) - 1]
            return httpx.Response(code, json={"choices": [{"text": "x"}]})
        return httpx.Response(404)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://engine:8000")


def warm_up_controller(tmp_path: Path, answers: list[int], seen: list[dict[str, Any]]):
    return EngineController(
        tmp_path / "data" / "engine" / "control",
        "http://engine:8000",
        tmp_path / "data",
        http=warm_up_http(answers, seen),
        poll_interval_s=0.01,
    )


async def test_the_engine_is_ready_only_after_answering_one_warm_up_request(
    tmp_path: Path,
) -> None:
    seen: list[dict[str, Any]] = []
    c = warm_up_controller(tmp_path, [200], seen)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.READY, pid=5)
    await c.wait_ready(1)
    assert len(seen) == 1
    body = seen[0]
    assert body["model"] == "m"
    assert body["prompt"] == "Hello"  # fixed; nothing a customer sent
    assert 1 <= body["max_tokens"] <= 16
    await c.wait_ready(1)  # already warm: no second warm-up for the same engine
    assert len(seen) == 1


async def test_a_failed_warm_up_is_tried_again_until_the_engine_answers(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    c = warm_up_controller(tmp_path, [503, 500, 200], seen)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.READY, pid=5)
    await c.wait_ready(1)
    assert len(seen) == 3


async def test_an_engine_that_never_answers_its_warm_up_is_not_ready(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    c = warm_up_controller(tmp_path, [503], seen)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.READY, pid=5)
    with pytest.raises(EngineError) as ei:
        await c.wait_ready(0.2)
    assert ei.value.code == "engine_start_timeout"
    assert seen  # it did try


async def test_a_restarted_engine_is_warmed_up_again(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    c = warm_up_controller(tmp_path, [200], seen)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.READY, pid=5)
    await c.wait_ready(1)
    await c.restart("test")
    cf.write_state(c.control_dir, 2, cf.READY, pid=6)
    await c.wait_ready(1)
    assert len(seen) == 2


async def test_a_cold_cpu_engine_gets_long_enough_for_its_first_answer(tmp_path: Path) -> None:
    """Phala CPU retest (13 Dec 2026): on a 4-vCPU tdx.large the engine's first answer took
    156 s, later ones 0.9 s (engine-only debug VM, same image). The box gave each warm-up try at
    most 120 s, so the first answer never finished and the box sat in "engine starting". One
    try now waits up to 15 minutes (never past the start deadline)."""
    timeouts: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/completions":
            timeouts.append(req.extensions["timeout"]["read"])
            return httpx.Response(200, json={"choices": [{"text": "x"}]})
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        return httpx.Response(200)

    c = EngineController(
        tmp_path / "data" / "engine" / "control",
        "http://engine:8000",
        tmp_path / "data",
        http=httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://engine:8000"
        ),
        poll_interval_s=0.01,
    )
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.READY, pid=5)
    await c.wait_ready(3600)
    assert timeouts and timeouts[0] >= 600  # well past the 156 s measured
    c2 = warm_up_controller(tmp_path / "b", [200], [])
    await c2.start(tmp_path / "b" / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c2.control_dir, 1, cf.READY, pid=5)
    await c2.wait_ready(1)  # a short deadline still bounds the try
