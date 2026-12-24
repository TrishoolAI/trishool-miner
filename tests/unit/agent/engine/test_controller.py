from __future__ import annotations

import asyncio
import json
import logging
import os
import time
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


async def test_restarting_is_the_supervisor_s_own_restart_of_this_start(tmp_path: Path) -> None:
    """GPU-4: `starting` with the crash it came from is the supervisor's automatic restart."""
    c = make(tmp_path)
    assert not c.restarting()  # nothing started
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    crash = {"reason": "unknown", "exit_code": 0, "phase": "api_up"}

    cf.write_state(c.control_dir, 1, cf.STARTING, last_crash=crash)
    assert c.restarting()
    for state, kw in [
        (cf.STARTING, {}),  # a first start, no crash behind it
        (cf.READY, {}),
        (cf.EXITED, {"crash": crash}),
    ]:
        cf.write_state(c.control_dir, 1, state, **kw)
        assert not c.restarting(), state
    cf.write_state(c.control_dir, 0, cf.STARTING, last_crash=crash)  # an older start's
    assert not c.restarting()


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


async def test_a_running_warm_up_is_never_cut_before_the_start_deadline(tmp_path: Path) -> None:
    """Phala CPU retest (13 Dec 2026): on a 4-vCPU tdx.large the engine's first answer took
    156 s, later ones 0.9 s (engine-only debug VM, same image). The box gave each warm-up try at
    most 120 s, so the first answer never finished and the box sat in "engine starting". A try now
    waits for as long as the start deadline allows, with no shorter cut."""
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
    assert timeouts and timeouts[0] >= 3500  # the whole start deadline, not a per-try cut
    c2 = warm_up_controller(tmp_path / "b", [200], [])
    await c2.start(tmp_path / "b" / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c2.control_dir, 1, cf.READY, pid=5)
    await c2.wait_ready(1)  # a short deadline still bounds the try


async def test_a_dev_first_try_cut_then_the_next_try_waits_to_the_deadline(tmp_path: Path) -> None:
    """Dev test aid (TRISHOOL_WARM_UP_FIRST_TRY_S): the first warm-up try
    of a start is cut at the set time, so a retest sees a cut try in the box's steps and log; the
    next try waits for the whole start deadline and the box comes up."""
    timeouts: list[float] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/completions":
            timeouts.append(req.extensions["timeout"]["read"])
            if len(timeouts) == 1:
                raise httpx.ReadTimeout("cut", request=req)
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
        warm_up_first_try_s=120.0,
    )
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.READY, pid=5)
    await c.wait_ready(3600)
    assert timeouts[0] == 120.0
    assert len(timeouts) == 2 and timeouts[1] >= 3500


# Start-up steps: the box shows each step between
# Weights verified and Live: engine up (ready and its health probe passed), each warm-up try, a
# try that was cut, warmed up. The warm-up only ever starts once the engine is up.


def steps_of(c: EngineController) -> list[tuple[str, dict[str, Any]]]:
    seen: list[tuple[str, dict[str, Any]]] = []

    async def on_step(step: str, detail: dict[str, Any]) -> None:
        seen.append((step, detail))

    c.on_step = on_step
    return seen


async def test_a_start_reports_engine_up_then_its_warm_up_tries_in_order(tmp_path: Path) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/completions":
            if req.extensions["timeout"]["read"] == 120.0:
                raise httpx.ReadTimeout("cut", request=req)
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
        warm_up_first_try_s=120.0,
    )
    seen = steps_of(c)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.READY, pid=5)

    await c.wait_ready(3600)

    assert [step for step, _ in seen] == [
        "engine_up",
        "warm_up",
        "warm_up_cut",
        "warm_up",
        "warmed_up",
    ]
    assert seen[1][1] == {"attempt": 1}
    assert seen[2][1]["attempt"] == 1 and seen[2][1]["reason"] == "timeout"
    assert isinstance(seen[2][1]["after_ms"], int)
    assert seen[3][1] == {"attempt": 2}
    assert seen[4][1]["attempt"] == 2 and isinstance(seen[4][1]["took_ms"], int)


async def test_engine_up_is_reported_once_per_engine_and_again_after_a_restart(
    tmp_path: Path,
) -> None:
    c = warm_up_controller(tmp_path, [200], [])
    seen = steps_of(c)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.READY, pid=5)
    await c.wait_ready(1)
    await c.wait_ready(1)
    await c.restart("test")
    cf.write_state(c.control_dir, 2, cf.READY, pid=6)

    await c.wait_ready(1)

    assert [step for step, _ in seen].count("engine_up") == 2


async def test_an_engine_that_refuses_its_warm_up_is_retried_without_a_step_per_retry(
    tmp_path: Path,
) -> None:
    """A refusal (still loading) is retried every poll; only a cut try is a step of its own."""
    c = warm_up_controller(tmp_path, [503, 500, 200], [])
    seen = steps_of(c)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.READY, pid=5)

    await c.wait_ready(1)

    assert [step for step, _ in seen] == ["engine_up", "warm_up", "warmed_up"]
    assert seen[2][1]["attempt"] == 3


async def test_no_warm_up_step_before_the_engine_is_up(tmp_path: Path) -> None:
    c = warm_up_controller(tmp_path, [200], [])
    seen = steps_of(c)
    await c.start(tmp_path / "data" / "models" / "rel", "rel", SETTINGS)
    cf.write_state(c.control_dir, 1, cf.STARTING, pid=5)

    with pytest.raises(EngineError):
        await c.wait_ready(0.1)

    assert seen == []


# Burst warm-up (13 Dec 2026): the first 8-wide burst about 50 s after the engine
# was ready got no first token within 20 s; a later burst was fine. Cold batch shapes are compiled
# on first use, so after the one-request warm-up the box also runs its declared width of short
# streamed requests at once, plus one long prompt, before it counts the engine ready. It is
# bounded, and a failed burst never keeps the box from reporting: the platform's check decides.


def burst_http(
    seen: list[dict[str, Any]],
    *,
    stream_code: int = 200,
    hold: asyncio.Event | None = None,
    live: list[int] | None = None,
    release_at: int = 0,
) -> httpx.AsyncClient:
    """Healthy engine. Plain completions answer 200; streamed ones answer `stream_code` with two
    chunks. With `hold`, every streamed request waits for it (so the test sees them all at once);
    `live` records how many streamed requests were in the engine at the same time; `hold` is set
    once `release_at` of them are in at once."""
    now = [0]

    async def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200)
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        if req.url.path == "/v1/completions":
            body = json.loads(req.content)
            seen.append(body)
            if not body.get("stream"):
                return httpx.Response(200, json={"choices": [{"text": "x"}]})
            now[0] += 1
            if live is not None:
                live.append(now[0])
            if hold is not None and release_at and now[0] >= release_at:
                hold.set()
            try:
                if hold is not None:
                    await hold.wait()
            finally:
                now[0] -= 1
            sse = b'data: {"choices":[{"text":"x"}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(stream_code, content=sse)
        return httpx.Response(404)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://engine:8000")


def burst_controller(
    tmp_path: Path, http: httpx.AsyncClient, width: int, **kw: float
) -> EngineController:
    return EngineController(
        tmp_path / "data" / "engine" / "control",
        "http://engine:8000",
        tmp_path / "data",
        http=http,
        poll_interval_s=0.01,
        warm_up_width=width,
        **kw,
    )


async def ready(c: EngineController, tmp_path: Path, settings: dict[str, Any] = SETTINGS) -> None:
    await c.start(tmp_path / "data" / "models" / "rel", "rel", settings)
    cf.write_state(c.control_dir, 1, cf.READY, pid=5)


async def test_the_burst_runs_the_declared_width_at_once_plus_one_long_prompt(
    tmp_path: Path,
) -> None:
    seen: list[dict[str, Any]] = []
    live: list[int] = []
    hold = asyncio.Event()
    http = burst_http(seen, hold=hold, live=live, release_at=9)
    c = burst_controller(tmp_path, http, width=8)
    await ready(c, tmp_path)
    await c.wait_ready(5)
    streamed = [b for b in seen if b.get("stream")]
    assert len(streamed) == 9 and max(live) == 9  # 8 short + 1 long, all in the engine at once
    short = [b for b in streamed if b["prompt"] == "Hello"]
    long = [b for b in streamed if b["prompt"] != "Hello"]
    assert len(short) == 8 and len(long) == 1
    assert set(long[0]["prompt"].split()) == {"Hello"}  # a fixed text, nothing a customer sent
    assert 1000 <= len(long[0]["prompt"].split()) <= 4096 // 2
    assert all(b["model"] == "m" and 1 <= b["max_tokens"] <= 16 for b in streamed)
    report = c.last_warm_up
    assert report is not None and report["ok"] is True and report["width"] == 8
    assert report["error"] is None and isinstance(report["took_ms"], int)


async def test_the_burst_is_no_wider_than_the_engine_runs_at_once(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    c = burst_controller(tmp_path, burst_http(seen), width=64)
    await ready(c, tmp_path, {**SETTINGS, "max_num_seqs": 4})
    await c.wait_ready(5)
    assert sum(1 for b in seen if b.get("stream") and b["prompt"] == "Hello") == 4
    assert c.last_warm_up is not None and c.last_warm_up["width"] == 4


async def test_the_long_prompt_fits_a_short_context(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    c = burst_controller(tmp_path, burst_http(seen), width=2)
    await ready(c, tmp_path, {"served_model_name": "m", "max_model_len": 512})
    await c.wait_ready(5)
    long = [b for b in seen if b.get("stream") and b["prompt"] != "Hello"]
    assert len(long) == 1 and len(long[0]["prompt"].split()) <= 512 // 2


async def test_a_burst_that_times_out_still_reports_ready(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    never = asyncio.Event()
    c = burst_controller(tmp_path, burst_http(seen, hold=never), width=8, warm_up_burst_s=0.2)
    await ready(c, tmp_path)
    began = time.monotonic()
    await c.wait_ready(5)  # returns: the burst never blocks the box from reporting
    assert time.monotonic() - began < 2
    report = c.last_warm_up
    assert report is not None and report["ok"] is False and report["error"] == "timeout"


async def test_a_burst_the_engine_refuses_still_reports_ready(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    c = burst_controller(tmp_path, burst_http(seen, stream_code=503), width=3)
    await ready(c, tmp_path)
    await c.wait_ready(5)
    report = c.last_warm_up
    assert report is not None and report["ok"] is False and report["error"] == "refused"


async def test_the_burst_runs_once_per_engine_generation(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    c = burst_controller(tmp_path, burst_http(seen), width=2)
    await ready(c, tmp_path)
    await c.wait_ready(5)
    await c.wait_ready(5)
    assert sum(1 for b in seen if b.get("stream")) == 3
    await c.restart("test")
    cf.write_state(c.control_dir, 2, cf.READY, pid=6)
    await c.wait_ready(5)
    assert sum(1 for b in seen if b.get("stream")) == 6


async def test_the_burst_never_runs_past_the_start_deadline(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    never = asyncio.Event()
    c = burst_controller(tmp_path, burst_http(seen, hold=never), width=2)
    await ready(c, tmp_path)
    began = time.monotonic()
    await c.wait_ready(0.5)  # the default burst bound is far longer than the start deadline
    assert time.monotonic() - began < 1.5
    assert c.last_warm_up is not None and c.last_warm_up["ok"] is False


async def test_the_burst_logs_no_prompt_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    seen: list[dict[str, Any]] = []
    c = burst_controller(tmp_path, burst_http(seen), width=2)
    await ready(c, tmp_path)
    with caplog.at_level(logging.DEBUG):
        await c.wait_ready(5)
    done = [r for r in caplog.records if getattr(r, "trishool_event", "") == "engine_burst_warm_up"]
    assert len(done) == 1
    fields = done[0].trishool_fields  # type: ignore[attr-defined]
    assert fields["count"] == 2 and fields["outcome"] == "ok" and "duration_ms" in fields
    assert "ttft_ms" in fields
    assert "Hello" not in caplog.text


def test_from_config_warms_at_the_declared_width(tmp_path: Path) -> None:
    from types import SimpleNamespace

    config = SimpleNamespace(
        data_dir=tmp_path,
        engine_url="http://127.0.0.1:8000",
        max_in_flight=7,
        warm_up_first_try_s=0.0,
    )
    c = EngineController.from_config(config)  # type: ignore[arg-type]
    assert c.warm_up_width == 7


# ---- stuck check while serving (slow vs stuck S1) ----------------------------------------------


def liveness_http(health: int | None, metrics: str | None) -> httpx.AsyncClient:
    """`health` None: /health never answers; `metrics` None: /metrics never answers."""

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            if health is None:
                raise httpx.ReadTimeout("frozen")
            return httpx.Response(health)
        if req.url.path == "/metrics":
            if metrics is None:
                raise httpx.ReadTimeout("frozen")
            return httpx.Response(200, text=metrics)
        return httpx.Response(404)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://engine:8000")


def liveness_controller(tmp_path: Path, client: httpx.AsyncClient) -> EngineController:
    control = tmp_path / "data" / "engine" / "control"
    return EngineController(control, "http://engine:8000", tmp_path / "data", http=client)


async def test_liveness_reads_health_and_both_token_counters(tmp_path: Path) -> None:
    page = (
        "vllm:kv_cache_usage_perc 0.1\n"
        "vllm:prompt_tokens_total 40\n"
        "vllm:generation_tokens_total 2\n"
    )
    c = liveness_controller(tmp_path, liveness_http(200, page))

    look = await c.liveness(2.0)

    assert (look.healthy, look.tokens) == (True, 42)


async def test_a_frozen_engine_reads_as_unhealthy_with_no_counters(tmp_path: Path) -> None:
    c = liveness_controller(tmp_path, liveness_http(None, None))

    look = await c.liveness(2.0)

    assert (look.healthy, look.tokens) == (False, None)


async def test_a_health_error_status_is_unhealthy(tmp_path: Path) -> None:
    c = liveness_controller(tmp_path, liveness_http(503, "vllm:kv_cache_usage_perc 0.1\n"))

    look = await c.liveness(2.0)

    assert (look.healthy, look.tokens) == (False, None)


def test_the_supervisor_counts_as_booted_only_once_it_wrote_idle_after_the_start(
    tmp_path: Path,
) -> None:
    ctl = make(tmp_path)
    cf.write_state(ctl.control_dir, 3, cf.READY)
    started = time.time()

    assert ctl.booted_since(started + 60) is False  # an older state, from before the restart
    cf.write_state(ctl.control_dir, 3, cf.IDLE)
    assert ctl.booted_since(started) is True
    cf.write_state(ctl.control_dir, 4, cf.STARTING)
    assert ctl.booted_since(started) is False


SGLANG_METRICS = (
    'sglang:token_usage{model_name="m"} 0.5\n'
    'sglang:num_queue_reqs{model_name="m"} 0\n'
    'sglang:page_size{model_name="m"} 16\n'
    'sglang:max_total_num_tokens{model_name="m"} 573712\n'
)


def sglang_http() -> httpx.AsyncClient:
    """SGLang 1.0.1 has no /version; its version is in /get_server_info (TEE test 24 Dec)."""

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/metrics":
            return httpx.Response(200, text=SGLANG_METRICS)
        if req.url.path == "/get_server_info":
            return httpx.Response(200, json={"version": "1.0.1", "tp_size": 1})
        return httpx.Response(404, json={"detail": "Not Found"})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://engine:8000")


async def test_an_sglang_start_names_its_engine_in_the_start_file(tmp_path: Path) -> None:
    c = make(tmp_path)
    md = tmp_path / "data" / "models" / "rel"

    await c.start(md, "rel", {**SETTINGS, "engine": "sglang"})
    start = cf.read_start(c.control_dir)

    assert start is not None
    assert start["engine"] == "sglang"
    assert start["settings"] == SETTINGS
    assert cf.validate_start(start, tmp_path / "data") is None


async def test_an_sglang_engine_describes_its_room_and_version(tmp_path: Path) -> None:
    """Without a version the box reports no room and is sent no requests."""
    c = EngineController(
        tmp_path / "data" / "engine" / "control",
        "http://engine:8000",
        tmp_path / "data",
        http=sglang_http(),
    )
    await c.start(tmp_path / "data" / "models" / "rel", "rel", {**SETTINGS, "engine": "sglang"})

    info = await c.describe()

    assert info == {
        "name": "sglang",
        "version": "1.0.1",
        "block_tokens": 16,
        "capacity_tokens": 573712,
        "cache_events": False,
    }
