"""Admission table (agent/serve/admission.py): settings, the token math, modes, counts, and the
server refusing before the engine sees anything."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import pytest

from trishool_miner.agent.serve.admission import (
    Admission,
    AdmissionSettings,
    AdmissionSettingsError,
    EngineNow,
    answer_reserve,
    idle_protected,
    kv_free,
    kv_need,
    parse_admission,
)
from trishool_miner.agent.serve.cachemap import BlockIndex

from .conftest import ROLE, Engine, Rig, Sink, delta, finish, make_req, sse, usage

RigFactory = Callable[..., Rig]
GOOD = sse(ROLE, delta("ok"), finish(), usage())


def _admission(settings: dict[str, Any] | None = None) -> Admission:
    return Admission(lambda: {"admission": settings} if settings is not None else {})


def _metrics(used: float, waiting: int = 0, blocks: int = 100, block: int = 10) -> str:
    return (
        f"vllm:kv_cache_usage_perc {used}\n"
        f"vllm:num_requests_waiting {waiting}\n"
        f'vllm:cache_config_info{{block_size="{block}",num_gpu_blocks="{blocks}"}} 1.0\n'
    )


# ---- settings -------------------------------------------------------------------------------


def test_absent_settings_put_the_new_checks_in_shadow_and_detail_off() -> None:
    settings = parse_admission(None)

    assert settings == AdmissionSettings()
    assert (settings.kv_fit_mode, settings.engine_queue_mode, settings.detail) == (
        "shadow",
        "shadow",
        False,
    )


@pytest.mark.parametrize(
    "raw",
    [
        {"unknown": 1},
        {"kv_fit": {"mode": "loud"}},
        {"kv_fit": {"headroom_pct": 95}},
        {"kv_fit": {"headroom_pct": True}},
        {"kv_fit": {"protect_idle_pct": 91}},
        {"engine_queue": {"limit": -1}},
        {"state": {"mode": "off"}},
        {"in_flight": {"mode": "shadow"}},
        {"detail": "yes"},
        {"kv_fit": {"mode": "enforce", "extra": 1}},
        [],
    ],
)
def test_bad_settings_are_refused(raw: Any) -> None:
    with pytest.raises(AdmissionSettingsError):
        parse_admission(raw)


def test_settings_are_read() -> None:
    settings = parse_admission(
        {
            "kv_fit": {
                "mode": "enforce",
                "headroom_pct": 20,
                "answer_reserve_max": 100,
                "protect_idle_pct": 30,
            },
            "engine_queue": {"mode": "off", "limit": 3},
            "retry_hint_ms": 250,
            "detail": True,
        }
    )

    assert settings == AdmissionSettings(
        engine_queue_mode="off",
        engine_queue_limit=3,
        kv_fit_mode="enforce",
        headroom_pct=20,
        answer_reserve_max=100,
        protect_idle_pct=30,
        retry_hint_ms=250,
        detail=True,
    )


# ---- the token math (golden) ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("params", "expected"),
    [({}, 4096), ({"max_tokens": 50}, 50), ({"max_completion_tokens": 99_999}, 16384)],
)
def test_answer_reserve_is_the_request_limit_or_default_under_the_cap(
    params: dict[str, Any], expected: int
) -> None:
    assert answer_reserve(params, AdmissionSettings()) == expected


def test_need_counts_only_uncached_prompt_tokens_plus_the_reserve() -> None:
    assert kv_need(prompt_tokens=1000, cached_tokens=600, reserve=100) == 500


def test_free_is_the_unused_card_less_bookings() -> None:
    assert kv_free(EngineNow(used_fraction=0.25, capacity_tokens=1000), booked=50) == 700


def test_free_also_drops_the_protected_idle_cache() -> None:
    now = EngineNow(used_fraction=0.25, capacity_tokens=1000)

    assert kv_free(now, booked=50, protected=200) == 500


@pytest.mark.parametrize(
    ("cached_on_card", "protect_idle_pct", "expected"),
    [
        (600, 20, 200),  # idle 600-250=350, capped at 20% of 1000
        (600, 50, 350),  # idle under the cap: all of it
        (200, 50, 0),  # the cache holds less than running requests use: nothing idle
        (None, 50, 0),  # cache events off
        (600, 0, 0),  # setting off
    ],
)
def test_idle_protected_is_idle_cache_up_to_the_share_of_the_card(
    cached_on_card: int | None, protect_idle_pct: int, expected: int
) -> None:
    now = EngineNow(used_fraction=0.25, capacity_tokens=1000)

    assert idle_protected(now, cached_on_card, protect_idle_pct) == expected


def test_free_is_unknown_without_capacity() -> None:
    assert kv_free(EngineNow(used_fraction=0.25), booked=0) is None


# ---- modes and counts -----------------------------------------------------------------------

HALF_FULL = EngineNow(queued=0, used_fraction=0.5, capacity_tokens=1000)


def _fit(admission: Admission, prompt: int, cached: int = 0, running: int = 1) -> Any:
    return admission.kv_fit(
        "r1",
        HALF_FULL,
        prompt_tokens=prompt,
        cached_tokens=cached,
        params={"max_tokens": 100},
        others_running=running,
    )


def test_kv_fit_admits_what_fits_under_the_headroom() -> None:
    admission = _admission({"kv_fit": {"mode": "enforce"}})

    assert _fit(admission, prompt=350) is None  # 450 <= 500 x 0.9


def test_kv_fit_enforced_refuses_with_its_numbers() -> None:
    admission = _admission({"kv_fit": {"mode": "enforce"}, "retry_hint_ms": 300})

    refusal = _fit(admission, prompt=600, cached=200)  # 500 > 450

    assert (refusal.check, refusal.prompt_tokens, refusal.cached_tokens) == ("kv_fit", 600, 200)
    assert refusal.retry_hint_ms == 300
    assert admission.heartbeat_fields()["admission"] == {
        "kv_fit": {"would_refuse": 0, "refused": 1}
    }


def test_kv_fit_in_shadow_lets_it_through_and_counts_would_refuse() -> None:
    admission = _admission()

    assert _fit(admission, prompt=600) is None
    assert admission.heartbeat_fields()["admission"] == {
        "kv_fit": {"would_refuse": 1, "refused": 0}
    }


def test_kv_fit_off_never_tokenizes_or_counts() -> None:
    admission = _admission({"kv_fit": {"mode": "off"}})

    assert not admission.wants_tokens()
    assert _fit(admission, prompt=10_000) is None
    assert admission.heartbeat_fields() == {}


def test_an_idle_box_admits_even_a_prompt_bigger_than_its_free_space() -> None:
    admission = _admission({"kv_fit": {"mode": "enforce"}})

    assert _fit(admission, prompt=5000, running=0) is None


def test_bookings_stop_a_burst_from_sharing_the_same_free_space() -> None:
    admission = _admission({"kv_fit": {"mode": "enforce"}})
    admission.book("r0", 300, reserve=0)

    assert _fit(admission, prompt=100).check == "kv_fit"  # free 500-300=200, x0.9=180 < 200
    admission.unbook("r0")
    assert _fit(admission, prompt=100) is None


def test_a_running_answer_keeps_its_unspent_reserve_booked_until_it_ends() -> None:
    admission = Admission(settings=lambda: {})
    admission.book("r0", 300, reserve=100)

    admission.first_token("r0")
    after_first_token = admission.booked()
    admission.generated("r0", 40)
    after_40_tokens = admission.booked()
    admission.generated("r0", 150)
    past_the_reserve = admission.booked()
    admission.unbook("r0")

    assert (after_first_token, after_40_tokens, past_the_reserve) == (100, 60, 0)
    assert admission.booked() == 0


def test_a_wave_of_growing_answers_refuses_what_the_engine_number_alone_would_admit() -> None:
    """Dev run 3: the card looked half free, but the answers already running would fill it."""
    admission = _admission({"kv_fit": {"mode": "enforce"}})
    for index in range(4):
        admission.book(f"w{index}", 0, reserve=100)  # four answers, 100 tokens still to come

    assert _fit(admission, prompt=50).check == "kv_fit"  # free 500-400=100, x0.9=90 < 150
    for index in range(4):
        admission.unbook(f"w{index}")
    assert _fit(admission, prompt=50) is None


def test_protected_idle_cache_refuses_a_prompt_that_would_evict_it() -> None:
    admission = _admission({"kv_fit": {"mode": "enforce", "protect_idle_pct": 30}})

    refusal = admission.kv_fit(
        "r1",
        HALF_FULL,
        prompt_tokens=200,
        cached_tokens=0,
        params={"max_tokens": 100},
        others_running=1,
        cached_on_card=900,  # 400 idle beyond the 500 in use, 300 of it protected
    )
    unprotected = _fit(_admission({"kv_fit": {"mode": "enforce"}}), prompt=200)

    assert refusal.check == "kv_fit"  # free 500-300=200, x0.9=180 < 300
    assert unprotected is None  # 300 <= 450


def test_unreadable_engine_numbers_never_refuse() -> None:
    admission = _admission({"kv_fit": {"mode": "enforce"}, "engine_queue": {"mode": "enforce"}})

    assert admission.engine_queue("r1", EngineNow()) is None
    assert (
        admission.kv_fit(
            "r1", EngineNow(), prompt_tokens=10**6, cached_tokens=0, params={}, others_running=5
        )
        is None
    )


def test_engine_queue_refuses_above_its_limit() -> None:
    admission = _admission({"engine_queue": {"mode": "enforce", "limit": 1}})

    assert admission.engine_queue("r1", EngineNow(queued=1)) is None
    assert admission.engine_queue("r1", EngineNow(queued=2)).check == "engine_queue"


def test_refusal_detail_only_when_the_release_turns_it_on() -> None:
    refusal = _fit(_admission({"kv_fit": {"mode": "enforce"}}), prompt=600, cached=200)

    assert refusal.fields(detail=False) == {}
    assert refusal.fields(detail=True) == {
        "reason": "kv_fit",
        "retry_hint_ms": 1000,
        "prompt_tokens": 600,
        "cached_tokens": 200,
    }


def test_heartbeat_sends_the_median_cost_once() -> None:
    admission = _admission()
    for ms in (5, 9, 40):
        admission.note_cost(ms)

    assert admission.heartbeat_fields() == {"admission_ms": 9}
    assert admission.heartbeat_fields() == {}


def test_decisions_log_numbers_and_never_text(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    admission = _admission({"kv_fit": {"mode": "enforce"}})

    _fit(admission, prompt=600, cached=200)

    record = next(r for r in caplog.records if r.getMessage() == "admission_refused")
    assert record.__dict__["trishool_fields"]["need"] == 500


# ---- cached tokens from the block index ------------------------------------------------------


def test_depth_counts_the_leading_blocks_a_cached_chain_holds() -> None:
    index = BlockIndex()
    index.add(None, ((b"a", (1, 2)), (b"b", (3, 4))))

    assert index.depth([1, 2, 3, 4, 5, 6], block=2) == 2
    assert index.depth([1, 2, 9, 9], block=2) == 1
    assert index.depth([9, 9], block=2) == 0


# ---- the server ------------------------------------------------------------------------------


async def test_an_enforced_kv_fit_refusal_never_reaches_the_engine(rig: RigFactory) -> None:
    engine = Engine(parts=GOOD, metrics=_metrics(0.95), prompt_tokens=200)
    r = rig(
        engine,
        settings={
            "served_model_name": "served-m",
            "admission": {"kv_fit": {"mode": "enforce"}, "detail": True},
        },
    )
    r.server.in_flight = 1  # another answer is running, so the box isn't idle
    sink = Sink()

    await r.server.handle(make_req(params={"max_tokens": 10}), sink)

    assert engine.seen == []
    assert sink.msgs == [
        (
            "failed",
            {
                "request_id": "r1",
                "code": "overloaded",
                "reason": "kv_fit",
                "retry_hint_ms": 1000,
                "prompt_tokens": 200,
                "cached_tokens": 0,
            },
        )
    ]


async def test_refusals_carry_no_detail_by_default(rig: RigFactory) -> None:
    engine = Engine(parts=GOOD, metrics=_metrics(0.95), prompt_tokens=200)
    r = rig(
        engine,
        settings={"served_model_name": "served-m", "admission": {"kv_fit": {"mode": "enforce"}}},
    )
    r.server.in_flight = 1
    sink = Sink()

    await r.server.handle(make_req(params={"max_tokens": 10}), sink)

    assert sink.msgs == [("failed", {"request_id": "r1", "code": "overloaded"})]


async def test_shadow_serves_and_counts(rig: RigFactory) -> None:
    engine = Engine(parts=GOOD, metrics=_metrics(0.95), prompt_tokens=200)
    r = rig(engine)
    r.server.in_flight = 1
    sink = Sink()

    await r.server.handle(make_req(params={"max_tokens": 10}), sink)

    assert len(engine.seen) == 1 and sink.of("done")
    assert r.server.admission.heartbeat_fields()["admission"]["kv_fit"]["would_refuse"] == 1


async def test_an_enforced_engine_queue_refuses_before_tokenizing(rig: RigFactory) -> None:
    engine = Engine(parts=GOOD, metrics=_metrics(0.1, waiting=3))
    r = rig(
        engine,
        settings={
            "served_model_name": "served-m",
            "admission": {"engine_queue": {"mode": "enforce"}},
        },
    )
    sink = Sink()

    await r.server.handle(make_req(), sink)

    assert engine.seen == [] and engine.tokenize_calls == 0
    assert sink.of("failed")[0]["code"] == "overloaded"


async def test_the_booking_ends_when_the_answer_ends(rig: RigFactory) -> None:
    r = rig(Engine(parts=GOOD, metrics=_metrics(0.1), prompt_tokens=50))

    await r.server.handle(make_req(), Sink())

    assert r.server.admission.booked() == 0


async def test_a_claim_is_made_on_admission_and_a_second_copy_is_a_replay(
    rig: RigFactory,
) -> None:
    claimed: list[bool] = []

    def claim() -> bool:
        claimed.append(True)
        return len(claimed) > 1

    r = rig(Engine(parts=GOOD + GOOD))
    first, second = make_req("r1"), make_req("r2")
    first.claim = second.claim = claim
    sink = Sink()

    await r.server.handle(first, sink)
    await r.server.handle(second, sink)

    assert len(r.engine.seen) == 1
    assert sink.of("failed") == [{"request_id": "r2", "code": "e2e_replay"}]


async def test_a_refused_request_is_not_claimed(rig: RigFactory) -> None:
    claimed: list[bool] = []
    engine = Engine(parts=GOOD, metrics=_metrics(0.95), prompt_tokens=200)
    r = rig(
        engine,
        settings={"served_model_name": "served-m", "admission": {"kv_fit": {"mode": "enforce"}}},
    )
    r.server.in_flight = 1
    req = make_req(params={"max_tokens": 10})
    req.claim = lambda: bool(claimed.append(True))

    await r.server.handle(req, Sink())

    assert claimed == []
