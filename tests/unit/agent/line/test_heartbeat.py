import asyncio

from trishool_miner.agent.interfaces import LineDownError
from trishool_miner.agent.line.heartbeat import HeartbeatSender, due


def test_a_heartbeat_is_early_only_after_a_10_point_move_and_one_second() -> None:
    assert due(15, 15, None, 10)
    assert not due(0.5, 15, 10, 30)
    assert due(1, 15, 10, 20)
    assert not due(2, 15, 10, 19)


async def test_unreadable_metrics_are_100_and_a_move_sends_early() -> None:
    sent: list[dict] = []
    readings = ["vllm:kv_cache_usage_perc 0.10\n", "vllm:kv_cache_usage_perc 0.30\n"]
    step = {"n": 0}

    async def metrics() -> str:
        text = readings[min(step["n"], 1)]
        step["n"] += 1
        return text

    clock = {"now": 0.0}

    def now() -> float:
        return clock["now"]

    async def sleep(seconds: float) -> None:
        clock["now"] += seconds
        await asyncio.sleep(0)

    async def send(_kind: str, body: dict) -> None:
        sent.append(body)
        if len(sent) == 2:
            raise LineDownError()

    sender = HeartbeatSender(
        send,
        lambda: 2,
        15,
        gpu_every=0,
        gpu_health_fn=_no_gpu,
        metrics_fn=metrics,
        clock=now,
        sleep=sleep,
    )
    with_error = HeartbeatSender(
        send, lambda: 0, 15, gpu_every=0, gpu_health_fn=_no_gpu, metrics_fn=_none, clock=now
    )

    await sender.run()
    unread = await with_error._sample()

    assert [body["kv_cache_pct"] for body in sent] == [10, 30]
    assert sent[0]["in_flight"] == 2
    assert unread == {"kv_cache_pct": 100}


async def test_gpu_slowdown_is_the_longest_single_gpu() -> None:
    sent: list[dict] = []
    clock = {"now": 0.0}

    def now() -> float:
        return clock["now"]

    async def sleep(seconds: float) -> None:
        clock["now"] += seconds
        await asyncio.sleep(0)

    async def health() -> list[dict]:
        t = clock["now"]
        gpu0 = ["hw_slowdown"] if 0 < t <= 5 else []
        gpu1 = ["sw_thermal_slowdown"] if 5 < t <= 10 else []
        return [{"index": 0, "throttle_reasons": gpu0}, {"index": 1, "throttle_reasons": gpu1}]

    async def send(_kind: str, body: dict) -> None:
        sent.append(body)
        if len(sent) == 2:
            raise LineDownError()

    sender = HeartbeatSender(
        send,
        lambda: 0,
        15,
        gpu_every=0,
        gpu_health_fn=health,
        metrics_fn=_steady,
        clock=now,
        sleep=sleep,
    )
    await sender.run()
    assert sent[0]["gpu_slowdown_ms"] == 0
    assert sent[1]["gpu_slowdown_ms"] == 5_000
    assert sent[1]["gpu_errors"] == 0


async def _steady() -> str:
    return "vllm:kv_cache_usage_perc 0.10\n"


async def _no_gpu() -> list:
    return []


async def _none() -> None:
    return None
