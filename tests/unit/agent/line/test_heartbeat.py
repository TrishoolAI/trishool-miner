import asyncio
import contextlib
import logging

from trishool_miner.agent.interfaces import LineDownError
from trishool_miner.agent.line import heartbeat
from trishool_miner.agent.line.heartbeat import HeartbeatSender, MetricReader, due
from trishool_miner.protocol.errors import ProtocolError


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


async def test_metric_reader_resolves_on_the_running_loop(monkeypatch) -> None:
    seen: dict[str, object] = {}

    class _Loop:
        async def getaddrinfo(self, host: str, port: object) -> list[object]:
            seen["host"] = host
            seen["port"] = port
            return []

    class _Response:
        status_code = 200
        text = "metrics"

    class _Client:
        def __init__(self, timeout: float) -> None:
            seen["timeout"] = timeout

        async def __aenter__(self) -> "_Client":
            return self

        async def __aexit__(self, *_args: object) -> bool:
            return False

        async def get(self, url: str) -> _Response:
            seen["url"] = url
            return _Response()

    monkeypatch.setattr(asyncio, "get_running_loop", lambda: _Loop())
    monkeypatch.setattr(heartbeat.httpx, "AsyncClient", _Client)
    assert await MetricReader("http://engine:8000")() == "metrics"
    assert seen == {
        "host": "engine",
        "port": None,
        "timeout": 0.2,
        "url": "http://engine:8000/metrics",
    }


async def _steady() -> str:
    return "vllm:kv_cache_usage_perc 0.10\n"


async def _no_gpu() -> list:
    return []


async def _none() -> None:
    return None


class _Xid:
    def __init__(self, fields: dict, fail: bool = False) -> None:
        self.fields, self.fail = fields, fail

    def snapshot(self) -> dict:
        if self.fail:
            raise RuntimeError("watcher broke")
        return self.fields


async def _vllm_with_start() -> str:
    return "vllm:kv_cache_usage_perc 0.2\nprocess_start_time_seconds 1765180800\n"


async def test_xids_and_fixed_start_times_ride_the_heartbeat() -> None:
    from trishool_miner.protocol import messages

    sender = HeartbeatSender(
        _discard,
        lambda: 0,
        15,
        gpu_every=0,
        gpu_health_fn=_no_gpu,
        metrics_fn=_steady,
        xid=_Xid({"gpu_xid_errors": 2, "gpu_xid_last": 79}),
        engine_started_at=lambda: 1765180000,
    )

    fields = await sender._sample()

    assert (fields["gpu_xid_errors"], fields["gpu_xid_last"]) == (2, 79)
    assert fields["engine_started_at"] == 1765180000
    messages.check_body("heartbeat", {"in_flight": 0, **fields})


async def test_the_engines_own_start_time_wins_over_the_agents_record() -> None:
    sender = HeartbeatSender(
        _discard,
        lambda: 0,
        15,
        gpu_every=0,
        gpu_health_fn=_no_gpu,
        metrics_fn=_vllm_with_start,
        engine_started_at=lambda: 1,
    )

    assert (await sender._sample())["engine_started_at"] == 1765180800


async def test_unknown_xids_and_start_times_are_left_out_and_a_broken_watcher_is_ignored() -> None:
    sender = HeartbeatSender(
        _discard,
        lambda: 0,
        15,
        gpu_every=0,
        gpu_health_fn=_no_gpu,
        metrics_fn=_steady,
        xid=_Xid({}, fail=True),
        engine_started_at=lambda: None,
    )

    fields = await sender._sample()

    assert not {"gpu_xid_errors", "gpu_xid_last", "engine_started_at"} & set(fields)


async def _discard(_kind: str, _body: dict) -> None:
    return None


class _XidWithSource(_Xid):
    def __init__(self, source: str | None) -> None:
        super().__init__({})
        self.source = source


async def test_the_xid_source_goes_once_per_line_once_known() -> None:
    from trishool_miner.protocol import messages

    xid = _XidWithSource(None)
    sender = HeartbeatSender(
        _discard, lambda: 0, 15, gpu_every=0, gpu_health_fn=_no_gpu, metrics_fn=_steady, xid=xid
    )

    deciding = await sender._sample()
    xid.source = "kmsg"
    first = await sender._sample()
    later = await sender._sample()

    assert "gpu_xid_source" not in deciding
    assert first["gpu_xid_source"] == "kmsg" and "gpu_xid_source" not in later
    messages.check_body("heartbeat", {"in_flight": 0, **first})


async def _beats(sender_kwargs: dict, metrics_text: str) -> list[dict]:
    sent: list[dict] = []

    async def metrics() -> str:
        return metrics_text

    async def send(_kind: str, body: dict) -> None:
        sent.append(body)
        raise LineDownError()

    sender = HeartbeatSender(
        send, lambda: 0, 15, gpu_every=0, gpu_health_fn=_no_gpu, metrics_fn=metrics, **sender_kwargs
    )
    await sender.run()
    return sent


async def test_heartbeat_echoes_the_settings_digest_and_feature_counts() -> None:
    """The digest the engine started with; only counts above 0."""
    page = (
        "vllm:kv_cache_usage_perc 0.25\n"
        "vllm:spec_decode_num_draft_tokens_total 300\n"
        "vllm:spec_decode_num_accepted_tokens_total 210\n"
    )

    sent = await _beats(
        {
            "settings_digest": lambda: "ab" * 32,
            "feature_counts": lambda: {"tool_requests": 3, "proofs_made": 1},
        },
        page,
    )

    assert sent[0]["settings_digest"] == "ab" * 32
    assert sent[0]["tool_requests"] == 3 and sent[0]["proofs_made"] == 1
    assert (sent[0]["spec_drafted_tokens"], sent[0]["spec_accepted_tokens"]) == (300, 210)


async def test_heartbeat_without_an_engine_or_features_sends_none_of_them() -> None:
    sent = await _beats(
        {"settings_digest": lambda: None, "feature_counts": dict},
        "vllm:kv_cache_usage_perc 0.25\n",
    )

    assert not {"settings_digest", "spec_drafted_tokens", "tool_requests"} & set(sent[0])


async def test_models_on_disk_go_on_the_first_beat_and_again_only_when_they_change() -> None:
    """The list of models on disk is sent once per line, then only when it changes."""
    sent: list[dict] = []
    clock = {"now": 0.0}
    disk = {"version": 1, "models": {"rel-1": 100}}

    async def sleep(seconds: float) -> None:
        clock["now"] += seconds
        await asyncio.sleep(0)

    async def send(_kind: str, body: dict) -> None:
        sent.append(body)
        if len(sent) == 2:
            disk["version"], disk["models"] = 2, {"rel-1": 100, "rel-2": 50}
        if len(sent) == 3:
            raise LineDownError()

    sender = HeartbeatSender(
        send,
        lambda: 0,
        15,
        gpu_every=0,
        gpu_health_fn=_no_gpu,
        metrics_fn=_none,
        clock=lambda: clock["now"],
        sleep=sleep,
        disk_models=lambda: (disk["version"], disk["models"]),
    )

    await sender.run()

    assert sent[0]["disk_models"] == {"rel-1": 100}
    assert "disk_models" not in sent[1]
    assert sent[2]["disk_models"] == {"rel-1": 100, "rel-2": 50}


async def test_the_heartbeat_carries_the_box_s_update_step() -> None:
    """Whatever step the box is in when a beat goes out (none while it serves)."""
    sent: list[dict] = []
    clock = {"now": 0.0}
    reports = iter([{"step": "downloading", "bytes_done": 5, "bytes_total": 9}, {}])

    async def sleep(seconds: float) -> None:
        clock["now"] += seconds
        await asyncio.sleep(0)

    async def send(_kind: str, body: dict) -> None:
        sent.append(body)
        if len(sent) == 2:
            raise LineDownError()

    sender = HeartbeatSender(
        send,
        lambda: 0,
        15,
        gpu_every=0,
        gpu_health_fn=_no_gpu,
        metrics_fn=_none,
        clock=lambda: clock["now"],
        sleep=sleep,
        step_report=lambda: next(reports),
    )

    await sender.run()

    assert (sent[0]["step"], sent[0]["bytes_done"], sent[0]["bytes_total"]) == ("downloading", 5, 9)
    assert "step" not in sent[1]


async def test_a_beat_that_fails_is_logged_and_the_next_beat_still_goes(caplog) -> None:
    """M1: any error in one beat (not a line drop) is logged with its type and the sender
    keeps beating; it waits a full interval before the next try, so it never spins."""
    sent: list[tuple[float, dict]] = []
    clock = {"now": 0.0}
    calls = {"n": 0}

    async def sleep(seconds: float) -> None:
        clock["now"] += seconds
        await asyncio.sleep(0)

    async def send(_kind: str, body: dict) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ProtocolError("bad_field", "disk_models")
        sent.append((clock["now"], body))
        if calls["n"] == 3:
            raise LineDownError()

    sender = HeartbeatSender(
        send,
        lambda: 0,
        15,
        gpu_every=0,
        gpu_health_fn=_no_gpu,
        metrics_fn=_none,
        clock=lambda: clock["now"],
        sleep=sleep,
    )
    caplog.set_level("WARNING")

    await sender.run()

    assert [at for at, _body in sent] == [15.0, 30.0]
    failed = [r for r in caplog.records if r.getMessage() == "heartbeat_failed"]
    assert len(failed) == 1
    assert failed[0].exc_info[0] is ProtocolError


async def test_a_heartbeat_task_that_dies_says_why() -> None:
    """M1: an error that ends the line's heartbeat task is logged, instead of dying unseen;
    a normal end or a cancel stays quiet."""
    records: list[logging.LogRecord] = []
    handler = _Collect(records)
    heartbeat.log.addHandler(handler)

    async def boom() -> None:
        raise RuntimeError("x")

    async def ends() -> None:
        return None

    try:
        for job in (boom, ends):
            task = asyncio.create_task(job())
            task.add_done_callback(heartbeat.log_task_end)
            with contextlib.suppress(RuntimeError):
                await task
            await asyncio.sleep(0)
        cancelled = asyncio.create_task(asyncio.sleep(10))
        cancelled.add_done_callback(heartbeat.log_task_end)
        cancelled.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await cancelled
        await asyncio.sleep(0)
    finally:
        heartbeat.log.removeHandler(handler)

    assert [r.getMessage() for r in records] == ["heartbeat_task_died"]
    assert records[0].exc_info[0] is RuntimeError


class _Collect(logging.Handler):
    def __init__(self, records: list[logging.LogRecord]) -> None:
        super().__init__(logging.DEBUG)
        self._records = records

    def emit(self, record: logging.LogRecord) -> None:
        self._records.append(record)
