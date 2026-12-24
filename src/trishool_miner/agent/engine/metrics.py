"""Engine metrics, read from a Prometheus page and reported as the same four fields.

vLLM and SGLang use different names. Both become `kv_cache_pct`, `queued`, `block_tokens`
and `capacity_tokens`. Cached-token counts on an answer stay in the engine's usage object;
this module only reads the gauges the heartbeat and the engine description need.

vLLM (0.34):
- cache use: `vllm:kv_cache_usage_perc` (0 to 1)
- waiting: `vllm:num_requests_waiting`; running: `vllm:num_requests_running`
- heartbeat health counters: `vllm:num_preemptions_total`, `vllm:generation_tokens_total`
- stuck check: `vllm:prompt_tokens_total` with `vllm:generation_tokens_total`
- speculative decoding (MTP), only when on: `vllm:spec_decode_num_draft_tokens_total`,
  `vllm:spec_decode_num_accepted_tokens_total`
- block size and block count: labels `block_size` and `num_gpu_blocks` on `vllm:cache_config_info`
- engine start (both engines): `process_start_time_seconds`, the Prometheus process collector's
  unix start time of the serving process
- cache events: `--kv-events-config` with `enable_kv_cache_events`, bound on the box network

SGLang (1.0.1, metrics_collector.py; on with `--enable-metrics`):
- cache salt: request field `cache_salt`, kept separate from `extra_key`
- cache use: `sglang:token_usage` (0 to 1)
- waiting: `sglang:num_queue_reqs`; running: `sglang:num_running_reqs`
- pre-emptions: `sglang:num_retracted_requests_total` (SGLang retracts a running request when
  the KV pool is full, its nearest match)
- stuck check: `sglang:prompt_tokens_total`, `sglang:generation_tokens_total`
- cached tokens: `cached_tokens` on the usage object, and the counter `sglang:cached_tokens_total`
- block size: `sglang:page_size` (one setting, the largest any rank reports);
  capacity: `sglang:max_total_num_tokens`
- no `process_start_time_seconds` (TEE test 24 Dec)
- cache events: `--kv-events-config`, bound on the box network
- eviction deletes radix leaves, so a chain loses its tail before the blocks it opens with
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

_SAMPLE = re.compile(
    r"^(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>\S+)$"
)
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:\\.|[^"\\])*)"')


@dataclass(frozen=True)
class EngineSample:
    name: str
    cache_pct: int | None
    queued: int | None
    block_tokens: int | None
    capacity_tokens: int | None
    # Heartbeat health (night7): requests running now; the engine's pre-emption and
    # generated-token counters (totals since it started; the heartbeat turns tokens into a rate).
    running: int | None = None
    preemptions_total: int | None = None
    generation_tokens_total: int | None = None
    started_at: int | None = None  # unix seconds the engine process started
    # MTP / speculative decoding (vLLM only, present only when it is on): tokens guessed and
    # tokens the model kept, totals since the engine started.
    spec_drafted_tokens: int | None = None
    spec_accepted_tokens: int | None = None
    # Prompt tokens processed, total since the engine started: with generation_tokens_total,
    # the progress a stuck check reads (a long prefill moves only this one).
    prompt_tokens_total: int | None = None


def percent_up(fraction: float) -> int | None:
    """`fraction` (0 to 1) rounded up to a percent. None when it is not a usable reading."""
    if not math.isfinite(fraction) or fraction < 0:
        return None
    if fraction > 1:
        return 100 if fraction <= 1.001 else None
    millionths = round(fraction * 1_000_000)
    return min(100, (millionths + 9_999) // 10_000)


def parse_metrics(text: str) -> EngineSample | None:
    """The routing fields in one metrics page. None when the page names neither engine."""
    samples = _samples(text)
    if _has(samples, "vllm:kv_cache_usage_perc") or _has(samples, "vllm:cache_config_info"):
        block, count = _info_ints(samples, "vllm:cache_config_info", "block_size", "num_gpu_blocks")
        capacity = block * count if block and count else None
        return EngineSample(
            "vllm",
            _percent(samples, "vllm:kv_cache_usage_perc"),
            _sum_ints(samples, "vllm:num_requests_waiting"),
            block,
            capacity,
            _sum_ints(samples, "vllm:num_requests_running"),
            _sum_ints(samples, "vllm:num_preemptions_total"),
            _sum_ints(samples, "vllm:generation_tokens_total"),
            _started(samples),
            _sum_ints(samples, "vllm:spec_decode_num_draft_tokens_total"),
            _sum_ints(samples, "vllm:spec_decode_num_accepted_tokens_total"),
            _sum_ints(samples, "vllm:prompt_tokens_total"),
        )
    if _has(samples, "sglang:token_usage") or _has(samples, "sglang:num_queue_reqs"):
        return EngineSample(
            "sglang",
            _percent(samples, "sglang:token_usage"),
            _sum_ints(samples, "sglang:num_queue_reqs"),
            _max_int(samples, "sglang:page_size"),
            _sum_ints(samples, "sglang:max_total_num_tokens"),
            _sum_ints(samples, "sglang:num_running_reqs"),
            _sum_ints(samples, "sglang:num_retracted_requests_total"),
            generation_tokens_total=_sum_ints(samples, "sglang:generation_tokens_total"),
            started_at=_started(samples),
            prompt_tokens_total=_sum_ints(samples, "sglang:prompt_tokens_total"),
        )
    return None


def _samples(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    found: dict[str, list[tuple[dict[str, str], float]]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.match(line)
        if match is None:
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        labels = {
            name: raw.replace(r"\"", '"')
            for name, raw in _LABEL.findall(match.group("labels") or "")
        }
        found.setdefault(match.group("name"), []).append((labels, value))
    return found


def _started(samples: dict[str, list[tuple[dict[str, str], float]]]) -> int | None:
    rows = samples.get("process_start_time_seconds")
    if not rows or rows[0][1] <= 0:
        return None
    return int(rows[0][1])


def _has(samples: dict[str, list[tuple[dict[str, str], float]]], name: str) -> bool:
    return bool(samples.get(name))


def _percent(samples: dict[str, list[tuple[dict[str, str], float]]], name: str) -> int | None:
    values = [percent_up(value) for _labels, value in samples.get(name, ())]
    usable = [value for value in values if value is not None]
    return max(usable) if usable else None


def _sum_ints(samples: dict[str, list[tuple[dict[str, str], float]]], name: str) -> int | None:
    rows = samples.get(name)
    if not rows:
        return None
    total = 0
    for _labels, value in rows:
        if value < 0:
            return None
        total += round(value)
    return total


def _max_int(samples: dict[str, list[tuple[dict[str, str], float]]], name: str) -> int | None:
    values = [round(value) for _labels, value in samples.get(name, ()) if value > 0]
    return max(values) if values else None


def _info_ints(
    samples: dict[str, list[tuple[dict[str, str], float]]],
    name: str,
    block_label: str,
    count_label: str,
) -> tuple[int | None, int | None]:
    for labels, _value in samples.get(name, ()):
        block = _label_int(labels.get(block_label))
        count = _label_int(labels.get(count_label))
        if block and count:
            return block, count
    return None, None


def _label_int(value: str | None) -> int | None:
    if value is None or not value.isdigit():
        return None
    number = int(value)
    return number if number > 0 else None
