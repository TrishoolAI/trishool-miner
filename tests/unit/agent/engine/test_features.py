"""On the box: the settings digest the heartbeat echoes, and
the feature counters it reports (only features in use show up: a zero is never sent)."""

from __future__ import annotations

import hashlib

from trishool_miner.agent.engine.features import FeatureCounts, settings_digest
from trishool_miner.agent.engine.metrics import parse_metrics


def test_settings_digest_is_sha256_of_the_canonical_json_whatever_the_key_order() -> None:
    settings = {"max_model_len": 4096, "gpu_memory_utilization": "0.9", "toploc_layer": 24}
    reordered = {"toploc_layer": 24, "gpu_memory_utilization": "0.9", "max_model_len": 4096}
    canonical = b'{"gpu_memory_utilization":"0.9","max_model_len":4096,"toploc_layer":24}'

    assert settings_digest(settings) == hashlib.sha256(canonical).hexdigest()
    assert settings_digest(reordered) == settings_digest(settings)


def test_settings_digest_keeps_non_ascii_as_utf8_like_the_platform() -> None:
    assert (
        settings_digest({"served_model_name": "é"})
        == hashlib.sha256('{"served_model_name":"é"}'.encode()).hexdigest()
    )


def test_no_counts_send_no_fields() -> None:
    assert FeatureCounts().fields() == {}


def test_only_counts_above_zero_are_sent() -> None:
    counts = FeatureCounts()

    counts.tool_requests += 2
    counts.proofs_made += 1

    assert counts.fields() == {"tool_requests": 2, "proofs_made": 1}


def test_vllm_speculative_counters_are_read_when_the_engine_has_them() -> None:
    page = (
        "vllm:kv_cache_usage_perc 0.25\n"
        'vllm:spec_decode_num_draft_tokens_total{engine="0"} 300\n'
        'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 210\n'
    )

    parsed = parse_metrics(page)

    assert parsed is not None
    assert (parsed.spec_drafted_tokens, parsed.spec_accepted_tokens) == (300, 210)


def test_no_speculative_counters_without_speculative_decoding() -> None:
    parsed = parse_metrics("vllm:kv_cache_usage_perc 0.25\n")

    assert parsed is not None
    assert (parsed.spec_drafted_tokens, parsed.spec_accepted_tokens) == (None, None)
