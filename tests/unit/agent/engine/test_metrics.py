from trishool_miner.agent.engine.metrics import parse_metrics, percent_up


def test_percent_rounds_up_and_rejects_a_bad_reading() -> None:
    assert percent_up(0) == 0
    assert percent_up(0.101) == 11
    assert percent_up(1) == 100
    assert percent_up(-0.1) is None
    assert percent_up(2) is None


def test_vllm_and_sglang_become_the_same_fields() -> None:
    vllm = """
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
vllm:kv_cache_usage_perc{engine="0"} 0.101
vllm:num_requests_waiting{engine="0"} 2
vllm:num_requests_waiting{engine="1"} 1
vllm:cache_config_info{block_size="16",num_gpu_blocks="100"} 1
"""
    sglang = """
sglang:token_usage{model_name="m"} 0.5
sglang:num_queue_reqs{model_name="m"} 4
sglang:page_size{model_name="m"} 16
sglang:max_total_num_tokens{model_name="m"} 1600
"""

    left = parse_metrics(vllm)
    right = parse_metrics(sglang)

    assert left is not None and right is not None
    assert (left.name, left.cache_pct, left.queued, left.block_tokens, left.capacity_tokens) == (
        "vllm",
        11,
        3,
        16,
        1600,
    )
    assert (
        right.name,
        right.cache_pct,
        right.queued,
        right.block_tokens,
        right.capacity_tokens,
    ) == ("sglang", 50, 4, 16, 1600)


def test_an_unreadable_page_is_not_an_engine() -> None:
    assert parse_metrics("") is None
    assert parse_metrics("not_metrics 1\n") is None


def test_the_token_counters_a_stuck_check_reads() -> None:
    """Slow vs stuck S1: prompt and generated token totals, from either engine."""
    vllm = """
vllm:kv_cache_usage_perc{engine="0"} 0.1
vllm:prompt_tokens_total{engine="0"} 1200
vllm:generation_tokens_total{engine="0"} 300
"""
    sglang = """
sglang:token_usage{model_name="m"} 0.5
sglang:prompt_tokens_total{model_name="m"} 70
sglang:generation_tokens_total{model_name="m"} 9
"""

    left, right = parse_metrics(vllm), parse_metrics(sglang)

    assert left is not None and right is not None
    assert (left.prompt_tokens_total, left.generation_tokens_total) == (1200, 300)
    assert (right.prompt_tokens_total, right.generation_tokens_total) == (70, 9)


SGLANG_PAGE = """# HELP sglang:token_usage The token usage.
# TYPE sglang:token_usage gauge
sglang:token_usage{model_name="m",engine_type="unified",tp_rank="0",pp_rank="0"} 0.25
sglang:num_running_reqs{model_name="m",engine_type="unified",tp_rank="0",pp_rank="0"} 3.0
sglang:num_queue_reqs{model_name="m",engine_type="unified",tp_rank="0",pp_rank="0"} 2.0
sglang:max_total_num_tokens{model_name="m",engine_type="unified",tp_rank="0",pp_rank="0"} 573712.0
sglang:max_total_num_tokens{model_name="m",engine_type="unified",tp_rank="0",pp_rank="1"} 573712.0
sglang:page_size{model_name="m",engine_type="unified",tp_rank="0",pp_rank="0"} 16.0
sglang:page_size{model_name="m",engine_type="unified",tp_rank="0",pp_rank="1"} 16.0
sglang:num_retracted_requests_total{model_name="m"} 5.0
sglang:prompt_tokens_total{model_name="m"} 120.0
sglang:generation_tokens_total{model_name="m"} 340.0
sglang:cached_tokens_total{model_name="m"} 5360.0
"""


def test_sglang_s_real_metric_names_give_every_heartbeat_field() -> None:
    """SGLang 1.0.1's names (metrics_collector.py): retracted requests are its pre-emptions.
    The page size is one setting however many ranks report it."""
    sample = parse_metrics(SGLANG_PAGE)

    assert sample is not None
    assert sample.name == "sglang"
    assert sample.cache_pct == 25
    assert sample.running == 3
    assert sample.queued == 2
    assert sample.block_tokens == 16
    assert sample.capacity_tokens == 2 * 573712
    assert sample.preemptions_total == 5
    assert sample.prompt_tokens_total == 120
    assert sample.generation_tokens_total == 340
