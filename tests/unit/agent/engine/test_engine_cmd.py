from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.engine import controlfile as cf
from trishool_miner.agent.engine import engine_cmd


def test_argv_has_only_allowed_flags_and_no_request_log_flags() -> None:
    argv = engine_cmd.build_argv("/weights/rel", {"served_model_name": "m", "max_num_seqs": 256})
    assert argv == [
        "vllm",
        "serve",
        "/weights/rel",
        "--host",
        "0.0.0.0",  # noqa: S104
        "--port",
        "8000",
        "--enable-prompt-tokens-details",
        "--served-model-name",
        "m",
        "--max-num-seqs",
        "256",
    ]


@pytest.mark.parametrize("value", [True, False, None, 0, "false"])
def test_trust_remote_code_never_produces_a_command(value: Any, tmp_path: Path) -> None:
    settings = {"served_model_name": "m", "trust_remote_code": value}
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/weights/rel", settings)
    path = tmp_path / "engine.json"
    path.write_text(json.dumps({"model_dir": "/weights/rel", "settings": settings}))
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.argv_from_file(path)
    start = {"generation": 1, "model_dir": str(tmp_path / "rel"), "settings": settings}
    assert cf.validate_start(start, tmp_path) == "trust_remote_code"


def test_argv_from_file_reads_the_checked_file(tmp_path: Path) -> None:
    path = tmp_path / "engine.json"
    path.write_text(
        json.dumps({"model_dir": "/weights/rel", "settings": {"served_model_name": "m"}})
    )
    assert engine_cmd.argv_from_file(path)[2] == "/weights/rel"
    path.write_text("not json")
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.argv_from_file(path)


def test_validate_start_rejects_bad_generation_dir_and_settings(tmp_path: Path) -> None:
    good = {
        "generation": 1,
        "model_dir": str(tmp_path / "models" / "rel"),
        "settings": {"served_model_name": "m"},
    }
    assert cf.validate_start(good, tmp_path) is None
    assert cf.validate_start({**good, "generation": True}, tmp_path) == "bad_generation"
    assert cf.validate_start({**good, "model_dir": "/etc"}, tmp_path) == "model_dir_outside_data"
    assert cf.validate_start({**good, "settings": {"host": "x"}}, tmp_path) == "bad_settings"
    assert cf.validate_start({**good, "settings": None}, tmp_path) == "bad_settings"


def test_image_limits_become_compact_json_flags() -> None:
    argv = engine_cmd.build_argv(
        "/weights/rel",
        {
            "served_model_name": "m",
            "max_model_len": 4096,
            "limit_mm_per_prompt": 4,
            "max_pixels": 100352,
        },
    )
    assert argv[argv.index("--max-model-len") + 1] == "4096"
    assert argv[argv.index("--limit-mm-per-prompt") + 1] == '{"image":4}'
    assert argv[argv.index("--mm-processor-kwargs") + 1] == '{"max_pixels":100352}'


def test_text_only_settings_omit_image_flags() -> None:
    argv = engine_cmd.build_argv("/weights/rel", {"served_model_name": "m", "max_model_len": 128})
    assert "--max-model-len" in argv
    assert "--limit-mm-per-prompt" not in argv
    assert "--mm-processor-kwargs" not in argv


def test_one_image_limit_omits_the_other_flag() -> None:
    images = engine_cmd.build_argv(
        "/weights/rel", {"served_model_name": "m", "limit_mm_per_prompt": 1}
    )
    pixels = engine_cmd.build_argv("/weights/rel", {"served_model_name": "m", "max_pixels": 784})
    assert "--limit-mm-per-prompt" in images and "--mm-processor-kwargs" not in images
    assert images[images.index("--limit-mm-per-prompt") + 1] == '{"image":1}'
    assert "--mm-processor-kwargs" in pixels and "--limit-mm-per-prompt" not in pixels
    assert pixels[pixels.index("--mm-processor-kwargs") + 1] == '{"max_pixels":784}'


@pytest.mark.parametrize(
    "settings",
    [
        {"limit_mm_per_prompt": 0},
        {"limit_mm_per_prompt": 65},
        {"limit_mm_per_prompt": True},
        {"limit_mm_per_prompt": "4"},
        {"limit_mm_per_prompt": {"image": 4}},
        {"limit_mm_per_prompt": {"image": 4, "video": 1}},
        {"max_pixels": 783},
        {"max_pixels": 67_108_865},
        {"max_pixels": False},
        {"max_pixels": "784"},
        {"max_pixels": {"max_pixels": 784}},
        {"mm_processor_kwargs": {"max_pixels": 784}},
    ],
)
def test_image_limits_outside_the_allow_list_are_refused(settings: dict[str, Any]) -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/weights/rel", {"served_model_name": "m", **settings})


def test_image_limit_edges_are_accepted() -> None:
    low = engine_cmd.build_argv(
        "/weights/rel",
        {"served_model_name": "m", "limit_mm_per_prompt": 1, "max_pixels": 784},
    )
    high = engine_cmd.build_argv(
        "/weights/rel",
        {"served_model_name": "m", "limit_mm_per_prompt": 64, "max_pixels": 67_108_864},
    )
    assert low[low.index("--limit-mm-per-prompt") + 1] == '{"image":1}'
    assert low[low.index("--mm-processor-kwargs") + 1] == '{"max_pixels":784}'
    assert high[high.index("--limit-mm-per-prompt") + 1] == '{"image":64}'
    assert high[high.index("--mm-processor-kwargs") + 1] == '{"max_pixels":67108864}'


def test_cache_events_are_off_unless_the_release_asks_and_stay_inside_the_box() -> None:
    off = engine_cmd.build_argv("/weights/rel", {"served_model_name": "m"})
    assert "--kv-events-config" not in off
    on = engine_cmd.build_argv("/weights/rel", {"served_model_name": "m"}, cache_events=True)
    raw = on[on.index("--kv-events-config") + 1]
    config = json.loads(raw)
    assert config["enable_kv_cache_events"] is True
    assert config["endpoint"] == "tcp://*:5557"
    assert config["topic"] == "kv-events"


def test_engine_cmd_imports_stdlib_only() -> None:
    tree = ast.parse(Path(engine_cmd.__file__).read_text())
    modules = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert modules <= {"__future__", "json", "re", "pathlib", "typing"}


def test_toploc_layer_is_accepted_and_ignored() -> None:
    """TOPLOC is retired (9 Dec). A release that still names toploc_layer (night13's) loads as if
    it didn't: no hidden-state extraction, no KV transfer, chunked prefill as the release sets."""
    from trishool_miner.agent.engine import engine_cmd as ec

    plain = ec.build_argv("/w", {"served_model_name": "m"})
    with_layer = ec.build_argv("/w", {"served_model_name": "m", "toploc_layer": 64})
    chunked = ec.build_argv(
        "/w", {"served_model_name": "m", "toploc_layer": 64, "enable_chunked_prefill": True}
    )

    assert with_layer == plain
    assert "--kv-transfer-config" not in chunked and "--speculative-config" not in chunked


def test_a_toploc_layer_out_of_range_is_still_refused() -> None:
    import pytest as _pytest

    from trishool_miner.agent.engine import engine_cmd as ec

    for settings in (
        {"served_model_name": "m", "toploc_layer": 0},
        {"served_model_name": "m", "toploc_layer": True},
    ):
        with _pytest.raises(ec.SettingsError):
            ec.build_argv("/w", settings)


def _flag(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv else None


def test_chunked_prefill_off_schedules_a_whole_max_model_len_prompt() -> None:
    """I5, 7 Dec: with chunked prefill off, a step must hold a whole prompt. A release that names
    no max_num_batched_tokens gets max_model_len. A toploc_layer no longer turns it off."""
    off = {"served_model_name": "m", "max_model_len": 4096, "enable_chunked_prefill": False}
    toploc = {"served_model_name": "m", "max_model_len": 8192, "toploc_layer": 24}

    assert _flag(engine_cmd.build_argv("/w", off), "--max-num-batched-tokens") == "4096"
    assert "--max-num-batched-tokens" not in engine_cmd.build_argv("/w", toploc)
    on = {"served_model_name": "m", "max_model_len": 4096}
    assert "--max-num-batched-tokens" not in engine_cmd.build_argv("/w", on)


def test_max_num_batched_tokens_is_allowed_in_range_and_named_once() -> None:
    named = {
        "served_model_name": "m",
        "max_model_len": 4096,
        "enable_chunked_prefill": False,
        "max_num_batched_tokens": 16384,
    }
    argv = engine_cmd.build_argv("/w", named)
    assert argv.count("--max-num-batched-tokens") == 1
    assert _flag(argv, "--max-num-batched-tokens") == "16384"
    for bad in (127, 4_000_001, "4096", True):
        with pytest.raises(engine_cmd.SettingsError):
            engine_cmd.build_argv("/w", {"served_model_name": "m", "max_num_batched_tokens": bad})


def test_glm53_recipe_settings_build_the_recipe_flags() -> None:
    # vLLM recipe for zai-org/GLM-5.3 on 8x H200 (Python frontend; tokenizer mode left on auto).
    glm = {
        "served_model_name": "glm-5.3",
        "tensor_parallel_size": 8,
        "max_model_len": 262144,
        "kv_cache_dtype": "fp8",
        "tool_call_parser": "glm47",
        "enable_auto_tool_choice": True,
        "reasoning_parser": "glm47",
    }
    argv = engine_cmd.build_argv("/w", glm)
    assert _flag(argv, "--tensor-parallel-size") == "8"
    assert _flag(argv, "--max-model-len") == "262144"
    assert _flag(argv, "--kv-cache-dtype") == "fp8"
    assert _flag(argv, "--tool-call-parser") == "glm47"
    assert _flag(argv, "--reasoning-parser") == "glm47"
    assert "--enable-auto-tool-choice" in argv
    assert argv.count("--reasoning-parser") == 1


@pytest.mark.parametrize("bad", ["deepseek_r1x", "", "GLM47", None, True, 1, "glm47 --x"])
def test_reasoning_parser_outside_the_allow_list_is_refused(bad: Any) -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/w", {"served_model_name": "m", "reasoning_parser": bad})


# MTP, reasoning parser and the Qwen4 n-gram offload. The
# box builds each vLLM object itself from a few plain values, so a release can't widen them.


@pytest.mark.parametrize(
    "spec",
    [
        {"method": "mtp", "num_speculative_tokens": 0},
        {"method": "mtp", "num_speculative_tokens": 5},
        {"method": "mtp", "num_speculative_tokens": True},
        {"method": "mtp", "num_speculative_tokens": "2"},
        {"method": "ngram", "num_speculative_tokens": 2},
        {"method": "extract_hidden_states", "num_speculative_tokens": 1},
        {"method": "mtp"},
        {"num_speculative_tokens": 2},
        {"method": "mtp", "num_speculative_tokens": 2, "model": "/elsewhere"},
        {"method": "mtp", "num_speculative_tokens": 2, "draft_model_config": {}},
        "mtp",
        None,
    ],
)
def test_speculative_config_outside_the_allow_list_is_refused(spec: Any) -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/w", {"served_model_name": "m", "speculative_config": spec})


def test_mtp_with_a_leftover_toploc_layer_loads_as_mtp() -> None:
    """The layer no longer takes vLLM's one speculative slot (TOPLOC retired, 9 Dec)."""
    mtp = {"method": "mtp", "num_speculative_tokens": 2}
    settings = {"served_model_name": "m", "toploc_layer": 24, "speculative_config": mtp}

    argv = engine_cmd.build_argv("/w", settings)

    assert argv == engine_cmd.build_argv(
        "/w", {"served_model_name": "m", "speculative_config": mtp}
    )


@pytest.mark.parametrize("tokens", [1, 4])
def test_mtp_becomes_one_compact_speculative_config_flag(tokens: int) -> None:
    settings = {
        "served_model_name": "m",
        "speculative_config": {"method": "mtp", "num_speculative_tokens": tokens},
    }

    argv = engine_cmd.build_argv("/w", settings)

    assert argv.count("--speculative-config") == 1
    assert _flag(argv, "--speculative-config") == (
        '{"method":"mtp","num_speculative_tokens":' + str(tokens) + "}"
    )


@pytest.mark.parametrize("parser", ["qwen3x", "", None, True, "deepseek_r1 --trust-remote-code"])
def test_unknown_reasoning_parser_is_refused(parser: Any) -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/w", {"served_model_name": "m", "reasoning_parser": parser})


@pytest.mark.parametrize("parser", engine_cmd.REASONING_PARSERS)
def test_reasoning_parser_becomes_its_flag(parser: str) -> None:
    argv = engine_cmd.build_argv("/w", {"served_model_name": "m", "reasoning_parser": parser})

    assert _flag(argv, "--reasoning-parser") == parser


@pytest.mark.parametrize("value", ["true", 1, None, {"cpu_offload": True}])
def test_ngram_cpu_offload_must_be_true_or_false(value: Any) -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/w", {"served_model_name": "m", "ngram_cpu_offload": value})


def test_ngram_cpu_offload_on_becomes_the_engram_config_and_off_adds_nothing() -> None:
    on = engine_cmd.build_argv("/w", {"served_model_name": "m", "ngram_cpu_offload": True})
    off = engine_cmd.build_argv("/w", {"served_model_name": "m", "ngram_cpu_offload": False})

    assert _flag(on, "--engram-config") == '{"cpu_offload":true}'
    assert "--engram-config" not in off
