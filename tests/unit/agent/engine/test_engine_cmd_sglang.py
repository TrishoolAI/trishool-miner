"""The SGLang command line: the same allow-list rule as vLLM, SGLang's own flag names."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.engine import controlfile as cf
from trishool_miner.agent.engine import engine_cmd

BASE = {"served_model_name": "m"}


def sglang(settings: dict[str, Any], **switches: bool) -> list[str]:
    return engine_cmd.build_argv("/weights/rel", settings, engine="sglang", **switches)


def test_sglang_argv_turns_on_metrics_cache_report_and_a_page_size_and_logs_no_access() -> None:
    """Metrics feed routing (off by default in SGLang), the cache report feeds billing's cached
    tokens, the page size keeps the cache map at one event per 16 tokens (SGLang's default is
    1), and the uvicorn access log is off: every path starts with `/`."""
    argv = sglang({**BASE, "max_num_seqs": 256})

    assert argv == [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        "/weights/rel",
        "--host",
        "0.0.0.0",  # noqa: S104
        "--port",
        "8000",
        "--enable-metrics",
        "--enable-cache-report",
        "--log-level",
        "info",
        "--served-model-name",
        "m",
        "--max-running-requests",
        "256",
        "--page-size",
        "16",
        "--uvicorn-access-log-exclude-prefixes",
        "/",
    ]


def test_sglang_settings_use_sglang_flag_names(tmp_path: Path) -> None:
    template = tmp_path / "chat.jinja"
    template.write_text("{{ messages }}")
    argv = engine_cmd.build_argv(
        tmp_path,
        {
            **BASE,
            "tensor_parallel_size": 2,
            "max_model_len": 8192,
            "mem_fraction_static": 0.85,
            "dtype": "bfloat16",
            "quantization": "fp8",
            "kv_cache_dtype": "fp8_e4m3",
            "chunked_prefill_size": 4096,
            "page_size": 64,
            "chat_template": "chat.jinja",
            "enable_prefix_caching": True,
        },
        engine="sglang",
    )

    def value(flag: str) -> str:
        return argv[argv.index(flag) + 1]

    assert value("--tp-size") == "2"
    assert value("--context-length") == "8192"
    assert value("--mem-fraction-static") == "0.85"
    assert value("--dtype") == "bfloat16"
    assert value("--quantization") == "fp8"
    assert value("--kv-cache-dtype") == "fp8_e4m3"
    assert value("--chunked-prefill-size") == "4096"
    assert value("--page-size") == "64"
    assert value("--chat-template") == str(template.resolve())
    assert "--disable-radix-cache" not in argv


def test_prefix_caching_off_disables_the_radix_cache() -> None:
    assert "--disable-radix-cache" in sglang({**BASE, "enable_prefix_caching": False})


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        ("hermes", "hermes"),
        ("llama3_json", "llama3"),
        ("qwen3_xml", "qwen3_coder"),
        ("qwen3_coder", "qwen3_coder"),
        ("deepseek_v3", "deepseekv3"),
        ("openai", "gpt-oss"),
        ("glm47", "glm47"),
    ],
)
def test_tool_call_parsers_are_named_in_sglang_s_words(ours: str, theirs: str) -> None:
    """Releases name parsers in one vocabulary; SGLang 1.0.1 registers others."""
    argv = sglang({**BASE, "tool_call_parser": ours, "enable_auto_tool_choice": True})

    assert argv[argv.index("--tool-call-parser") + 1] == theirs
    assert "--enable-auto-tool-choice" not in argv  # SGLang has no such flag


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [("deepseek_r1", "deepseek-r1"), ("deepseek_v3", "deepseek-v3"), ("glm47", "glm45")],
)
def test_reasoning_parsers_are_named_in_sglang_s_words(ours: str, theirs: str) -> None:
    argv = sglang({**BASE, "reasoning_parser": ours})

    assert argv[argv.index("--reasoning-parser") + 1] == theirs


@pytest.mark.parametrize(
    "setting",
    [
        {"tool_call_parser": "granite"},
        {"reasoning_parser": "granite"},
        {"gpu_memory_utilization": 0.9},
        {"max_num_batched_tokens": 8192},
        {"enable_chunked_prefill": False},
        {"limit_mm_per_prompt": 1},
        {"max_pixels": 784},
        {"language_model_only": True},
        {"tokenizer_mode": "hf"},
        {"speculative_config": {"method": "mtp", "num_speculative_tokens": 1}},
        {"toploc_layer": 28},
        {"ngram_cpu_offload": True},
        {"log_requests": True},
        {"log_requests_level": 3},
        {"crash_dump_folder": "/tmp/x"},  # noqa: S108
        {"uvicorn_access_log_exclude_prefixes": []},
        {"enable_metrics": False},
        {"trust_remote_code": False},
        {"page_size": 1},
        {"page_size": 8},
        {"mem_fraction_static": 0.99},
        {"mem_fraction_static": True},
        {"chunked_prefill_size": 64},
        {"quantization": "gguf"},
        {"kv_cache_dtype": "nvfp4_ds_mla"},
    ],
)
def test_a_setting_off_the_sglang_allow_list_is_refused(setting: dict[str, Any]) -> None:
    """Fail closed: request logging, crash dumps, access logs and anything unmapped."""
    with pytest.raises(engine_cmd.SettingsError):
        sglang({**BASE, **setting})


def test_sglang_cache_events_bind_on_the_box_network_or_loopback() -> None:
    """SGLang's own config keys: it binds only when told to for a concrete address."""
    off = sglang(BASE)
    box = sglang(BASE, cache_events=True)
    loop = sglang(BASE, cache_events=True, loopback=True)

    assert "--kv-events-config" not in off
    assert json.loads(box[box.index("--kv-events-config") + 1]) == {
        "bind": True,
        "endpoint": "tcp://*:5557",
        "publisher": "zmq",
        "topic": "kv-events",
    }
    assert json.loads(loop[loop.index("--kv-events-config") + 1])["endpoint"] == (
        "tcp://127.0.0.1:5557"
    )
    assert loop[loop.index("--host") + 1] == "127.0.0.1"


def test_an_eager_box_turns_cuda_graphs_off() -> None:
    assert "--disable-cuda-graph" in sglang(BASE, eager=True)
    assert "--disable-cuda-graph" not in sglang(BASE)


@pytest.mark.parametrize("engine", ["tgi", "", None, "SGLANG", 1])
def test_an_unknown_engine_is_refused(engine: Any) -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/weights/rel", BASE, engine=engine)


def test_vllm_stays_the_default_engine() -> None:
    assert engine_cmd.build_argv("/weights/rel", BASE)[:2] == ["vllm", "serve"]
    assert engine_cmd.engine_of(None) == "vllm"


def test_the_engine_file_names_its_engine(tmp_path: Path) -> None:
    path = tmp_path / "engine.json"
    path.write_text(json.dumps({"model_dir": "/weights/rel", "settings": BASE, "engine": "sglang"}))

    assert engine_cmd.argv_from_file(path)[:3] == ["python3", "-m", "sglang.launch_server"]
    assert engine_cmd.engine_from_file(path) == "sglang"


def test_an_engine_file_without_an_engine_is_vllm(tmp_path: Path) -> None:
    path = tmp_path / "engine.json"
    path.write_text(json.dumps({"model_dir": "/weights/rel", "settings": BASE}))

    assert engine_cmd.engine_from_file(path) == "vllm"


def test_a_start_file_names_sglang_only_when_it_runs_sglang(tmp_path: Path) -> None:
    """A vLLM start file stays exactly as before."""
    vllm = cf.write_start(tmp_path, 1, str(tmp_path / "m"), "rel", BASE)
    assert "engine" not in vllm
    started = cf.write_start(tmp_path, 2, str(tmp_path / "m"), "rel", BASE, engine="sglang")
    assert started["engine"] == "sglang"
    assert cf.read_start(tmp_path)["engine"] == "sglang"  # type: ignore[index]


def test_validate_start_checks_settings_against_the_named_engine(tmp_path: Path) -> None:
    start = {
        "generation": 1,
        "model_dir": str(tmp_path / "models" / "rel"),
        "settings": {**BASE, "mem_fraction_static": 0.8},
    }

    assert cf.validate_start(start, tmp_path) == "bad_settings"  # not a vLLM key
    assert cf.validate_start({**start, "engine": "sglang"}, tmp_path) is None
    assert cf.validate_start({**start, "engine": "tgi"}, tmp_path) == "bad_settings"


def test_the_sglang_image_checks_exactly_the_flags_the_code_passes() -> None:
    dockerfile = (Path(__file__).parents[4] / "image" / "engine-sglang.Dockerfile").read_text()
    run = dockerfile[dockerfile.index("python3 /tmp/check_sglang_flags.py") :].split("\n", 1)[0]
    listed = [word for word in run.split() if word.startswith("--") and "=" not in word]

    assert listed == ["--sglang-version", *engine_cmd.SGLANG_IMAGE_CHECKED_FLAGS]
