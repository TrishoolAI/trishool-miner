from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.engine import EngineError, build_argv, parse_settings

REL = "rel-1"


def argv_for(tmp_path: Path, settings: dict[str, Any]) -> list[str]:
    model_dir = tmp_path / "models" / REL
    return build_argv(model_dir, parse_settings(settings, model_dir, REL))


def test_valid_settings_build_argv(tmp_path: Path) -> None:
    argv = argv_for(
        tmp_path,
        {
            "served_model_name": "m1",
            "tensor_parallel_size": 2,
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.9,
            "dtype": "bfloat16",
            "quantization": None,
            "kv_cache_dtype": "fp8",
            "enable_prefix_caching": True,
            "enable_chunked_prefill": False,
            "max_num_seqs": 64,
            "tool_call_parser": "hermes",
            "enable_auto_tool_choice": True,
            "chat_template": "chat.jinja",
            "ready_timeout_s": 900,
            "cache_events": True,
        },
    )
    assert argv[:3] == ["vllm", "serve", str(tmp_path / "models" / REL)]
    assert argv[3:7] == ["--host", "0.0.0.0", "--port", "8000"]  # noqa: S104
    assert "--enable-prompt-tokens-details" in argv
    for pair in (
        ["--served-model-name", "m1"],
        ["--tensor-parallel-size", "2"],
        ["--max-model-len", "8192"],
        ["--gpu-memory-utilization", "0.9"],
        ["--dtype", "bfloat16"],
        ["--kv-cache-dtype", "fp8"],
        ["--max-num-seqs", "64"],
        ["--tool-call-parser", "hermes"],
        ["--chat-template", str(tmp_path / "models" / REL / "chat.jinja")],
    ):
        i = argv.index(pair[0])
        assert argv[i + 1] == pair[1]
    assert "--enable-prefix-caching" in argv
    assert "--no-enable-chunked-prefill" in argv
    assert "--enable-auto-tool-choice" in argv
    assert "--quantization" not in argv
    # agent-side keys never reach vLLM
    assert "--ready-timeout-s" not in argv
    assert "--kv-events-config" in argv
    assert not any(a.startswith("--trust-remote-code") for a in argv)


def test_defaults_served_name_to_release(tmp_path: Path) -> None:
    argv = argv_for(tmp_path, {})
    assert argv[argv.index("--served-model-name") + 1] == REL


@pytest.mark.parametrize("value", [True, False, None, 0, "false"])
def test_trust_remote_code_always_rejected(tmp_path: Path, value: Any) -> None:
    with pytest.raises(EngineError) as ei:
        argv_for(tmp_path, {"trust_remote_code": value})
    assert ei.value.code == "engine_setting_not_allowed"


@pytest.mark.parametrize(
    "key",
    [
        "trust-remote-code",
        "api_key",
        "host",
        "port",
        "ssl_keyfile",
        "foo",
        "extra_args",
        "mm_processor_kwargs",
    ],
)
def test_unknown_key_rejected(tmp_path: Path, key: str) -> None:
    with pytest.raises(EngineError) as ei:
        argv_for(tmp_path, {key: "x"})
    assert ei.value.code == "engine_setting_not_allowed"


@pytest.mark.parametrize(
    "name",
    [
        "../x",
        "/etc/passwd",
        "..",
        ".hidden/../x",
        "x y",
        "",
        "a\\b",
        "a/../x",
        "../a/x",
        "a/..",
        "./x",
        "a/./x",
        "a//x",
        "a/b/c",
        "/abs/x",
        "a/",
        "/",
    ],
)
def test_chat_template_traversal_rejected(tmp_path: Path, name: str) -> None:
    with pytest.raises(EngineError):
        argv_for(tmp_path, {"chat_template": name})


def test_chat_template_symlink_escape_rejected(tmp_path: Path) -> None:
    d = tmp_path / "models" / REL
    d.mkdir(parents=True)
    (d / "evil.jinja").symlink_to(tmp_path)
    with pytest.raises(EngineError):
        parse_settings({"chat_template": "evil.jinja"}, d, REL)


def test_gpu_memory_utilization_accepts_a_decimal_string(tmp_path: Path) -> None:
    argv = argv_for(tmp_path, {"gpu_memory_utilization": "0.5"})
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.5"


@pytest.mark.parametrize(
    "settings",
    [
        {"tensor_parallel_size": 0},
        {"tensor_parallel_size": 9},
        {"tensor_parallel_size": True},
        {"gpu_memory_utilization": 0.1},
        {"gpu_memory_utilization": 0.99},
        {"gpu_memory_utilization": "0.1"},
        {"gpu_memory_utilization": "nope"},
        {"dtype": "float64"},
        {"quantization": "evil"},
        {"enable_prefix_caching": "yes"},
        {"tool_call_parser": "../x"},
        {"allowed_tiers": ["green"]},
        {"system_policy": {"blue": "x"}},
        {"served_model_name": "bad name; rm"},
        {"ready_timeout_s": "10"},
        {"limit_mm_per_prompt": 0},
        {"limit_mm_per_prompt": 65},
        {"limit_mm_per_prompt": True},
        {"limit_mm_per_prompt": "4"},
        {"limit_mm_per_prompt": {"image": 4}},
        {"max_pixels": 783},
        {"max_pixels": 67_108_865},
        {"max_pixels": {"max_pixels": 784}},
    ],
)
def test_invalid_values_rejected(tmp_path: Path, settings: dict[str, Any]) -> None:
    with pytest.raises(EngineError) as ei:
        argv_for(tmp_path, settings)
    assert ei.value.code == "engine_setting_not_allowed"


def test_signed_image_limits_reach_vllm(tmp_path: Path) -> None:
    argv = argv_for(
        tmp_path,
        {"max_model_len": 128, "limit_mm_per_prompt": 2, "max_pixels": 784},
    )
    assert argv[argv.index("--max-model-len") + 1] == "128"
    assert argv[argv.index("--limit-mm-per-prompt") + 1] == '{"image":2,"video":0,"audio":0}'
    assert argv[argv.index("--mm-processor-kwargs") + 1] == '{"max_pixels":784}'


def test_agent_side_settings_parsed(tmp_path: Path) -> None:
    p = parse_settings({"ready_timeout_s": 5, "cache_events": True}, tmp_path, REL)
    assert (p.ready_timeout_s, p.cache_events) == (5, True)


# Qwen4 text-only without remote code (BX-26): the repo's standard template lives one folder
# down (tokenizer-compat/chat_template.jinja); vLLM's own qwen4 tokenizer mode needs the
# checkpoint's Python encoder, so a release names tokenizer_mode "hf"; the image processor is
# custom code too, so the release turns images off with language_model_only.
QWEN4 = {
    "served_model_name": "qwen4",
    "tokenizer_mode": "hf",
    "chat_template": "tokenizer-compat/chat_template.jinja",
    "language_model_only": True,
}


def test_qwen4_text_only_settings_build_argv(tmp_path: Path) -> None:
    argv = argv_for(tmp_path, QWEN4)
    model_dir = tmp_path / "models" / REL
    assert argv[argv.index("--tokenizer-mode") + 1] == "hf"
    assert argv[argv.index("--chat-template") + 1] == str(
        model_dir / "tokenizer-compat" / "chat_template.jinja"
    )
    assert "--language-model-only" in argv
    assert not any(a.startswith("--trust-remote-code") for a in argv)


def test_language_model_only_false_adds_no_flag(tmp_path: Path) -> None:
    argv = argv_for(tmp_path, {"language_model_only": False})
    assert "--language-model-only" not in argv


@pytest.mark.parametrize(
    "settings",
    [
        {"tokenizer_mode": "qwen4"},  # needs the checkpoint's own Python encoder
        {"tokenizer_mode": "auto"},  # vLLM rewrites auto to qwen4 for this architecture
        {"tokenizer_mode": "custom"},
        {"tokenizer_mode": "mistral"},
        {"tokenizer_mode": True},
        {"tokenizer_mode": None},
        {"language_model_only": "true"},
        {"language_model_only": 1},
        {"language_model_only": True, "limit_mm_per_prompt": 1},
        {"language_model_only": True, "max_pixels": 1024},
    ],
)
def test_qwen4_settings_bad_values_rejected(tmp_path: Path, settings: dict[str, Any]) -> None:
    with pytest.raises(EngineError) as ei:
        argv_for(tmp_path, settings)
    assert ei.value.code == "engine_setting_not_allowed"


def test_chat_template_subfolder_symlink_escape_rejected(tmp_path: Path) -> None:
    d = tmp_path / "models" / REL
    (d / "tokenizer-compat").mkdir(parents=True)
    (d / "tokenizer-compat" / "chat_template.jinja").symlink_to(tmp_path / "outside.jinja")
    with pytest.raises(EngineError):
        parse_settings({"chat_template": "tokenizer-compat/chat_template.jinja"}, d, REL)


def test_chat_template_symlinked_subfolder_escape_rejected(tmp_path: Path) -> None:
    d = tmp_path / "models" / REL
    d.mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    (d / "tokenizer-compat").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(EngineError):
        parse_settings({"chat_template": "tokenizer-compat/chat_template.jinja"}, d, REL)


def test_effort_settings_reach_the_agent_and_never_the_engine(tmp_path: Path) -> None:
    settings = {
        "reasoning_effort_map": {"low": "low", "medium": "high", "high": "max"},
        "reasoning_effort_default": "medium",
        "can_disable_thinking": False,
    }
    assert argv_for(tmp_path, settings) == argv_for(tmp_path, {})


@pytest.mark.parametrize(
    "bad",
    [
        {"reasoning_effort_map": {}},
        {"reasoning_effort_map": {"none": "low"}},
        {"reasoning_effort_map": {"low": "minimal"}},
        {"reasoning_effort_map": ["low"]},
        {"reasoning_effort_default": "max"},
        {"reasoning_effort_default": None},
        {"can_disable_thinking": "false"},
    ],
)
def test_bad_effort_settings_are_refused(tmp_path: Path, bad: dict[str, Any]) -> None:
    with pytest.raises(EngineError):
        parse_settings(bad, tmp_path, REL)


def test_an_admission_table_is_allowed_and_checked(tmp_path: Path) -> None:
    parse_settings({"admission": {"kv_fit": {"mode": "enforce"}}}, tmp_path, "rel-1")

    with pytest.raises(EngineError):
        parse_settings({"admission": {"kv_fit": {"mode": "loud"}}}, tmp_path, "rel-1")
