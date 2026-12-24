"""Nothing in a request or a release can make vLLM run anything on the box: every vLLM switch that
could load code, take a template, adapter, tool server or local file from outside, or fetch media
from the internet stays off, whatever a release or a compose sets. Media URLs are refused; inline
`data:` images still work."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.engine import engine_cmd
from trishool_miner.agent.engine import supervisor as sup

BASE = {"served_model_name": "m"}

# Each switch as a release could try to set it. None of these names is in VLLM_KEYS.
FLAG_SETTINGS = [
    pytest.param({"tool_server": "demo"}, id="--tool-server"),
    pytest.param({"tool_server": "mcp.example:8080"}, id="--tool-server-mcp"),
    pytest.param({"trust_request_chat_template": True}, id="--trust-request-chat-template"),
    pytest.param({"trust_remote_code": True}, id="--trust-remote-code"),
    pytest.param({"enable_lora": True}, id="--enable-lora"),
    pytest.param({"lora_modules": "a=/data/a"}, id="--lora-modules"),
    pytest.param({"trust_request_mm_kwargs": True}, id="--trust-request-mm-kwargs"),
    pytest.param({"enable_mm_embeds": True}, id="--enable-mm-embeds"),
    pytest.param({"enable_prompt_embeds": True}, id="--enable-prompt-embeds"),
    pytest.param({"allowed_local_media_path": "/"}, id="--allowed-local-media-path"),
    pytest.param({"allowed_media_domains": ["example.com"]}, id="--allowed-media-domains"),
    pytest.param({"media_io_kwargs": {"video": {"num_frames": 4}}}, id="--media-io-kwargs"),
    pytest.param({"mm_processor_kwargs": {"max_pixels": 784}}, id="--mm-processor-kwargs"),
    pytest.param({"limit_mm_per_prompt": {"image": 1, "video": 4}}, id="video-via-limit"),
]

# Each environment switch as a compose, an image or a parent process could try to set it.
ENV_SWITCHES = [
    pytest.param("VLLM_SERVER_DEV_MODE", "1", id="VLLM_SERVER_DEV_MODE"),
    pytest.param("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "1", id="VLLM_ALLOW_RUNTIME_LORA_UPDATING"),
    pytest.param("VLLM_ALLOW_INSECURE_SERIALIZATION", "1", id="VLLM_ALLOW_INSECURE_SERIALIZATION"),
    pytest.param("VLLM_MEDIA_URL_ALLOW_REDIRECTS", "1", id="VLLM_MEDIA_URL_ALLOW_REDIRECTS"),
    pytest.param("VLLM_PLUGINS", "evil", id="VLLM_PLUGINS"),
    pytest.param("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1", id="VLLM_ALLOW_LONG_MAX_MODEL_LEN"),
    pytest.param("HF_HUB_OFFLINE", "0", id="HF_HUB_OFFLINE"),
    pytest.param("PYTHONPATH", "/data/evil", id="PYTHONPATH"),
    pytest.param("PYTHONSTARTUP", "/data/evil.py", id="PYTHONSTARTUP"),
]

# Flags that must never appear in any command the box builds.
NEVER_IN_ARGV = (
    "--tool-server",
    "--trust-request-chat-template",
    "--trust-remote-code",
    "--enable-lora",
    "--lora-modules",
    "--trust-request-mm-kwargs",
    "--enable-mm-embeds",
    "--enable-prompt-embeds",
    "--allowed-local-media-path",
    "--media-io-kwargs",
)

# Every setting a release may name, at an accepted value: the widest command a release can ask
# for. Built in two halves because TOPLOC and MTP, and language-model-only and image limits,
# are refused together.
WIDEST = [
    {
        **BASE,
        "tensor_parallel_size": 2,
        "max_model_len": 8192,
        "limit_mm_per_prompt": 4,
        "max_pixels": 784,
        "gpu_memory_utilization": 0.9,
        "dtype": "bfloat16",
        "quantization": "fp8",
        "kv_cache_dtype": "fp8",
        "enable_prefix_caching": True,
        "max_num_seqs": 64,
        "max_num_batched_tokens": 8192,
        "enable_chunked_prefill": True,
        "tool_call_parser": "hermes",
        "reasoning_parser": "qwen3",
        "enable_auto_tool_choice": True,
        "tokenizer_mode": "hf",
        "speculative_config": {"method": "mtp", "num_speculative_tokens": 1},
        "ngram_cpu_offload": True,
    },
    {**BASE, "language_model_only": True, "toploc_layer": 24, "enable_chunked_prefill": False},
]


@pytest.mark.parametrize("setting", FLAG_SETTINGS)
def test_a_release_cannot_turn_on_a_must_stay_off_switch(setting: dict[str, Any]) -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/weights/rel", {**BASE, **setting})


@pytest.mark.parametrize("setting", FLAG_SETTINGS)
def test_an_engine_file_with_a_must_stay_off_switch_gives_no_command(
    setting: dict[str, Any], tmp_path: Path
) -> None:
    engine_file = tmp_path / "engine.json"
    engine_file.write_text(
        json.dumps({"model_dir": "/weights/rel", "settings": {**BASE, **setting}})
    )

    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.argv_from_file(engine_file)


@pytest.mark.parametrize("settings", WIDEST)
@pytest.mark.parametrize("loopback", [False, True])
def test_no_command_the_box_builds_holds_a_must_stay_off_flag(
    settings: dict[str, Any], loopback: bool
) -> None:
    argv = engine_cmd.build_argv("/weights/rel", settings, cache_events=True, loopback=loopback)

    assert [flag for flag in argv if flag.split("=")[0] in NEVER_IN_ARGV] == []


@pytest.mark.parametrize(("name", "value"), ENV_SWITCHES)
def test_the_engine_never_gets_a_must_stay_off_environment_switch(name: str, value: str) -> None:
    env = sup.engine_env({"PATH": "/usr/bin", name: value})

    assert env.get(name, "") != value


def test_media_redirects_are_off_whatever_the_box_was_given() -> None:
    env = sup.engine_env({"VLLM_MEDIA_URL_ALLOW_REDIRECTS": "1"})

    assert env["VLLM_MEDIA_URL_ALLOW_REDIRECTS"] == "0"


@pytest.mark.parametrize("settings", [BASE, *WIDEST])
def test_every_command_allows_media_urls_from_a_domain_that_never_resolves(
    settings: dict[str, Any],
) -> None:
    """vLLM fetches http(s) media from any domain unless `--allowed-media-domains` is set.
    `media.invalid` is a reserved name (RFC 6761) that never resolves, so every URL is refused
    before any connection; inline `data:` images are not URLs and still work."""
    argv = engine_cmd.build_argv("/weights/rel", settings)

    assert argv.count("--allowed-media-domains") == 1
    assert argv[argv.index("--allowed-media-domains") + 1] == "media.invalid"


@pytest.mark.parametrize(
    ("settings", "limits"),
    [
        (BASE, '{"video":0,"audio":0}'),
        ({**BASE, "limit_mm_per_prompt": 4}, '{"image":4,"video":0,"audio":0}'),
    ],
)
def test_video_and_audio_are_always_off(settings: dict[str, Any], limits: str) -> None:
    """A release names only an image count; video and audio inputs are never accepted (a model
    that leaves image unnamed keeps vLLM's own image default)."""
    argv = engine_cmd.build_argv("/weights/rel", settings)

    assert argv.count("--limit-mm-per-prompt") == 1
    assert argv[argv.index("--limit-mm-per-prompt") + 1] == limits


def test_a_language_model_only_release_needs_no_media_limits() -> None:
    argv = engine_cmd.build_argv("/weights/rel", {**BASE, "language_model_only": True})

    assert "--language-model-only" in argv
    assert "--limit-mm-per-prompt" not in argv


def test_the_engine_image_build_checks_the_media_flags_exist() -> None:
    dockerfile = (Path(__file__).parents[4] / "image" / "engine.Dockerfile").read_text()
    run = dockerfile[dockerfile.index("python3 -B /tmp/check_vllm_flags.py") :].split("\n", 1)[0]

    assert "--allowed-media-domains" in run.split()
    assert "--limit-mm-per-prompt" in run.split()
