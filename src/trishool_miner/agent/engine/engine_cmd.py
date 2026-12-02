"""The one place that turns checked engine settings into the vLLM command line.

STDLIB ONLY and no package imports: this file is also copied next to supervisor.py inside the
engine image. Anything not listed in VLLM_KEYS is refused, `trust_remote_code` in every spelling.
`engine.json` (what the supervisor reads back) is `{"model_dir": str, "settings": {...}}`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

VLLM_HOST = "0.0.0.0"  # inside the engine container; no published port, internal network only  # noqa: S104
VLLM_PORT = 8000
# DEV-BOX VERIFICATION: request logging. Recent vLLM has request logging OFF by default
# (`--enable-log-requests` opts in; `--disable-log-requests` is deprecated/removed in newer
# releases). We emit nothing; if v0.34 turns out to log requests by default, put the right
# flag(s) here (e.g. ("--disable-log-requests",)) -- this is the only place to change.
REQUEST_LOG_FLAGS: tuple[str, ...] = ()
# Published only inside the engine container. Compose puts that container on the internal
# `box` network and rejects a published port, so nothing outside the box can connect.
KV_EVENTS_CONFIG = (
    '{"enable_kv_cache_events":true,"endpoint":"tcp://*:5557",'
    '"publisher":"zmq","topic":"kv-events"}'
)

DTYPES = ("auto", "bfloat16", "float16")
QUANTIZATIONS = ("awq", "gptq", "fp8", "compressed-tensors", "bitsandbytes", "modelopt")
KV_CACHE_DTYPES = ("auto", "fp8", "fp8_e4m3", "fp8_e5m2")
TOOL_CALL_PARSERS = (
    "hermes",
    "llama3_json",
    "mistral",
    "pythonic",
    "qwen3_xml",
    "qwen3_coder",
    "deepseek_v3",
    "granite",
    "internlm",
    "openai",
)
VLLM_KEYS = frozenset(
    {
        "served_model_name",
        "tensor_parallel_size",
        "max_model_len",
        "limit_mm_per_prompt",
        "max_pixels",
        "gpu_memory_utilization",
        "dtype",
        "quantization",
        "kv_cache_dtype",
        "enable_prefix_caching",
        "max_num_seqs",
        "enable_chunked_prefill",
        "tool_call_parser",
        "enable_auto_tool_choice",
        "chat_template",
    }
)
_TEMPLATE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:-]{0,127}$")


class SettingsError(ValueError):
    """The settings are not on the allow-list (or have a bad value)."""


def _int(value: Any, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise SettingsError("bad_setting")
    return value


def _enum(value: Any, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise SettingsError("bad_setting")
    return value


def _bool(value: Any) -> bool:
    if not isinstance(value, bool):
        raise SettingsError("bad_setting")
    return value


def _chat_template(name: Any, model_dir: Path) -> str:
    """A bare filename inside the model dir; no separators, no traversal."""
    if not isinstance(name, str) or not _TEMPLATE_RE.fullmatch(name) or name in (".", ".."):
        raise SettingsError("bad_setting")
    path = (model_dir / name).resolve()
    if path.parent != model_dir.resolve():
        raise SettingsError("bad_setting")
    return str(path)


def _gpu_memory_utilization(value: Any) -> float:
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            raise SettingsError("bad_setting") from None
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0.5 <= value <= 0.98:
        raise SettingsError("bad_setting")
    return float(value)


def served_model_name(settings: dict[str, Any]) -> str:
    name = settings.get("served_model_name")
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise SettingsError("bad_setting")
    return name


def build_argv(
    model_dir: str | Path, settings: dict[str, Any], *, cache_events: bool = False
) -> list[str]:
    """`vllm serve <model_dir> --host .. --port .. <allowed flags>`; raises SettingsError."""
    if not isinstance(settings, dict) or any(key not in VLLM_KEYS for key in settings):
        raise SettingsError("setting_not_allowed")
    directory = Path(model_dir)
    args = ["--served-model-name", served_model_name(settings)]

    def put(flag: str, value: Any) -> None:
        args.extend([flag, str(value)])

    if "tensor_parallel_size" in settings:
        put("--tensor-parallel-size", _int(settings["tensor_parallel_size"], 1, 8))
    if "max_model_len" in settings:
        put("--max-model-len", _int(settings["max_model_len"], 128, 4_000_000))
    # The box builds both objects. A release names a count or a pixel cap, never a
    # processor dict or a second modality, so it cannot widen what was signed.
    if "limit_mm_per_prompt" in settings:
        images = _int(settings["limit_mm_per_prompt"], 1, 64)
        put("--limit-mm-per-prompt", json.dumps({"image": images}, separators=(",", ":")))
    if "max_pixels" in settings:
        pixels = _int(settings["max_pixels"], 784, 67_108_864)
        put("--mm-processor-kwargs", json.dumps({"max_pixels": pixels}, separators=(",", ":")))
    if "gpu_memory_utilization" in settings:
        put("--gpu-memory-utilization", _gpu_memory_utilization(settings["gpu_memory_utilization"]))
    if "dtype" in settings:
        put("--dtype", _enum(settings["dtype"], DTYPES))
    if settings.get("quantization") is not None:
        put("--quantization", _enum(settings["quantization"], QUANTIZATIONS))
    if "kv_cache_dtype" in settings:
        put("--kv-cache-dtype", _enum(settings["kv_cache_dtype"], KV_CACHE_DTYPES))
    for key, flag in (
        ("enable_prefix_caching", "--enable-prefix-caching"),
        ("enable_chunked_prefill", "--enable-chunked-prefill"),
    ):
        if key in settings:
            args.append(flag if _bool(settings[key]) else "--no-" + flag[2:])
    if "max_num_seqs" in settings:
        put("--max-num-seqs", _int(settings["max_num_seqs"], 1, 4096))
    if "tool_call_parser" in settings:
        put("--tool-call-parser", _enum(settings["tool_call_parser"], TOOL_CALL_PARSERS))
    if "enable_auto_tool_choice" in settings and _bool(settings["enable_auto_tool_choice"]):
        args.append("--enable-auto-tool-choice")
    if "chat_template" in settings:
        put("--chat-template", _chat_template(settings["chat_template"], directory))

    argv = [
        "vllm",
        "serve",
        str(directory),
        "--host",
        VLLM_HOST,
        "--port",
        str(VLLM_PORT),
        # Always on: usage then includes prompt_tokens_details.cached_tokens. Not a signed
        # setting, so a release cannot turn billing's cached-token count off. vLLM 0.34.0
        # registers this flag (default false) and accepts request field cache_salt.
        "--enable-prompt-tokens-details",
        *args,
        *REQUEST_LOG_FLAGS,
    ]
    if cache_events:
        argv.extend(["--kv-events-config", KV_EVENTS_CONFIG])
    return argv


def load_engine_file(path: Path) -> tuple[str, dict[str, Any]]:
    """Read `engine.json`; raises SettingsError if it is missing, malformed or not allowed."""
    model_dir, settings, _cache_events = _read_engine_file(path)
    return model_dir, settings


def argv_from_file(path: Path) -> list[str]:
    model_dir, settings, cache_events = _read_engine_file(path)
    return build_argv(model_dir, settings, cache_events=cache_events)


def _read_engine_file(path: Path) -> tuple[str, dict[str, Any], bool]:
    try:
        with open(path, encoding="utf-8") as handle:
            body = json.load(handle)
    except (OSError, ValueError) as error:
        raise SettingsError("engine_file_unreadable") from error
    if not isinstance(body, dict) or not isinstance(body.get("model_dir"), str):
        raise SettingsError("engine_file_malformed")
    settings = body.get("settings")
    if not isinstance(settings, dict):
        raise SettingsError("engine_file_malformed")
    cache_events = body.get("cache_events", False)
    if not isinstance(cache_events, bool):
        raise SettingsError("bad_setting")
    build_argv(body["model_dir"], settings)
    return body["model_dir"], settings, cache_events
