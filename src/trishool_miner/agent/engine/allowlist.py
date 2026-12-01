"""Engine settings allow-list (guard rail 2) and the vLLM argv builder.

Settings come from the signed manifest (`engine_settings`). Anything not listed here is refused.
`trust_remote_code` is never allowed, whatever its value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import EngineError

NOT_ALLOWED = "engine_setting_not_allowed"

VLLM_HOST = "0.0.0.0"  # inside the engine container; no published port, internal network only  # noqa: S104
VLLM_PORT = 8000
# DEV-BOX VERIFICATION: request logging. Recent vLLM has request logging OFF by default
# (`--enable-log-requests` opts in; `--disable-log-requests` is deprecated/removed in newer
# releases). We emit nothing; if v0.34 turns out to log requests by default, put the right
# flag(s) here (e.g. ("--disable-log-requests",)) -- this is the only place to change.
REQUEST_LOG_FLAGS: tuple[str, ...] = ()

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
TIERS = ("blue", "red")
_TEMPLATE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:-]{0,127}$")

ALLOWED_KEYS = frozenset(
    {
        "served_model_name",
        "tensor_parallel_size",
        "max_model_len",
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
        "ready_timeout_s",
        "allowed_tiers",
        "system_policy",
    }
)


def _bad() -> EngineError:
    return EngineError(NOT_ALLOWED)


def _int(v: Any, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise _bad()
    return v


def _enum(v: Any, choices: tuple[str, ...]) -> str:
    if not isinstance(v, str) or v not in choices:
        raise _bad()
    return v


def _bool(v: Any) -> bool:
    if not isinstance(v, bool):
        raise _bad()
    return v


@dataclass(frozen=True)
class EngineSettings:
    vllm_args: list[str] = field(default_factory=list)  # flags after `vllm serve <dir>`
    served_model_name: str = ""
    ready_timeout_s: int | None = None
    allowed_tiers: list[str] = field(default_factory=lambda: list(TIERS))
    system_policy: dict[str, str] = field(default_factory=dict)


def _chat_template(name: Any, model_dir: Path) -> str:
    """A bare filename that exists inside the model dir; no separators, no traversal."""
    if not isinstance(name, str) or not _TEMPLATE_RE.fullmatch(name) or name in (".", ".."):
        raise _bad()
    path = (model_dir / name).resolve()
    try:
        path.relative_to(model_dir.resolve())
    except ValueError:
        raise _bad() from None
    if path.parent != model_dir.resolve():
        raise _bad()
    return str(path)


def parse_settings(
    settings: dict[str, Any], model_dir: Path, model_release_id: str
) -> EngineSettings:
    """Validate against the allow-list. Raises EngineError('engine_setting_not_allowed')."""
    if not isinstance(settings, dict):
        raise _bad()
    for key in settings:
        if key not in ALLOWED_KEYS:  # includes trust_remote_code in every spelling
            raise _bad()

    name = settings.get("served_model_name", model_release_id)
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise _bad()
    args: list[str] = ["--served-model-name", name]

    def put(flag: str, value: Any) -> None:
        args.extend([flag, str(value)])

    if "tensor_parallel_size" in settings:
        put("--tensor-parallel-size", _int(settings["tensor_parallel_size"], 1, 8))
    if "max_model_len" in settings:
        put("--max-model-len", _int(settings["max_model_len"], 128, 4_000_000))
    if "gpu_memory_utilization" in settings:
        g = settings["gpu_memory_utilization"]
        if isinstance(g, str):
            try:
                g = float(g)
            except ValueError:
                raise _bad() from None
        if isinstance(g, bool) or not isinstance(g, (int, float)) or not 0.5 <= g <= 0.98:
            raise _bad()
        put("--gpu-memory-utilization", float(g))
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
        put("--chat-template", _chat_template(settings["chat_template"], model_dir))

    ready: int | None = None
    if "ready_timeout_s" in settings:
        ready = _int(settings["ready_timeout_s"], 1, 24 * 3600)

    tiers = list(TIERS)
    if "allowed_tiers" in settings:
        t = settings["allowed_tiers"]
        if not isinstance(t, list) or any(x not in TIERS for x in t):
            raise _bad()
        tiers = list(dict.fromkeys(t))

    policy: dict[str, str] = {}
    if "system_policy" in settings:
        p = settings["system_policy"]
        if not isinstance(p, dict):
            raise _bad()
        for tier, text in p.items():
            if tier not in TIERS or not isinstance(text, str) or len(text) > 32_768:
                raise _bad()
        policy = dict(p)

    return EngineSettings(args, name, ready, tiers, policy)


def build_argv(model_dir: Path, parsed: EngineSettings) -> list[str]:
    """`vllm serve <model_dir> --host .. --port .. <allowed flags>`; never trust-remote-code."""
    argv = [
        "vllm",
        "serve",
        str(model_dir),
        "--host",
        VLLM_HOST,
        "--port",
        str(VLLM_PORT),
        *parsed.vllm_args,
        *REQUEST_LOG_FLAGS,
    ]
    if any(a.startswith("--trust-remote-code") for a in argv):  # belt and braces
        raise _bad()
    return argv
