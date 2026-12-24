"""The one place that turns checked engine settings into the engine's command line.

STDLIB ONLY and no package imports: this file is also copied next to supervisor.py inside the
engine images. Two engines: vLLM (the default) and SGLang, chosen per release by the `engine`
key. Anything not listed in that engine's keys (VLLM_KEYS, SGLANG_KEYS) is refused,
`trust_remote_code` in every spelling. `engine.json` (what the supervisor reads back) is
`{"model_dir": str, "settings": {...}}`, plus `"engine": "sglang"` for an SGLang release.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

VLLM_HOST = "0.0.0.0"  # inside the engine container; no published port, internal network only  # noqa: S104
# The one-container (non-TEE) box: agent and engine share the container, so the engine listens on
# loopback only and nothing on the host's Docker bridge can reach it.
LOOPBACK_HOST = "127.0.0.1"
VLLM_PORT = 8000
# The engine runs at INFO (start-up phases), so every log that could carry a request is switched
# off explicitly, read in the pinned vLLM 0.35's source: `enable_log_requests` (default off,
# BooleanOptionalAction; output logging needs it) and uvicorn's access log. No setting can turn
# either back on: none is in VLLM_KEYS. Serving stats stay ON on purpose: in vLLM 0.35
# `--disable-log-stats` also removes every `vllm:*` metric, and the agent reads /metrics for the
# room it reports (no room reported = no request routed; combined-9/10, 11 Dec). Privacy review
# of 0.35's source (11 Dec): the stats line (v1/metrics/loggers.py) is counts, rates and cache
# use only; `vllm:*` labels come from server config or fixed enums (model_name, engine, reason,
# finished_reason, ...), never a request id, the OpenAI `user` field, cache_salt, prompt or output.
# What could add per-request detail is refused by the allowlist (not in VLLM_KEYS): LoRA (adapter
# names become labels), OTLP tracing, iteration-detail logs, MFU and CUDA-graph metrics. The
# served model name comes from the release, never a customer. The supervisor also keeps no raw
# engine line (start_phase): these flags are the first guard, not the only one.
REQUEST_LOG_FLAGS: tuple[str, ...] = (
    "--no-enable-log-requests",
    "--disable-uvicorn-access-log",
)
# Media input (vLLM 0.35 read): vLLM fetches http(s) media URLs from any domain unless
# `--allowed-media-domains` is set. `media.invalid` is reserved (RFC 6761) and never resolves, so
# every URL is refused before a connection is made; inline `data:` images are not URLs and still
# work. Redirects are off too (VLLM_MEDIA_URL_ALLOW_REDIRECTS=0, supervisor.ENGINE_ENV_FIXED).
# `file:` URLs need `--allowed-local-media-path`, which is never set (not in VLLM_KEYS).
MEDIA_FLAGS: tuple[str, ...] = ("--allowed-media-domains", "media.invalid")
# Video and audio inputs are never accepted. A modality left unnamed keeps vLLM's default (999),
# so image stays as the release (or vLLM) says. vLLM ignores the flag for text-only models.
OFF_MODALITIES = {"video": 0, "audio": 0}
# Every flag the box passes that a vLLM bump could drop: the engine image build checks each one
# exists in the pinned vLLM's source (image/check_vllm_flags.py).
IMAGE_CHECKED_FLAGS: tuple[str, ...] = (
    *REQUEST_LOG_FLAGS,
    "--allowed-media-domains",
    "--limit-mm-per-prompt",
)
# Published only inside the engine container. Compose puts that container on the internal
# `box` network and rejects a published port, so nothing outside the box can connect.
KV_EVENTS_PORT = 5557

# TOPLOC (off unless a release sets `toploc_layer`): vLLM 0.34's hidden-state extraction
# (docs/features/speculative_decoding/extract_hidden_states.md) writes each request's hidden
# states to a .safetensors file in the engine container's own /dev/shm; toploc_server.py, next
# to vLLM in the engine image, turns one into proofs and deletes it. Hidden states never leave
# the engine container. Chunked prefill must be off for the extraction.
TOPLOC_DIR = "/dev/shm/trishool-hs"  # noqa: S108 - the engine container's own tmpfs
TOPLOC_PORT = 8001

DTYPES = ("auto", "bfloat16", "float16")
QUANTIZATIONS = ("awq", "gptq", "fp8", "compressed-tensors", "bitsandbytes", "modelopt")
# nvfp4_ds_mla: NVFP4 KV for DeepSeek-V3.2-shaped sparse MLA (GLM-5.3) on SM100 only; vLLM 0.35.0
# refuses it at start on other GPUs or attention. Plain "nvfp4" has no sparse-MLA backend.
KV_CACHE_DTYPES = ("auto", "fp8", "fp8_e4m3", "fp8_e5m2", "nvfp4_ds_mla")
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
    "glm47",  # GLM-4.7 / GLM-5.x (GLM-5.3 recipe); vLLM 0.34.0 registers it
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
        "max_num_batched_tokens",
        "enable_chunked_prefill",
        "tool_call_parser",
        "reasoning_parser",
        "enable_auto_tool_choice",
        "chat_template",
        "toploc_layer",
        "tokenizer_mode",
        "language_model_only",
        "speculative_config",
        "ngram_cpu_offload",
    }
)
# MTP (multi-token prediction) uses the model's own prediction heads: same answers, fewer steps.
# Only "mtp" here; TOPLOC's extract_hidden_states is built by the box from toploc_layer and both
# need vLLM's one speculative slot, so a release can't have both.
SPECULATIVE_METHODS = ("mtp",)
SPECULATIVE_TOKENS = (1, 4)
# Splits the model's thinking from its answer (`reasoning_content`); vLLM 0.34.0 registers each.
# glm47 is the GLM-5.3 recipe's.
REASONING_PARSERS = ("deepseek_r1", "deepseek_v3", "glm45", "glm47", "granite", "mistral", "qwen3")
# Only "hf": a checkpoint whose own tokenizer mode needs its Python encoder (vLLM's "qwen4",
# chosen automatically for Qwen4MoeForConditionalGeneration, even from "auto") is served with
# the plain Hugging Face tokenizer and a Jinja template from the model's own files instead.
TOKENIZER_MODES = ("hf",)
_TEMPLATE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:-]{0,127}$")


VLLM, SGLANG = "vllm", "sglang"
ENGINES = (VLLM, SGLANG)

# ---- SGLang (1.0.1, read in its source at the tag) ---------------------------------------------
# Same key names as vLLM where the meaning is the same; SGLang's own names where it differs
# (its memory fraction is the static pool's share, not the GPU's, so it is not
# gpu_memory_utilization). Multimodal, speculative and TOPLOC settings are not offered yet.
SGLANG_KEYS = frozenset(
    {
        "served_model_name",
        "tensor_parallel_size",
        "max_model_len",
        "mem_fraction_static",
        "dtype",
        "quantization",
        "kv_cache_dtype",
        "enable_prefix_caching",
        "max_num_seqs",
        "chunked_prefill_size",
        "page_size",
        "tool_call_parser",
        "reasoning_parser",
        "enable_auto_tool_choice",
        "chat_template",
    }
)
SGLANG_QUANTIZATIONS = (
    "awq",
    "gptq",
    "fp8",
    "compressed-tensors",
    "bitsandbytes",
    "modelopt",
    "modelopt_fp4",
)
SGLANG_KV_CACHE_DTYPES = ("auto", "fp8_e4m3", "fp8_e5m2", "nvfp4")
# Our parser names (the vLLM vocabulary releases use) to the names SGLang 1.0.1 registers
# (function_call/parser_names.py, parser/reasoning_parser.py). A name with no checked match
# (granite, internlm) is refused rather than guessed.
SGLANG_TOOL_CALL_PARSERS = {
    "hermes": "hermes",
    "llama3_json": "llama3",
    "mistral": "mistral",
    "pythonic": "pythonic",
    "qwen3_xml": "qwen3_coder",
    "qwen3_coder": "qwen3_coder",
    "deepseek_v3": "deepseekv3",
    "openai": "gpt-oss",
    "glm47": "glm47",
}
SGLANG_REASONING_PARSERS = {
    "deepseek_r1": "deepseek-r1",
    "deepseek_v3": "deepseek-v3",
    "glm45": "glm45",
    "glm47": "glm45",  # SGLang's GLM-4.5 detector also reads GLM-4.7 / GLM-5.x thinking
    "mistral": "mistral",
    "qwen3": "qwen3",
}
# SGLang's default page is 1 token, so the cache map would get one event per token: a release
# that names none gets 16 (vLLM's block size).
SGLANG_PAGE_SIZES = (16, 32, 64)
SGLANG_DEFAULT_PAGE_SIZE = 16
# Always on: routing reads /metrics (off by default in SGLang); usage carries
# prompt_tokens_details.cached_tokens for billing (TEE test 24 Dec: the same place as vLLM).
# Request logging (`--log-requests`) and crash dumps (`--crash-dump-folder`) are off by default
# and no setting can turn them on. The uvicorn access log names paths and statuses only, but is
# off too: every path starts with `/`.
SGLANG_ALWAYS = ("--enable-metrics", "--enable-cache-report", "--log-level", "info")
SGLANG_ACCESS_LOG_OFF = ("--uvicorn-access-log-exclude-prefixes", "/")
# Every flag the box passes to SGLang: the SGLang image build checks each exists in the pinned
# SGLang's source (image/check_sglang_flags.py).
SGLANG_IMAGE_CHECKED_FLAGS: tuple[str, ...] = (
    "--model-path",
    "--host",
    "--port",
    "--served-model-name",
    "--enable-metrics",
    "--enable-cache-report",
    "--log-level",
    "--page-size",
    "--uvicorn-access-log-exclude-prefixes",
    "--kv-events-config",
    "--tp-size",
    "--context-length",
    "--mem-fraction-static",
    "--dtype",
    "--quantization",
    "--kv-cache-dtype",
    "--max-running-requests",
    "--chunked-prefill-size",
    "--disable-radix-cache",
    "--tool-call-parser",
    "--reasoning-parser",
    "--chat-template",
    "--disable-cuda-graph",
)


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
    """A file of the model's own: `name` or `folder/name` inside the model dir. Each part is a
    plain name (no `.`/`..`, no separators beyond the one `/`, never absolute); after symlinks
    the file must still sit at that exact place inside the model dir."""
    if not isinstance(name, str):
        raise SettingsError("bad_setting")
    parts = name.split("/")
    if not 1 <= len(parts) <= 2 or any(
        not _TEMPLATE_RE.fullmatch(part) or part in (".", "..") for part in parts
    ):
        raise SettingsError("bad_setting")
    root = model_dir.resolve()
    path = (model_dir / name).resolve()
    if path != root.joinpath(*parts):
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


def _mtp_config(value: Any) -> dict[str, Any]:
    """Exactly {method, num_speculative_tokens}: no draft model path or other vLLM field."""
    if not isinstance(value, dict) or set(value) != {"method", "num_speculative_tokens"}:
        raise SettingsError("bad_setting")
    return {
        "method": _enum(value["method"], SPECULATIVE_METHODS),
        "num_speculative_tokens": _int(value["num_speculative_tokens"], *SPECULATIVE_TOKENS),
    }


TOPLOC_KV_TRANSFER = {
    "kv_connector": "ExampleHiddenStatesConnector",
    "kv_role": "kv_producer",
    # Paths are set by the agent only (a customer's kv_transfer_params is dropped).
    "kv_connector_extra_config": {
        "shared_storage_path": TOPLOC_DIR,
        "allow_custom_save_path": True,
    },
}


def toploc_speculative_config(layer: int) -> dict[str, Any]:
    return {
        "method": "extract_hidden_states",
        "num_speculative_tokens": 1,
        "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": [layer]}},
    }


def toploc_enabled(settings: dict[str, Any]) -> bool:
    return isinstance(settings, dict) and "toploc_layer" in settings


def _compact(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def engine_of(value: Any) -> str:
    """The engine a release names (`engine` key); none named is vLLM."""
    if value is None:
        return VLLM
    return _enum(value, ENGINES)


def _mem_fraction_static(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0.3 <= value <= 0.95:
        raise SettingsError("bad_setting")
    return float(value)


def sglang_kv_events_config(host: str) -> str:
    # `bind`: SGLang connects instead of binding when the endpoint names a concrete address.
    return _compact(
        {
            "bind": True,
            "endpoint": f"tcp://{host}:{KV_EVENTS_PORT}",
            "publisher": "zmq",
            "topic": "kv-events",
        }
    )


def _sglang_argv(
    directory: Path,
    settings: dict[str, Any],
    *,
    cache_events: bool,
    eager: bool,
    loopback: bool,
) -> list[str]:
    if any(key not in SGLANG_KEYS for key in settings):
        raise SettingsError("setting_not_allowed")
    args = ["--served-model-name", served_model_name(settings)]

    def put(flag: str, value: Any) -> None:
        args.extend([flag, str(value)])

    if "tensor_parallel_size" in settings:
        put("--tp-size", _int(settings["tensor_parallel_size"], 1, 8))
    if "max_model_len" in settings:
        put("--context-length", _int(settings["max_model_len"], 128, 4_000_000))
    if "mem_fraction_static" in settings:
        put("--mem-fraction-static", _mem_fraction_static(settings["mem_fraction_static"]))
    if "dtype" in settings:
        put("--dtype", _enum(settings["dtype"], DTYPES))
    if settings.get("quantization") is not None:
        put("--quantization", _enum(settings["quantization"], SGLANG_QUANTIZATIONS))
    if "kv_cache_dtype" in settings:
        put("--kv-cache-dtype", _enum(settings["kv_cache_dtype"], SGLANG_KV_CACHE_DTYPES))
    if "enable_prefix_caching" in settings and not _bool(settings["enable_prefix_caching"]):
        args.append("--disable-radix-cache")
    if "max_num_seqs" in settings:
        put("--max-running-requests", _int(settings["max_num_seqs"], 1, 4096))
    if "chunked_prefill_size" in settings:
        put("--chunked-prefill-size", _int(settings["chunked_prefill_size"], 128, 4_000_000))
    page = settings.get("page_size", SGLANG_DEFAULT_PAGE_SIZE)
    if isinstance(page, bool) or page not in SGLANG_PAGE_SIZES:
        raise SettingsError("bad_setting")
    put("--page-size", page)
    if "tool_call_parser" in settings:
        tool_parser = _enum(settings["tool_call_parser"], tuple(SGLANG_TOOL_CALL_PARSERS))
        put("--tool-call-parser", SGLANG_TOOL_CALL_PARSERS[tool_parser])
    if "reasoning_parser" in settings:
        reasoning = _enum(settings["reasoning_parser"], tuple(SGLANG_REASONING_PARSERS))
        put("--reasoning-parser", SGLANG_REASONING_PARSERS[reasoning])
    if "enable_auto_tool_choice" in settings:
        _bool(settings["enable_auto_tool_choice"])  # checked; SGLang has no such flag
    if "chat_template" in settings:
        put("--chat-template", _chat_template(settings["chat_template"], directory))

    host = LOOPBACK_HOST if loopback else VLLM_HOST
    argv = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(directory),
        "--host",
        host,
        "--port",
        str(VLLM_PORT),
        *SGLANG_ALWAYS,
        *args,
        *SGLANG_ACCESS_LOG_OFF,
    ]
    if cache_events:
        argv.extend(
            ["--kv-events-config", sglang_kv_events_config("*" if host == VLLM_HOST else host)]
        )
    if eager:
        argv.append("--disable-cuda-graph")
    return argv


def kv_events_config(host: str) -> str:
    return _compact(
        {
            "enable_kv_cache_events": True,
            "endpoint": f"tcp://{host}:{KV_EVENTS_PORT}",
            "publisher": "zmq",
            "topic": "kv-events",
        }
    )


def build_argv(
    model_dir: str | Path,
    settings: dict[str, Any],
    *,
    engine: str = VLLM,
    cache_events: bool = False,
    eager: bool = False,
    loopback: bool = False,
) -> list[str]:
    """`vllm serve <model_dir> --host .. --port .. <allowed flags>` (or SGLang's launch
    command for `engine="sglang"`); raises SettingsError."""
    if not isinstance(settings, dict):
        raise SettingsError("setting_not_allowed")
    directory = Path(model_dir)
    if _enum(engine, ENGINES) == SGLANG:
        return _sglang_argv(
            directory, settings, cache_events=cache_events, eager=eager, loopback=loopback
        )
    if any(key not in VLLM_KEYS for key in settings):
        raise SettingsError("setting_not_allowed")
    args = ["--served-model-name", served_model_name(settings)]

    def put(flag: str, value: Any) -> None:
        args.extend([flag, str(value)])

    if "tensor_parallel_size" in settings:
        put("--tensor-parallel-size", _int(settings["tensor_parallel_size"], 1, 8))
    if "max_model_len" in settings:
        put("--max-model-len", _int(settings["max_model_len"], 128, 4_000_000))
    # The box builds both objects. A release names a count or a pixel cap, never a
    # processor dict or a second modality, so it cannot widen what was signed.
    limits: dict[str, int] = {}
    if "limit_mm_per_prompt" in settings:
        limits["image"] = _int(settings["limit_mm_per_prompt"], 1, 64)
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
    if "max_num_batched_tokens" in settings:
        put("--max-num-batched-tokens", _int(settings["max_num_batched_tokens"], 128, 4_000_000))
    if "tool_call_parser" in settings:
        put("--tool-call-parser", _enum(settings["tool_call_parser"], TOOL_CALL_PARSERS))
    if "reasoning_parser" in settings:
        put("--reasoning-parser", _enum(settings["reasoning_parser"], REASONING_PARSERS))
    if "enable_auto_tool_choice" in settings and _bool(settings["enable_auto_tool_choice"]):
        args.append("--enable-auto-tool-choice")
    if "chat_template" in settings:
        put("--chat-template", _chat_template(settings["chat_template"], directory))
    if "tokenizer_mode" in settings:
        put("--tokenizer-mode", _enum(settings["tokenizer_mode"], TOKENIZER_MODES))
    if "language_model_only" in settings and _bool(settings["language_model_only"]):
        # Images off (every modality limit 0): no image processor is built, so a checkpoint
        # whose processor is custom code still loads without remote code.
        if "limit_mm_per_prompt" in settings or "max_pixels" in settings:
            raise SettingsError("bad_setting")
        args.append("--language-model-only")
    else:
        put("--limit-mm-per-prompt", json.dumps(limits | OFF_MODALITIES, separators=(",", ":")))
    if "ngram_cpu_offload" in settings and _bool(settings["ngram_cpu_offload"]):
        # Qwen4's n-gram (PLE) table in pinned host memory instead of the GPUs; needs the engine
        # image that knows --engram-config (the Qwen4 build).
        put("--engram-config", _compact({"cpu_offload": True}))
    if "speculative_config" in settings:
        if "toploc_layer" in settings:
            raise SettingsError("bad_setting")
        put("--speculative-config", _compact(_mtp_config(settings["speculative_config"])))
    if "toploc_layer" in settings:
        # The model's last layer is its num_hidden_layers (vLLM saves that layer's output).
        layer = _int(settings["toploc_layer"], 1, 1024)
        if settings.get("enable_chunked_prefill") is True:
            raise SettingsError("bad_setting")
        if "--enable-chunked-prefill" not in args and "--no-enable-chunked-prefill" not in args:
            args.append("--no-enable-chunked-prefill")
        put("--speculative-config", _compact(toploc_speculative_config(layer)))
        put("--kv-transfer-config", _compact(TOPLOC_KV_TRANSFER))
    # Chunked prefill off: vLLM schedules each prompt in one step, so a step must hold a whole
    # max_model_len prompt or long prompts never run (I5, 7 Dec: 3,300-3,800-token prompts failed
    # on a 4,096 release). A release that names no max_num_batched_tokens gets max_model_len.
    if (
        "--no-enable-chunked-prefill" in args
        and "max_model_len" in settings
        and "max_num_batched_tokens" not in settings
    ):
        put("--max-num-batched-tokens", settings["max_model_len"])

    host = LOOPBACK_HOST if loopback else VLLM_HOST
    argv = [
        "vllm",
        "serve",
        str(directory),
        "--host",
        host,
        "--port",
        str(VLLM_PORT),
        # Always on: usage then includes prompt_tokens_details.cached_tokens. Not a signed
        # setting, so a release cannot turn billing's cached-token count off. vLLM 0.34.0
        # registers this flag (default false). The request field cache_salt needs no flag:
        # vLLM always accepts it (1-128 characters) and keys the prompt's first cache block on it.
        "--enable-prompt-tokens-details",
        *args,
        *MEDIA_FLAGS,
        *REQUEST_LOG_FLAGS,
    ]
    if cache_events:
        argv.extend(["--kv-events-config", kv_events_config("*" if host == VLLM_HOST else host)])
    if eager:
        # Set by the box (CPU compose), never by a release: vLLM's compile step stalled the
        # CPU engine inside a sealed VM until its worker died.
        argv.append("--enforce-eager")
    return argv


def load_engine_file(path: Path) -> tuple[str, dict[str, Any]]:
    """Read `engine.json`; raises SettingsError if it is missing, malformed or not allowed."""
    model_dir, settings, _engine, _switches = _read_engine_file(path)
    return model_dir, settings


def engine_from_file(path: Path) -> str:
    return _read_engine_file(path)[2]


def argv_from_file(path: Path) -> list[str]:
    model_dir, settings, engine, switches = _read_engine_file(path)
    return build_argv(model_dir, settings, engine=engine, **switches)


BOX_SWITCHES = ("cache_events", "eager", "loopback")


def _read_engine_file(path: Path) -> tuple[str, dict[str, Any], str, dict[str, bool]]:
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
    switches = {name: body.get(name, False) for name in BOX_SWITCHES}
    if not all(isinstance(value, bool) for value in switches.values()):
        raise SettingsError("bad_setting")
    engine = engine_of(body.get("engine"))
    build_argv(body["model_dir"], settings, engine=engine)
    return body["model_dir"], settings, engine, switches
