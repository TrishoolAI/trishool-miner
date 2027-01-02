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
    "--kv-transfer-config",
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
        "kv_offload_gib",
    }
)
# RAM overflow (27 Dec window): a conversation pushed out of the cards' KV cache is kept in the
# engine's own RAM and read back instead of being recomputed. vLLM's OffloadingConnector only
# (SimpleCPUOffloadConnector brought nothing back on our build, 26 Dec). Its buffer is a file in
# the engine container's own /dev/shm (private to it: no shared IPC), so the compose's engine
# shm_size must exceed it (release.py ENGINE_SHM_GB). Prefix-cache keys, cache_salt included,
# are the same as on the cards: customers stay apart. Gone when the engine stops.
KV_OFFLOAD_GIB = (1, 4096)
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


class SettingsError(ValueError):
    """The settings are not on the allow-list (or have a bad value)."""


# ---- Image profile -----------------------------------------------------------------------------
# An engine image built for one model family may carry `engine_profile.json` next to this file
# (image/profiles/*.json, copied in by engine.Dockerfile's ENGINE_PROFILE). It adds the vLLM flags
# that family needs and that are the same on every box running that image, so they are pinned by
# the image digest (and the measured compose) instead of being signed settings. The agent's own
# copy of this file has no profile next to it: its checks of the signed settings are unchanged.
# Every value is an exact one from the lists below; an unknown key or value fails the image build
# (engine.Dockerfile loads it) and the supervisor (it refuses to start the engine).
PROFILE_FILE = Path(__file__).with_name("engine_profile.json")
PROFILE_KEYS = frozenset(
    {
        "name",
        "text_only",
        "rust_frontend",
        "attention_backend",
        "kernel_config",
        "draft",
        "ready_timeout_s",
    }
)
# FLASHINFER_MLA_SPARSE: GLM-5.4's sparse MLA on SM100, measured 24 Dec.
ATTENTION_BACKENDS = ("FLASHINFER_MLA_SPARSE",)
# {"sparse_indexer_topk_backend": "flashinfer_gvr2"}: GLM-5.4's top-k indexer kernel.
KERNEL_CONFIGS = ({"sparse_indexer_topk_backend": "flashinfer_gvr2"},)
DRAFT_KEYS = frozenset(
    {"dir", "method", "num_speculative_tokens", "attention_backend", "kv_cache_dtype"}
)
# Optional draft keys: vLLM's GLM-5.4 recipe samples the drafted tokens and checks them a block at a
# time (both keep the target's answers; +19% accepted per step on the stand-in, 26 Dec). Left out,
# vLLM's defaults (greedy, standard) apply: the rollback image's profile names neither.
DRAFT_SAMPLE_KEYS = {
    "draft_sample_method": ("greedy", "probabilistic"),
    "rejection_sample_method": ("standard", "block"),
}
DRAFT_METHODS = ("dflash",)
DRAFT_TOKENS = (1, 8)
# The draft is a small GQA model: it must not inherit the target's sparse-MLA backend and MLA-only
# KV dtype (vLLM then fails at start with "not enough values to unpack", 24 Dec).
DRAFT_ATTENTION_BACKENDS = ("FLASH_ATTN",)
DRAFT_KV_CACHE_DTYPES = ("auto",)
# The draft lives inside the pinned weights (same Merkle root): one plain folder name.
_DRAFT_DIR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def parse_profile(body: Any) -> dict[str, Any]:
    """The checked profile; raises SettingsError on anything not listed above."""
    if not isinstance(body, dict) or any(key not in PROFILE_KEYS for key in body):
        raise SettingsError("bad_profile")
    out: dict[str, Any] = {}
    if "name" in body:
        if not isinstance(body["name"], str) or not _TEMPLATE_RE.fullmatch(body["name"]):
            raise SettingsError("bad_profile")
        out["name"] = body["name"]
    if "text_only" in body:
        out["text_only"] = _bool(body["text_only"])
    if "rust_frontend" in body:
        out["rust_frontend"] = _bool(body["rust_frontend"])
    if "attention_backend" in body:
        out["attention_backend"] = _enum(body["attention_backend"], ATTENTION_BACKENDS)
    if "kernel_config" in body:
        if body["kernel_config"] not in KERNEL_CONFIGS:
            raise SettingsError("bad_profile")
        out["kernel_config"] = dict(body["kernel_config"])
    if "ready_timeout_s" in body:
        out["ready_timeout_s"] = _int(body["ready_timeout_s"], 600, 7200)
    if "draft" in body:
        draft = body["draft"]
        if not isinstance(draft, dict) or not DRAFT_KEYS <= set(draft) <= DRAFT_KEYS | set(
            DRAFT_SAMPLE_KEYS
        ):
            raise SettingsError("bad_profile")
        if not isinstance(draft["dir"], str) or not _DRAFT_DIR_RE.fullmatch(draft["dir"]):
            raise SettingsError("bad_profile")
        out["draft"] = {
            "dir": draft["dir"],
            "method": _enum(draft["method"], DRAFT_METHODS),
            "num_speculative_tokens": _int(draft["num_speculative_tokens"], *DRAFT_TOKENS),
            "attention_backend": _enum(draft["attention_backend"], DRAFT_ATTENTION_BACKENDS),
            "kv_cache_dtype": _enum(draft["kv_cache_dtype"], DRAFT_KV_CACHE_DTYPES),
        }
        for key, choices in DRAFT_SAMPLE_KEYS.items():
            if key in draft:
                out["draft"][key] = _enum(draft[key], choices)
    return out


def load_profile(path: Path = PROFILE_FILE) -> dict[str, Any] | None:
    """The image's profile, or None when the image has none."""
    if not path.exists():
        return None
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SettingsError("bad_profile") from error
    return parse_profile(body)


def uses_rust_frontend(profile: dict[str, Any] | None) -> bool:
    return bool(profile and profile.get("rust_frontend"))


def profile_env(profile: dict[str, Any] | None) -> dict[str, str]:
    """vLLM's own start-up limits for a slow-starting family: how long its front end waits for
    the engine to be ready, and its RPC limit (ms). GLM-5.4 at TP4 needs ~17-34 min (weights,
    compile, FlashInfer MoE autotune, CUDA graphs; 24 Dec); vLLM's defaults give up at ~10 min.
    The Rust front end (vllm-rs) reads the same ready limit. A profile's front-end switch is the
    only way VLLM_USE_RUST_FRONTEND reaches the engine (the box's own environment never passes
    it: supervisor.engine_env is an allow-list). Numbers and the one switch only."""
    env: dict[str, str] = {}
    if profile and "ready_timeout_s" in profile:
        seconds = profile["ready_timeout_s"]
        env["VLLM_ENGINE_READY_TIMEOUT_S"] = str(seconds)
        env["VLLM_RPC_TIMEOUT"] = str(seconds * 1000 // 6)
    if uses_rust_frontend(profile):
        env["VLLM_USE_RUST_FRONTEND"] = "1"
    return env


def draft_config(profile: dict[str, Any], model_dir: Path) -> dict[str, Any] | None:
    """vLLM's --speculative-config for the profile's draft, when the weights carry it: the
    folder must sit at exactly `model_dir/<dir>` after symlinks and hold a config.json."""
    draft = profile.get("draft")
    if not draft:
        return None
    root = model_dir.resolve()
    folder = (model_dir / draft["dir"]).resolve()
    if folder != root / draft["dir"] or not (folder / "config.json").is_file():
        return None
    return {
        "method": draft["method"],
        "model": str(folder),
        "num_speculative_tokens": draft["num_speculative_tokens"],
        "attention_backend": draft["attention_backend"],
        "kv_cache_dtype": draft["kv_cache_dtype"],
        **{key: draft[key] for key in DRAFT_SAMPLE_KEYS if key in draft},
    }


MAX_PIXELS_LOW = 784  # one 28 x 28 cell: the floor when the model names no minimum
MAX_PIXELS_HIGH = 67_108_864
PROCESSOR_FILE = "preprocessor_config.json"


def max_pixels_floor(model_dir: str | Path) -> int:
    """The smallest `max_pixels` the model's own image processor can honour (OP-66).

    The processor upscales any picture to its minimum area (`size.shortest_edge`, or
    `min_pixels`); a cap below that contradicts it. GLM's processor (Glm4v*) counts both temporal
    frames of a picture against the cap, so its floor is minimum x temporal_patch_size (25,088 on
    GLM 5.4). A model with no readable processor file keeps MAX_PIXELS_LOW. The file must sit
    inside the model folder after symlinks."""
    root = Path(model_dir)
    path = root / PROCESSOR_FILE
    try:
        if path.resolve() != root.resolve() / PROCESSOR_FILE or not path.is_file():
            return MAX_PIXELS_LOW
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return MAX_PIXELS_LOW
    if not isinstance(body, dict):
        return MAX_PIXELS_LOW
    size = body.get("size")
    minimum = size.get("shortest_edge") if isinstance(size, dict) else None
    if minimum is None:
        minimum = body.get("min_pixels")
    if not _positive(minimum):
        return MAX_PIXELS_LOW
    factor = body.get("temporal_patch_size", 1)
    kind = body.get("image_processor_type")
    if not (isinstance(kind, str) and kind.startswith("Glm4v") and _positive(factor)):
        factor = 1
    return min(max(MAX_PIXELS_LOW, minimum * factor), MAX_PIXELS_HIGH)


def _positive(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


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


def kv_offload_config(gib: int) -> dict[str, Any]:
    return {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"cpu_bytes_to_use": gib * 2**30},
    }


def toploc_enabled(settings: dict[str, Any]) -> bool:
    return isinstance(settings, dict) and "toploc_layer" in settings


def _compact(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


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
    cache_events: bool = False,
    eager: bool = False,
    loopback: bool = False,
    profile: dict[str, Any] | None = None,
) -> list[str]:
    """`vllm serve <model_dir> --host .. --port .. <allowed flags>`; raises SettingsError.
    `profile` is the engine image's own (load_profile), never a release's."""
    if not isinstance(settings, dict) or any(key not in VLLM_KEYS for key in settings):
        raise SettingsError("setting_not_allowed")
    profile = profile or {}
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
    limits: dict[str, int] = {}
    if "limit_mm_per_prompt" in settings:
        limits["image"] = _int(settings["limit_mm_per_prompt"], 1, 64)
    if "max_pixels" in settings:
        pixels = _int(settings["max_pixels"], max_pixels_floor(directory), MAX_PIXELS_HIGH)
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
        if profile.get("text_only"):
            # The image serves text only (GLM-5.4 under vLLM's Python front end, which
            # refuses its multimodal path): every modality 0, whatever the release says.
            limits = {"image": 0}
        put("--limit-mm-per-prompt", json.dumps(limits | OFF_MODALITIES, separators=(",", ":")))
    if "attention_backend" in profile:
        put("--attention-backend", profile["attention_backend"])
    if "kernel_config" in profile:
        put("--kernel-config", _compact(profile["kernel_config"]))
    if "ngram_cpu_offload" in settings and _bool(settings["ngram_cpu_offload"]):
        # Qwen4's n-gram (PLE) table in pinned host memory instead of the GPUs; needs the engine
        # image that knows --engram-config (the Qwen4 build).
        put("--engram-config", _compact({"cpu_offload": True}))
    if "speculative_config" in settings:
        if "toploc_layer" in settings:
            raise SettingsError("bad_setting")
        put("--speculative-config", _compact(_mtp_config(settings["speculative_config"])))
    elif "toploc_layer" not in settings:
        # The image's draft model (DFlash), when the release names no MTP and no proofs: a
        # release falls back to MTP by naming speculative_config, with no new image.
        draft = draft_config(profile, directory)
        if draft is not None:
            put("--speculative-config", _compact(draft))
    if "toploc_layer" in settings:
        # The model's last layer is its num_hidden_layers (vLLM saves that layer's output).
        layer = _int(settings["toploc_layer"], 1, 1024)
        if settings.get("enable_chunked_prefill") is True:
            raise SettingsError("bad_setting")
        if "--enable-chunked-prefill" not in args and "--no-enable-chunked-prefill" not in args:
            args.append("--no-enable-chunked-prefill")
        put("--speculative-config", _compact(toploc_speculative_config(layer)))
        put("--kv-transfer-config", _compact(TOPLOC_KV_TRANSFER))
    if "kv_offload_gib" in settings:
        # vLLM has one KV-transfer slot: TOPLOC's hidden-state connector or the RAM overflow.
        if "toploc_layer" in settings:
            raise SettingsError("bad_setting")
        gib = _int(settings["kv_offload_gib"], *KV_OFFLOAD_GIB)
        put("--kv-transfer-config", _compact(kv_offload_config(gib)))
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
        # The Rust front end refuses --allowed-media-domains at start. It has no URL fetching to
        # close: the box passes only inline `data:` images (agent/serve/allow_list.py).
        *(() if uses_rust_frontend(profile) else MEDIA_FLAGS),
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
    model_dir, settings, _switches = _read_engine_file(path)
    return model_dir, settings


def argv_from_file(path: Path) -> list[str]:
    model_dir, settings, switches = _read_engine_file(path)
    return build_argv(model_dir, settings, **switches, profile=load_profile())


BOX_SWITCHES = ("cache_events", "eager", "loopback")


def _read_engine_file(path: Path) -> tuple[str, dict[str, Any], dict[str, bool]]:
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
    build_argv(body["model_dir"], settings)
    return body["model_dir"], settings, switches
