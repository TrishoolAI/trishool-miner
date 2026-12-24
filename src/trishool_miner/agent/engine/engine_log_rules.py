"""What of the engine's log may leave the box, per engine (vLLM, SGLang) and exact version: an
audited ruleset for each version an engine image may ship. STDLIB ONLY: copied next to
supervisor.py in the engine image.

A vLLM version with no ruleset here is refused by the image build (image/check_vllm_flags.py),
and an engine that still starts with one gets every line withheld (engine_log.LogGuard). Adding a
version: run image/vllm_log_audit_diff.py (`--engine sglang` for SGLang) from the last audited
version, review every flagged call, and add its ruleset below (image/README.md, "Upgrading vLLM";
docs/sglang_log_audit.md). Never edit an audited one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# vLLM's record header (INFO: file name only). Every line of a multi-line record repeats it, and
# every line but the record's last ends in `\r\n` (vLLM's formatter).
VLLM_HEADER = re.compile(
    r"^(?:DEBUG|INFO|WARNING|ERROR|CRITICAL) \d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)? \[[^\]\s]+:\d+\] "
)
VLLM_UVICORN = re.compile(r"^(?:DEBUG|INFO|WARNING|ERROR|CRITICAL|TRACE):\s+")


@dataclass(frozen=True)
class Ruleset:
    """drop: a record matching any goes whole (searched on the line without its process prefix
    and colour codes). safe_messages: an exception message is kept only when it wholly matches
    one; otherwise only its type stays.

    The engine's line shapes: header starts a record that names its `[file.py:line]`;
    record_start starts one that does not (uvicorn, a logger set up before ours). access matches
    an HTTP access line (groups: before the path, the path, after it); a path that is not wholly
    one of access_paths (the engine's own fixed routes) is withheld from the line."""

    drop: tuple[re.Pattern[str], ...]
    safe_messages: tuple[re.Pattern[str], ...]
    header: re.Pattern[str] = VLLM_HEADER
    record_start: re.Pattern[str] = VLLM_UVICORN
    access: re.Pattern[str] | None = None
    access_paths: frozenset[str] = frozenset()


def _compile(patterns: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(pattern) for pattern in patterns)


# ---- vLLM 0.35.0 ------------------------------------------------------------------------------

# Records and lines that can carry request or answer text at INFO and above with request logging
# off: the vLLM v0.35.0 source audit, numbered as in the PR's write-up. Searched on
# the line without its process prefix and colour codes; a record that matches goes whole.
_V0_35_0_DROP = (
    # 1 the crash dump: sampling params (stop strings, schemas, grammars), media tensors.
    r"\[dump_input\.py:\d+\] Dumping scheduler output",
    r"\bSchedulerOutput\(|\bNewRequestData\(|\bCachedRequestData\(",
    # 2-3 grammar failures: generated token ids, grammar and text fragments.
    r"\[scheduler\.py:\d+\] Unexpected: grammar rejected tokens ",
    r"\[backend_guidance\.py:\d+\] LLMatcher error: ",
    # 4-6 media: the message part, the customer's URL or object URI.
    r"\[chat_message\.py:\d+\] Skipping multimodal part '",
    r"\[connections\.py:\d+\] HTTP fetch failed for ",
    r"\[s3_transport\.py:\d+\] Could not load ",
    # 7-9 chat template errors, raw tool-call text, model citations.
    r"\[hf\.py:\d+\] Chat template rejected the request: ",
    r"\[harmony\.py:\d+\] Invalid JSON in browser tool call",
    r"\[serving\.py:\d+\] Skipping malformed citation payload: ",
    # 10-12 exception text from the Anthropic/Cohere routes, realtime audio, engine validation.
    r"\[api_router\.py:\d+\] Error in (?:create_messages|count_tokens|/cohere/v2/chat)",
    r"\[connection\.py:\d+\] (?:Error handling event|Unexpected error in connection|"
    r"Failed to decode audio|Error in generation): ",
    r"\[core\.py:\d+\] Request \S+ failed validation: ",
    # 13-15 generated tool-call arguments; every tool or reasoning parser warning and error.
    r"\[utils\.py:\d+\] (?:Tool call arguments '|Tool call has non-simple function name:|"
    r"Non-JSON-representable constant|Dict argument keys are not all literals|"
    r"Unsupported unary operand|Unsupported AST node type)",
    r"^(?:WARNING|ERROR|CRITICAL) \S+ \S+ \[\w+_(?:tool|reasoning)_parser\.py:\d+\] ",
    r"\[mistral\.py:\d+\] (?:Named tool .* not found in tools list|Failed to convert token |"
    r"Truncating tool[_ ]call[_ ]?(?:ID|id))",
    # 16 multimodal ids the client chooses.
    r"\[scheduler\.py:\d+\] (?:Encoder cache entry for multimodal identifier |"
    r"Request \S+ input \d+ \(identifier )",
    # 17-19 request and response logging: off by our flags, dropped if ever on.
    r"\[request_logger\.py:\d+\] ",
    r"\[log_response\.py:\d+\] response_body=",
    r"\[async_llm\.py:\d+\] Request \S+ failed (?:\(bad request\): |\(input error\): |due to )",
    r"\bReceived request\b|\bGenerated response\b",
    # 20 pydantic warnings and errors echo the values they refused.
    r"Pydantic serializer warnings|\binput_value=",
    # Generic shapes of request text, whatever printed them.
    r"\bSamplingParams\(|\bprompt_token_ids\b|\bprompt_embeds\b",
    r"\bdata:[\w/+.-]+;base64,",
    r"https?://(?!127\.0\.0\.1|localhost|0\.0\.0\.0)",
    r"\bRequest body\b|\"(?:messages|prompt|content|input|text|arguments|tools)\"\s*:",
    r"^Exception in callback ",
)
# Exception messages are withheld unless they are wholly one of these: torch, the CUDA runtime
# and vLLM build them from numbers and a fixed vocabulary, never from a request. The vLLM and
# torch texts are quoted from their source (vLLM v0.35.0): the crash reasons a
# sealed box must be able to show. The type always stays, whatever the message.
_V0_35_0_SAFE_MESSAGES = (
    r"CUDA out of memory\.[\w .,;:()%/=-]*",
    r"CUDA error: [a-z ,'-]+",
    r"NCCL error[\w .,:()/-]*",
    r"(?:CPU|cpu) out of memory[\w .,;:()%/=-]*",
    # torch aten/src/ATen/EmptyTensor.cpp: pinned memory asked for on a box with no GPU.
    r"pin_memory=True requires a CUDA or other accelerator backend; no pinned memory "
    r"allocator is available on this system\.",
    # vllm/v1/engine/exceptions.py EngineDeadError.ENGINE_DEAD_MESSAGE.
    r"EngineCore encountered an issue\. See stack trace \(above\) for the root cause\.",
    # vllm/v1/executor/multiproc_executor.py: the step limit; the method is vLLM's own name.
    r"RPC call to [a-z_]{1,64} timed out\.",
    r"Executor failed\.",
    r"One or more workers failed",
    r"Worker failed with KV connector output",
)


# ---- SGLang 1.0.1 ------------------------------------------------------------------------------

# Our logging config (SGLANG_LOGGING_CONFIG_PATH) prints
# `[%(asctime)s %(processName)s] %(levelname)s [%(filename)s:%(lineno)d] %(message)s`; a record
# continued on more lines does not repeat it. Lines logged before that config is read, and
# uvicorn's, carry only `[time]`.
_SGLANG_TIME = r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?(?: [^\]]*)?\] "
SGLANG_HEADER = re.compile(
    _SGLANG_TIME + r"(?:DEBUG|INFO|WARNING|ERROR|CRITICAL) \[[^\]\s]+:\d+\] "
)
SGLANG_RECORD_START = re.compile(_SGLANG_TIME)
# uvicorn's access line, always on in SGLang:
# `[time] INFO:     127.0.0.1:52574 - "POST /v1/chat/completions HTTP/1.1" 200 OK`.
SGLANG_ACCESS = re.compile(
    "^(" + _SGLANG_TIME[1:] + r'(?:INFO|WARNING|ERROR):\s+\S+ - "\S+ )(\S*)( HTTP/[\d.]+" .*)$'
)

# SGLang v1.0.1's own fixed routes (srt/entrypoints), and the metrics mount. A route with a path
# parameter (/v1/responses/{response_id}) or any query string is withheld from the access line.
_V1_0_1_ACCESS_PATHS = frozenset(
    [
        "/",
        "/abort_request",
        "/add_external_corpus",
        "/begin_weight_update",
        "/checkpoint/prepare",
        "/checkpoint/restore",
        "/checkpoint/status",
        "/classify",
        "/close_session",
        "/configure_logging",
        "/continue_generation",
        "/destroy_weights_update_group",
        "/detokenize",
        "/dump_expert_distribution_record",
        "/encode",
        "/end_weight_update",
        "/flush_cache",
        "/freeze_gc",
        "/generate",
        "/get_hicache_l3_cache_layout",
        "/get_model_info",
        "/get_remote_instance_transfer_engine_info",
        "/get_server_info",
        "/get_transfer_engine_info",
        "/get_weights_by_name",
        "/health",
        "/health_generate",
        "/hicache/storage-backend",
        "/hicache/storage-backend/clear",
        "/init_weights_send_group_for_remote_instance",
        "/init_weights_update_group",
        "/invocations",
        "/is_scaling_elastic_ep",
        "/list_external_corpora",
        "/load_lora_adapter",
        "/load_lora_adapter_from_tensors",
        "/metrics",
        "/model_info",
        "/open_session",
        "/parse_function_call",
        "/pause_generation",
        "/pd_role_switch",
        "/ping",
        "/plugin_weight_update",
        "/ready",
        "/register_transfer_engine_info",
        "/release_memory_occupation",
        "/remote_instance_transfer_engine_info",
        "/remove_external_corpus",
        "/resume_memory_occupation",
        "/scale_elastic_ep",
        "/send_weights_to_remote_instance",
        "/separate_reasoning",
        "/server_info",
        "/set_internal_state",
        "/set_trace_level",
        "/slow_down",
        "/start_expert_distribution_record",
        "/start_profile",
        "/stop_expert_distribution_record",
        "/stop_profile",
        "/tokenize",
        "/unified-cache/external-linker",
        "/unload_lora_adapter",
        "/update_weight_version",
        "/update_weights_from_disk",
        "/update_weights_from_distributed",
        "/update_weights_from_ipc",
        "/update_weights_from_tensor",
        "/v1/audio/transcriptions",
        "/v1/chat/completions",
        "/v1/classify",
        "/v1/completions",
        "/v1/decisions",
        "/v1/detokenize",
        "/v1/embeddings",
        "/v1/loads",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/models",
        "/v1/realtime",
        "/v1/rerank",
        "/v1/responses",
        "/v1/score",
        "/v1/systemone",
        "/v1/tokenize",
        "/v2/embed",
        "/weights_checker",
    ]
)

# Records that can carry request or answer text at INFO and above with request logging off:
# the SGLang v1.0.1 source audit (docs/sglang_log_audit.md), numbered as there. Matched on the file
# name and the fixed start of the message, so a moved line still matches; a basename shared by
# several files (serving.py, server.py) is pinned by its message.
_V1_0_1_DROP = (
    # 1 grammar failures quote the customer's schema, regex, EBNF or structural tag (constrained/,
    # sampling/grammar_mask.py); a request aborted with a grammar error; xgrammar's accept_token
    # error (`Key string: <schema>`, the output token ids).
    r"\[base_grammar_backend\.py:\d+\] Skip unsupported key_type=",
    r"\[grammar_manager\.py:\d+\] Grammar compilation raised an exception: ",
    r"\[llguidance_backend\.py:\d+\] Hit invalid grammar: ",
    r"\[llguidance_backend\.py:\d+\] Hit invalid json_schema: ",
    r"\[llguidance_backend\.py:\d+\] Hit invalid ebnf: ",
    r"\[llguidance_backend\.py:\d+\] Hit invalid structural_tag: ",
    r"\[outlines_backend\.py:\d+\] Hit invalid regex schema: ",
    r"\[outlines_backend\.py:\d+\] Hit invalid json_schema: ",
    r"\[xgrammar_backend\.py:\d+\] Hit invalid json_schema: ",
    r"\[xgrammar_backend\.py:\d+\] Hit invalid ebnf: ",
    r"\[xgrammar_backend\.py:\d+\] Hit invalid grammar: ",
    r"\[xgrammar_backend\.py:\d+\] Hit invalid regex: ",
    r"\[xgrammar_backend\.py:\d+\] Hit invalid structural_tag: ",
    r"\[grammar_mask\.py:\d+\] Bit mask generation took ",
    r"^\[[^\]]*\] (?:WARNING|ERROR|CRITICAL) \[req\.py:\d+\] ",
    r"\[scheduler\.py:\d+\] .*(?:, req\.rid=|grammar)",
    r", self.rid=",
    r"\[batch_result_processor\.py:\d+\] Grammar accept_token failed for req ",
    r"\[watchdog\.py:\d+\] \w+ debug info:",
    # 2 request handling (entrypoints/): exception text from parsing, templates and validation,
    # stream chunks, tool-call arguments, client betas, kwargs and languages.
    r"\[serving\.py:\d+\] Error converting Anthropic request: ",
    r"\[serving\.py:\d+\] Anthropic request opted into betas ",
    r"\[serving\.py:\d+\] Non-streaming request rejected: ",
    r"\[serving\.py:\d+\] Error processing Anthropic request: ",
    r"\[serving\.py:\d+\] Error converting streaming request: ",
    r"\[serving\.py:\d+\] Failed to open OpenAI stream: ",
    r"\[serving\.py:\d+\] OpenAI stream raised before first chunk: ",
    r"\[serving\.py:\d+\] OpenAI stream raised mid-flight: ",
    r"\[serving\.py:\d+\] Forwarding upstream stream error ",
    r"\[serving\.py:\d+\] Failed to parse Anthropic stream chunk ",
    r"\[serving\.py:\d+\] Dropping tool_call argument delta with no open tool_use block: ",
    r"\[serving\.py:\d+\] Tool .* emitted invalid JSON arguments: ",
    r"\[serving\.py:\d+\] Error converting count_tokens request: ",
    r"\[serving\.py:\d+\] Error counting tokens: ",
    r"\[serving_embedding\.py:\d+\] Cohere embedding request failed with HTTP ",
    r"\[http_server\.py:\d+\] \[http_server\] Client disconnected: ",
    r"\[http_server\.py:\d+\] \[http_server\] Error: ",
    r"\[serving_base\.py:\d+\] DS32EncodingError: ",
    r"\[serving_base\.py:\d+\] Error in request: ",
    r"\[serving_chat\.py:\d+\] Stream failed mid-response, ending its open choices: ",
    r"\[serving_chat\.py:\d+\] Reasoning parsing error: ",
    r"\[serving_chat\.py:\d+\] Tool call parsing error: ",
    r"\[serving_responses\.py:\d+\] Tool call parsing error: ",
    r"\[serving_responses\.py:\d+\] Required tool JSON parse error: ",
    r"\[serving_ernie55\.py:\d+\] ignoring chat_template_kwargs\[",
    r"\[session\.py:\d+\] \[realtime\] .*: include\[\] received but not implemented",
    r"\[session\.py:\d+\] \[realtime\] .* configured: resample ",
    # 3 tool-call parsers: every warning and error of a detector (model output, client tool names),
    # and the parsers' other files; output and response-template parsers.
    r"^\[[^\]]*\] (?:WARNING|ERROR|CRITICAL) \[(?!slow_rank_)\w+_detector\.py:\d+\] ",
    r"\[internlm_detector\.py:\d+\] \[InternLM Tool Call\] Parsed tool call #",
    r"\[function_call_parser\.py:\d+\] Error getting structure constraint: ",
    r"\[minimax_m2\.py:\d+\] Invalid function name: ",
    r"\[minimax_m2\.py:\d+\] invalid tool call for ",
    r"\[minimax_m3\.py:\d+\] invalid MiniMax M3 tool call returned as content: ",
    r"\[minimax_m3\.py:\d+\] invalid tool call for ",
    r"\[deepseek_recipe_output\.py:\d+\] Model attempted to call undefined function: ",
    r"\[inkling_output\.py:\d+\] Inkling output failed TMLv0 parsing; surfacing as text: ",
    r"\[response_template\.py:\d+\] response_template: malformed tool call value: ",
    r"\[response_template\.py:\d+\] response_template: malformed tool name: ",
    r"\[response_template\.py:\d+\] Model attempted to call undefined function: ",
    # 4 media: URLs, paths, base64 data and processor kwargs (multimodal/, encoder disaggregation).
    r"\[media_io\.py:\d+\] Video .* does not exist",
    r"\[multimodal_processor_mixin\.py:\d+\] \[load_mm_data\(simple\)\] invalid ",
    r"\[mimo_audio\.py:\d+\] Slow audio download: ",
    r"\[mimo_audio\.py:\d+\] Failed to download audio: ",
    r"\[mimo_audio\.py:\d+\] Failed to decode audio: ",
    r"\[mimo_v2\.py:\d+\] Video decode failed in _preprocess_video_sync: ",
    r"\[mimo_v2\.py:\d+\] MiMo processor failed in process_mm_data_async: ",
    r"\[mimo_v2_asr\.py:\d+\] MiMo ASR processor failed in process_mm_data_async: ",
    r"\[minicpmv4_7\.py:\d+\] Ignoring unknown downsample_mode ",
    r"\[minicpmv4_7\.py:\d+\] Ignoring non-numeric max_slice_nums ",
    r"\[unlimited_ocr\.py:\d+\] Unknown image_mode ",
    r"\[base_processor\.py:\d+\] Due to .*, falling back to decode\+retokenize",
    r"\[scheduler\.py:\d+\] Multimodal feature reconstruction failed ",
    r"\[runtime\.py:\d+\] batch_encode raised: ",
    r"\[runtime\.py:\d+\] Per-request encode failed for req_id=",
    r"\[runtime\.py:\d+\] DP worker \d+ error on ",
    r"\[server\.py:\d+\] Rank \d+ encode failed: ",
    r"\[http_server\.py:\d+\] DP worker error for req_id=",
    r"\[http_server\.py:\d+\] Unexpected error in encoder logic for ",
    r"\[http_server\.py:\d+\] DP worker send error for req_id=",
    r"\[grpc_server\.py:\d+\] Encode error: ",
    r"\[receiver\.py:\d+\] Received error signal from encoder for ",
    r"\[receiver\.py:\d+\] Encoder .* returned error \d+: ",
    r"\[receiver\.py:\d+\] Encoder error for req_id=",
    r"\[receiver\.py:\d+\] Waiting request .* failed: ",
    r"\[receiver\.py:\d+\] Encode failed for request ",
    # 5 off by default (a flag or env turns them on): PD and Rust ingress errors, the dynamic batch
    # tokenizer, kv-canary token ids, routing keys, LoRA names and paths, Unlimited-OCR rids.
    r"\[conn\.py:\d+\] PD rebootstrap prefill failed for rid=",
    r"\[server\.py:\d+\] rust ingress: dropping undecodable request ",
    r"\[server\.py:\d+\] rust ingress: rejecting request ",
    r"\[async_dynamic_batch_tokenizer\.py:\d+\] Error in dynamic batch loop: ",
    r"\[async_dynamic_batch_tokenizer\.py:\d+\] Error in dynamic batch processing: ",
    r"\[cache_agnostic\.py:\d+\] routing_key_counts=",
    r"\[cache_agnostic\.py:\d+\] waiting_keys_after=",
    r"^\[[^\]]*\] (?:INFO|WARNING|ERROR|CRITICAL) "
    r"\[(?:tokenizer_manager_hook|detokenizer_swap|violation_reporter)\.py:\d+\] ",
    r"\[tokenizer_control_mixin\.py:\d+\] Unloading least recently used LoRA adapter ",
    r"\[tokenizer_control_mixin\.py:\d+\] Start load Lora adapter\. ",
    r"\[tokenizer_control_mixin\.py:\d+\] Start load Lora adapter from tensors\. ",
    r"\[tokenizer_control_mixin\.py:\d+\] Start unload Lora adapter\. ",
    r"\[tokenizer_manager\.py:\d+\] Reloading evicted adapter: ",
    r"\[lora_manager\.py:\d+\] LoRA adapter loading starts: ",
    r"\[lora_manager\.py:\d+\] LoRA adapter loading completes: ",
    r"\[lora_manager\.py:\d+\] .* is already loaded with name: ",
    r"\[lora_manager\.py:\d+\] LoRA adapter unloading starts: ",
    r"\[lora_manager\.py:\d+\] LoRA adapter unloading completes: ",
    r"\[lora_manager\.py:\d+\] LoRA adapter '",
    r"\[lora_manager\.py:\d+\] LoRA adapter loading from tensors starts: ",
    r"\[lora_manager\.py:\d+\] LoRA adapter loading from tensors completes: ",
    r"\[mem_pool\.py:\d+\] LoRA adapter '",
    r"\[document_reuse\.py:\d+\] \[Unlimited-OCR v2\] (?!reuse planning failed)",
    # 6 an exception's text logged as the message during a CUDA-graph replay (model_executor/).
    r"^\[[^\]]*\] ERROR \[context(?:_manager)?\.py:\d+\] ",
    # 7 request logging (`--log-requests`, off; also settable over /configure_logging): its own
    # header-less format, text or JSON.
    r"^\[[^\]]*\] (?:Receive(?: OpenAI)?|Finish): obj=",
    r"\"event\": ?\"request\.",
    # 8 the watchdog's batch dump: Req(...) prints input and output ids, grammar, sampling params.
    r"\[watchdog\.py:\d+\] \w+ debug info:",
    # Generic shapes of request text, whatever printed them.
    r"\bReq\(rid=|\binput_ids=|\boutput_ids=|\bkey_string=|\baccepted_tokens=|\bgrammar_key=",
    r"\bsampling_params=|\bself\.grammar=|^Key string: |^Accepted tokens: ",
    r"\bSamplingParams\(|\bprompt_token_ids\b|\bprompt_embeds\b",
    r"\bdata:[\w/+.-]+;base64,",
    r"https?://(?!127\.0\.0\.1|localhost|0\.0\.0\.0)",
    r"\bRequest body\b|\"(?:messages|prompt|content|input|text|arguments|tools)\"\s*:",
    r"Pydantic serializer warnings|\binput_value=",
    r"^Exception in callback ",
    # A key passed on the command line, printed in server_args (a secret, not request text).
    r"'(?:admin_)?api_key': '",
)
# torch, the CUDA runtime and NCCL build these from numbers and a fixed vocabulary.
_V1_0_1_SAFE_MESSAGES = (
    r"CUDA out of memory\.[\w .,;:()%/=-]*",
    r"CUDA error: [a-z ,'-]+",
    r"NCCL error[\w .,:()/-]*",
)


# ---- the audited versions -----------------------------------------------------------------------

RULESETS: dict[str, Ruleset] = {
    "0.35.0": Ruleset(_compile(_V0_35_0_DROP), _compile(_V0_35_0_SAFE_MESSAGES)),
}
SGLANG_RULESETS: dict[str, Ruleset] = {
    "1.0.1": Ruleset(
        _compile(_V1_0_1_DROP),
        _compile(_V1_0_1_SAFE_MESSAGES),
        header=SGLANG_HEADER,
        record_start=SGLANG_RECORD_START,
        access=SGLANG_ACCESS,
        access_paths=_V1_0_1_ACCESS_PATHS,
    ),
}
ENGINE_RULESETS: dict[str, dict[str, Ruleset]] = {"vllm": RULESETS, "sglang": SGLANG_RULESETS}


def ruleset_for(version: str | None) -> Ruleset | None:
    """The audited ruleset for this exact vLLM version, or None (every line is then withheld)."""
    return ruleset_for_engine("vllm", version)


def ruleset_for_engine(engine: str, version: str | None) -> Ruleset | None:
    """The audited ruleset for this engine ("vllm", "sglang") at this exact version, or None:
    an unknown engine or an unaudited version gets every line withheld."""
    return ENGINE_RULESETS.get(engine, {}).get(version) if version else None
