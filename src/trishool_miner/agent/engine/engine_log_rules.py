"""What of vLLM's log may leave the box, per vLLM version: an audited ruleset for each version an
engine image may ship. STDLIB ONLY: copied next to supervisor.py in the engine image.

A vLLM version with no ruleset here is refused by the image build (image/check_vllm_flags.py),
and an engine that still starts with one gets every line withheld (engine_log.LogGuard). Adding a
version: run tools/vllm_log_audit_diff.py from the last audited version, review every flagged
call, and add its ruleset below (image/README.md, "Upgrading vLLM"). Never edit an audited one.
An image that serves through the Rust front end needs that version's RUST_FRONTEND_RULESETS entry
too (its own audit of vllm-rs; the image build checks it).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Ruleset:
    """drop: a record matching any goes whole (searched on the line without its process prefix
    and colour codes). safe_messages: an exception message is kept only when it wholly matches
    one; otherwise only its type stays. rust_keep: a line of the Rust front end
    (`(RustFrontend pid=N)`) is kept only when it wholly matches one, an allow-list.
    strict_plain: a plain line with neither process prefix nor record header is withheld."""

    drop: tuple[re.Pattern[str], ...]
    safe_messages: tuple[re.Pattern[str], ...]
    rust_keep: tuple[re.Pattern[str], ...] = ()
    strict_plain: bool = False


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


# ---- the audited versions -----------------------------------------------------------------------

RULESETS: dict[str, Ruleset] = {
    "0.35.0": Ruleset(_compile(_V0_35_0_DROP), _compile(_V0_35_0_SAFE_MESSAGES)),
    # The GLM-5.4 day-0 build (vllm/vllm-openai@sha256:bde579c2..., commit 3f71d086c, 24 Dec), used
    # only by the GLM-5.4 engine image (ENGINE_PROFILE glm54-tp4). Audit vs 0.35.0
    # (image/vllm_log_audit_diff.py): 193 new or changed calls, 14 flagged request-like; none is
    # on this image's path (KV-transfer connectors mooncake/moriio/nixl/umbp, the weight-cache
    # daemon, molmo2, the MiniCPM5 tool parser are never started; GLM Loop's all-reduce warning
    # carries a kernel error, not a request). So 0.35.0's rules apply unchanged.
    "0.1.dev26450+g3f71d086c": Ruleset(_compile(_V0_35_0_DROP), _compile(_V0_35_0_SAFE_MESSAGES)),
}


# ---- the Rust front end (vllm-rs) ------------------------------------------------------------
# An image profile with `rust_frontend` runs vLLM's OpenAI server as the vllm-rs binary: the engine
# core's lines are the Python ones above, the server's are vllm-rs's own (`[name.rs:N]`). A version
# serves through vllm-rs only once its binary's log calls are audited and listed here.

# GLM-5.4 day-0 build: audit of vllm-rs (26 Dec, in the miner PR's write-up). Its lines are
# `LEVEL MM-DD HH:MM:SS [file:N] span{fields}: message key=value`; the span of a request records
# the client's request id, and parser, stream and validation errors quote generated text, schemas
# or ids. So an allow-list: only these fixed start-up, progress and shutdown messages pass, each
# right after its location (no request span), with the fields vLLM adds (operator config,
# counts). A plain line with no prefix is withheld: panics and multi-line values print so.
_RUST_HEAD = r"(?:INFO|WARNING|ERROR) \d\d-\d\d \d\d:\d\d:\d\d \["


def _rust(location: str, *messages: str) -> str:
    return (
        _RUST_HEAD
        + re.escape(location)
        + r":\d+\] (?:"
        + "|".join(re.escape(message) for message in messages)
        + r")(?: [^\n]*)?"
    )


_GLM54_RUST_KEEP = (
    # A start-up failure's first line, exactly: its context is fixed text (the causes that
    # follow are unprefixed lines and stay withheld). Seen 26 Dec: the engine did not connect
    # within VLLM_ENGINE_READY_TIMEOUT_S; a model the front end cannot serve images for.
    _RUST_HEAD + r"cmd/src/main\.rs:\d+\] process failed with error: "
    r"(?:failed to connect to engine core|failed to create chat/text backends)",
    _RUST_HEAD
    + r"unsupported\.rs:\d+\] argument '[a-z_]{1,64}' currently has no effect in Rust frontend, "
    r"ignoring",
    _rust(
        "cmd/src/main.rs",
        "raised open-file soft limit",
        "capping tokio worker threads",
        "received shutdown signal (SIGTERM), shutting down...",
        "received shutdown signal (Ctrl-C), shutting down...",
    ),
    _rust("runtime.rs", "capping request runtime worker threads"),
    _rust(
        "hf.rs",
        "loading tokenizer with fastokens",
        "loading tokenizer with huggingface tokenizers",
        "failed to load tokenizer with fastokens; falling back to HuggingFace tokenizers",
        "loaded chat backend with Hugging Face model files",
        "loaded response_template for the `hf` parser",
        "the `hf` parser cannot execute the model's response_template",
    ),
    _rust("added_tokens.rs", "failed to load tokenizer_config.json; skipping extra added tokens"),
    _rust(
        "hf/mod.rs",
        "loaded text backend with Hugging Face model files",
        "using configured chat template override",
        "loaded dedicated chat template file, overriding tokenizer_config chat_template",
    ),
    _rust("format.rs", "chat template renders none of the content probes; using string content."),
    _rust(
        "parsers.rs",
        "using unified parser",
        "using tool parser",
        "using reasoning parser",
        "reasoning parsing disabled",
        "the model ships a response_template;",
    ),
    _rust(
        "multimodal.rs",
        "no multimodal modality resolved; disabling multimodal support for this model",
        "placeholder tokens did not resolve;",
        "video placeholder token collides",
        "model spec does not provide an audio processor;",
    ),
    _rust(
        "server/src/lib.rs",
        "resolved coordinator mode",
        "starting vLLM server",
        "OpenAI server is ready to accept requests",
        "HTTP graceful shutdown deadline elapsed; aborting server",
    ),
    _rust(
        "transport.rs",
        "waiting for engines to connect",
        "bound local transport sockets",
        "engines connected",
        "bootstrapped engines connected",
        "received ENGINE_CORE_DEAD sentinel from engine",
        "engine disconnected from input socket",
        "output loop rx dropped, shutting down output loop",
    ),
    _rust("routes.rs", "Scale-out endpoints are disabled."),
    _rust("client.rs", "shutting down engine-core client", "engine-core client shut down"),
    _rust("state.rs", "shutdown deadline elapsed before app state became idle"),
    _rust("readiness.rs", "failed to ask the engines whether they are ready"),
    # Counts and rates only; vLLM's stats line (every 10 s while serving).
    _RUST_HEAD + r"log_stats\.rs:\d+\] (?:Avg prompt tput|SpecDecoding metrics): [\w .,:%/()-]*",
    # tower-http on a 5xx answer: the status and time, never the path.
    _RUST_HEAD
    + r"on_failure\.rs:\d+\] response failed classification=Status code: \d{3} [A-Za-z ]+ "
    r"latency=\d+ (?:ns|µs|us|ms|s)",
)

RUST_FRONTEND_RULESETS: dict[str, Ruleset] = {
    "0.1.dev26450+g3f71d086c": Ruleset(
        _compile(_V0_35_0_DROP),
        _compile(_V0_35_0_SAFE_MESSAGES),
        rust_keep=_compile(_GLM54_RUST_KEEP),
        strict_plain=True,
    ),
}


def ruleset_for(version: str | None, *, rust_frontend: bool = False) -> Ruleset | None:
    """The audited ruleset for this exact vLLM version and front end, or None (every line is
    then withheld)."""
    rulesets = RUST_FRONTEND_RULESETS if rust_frontend else RULESETS
    return rulesets.get(version) if version else None
