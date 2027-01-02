"""Request payload: the platform's `trishool` key, and which fields reach the engine.

Every request, plain or sealed, passes allow_list.py first: the engine gets only the fields and
values the gateway allows. A payload that isn't a chat request at all is the platform's fault
(`bad_payload`); a chat request outside the allow-list is the customer's (`invalid_input`).
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from trishool_miner.agent.engine import allowlist as allow_list_engine
from trishool_miner.agent.interfaces import ChatRequest, PrefixCut
from trishool_miner.agent.serve import allow_list
from trishool_miner.agent.serve.gate import GateRefusedError, Rules, deciding_level
from trishool_miner.protocol.e2e import MAX_BODY_DEPTH, nests_within
from trishool_miner.protocol.objects import Extension


def safe_params(params: dict[str, Any]) -> dict[str, Any]:
    """Customer fields to copy onto the engine request: the allow-list's engine fields only.

    The caller sets `model`, `stream`, `n`, `cache_salt` and `stream_options` itself.
    """
    fields = {name: params[name] for name in allow_list.ENGINE_FIELDS if name in params}
    if fields.get("reasoning_effort") == "xhigh":
        fields["reasoning_effort"] = "high"  # the most our engines take, as the gateway serves it
    kwargs = fields.pop("chat_template_kwargs", None)
    if isinstance(kwargs, dict):
        thinking = {key: kwargs[key] for key in allow_list.THINKING_KEYS if key in kwargs}
        if thinking:
            fields["chat_template_kwargs"] = thinking
    return fields


# The tool-call opener of the Qwen/Hermes family (Qwen3.x). With no tools on offer, Qwen3.8 at
# times writes an invented call after </think> anyway; vLLM's tool parser strips it, leaving an
# empty answer (B5, 13 Dec). Barring the marker makes the model answer in text. Models without it
# as one token are only barred from writing it literally, which they have no reason to do.
TOOL_CALL_MARKER = "<tool_call>"


def tool_markup_guard(params: dict[str, Any]) -> dict[str, Any]:
    """Engine fields that keep a request offering no tools from opening a tool call."""
    if params.get("tools") and params.get("tool_choice") != "none":
        return {}
    return {"bad_words": [TOOL_CALL_MARKER]}


THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
REASONING_FIELDS = ("reasoning_content", "reasoning")


def keep_quoted_think(
    messages: list[dict[str, Any]], resuming: bool = False
) -> list[dict[str, Any]]:
    """Earlier answers as the engine should render them: whole, even when they quote think tags.

    GLM's renderers (the model's template and vLLM's Rust one alike) read an earlier answer that
    holds a literal `</think>` and no `reasoning_content` as "reasoning, then answer" and keep only
    the text after the last `</think>`. An agent whose answers quote the tags lost most of its
    history, and the model then never closed its think block: blank answers (27-28 Dec). With a
    `reasoning_content` the renderer keeps such an answer as sent. Only an answer that starts with
    a think block (a client echoing inline reasoning) is split, at its first `</think>`. The
    reasoning goes under both names, `reasoning_content` and `reasoning`: vLLM's Python front end
    reads only the second, its Rust one either (29 Dec). Runs in
    the box after decryption, so plain and sealed requests get the same prompt. A resumed final
    answer (`continue_final_message`) is the box's own partial text and is left alone.
    """
    last = len(messages) - 1
    return [
        message if resuming and index == last else _keep_whole(message)
        for index, message in enumerate(messages)
    ]


def _keep_whole(message: dict[str, Any]) -> dict[str, Any]:
    if message.get("role") != "assistant":
        return message
    sent = next((message[f] for f in REASONING_FIELDS if isinstance(message.get(f), str)), None)
    if sent is not None:
        return _under_both_names(message, sent)
    content = message.get("content")
    if isinstance(content, list):
        text = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        return _under_both_names(message, "") if THINK_CLOSE in text else message
    if not isinstance(content, str) or THINK_CLOSE not in content:
        return message
    lead = content.lstrip()
    if lead.startswith(THINK_OPEN):
        reasoning, _, answer = lead[len(THINK_OPEN) :].partition(THINK_CLOSE)
        return _under_both_names(message | {"content": answer}, reasoning)
    return _under_both_names(message, "")


def _under_both_names(message: dict[str, Any], reasoning: str) -> dict[str, Any]:
    """vLLM's Rust front end reads either name; its Python one (0.35) reads only `reasoning`."""
    missing = {f: reasoning for f in REASONING_FIELDS if not isinstance(message.get(f), str)}
    return message | missing if missing else message


def engine_stream_options(params: dict[str, Any], sealed: bool = False) -> dict[str, Any]:
    """The engine's `stream_options`: the customer's, with `include_usage` always true. The
    box signs the engine's token counts, so it asks for them even when the customer turned
    them off (a sealed body reaches the box unrewritten); `wants_usage` says whether the
    customer sees them.

    A sealed request also gets `continuous_usage_stats`, whatever its body says: the platform
    can't count sealed text, so a cut answer is billed from the running usage on its events.

    A top-level `cache_salt` is not part of this. The platform's salt is `trishool.cache_salt`.
    """
    raw = params.get("stream_options")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise BadRequestError("bad_payload")
    options = {key: raw[key] for key in allow_list.STREAM_OPTION_KEYS if key in raw}
    options["include_usage"] = True
    if sealed:
        options["continuous_usage_stats"] = True
    return options


def wants_usage(params: dict[str, Any]) -> bool:
    """Whether the customer wants the usage frame in their stream (OpenAI's default: yes)."""
    raw = params.get("stream_options")
    return not (isinstance(raw, dict) and raw.get("include_usage") is False)


class BadRequestError(ValueError):
    """The platform's payload is not a usable chat request."""

    @property
    def code(self) -> str:
        return str(self.args[0])


class CustomerInputError(BadRequestError):
    """The chat request breaks the allow-list: the customer's to fix, never the box's fault.

    `refused` is the request gate's detail (box_protocol_v1.md "Request gate"), sent as
    request_refused when the platform sent rules; without rules the box answers invalid_input,
    as before the gate.
    """

    def __init__(self, refused: GateRefusedError | None = None) -> None:
        super().__init__("invalid_input")
        self.refused = refused


def decides_effort(settings: dict[str, Any]) -> bool:
    """The release decides the engine's reasoning_effort: the customer's own never reaches it."""
    return any(key in settings for key in allow_list_engine.EFFORT_KEYS)


def box_effort(
    params: dict[str, Any], settings: dict[str, Any], follows_plain: bool = False
) -> dict[str, Any]:
    """The engine's `reasoning_effort` when the release decides effort (box_protocol_v1.md
    "Reasoning effort"): the customer's level (`reasoning_effort` or `reasoning.effort`) through
    `reasoning_effort_map`, `reasoning_effort_default` when the request names none, and "none" or
    `enable_thinking: false` refused when `can_disable_thinking` is false. xhigh is high. A
    release with none of the keys changes nothing.

    follows_plain (the platform sent rules): a level the map doesn't name is served at the
    template's default (reasoning_effort None: none reaches the engine), as the platform serves a
    plain request, and xhigh with no high in the
    map is an unknown level; refusals carry the gate's detail. Otherwise an unnamed level is
    refused, as before the gate.
    """
    if not decides_effort(settings):
        return {}
    level, param = deciding_level(params)
    kwargs = params.get("chat_template_kwargs")
    thinking_off = isinstance(kwargs, dict) and kwargs.get("enable_thinking") is False
    if level in ("none", "minimal") or (level is None and thinking_off):
        if settings.get("can_disable_thinking") is False:
            if level is None:
                param = "chat_template_kwargs.enable_thinking"
            raise CustomerInputError(GateRefusedError("thinking_always_on", param))
        return {}
    effort_map = settings.get("reasoning_effort_map")
    if level == "xhigh":
        if follows_plain and isinstance(effort_map, dict) and "high" not in effort_map:
            raise CustomerInputError(GateRefusedError.fields_refused([allow_list.Problem(param)]))
        level = "high"
    if level is None:
        level = settings.get("reasoning_effort_default")
        if level is None:
            return {}
    if isinstance(effort_map, dict):
        if level not in effort_map:
            if follows_plain:
                return {"reasoning_effort": None}
            raise CustomerInputError
        level = effort_map[level]
    return {"reasoning_effort": level}


def plain_effort(
    params: dict[str, Any], rules: Rules | None, settings: dict[str, Any]
) -> dict[str, Any]:
    """A plain request's engine `reasoning_effort` (box_protocol_v1.md "Reasoning effort"): with
    `rules.customer_effort` sent, the customer's own level goes through the release's map as a
    sealed one does, so engine-only levels reach plain requests too and a live map change reaches
    them at once. Without it the gateway's word stands (an older platform maps it itself)."""
    if rules is None or not rules.carries_effort:
        return {}
    asked = {
        key: value for key, value in params.items() if key not in ("reasoning_effort", "reasoning")
    }
    if rules.customer_effort is not None:
        asked["reasoning_effort"] = rules.customer_effort
    return box_effort(asked, settings, follows_plain=True)


def resume_options(req: ChatRequest) -> dict[str, Any]:
    """The engine's options for resuming a cut answer (box_protocol_v1.md "Resuming an answer").

    Only on a request the platform marked resume (staff turned it on for the model); on any
    other both options are dropped. A resume needs the answer so far as the last message, with
    role assistant, and no generation prompt; anything else is the customer's to fix.
    """
    if not req.resume:
        return {}
    is_resume = req.params.get("continue_final_message") is True
    adds_prompt = req.params.get("add_generation_prompt")
    if not is_resume:
        if adds_prompt is False:
            raise CustomerInputError
        return {}
    if adds_prompt is True or not req.messages or req.messages[-1].get("role") != "assistant":
        raise CustomerInputError
    return {"continue_final_message": True, "add_generation_prompt": False}


def read_body(body: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The chat body's messages and known fields, or CustomerInputError with the gate's detail:
    every failing field, else the first content part the engine can't take."""
    try:
        return allow_list.read_request(body)
    except allow_list.FieldsRefusedError as refused:
        raise CustomerInputError(GateRefusedError.fields_refused(refused.problems)) from None
    except allow_list.PartRefusedError as refused:
        raise CustomerInputError(GateRefusedError(refused.rule, "messages")) from None


def parse_request(request_id: str, payload: str) -> ChatRequest:
    """Read a `request` payload: the customer's chat body plus the platform's `trishool` key,
    which never reaches the engine."""
    try:
        body = json.loads(payload)
        if not nests_within(body, MAX_BODY_DEPTH):
            raise BadRequestError("bad_payload")
        extension = Extension.model_validate(body.pop("trishool"))
    except (
        ValueError,
        RecursionError,
        KeyError,
        AttributeError,
        TypeError,
        ValidationError,
    ) as exc:
        raise BadRequestError("bad_payload") from exc
    messages, params = read_body(body)
    prefix = tuple(PrefixCut(entry.fp, entry.msg, entry.end) for entry in (extension.prefix or []))
    return ChatRequest(
        request_id=request_id,
        params=params,
        messages=messages,
        cache_salt=extension.cache_salt,
        activation_capture=extension.activation_capture,
        client_nonce=extension.client_nonce,
        prefix=prefix,
    )


def progress_ids(params: dict[str, Any]) -> dict[str, Any]:
    """Engine fields that make a request offering tools show each decode step.

    The engine's GLM tool parser holds a tool call back until `</tool_call>`, so a model that
    goes straight to a long call (a file write) sends nothing for a minute or more and the box
    would see no first token. With `return_token_ids` every step arrives as a chunk carrying its
    token ids; the box strips them (`without_token_ids`) before anything reaches the customer.
    """
    if params.get("tools") and params.get("tool_choice") != "none":
        return {"return_token_ids": True}
    return {}


def without_token_ids(event: dict[str, Any]) -> dict[str, Any] | None:
    """The engine event without the token ids `progress_ids` asked for, or None when it carried
    none. vLLM's Python front end puts the prompt's ids at the top, its Rust one in `prompt`."""
    choices = event.get("choices")
    prompt = event.get("prompt")
    has_ids = "prompt_token_ids" in event or (
        isinstance(prompt, dict) and "prompt_token_ids" in prompt
    )
    has_ids = has_ids or any(
        isinstance(choice, dict) and "token_ids" in choice
        for choice in (choices if isinstance(choices, list) else [])
    )
    if not has_ids:
        return None
    stripped = {key: value for key, value in event.items() if key != "prompt_token_ids"}
    if isinstance(prompt, dict):
        rest = {key: value for key, value in prompt.items() if key != "prompt_token_ids"}
        if any(value is not None for value in rest.values()):
            stripped["prompt"] = rest
        else:
            del stripped["prompt"]
    if isinstance(choices, list):
        stripped["choices"] = [
            {key: value for key, value in choice.items() if key != "token_ids"}
            if isinstance(choice, dict)
            else choice
            for choice in choices
        ]
    return stripped


def is_bare_step(event: dict[str, Any]) -> bool:
    """An event with nothing for the customer: every choice an empty delta, no finish, no
    logprobs (a decode step whose text the engine's parser is still holding)."""
    choices = event.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            return False
        if choice.get("finish_reason") is not None or choice.get("logprobs") is not None:
            return False
        step = choice.get("delta")
        if not isinstance(step, dict) or any(value not in (None, "") for value in step.values()):
            return False
    return True
