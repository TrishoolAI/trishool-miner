"""The engine upgrade check: the chat renderer honours an earlier answer's empty reasoning."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

CHECK = Path(__file__).resolve().parents[4] / "image" / "check_render_keeps_answers.py"
ASSISTANT, THINK, END, TEXT = 3, 41, 42, 7
IDS = {"<|assistant|>": ASSISTANT, "<think>": THINK, "</think>": END}


def load():
    spec = importlib.util.spec_from_file_location("check_render_keeps_answers", CHECK)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_renderer(honoured: tuple[str, ...]):
    """GLM-like: an earlier answer with an honoured field gets `<think></think>`, else an open
    `<think>` with the answer inside (what vLLM's Rust GLM renderer does with a quoted tag)."""

    def render(messages: list[dict]) -> list[int]:
        ids = []
        for message in messages:
            if message["role"] == "assistant":
                closed = any(isinstance(message.get(field), str) for field in honoured)
                ids += [ASSISTANT, THINK] + ([END] if closed else []) + [TEXT]
            else:
                ids += [1, TEXT]
        return [*ids, ASSISTANT, THINK]

    return render


def test_passes_a_renderer_that_honours_both_fields():
    assert load().verdict(fake_renderer(("reasoning_content", "reasoning")), IDS) == []


def test_refuses_a_renderer_that_ignores_both_names():
    problems = load().verdict(fake_renderer(()), IDS)

    assert problems[0].startswith("an empty reasoning is ignored")


@pytest.mark.parametrize(
    ("honoured", "ignored"),
    [(("reasoning",), "reasoning_content"), (("reasoning_content",), "reasoning")],
)
def test_only_notes_a_renderer_that_reads_one_name(honoured, ignored):
    problems = load().verdict(fake_renderer(honoured), IDS)

    assert problems == [f"note: `{ignored}` alone is ignored"]


def test_refuses_when_the_check_would_be_blind():
    def always_closed(messages: list[dict]) -> list[int]:
        return [ASSISTANT, THINK, END, TEXT]

    problems = load().verdict(always_closed, IDS)

    assert any("blind" in problem for problem in problems)


def test_the_box_sends_what_the_check_assumes():
    from trishool_miner.agent.serve.policy import keep_quoted_think

    check = load()

    assert keep_quoted_think(check.CONVERSATION) == check.with_empty(*check.FIELDS)


def test_refuses_a_tokenizer_without_glm_markers():
    with pytest.raises(SystemExit, match="not a GLM tokenizer"):
        load().special_ids({"added_tokens": [{"content": "<think>", "id": 1}]})
