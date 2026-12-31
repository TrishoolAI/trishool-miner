"""The engine image's patch for vLLM 0.35's glm47 parser: a later `</think>` is answer text."""

from __future__ import annotations

import importlib.util
import textwrap
from pathlib import Path

import pytest

PATCH = Path(__file__).resolve().parents[4] / "image" / "patch_glm47_later_think_end.py"

# The reasoning transitions of vLLM 0.35.0's vllm/parser/glm47_moe.py, as shipped.
SHIPPED = """    reasoning_transitions = (
        {
            (ParserState.CONTENT, "THINK_START"): Transition(
                ParserState.REASONING,
                (EventType.REASONING_START,),
            ),
            (ParserState.REASONING, "THINK_END"): Transition(
                ParserState.CONTENT,
                (EventType.REASONING_END,),
            ),
            (ParserState.CONTENT, "THINK_END"): Transition(
                ParserState.CONTENT,
                (),
            ),
        }
        if thinking
        else {}
    )
"""


def load():
    spec = importlib.util.spec_from_file_location("patch_glm47_later_think_end", PATCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def transitions(text: str) -> dict:
    """The reasoning transitions the text builds, with stand-ins for vLLM's types."""
    names = {
        "ParserState": type("ParserState", (), {"CONTENT": "CONTENT", "REASONING": "REASONING"}),
        "EventType": type("EventType", (), {"REASONING_START": "RS", "REASONING_END": "RE"}),
        "Transition": lambda state, events: (state, events),
        "thinking": True,
    }
    exec(compile(textwrap.dedent(text), "glm47_moe.py", "exec"), names)  # noqa: S102 - our own test text
    return names["reasoning_transitions"]


def test_drops_only_the_swallowing_transition():
    new = load().patch_text(SHIPPED)

    assert transitions(SHIPPED)[("CONTENT", "THINK_END")] == ("CONTENT", ())
    assert ("CONTENT", "THINK_END") not in transitions(new)
    assert transitions(new) == {
        ("CONTENT", "THINK_START"): ("REASONING", ("RS",)),
        ("REASONING", "THINK_END"): ("CONTENT", ("RE",)),
    }


def test_refuses_a_second_run():
    patch = load()

    with pytest.raises(patch.SourceMovedError, match="already patched"):
        patch.patch_text(patch.patch_text(SHIPPED))


@pytest.mark.parametrize(
    "moved",
    [
        SHIPPED.replace("                (),\n", "                (EventType.REASONING_END,),\n"),
        SHIPPED.replace(
            '"THINK_END"): Transition(\n                ParserState.CONTENT,\n                (),',
            '"THINK_END"): Transition(ParserState.CONTENT, ()',
        ),
        SHIPPED + SHIPPED,
        "",
    ],
    ids=["events_changed", "reformatted", "twice", "missing"],
)
def test_refuses_source_it_was_not_written_for(moved):
    patch = load()

    with pytest.raises(patch.SourceMovedError, match="anchor found"):
        patch.patch_text(moved)
