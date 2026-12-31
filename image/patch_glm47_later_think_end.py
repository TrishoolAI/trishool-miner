"""In-container patch: vLLM's glm47 output parser keeps a later `</think>` in the answer.

Bug: the glm47 (= glm45) parser has a transition (CONTENT, THINK_END) -> CONTENT with no events.
Once reasoning has ended, a later `</think>` the model writes (an answer that quotes the tag, e.g.
code that handles it) is consumed as a terminal and emits nothing: those characters vanish from
the answer, in both streaming and non-streaming replies.

Fix: drop that one transition. The engine emits a terminal with no transition as text in the
current state (StreamingParserEngine._on_terminal -> _emit_for_state), so a later `</think>`
comes out as answer text. The first `</think>` (REASONING -> CONTENT) is untouched, and so is
reasoning-end detection (_derive_reasoning_end_token_ids only reads REASONING transitions).

Exact anchor, idempotent, and the build fails if vLLM's source moves. Run once before
`vllm serve`: python3 image/patch_glm47_later_think_end.py (engine.Dockerfile
GLM47_THINK_PATCH=1). It applies to the Python front end only: the Rust front end's glm47
parser (vllm_parser DelimitedReasoningParser) looks only for `<think>` once in content, so it
already keeps a later `</think>` as text.
"""

import importlib.util
import pathlib
import sys

MARK = "# [patch] glm47: a later </think> in content is answer text"
ANCHOR = (
    '            (ParserState.CONTENT, "THINK_END"): Transition(\n'
    "                ParserState.CONTENT,\n"
    "                (),\n"
    "            ),\n"
)


class SourceMovedError(Exception):
    """vLLM's source isn't what this patch was written for: the build must stop."""


def patch_text(src: str) -> str:
    """The patched glm47_moe.py text. Raises SourceMoved unless the anchor is there exactly once."""
    if MARK in src:
        raise SourceMovedError("already patched")
    if src.count(ANCHOR) != 1:
        raise SourceMovedError(f"anchor found {src.count(ANCHOR)} times")
    return src.replace(ANCHOR, f"            {MARK}\n")


def main() -> None:
    spec = importlib.util.find_spec("vllm.parser.glm47_moe")
    if spec is None or spec.origin is None:
        sys.exit("vllm.parser.glm47_moe not found")
    path = pathlib.Path(spec.origin)
    src = path.read_text()
    if MARK in src:
        print("already patched:", path)
        return
    try:
        path.write_text(patch_text(src))
    except SourceMovedError as moved:
        sys.exit(f"{moved} in {path}; not patching")
    for pyc in path.parent.glob("__pycache__/glm47_moe.*.pyc"):
        pyc.unlink()
    print("patched:", path)


if __name__ == "__main__":
    main()
