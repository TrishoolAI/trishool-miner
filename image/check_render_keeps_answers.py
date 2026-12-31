"""Engine upgrade check: the chat renderer still honours an earlier answer's empty reasoning.

The box keeps an earlier answer that quotes `</think>` whole by sending it with `reasoning_content`
and `reasoning` set to "" (agent/serve/policy.py keep_quoted_think). A GLM renderer that ignores
both puts the whole earlier answer inside an unclosed think block, and the model then stops
closing its own: blank answers. Upstream vLLM has already dropped `reasoning_content` as a request
field, so every new engine image is checked before release: render one synthetic conversation as
sent and as the box sends it, through that image's own renderer, and fail unless the box's version
closes the earlier answer's think block right away. Synthetic text only; stdlib only.

    python3 image/check_render_keeps_answers.py --url http://127.0.0.1:8000 \
        --tokenizer DIR/tokenizer.json
(image/check_render_keeps_answers.sh starts the candidate image's renderer and runs this.)
"""

import argparse
import json
import sys
import urllib.request
from collections.abc import Callable

QUOTING_ANSWER = "Here is the parser: if tok == '</think>': stop. Done."
CONVERSATION = [
    {"role": "user", "content": "Write a tiny parser."},
    {"role": "assistant", "content": QUOTING_ANSWER},
    {"role": "user", "content": "Thanks."},
]
FIELDS = ("reasoning_content", "reasoning")


def special_ids(tokenizer_json: dict) -> dict[str, int]:
    """The ids of the GLM markers this check reads, from the model's tokenizer.json."""
    ids = {token["content"]: token["id"] for token in tokenizer_json.get("added_tokens", [])}
    wanted = ("<|assistant|>", "<think>", "</think>")
    missing = [name for name in wanted if name not in ids]
    if missing:
        raise SystemExit(f"tokenizer has no {missing}: not a GLM tokenizer")
    return {name: ids[name] for name in wanted}


def with_empty(*fields: str) -> list[dict]:
    """The conversation with the earlier answer's `fields` set to "" (the box sends both)."""
    return [
        message | dict.fromkeys(fields, "") if message["role"] == "assistant" else message
        for message in CONVERSATION
    ]


def earlier_answer_closed(token_ids: list[int], ids: dict[str, int]) -> bool:
    """True when the first assistant turn opens with a think block that closes at once."""
    assistant = ids["<|assistant|>"]
    if assistant not in token_ids:
        return False
    start = token_ids.index(assistant) + 1
    return token_ids[start : start + 2] == [ids["<think>"], ids["</think>"]]


def verdict(render: Callable[[list[dict]], list[int]], ids: dict[str, int]) -> list[str]:
    """Problems found, in plain words; empty when the renderer keeps earlier answers whole.
    Only the first two block a release; a `note:` says one name alone is ignored."""
    problems = []
    as_sent = render(CONVERSATION)
    if earlier_answer_closed(as_sent, ids):
        problems.append("the conversation as sent already closes the think block: check is blind")
    box = render(with_empty(*FIELDS))
    if box == as_sent or not earlier_answer_closed(box, ids):
        problems.append(
            "an empty reasoning is ignored: earlier answers that quote </think> would be "
            "rendered inside an open think block (blank answers)"
        )
    problems += [
        f"note: `{field}` alone is ignored"
        for field in FIELDS
        if not earlier_answer_closed(render(with_empty(field)), ids)
    ]
    return problems


def renderer(url: str, model: str) -> Callable[[list[dict]], list[int]]:
    if not url.startswith(("http://", "https://")):
        raise SystemExit(f"--url must be http(s): {url}")

    def render(messages: list[dict]) -> list[int]:
        body = json.dumps({"model": model, "messages": messages}).encode()
        request = urllib.request.Request(  # noqa: S310 - http(s) only, checked above
            f"{url}/v1/chat/completions/render",
            data=body,
            headers={"content-type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=60) as answer:  # noqa: S310
            return json.load(answer)["token_ids"]

    return render


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--url", required=True, help="a running `vllm-rs render` (or serve) base URL"
    )
    parser.add_argument("--tokenizer", required=True, help="the model's tokenizer.json")
    parser.add_argument("--model", default="glm", help="the served model name")
    args = parser.parse_args()
    with open(args.tokenizer) as handle:
        ids = special_ids(json.load(handle))
    problems = verdict(renderer(args.url, args.model), ids)
    blocking = [problem for problem in problems if not problem.startswith("note:")]
    print("REFUSED" if blocking else "PASS")
    for problem in problems:
        print(" ", problem)
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main())
