"""Check on a real GPU that each capture belongs to its own request (standard library only).

Run beside an engine built from dflash.Dockerfile, with nothing else calling it. It talks to the
engine and its private reader directly, so it needs no agent or gateway. Every prompt is captured
alone, then all together in shuffled order between unmarked requests; each vector must be nearest
to its own reference. Prints scores only, never prompts or vectors.

    python3 check_dflash_capture.py --model <served name> --layers 5 --width 4096
"""

import argparse
import json
import math
import random
import struct
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

CAPACITY = 4  # the engine keeps at most four captures at once


def floats(raw):
    """Little-endian BF16 to Python floats."""
    words = struct.unpack(f"<{len(raw) // 2}H", raw)
    return struct.unpack(f"<{len(words)}f", b"".join(struct.pack("<I", w << 16) for w in words))


def cosine(a, b):
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    size = math.sqrt(math.fsum(x * x for x in a) * math.fsum(y * y for y in b))
    return dot / size if size else 0.0


def scores(sample, references, layers):
    """The worst layer's cosine of one sample against each reference."""
    width = len(sample) // layers
    cuts = [slice(i * width, (i + 1) * width) for i in range(layers)]
    return [min(cosine(sample[cut], other[cut]) for cut in cuts) for other in references]


def post(url, data, kind="application/json"):
    request = urllib.request.Request(url, data=data, headers={"Content-Type": kind})  # noqa: S310
    with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
        return response.read(), response.headers


def ask(args, prompt, is_marked):
    ticket = uuid4().hex
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 16,
        "temperature": 0,
        "cache_salt": ("df5:" if is_marked else "plain-") + ticket,
    }
    answer = json.loads(post(args.engine + "/v1/chat/completions", json.dumps(body).encode())[0])
    if not is_marked:
        return None
    raw, headers = post(args.reader + "/take", ticket.encode(), "text/plain")
    if headers["X-Prompt-Tokens"] != str(answer["usage"]["prompt_tokens"]):
        raise SystemExit("FAIL: the sample's prompt length is not the request's")
    if len(raw) != 2 * args.layers * args.width:
        raise SystemExit("FAIL: wrong sample size")
    return floats(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--width", type=int, default=6144)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--engine", default="http://127.0.0.1:8000")
    parser.add_argument("--reader", default="http://127.0.0.1:8002")
    args = parser.parse_args()
    # Short, middle and long enough to be split over prefill chunks.
    prompts = [
        f"Task {i}. Explain this code.\n" + f"def f{i}(n): return n + {i}\n" * size
        for i, size in enumerate((1, 60, 600, 3000))
    ]
    references = [ask(args, prompt, True) for prompt in prompts]
    worst_own, best_other = 1.0, -1.0
    for _ in range(args.rounds):
        jobs = [(i, True) for i in range(CAPACITY)] + [(i % CAPACITY, False) for i in range(12)]
        random.shuffle(jobs)
        with ThreadPoolExecutor(len(jobs)) as pool:
            samples = list(pool.map(lambda job: ask(args, prompts[job[0]], job[1]), jobs))
        for (i, is_marked), sample in zip(jobs, samples, strict=True):
            if not is_marked:
                continue
            row = scores(sample, references, args.layers)
            worst_own = min(worst_own, row[i])
            best_other = max(best_other, *(s for j, s in enumerate(row) if j != i))
            if max(range(len(row)), key=row.__getitem__) != i:
                raise SystemExit("FAIL: a sample is nearest to another request's reference")
    print(f"worst cosine to own reference {worst_own:.5f}, best to another {best_other:.5f}")
    sys.exit(0 if worst_own > 0.99 else "FAIL: a sample is far from its own reference")


if __name__ == "__main__":
    main()
