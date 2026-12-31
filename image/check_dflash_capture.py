"""Check on a real GPU that each capture belongs to its own request (standard library only).

Run beside an engine built from dflash.Dockerfile, with nothing else calling it. It talks to the
engine and its private reader directly, so it needs no agent or gateway. Every prompt is captured
alone, then all together in shuffled order between unmarked requests; each vector must be nearest
to its own reference. It also checks that ordinary answers carry nothing, that a bad or used ticket
gets nothing, and that cancelled captures give their buffers back. Prints scores only, never
prompts or vectors.

    python3 check_dflash_capture.py --model <served name> --layers 5 --width 4096
"""

import argparse
import json
import math
import random
import struct
import sys
import urllib.error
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


def body_of(args, prompt, salt, **more):
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 16,
        "temperature": 0,
        "cache_salt": salt,
    }
    return json.dumps(body | more).encode()


def is_taken(args, ticket):
    """Whether the reader gave a sample for this ticket (and so freed it)."""
    try:
        post(args.reader + "/take", ticket.encode(), "text/plain")
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        return False
    return True


def check_tickets(args):
    ticket = uuid4().hex
    url = args.engine + "/v1/chat/completions"
    plain = post(url, body_of(args, "hi", ticket))[0]
    if b"activation" in plain or is_taken(args, ticket):
        raise SystemExit("FAIL: an ordinary request has a sample")
    post(url, body_of(args, "hi", "df5:" + ticket))
    if is_taken(args, "nonsense") or is_taken(args, uuid4().hex):
        raise SystemExit("FAIL: a bad ticket got a sample")
    if not is_taken(args, ticket) or is_taken(args, ticket):
        raise SystemExit("FAIL: a ticket must work exactly once")
    print("tickets: ordinary none, bad none, used none")


def check_cancels(args, prompt):
    """Cut more captures than there are buffers, as the agent does: drop the stream, then take
    and throw away. A capture afterwards must still find a buffer."""
    freed = 0
    for _ in range(2 * CAPACITY):
        ticket = uuid4().hex
        data = body_of(args, prompt, "df5:" + ticket, stream=True, max_tokens=512)
        request = urllib.request.Request(  # noqa: S310
            args.engine + "/v1/chat/completions", data, {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
            while b'"content":"' not in (line := response.readline()) and line:
                pass
        freed += is_taken(args, ticket)
    ask(args, prompt, True)
    print(f"cancels: {freed} of {2 * CAPACITY} buffers given back, the next capture worked")


def ask(args, prompt, is_marked):
    ticket = uuid4().hex
    salt = ("df5:" if is_marked else "plain-") + ticket
    raw_answer = post(args.engine + "/v1/chat/completions", body_of(args, prompt, salt))[0]
    if not is_marked:
        if b"activation" in raw_answer:
            raise SystemExit("FAIL: an ordinary answer carries a sample")
        return None
    answer = json.loads(raw_answer)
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
        for i, size in enumerate((1, 60, 600, 1500))
    ]
    check_tickets(args)
    check_cancels(args, prompts[1])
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
