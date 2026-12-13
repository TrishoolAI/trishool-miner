"""Build step: let vLLM 0.35's hidden-states connector (TOPLOC's extraction) run on a CPU engine.

vLLM 0.35.0's ExampleHiddenStatesConnector copies a finished request's hidden states out of the
KV cache with a CUDA copy stream, CUDA events and pinned host memory. On a CPU engine there is
no CUDA: the first finished request raised `RuntimeError: pin_memory=True requires a CUDA or
other accelerator backend` in the worker, which killed the engine right after its first answer
(Phala tdx.large, 13 Dec 2026; reproduced on the dev VM with the same image and argv).

This adds one branch: when the KV cache lives on the CPU, the hidden states are copied at once
(a plain clone) and the "copy done" marker is already done. The GPU path is unchanged, byte for
byte, only indented under `else:`. The exact source text is matched; if vLLM's file differs, the
build fails instead of guessing.

usage: python3 patch_hidden_states_cpu.py [path-to-example_hidden_states_connector.py]
"""

from __future__ import annotations

import sys
from pathlib import Path

MODULE = "vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector"

START = "        copy_stream = self._get_copy_stream()\n"
END = "        copy_done.record(copy_stream)\n"

CPU_BRANCH = (
    '        if self._kv_cache.device.type == "cpu":\n'
    "            # trishool: a CPU engine has no CUDA stream, event or pinned memory. The hidden\n"
    "            # states are copied now, so the copy is already done.\n"
    "            pinned_hs = extract_from_kv_cache(\n"
    "                self._kv_cache, slot_mapping, num_tokens\n"
    "            ).clone()\n"
    "            copy_done = _TrishoolCopyDone()\n"
    "        else:\n"
)

DONE_CLASS = '''

class _TrishoolCopyDone:
    """trishool: stands in for a finished CUDA event on a CPU engine (the copy ran inline)."""

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        return None

    def record(self, *_args: object) -> None:
        return None
'''

MARK = "_TrishoolCopyDone"


def patch_text(text: str) -> str:
    if MARK in text:
        raise SystemExit("already patched")
    if text.count(START) != 1 or text.count(END) != 1:
        raise SystemExit("vLLM hidden-states connector source changed: review the CPU patch")
    head, rest = text.split(START, 1)
    block, tail = rest.split(END, 1)
    block = START + block + END
    for needed in ("pin_memory=True", "torch.cuda.Event()", "copy_done = torch.cuda.Event()"):
        if needed not in block:
            raise SystemExit(f"vLLM hidden-states connector source changed ({needed!r} missing)")
    indented = "".join(("    " + line) if line.strip() else line for line in block.splitlines(True))
    return head + CPU_BRANCH + indented + tail.rstrip("\n") + "\n" + DONE_CLASS


def main() -> None:
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        import importlib.util

        spec = importlib.util.find_spec(MODULE)
        if spec is None or spec.origin is None:
            raise SystemExit(f"{MODULE} not found")
        path = Path(spec.origin)
    new = patch_text(path.read_text(encoding="utf-8"))
    compile(new, str(path), "exec")
    path.write_text(new, encoding="utf-8")
    print(f"patched {path}")


if __name__ == "__main__":
    main()
