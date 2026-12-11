"""Image build check: the pinned vLLM defines every flag the engine command needs to keep request,
stats and access logging off. STDLIB ONLY; never imports vLLM (its help screen must find a GPU,
the build machine has none): it reads vLLM's installed source.

    python3 check_vllm_flags.py --no-enable-log-requests --disable-log-stats ...

A flag counts when its `"--name"` is in a vLLM source file or its field name (`name_with_
underscores`, for options vLLM builds from a dataclass); a `--no-name` form also needs that file to
make `--name` a BooleanOptionalAction. Exits 1 naming each missing flag.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def missing_flags(root: Path, flags: list[str]) -> list[str]:
    sources = [path.read_text(errors="replace") for path in root.rglob("*.py")]
    return [flag for flag in flags if not _defined(sources, flag.removeprefix("--"))]


def _defined(sources: list[str], name: str) -> bool:
    if name.startswith("no-"):
        base = name.removeprefix("no-")
        return any(f'"--{base}"' in text and "BooleanOptionalAction" in text for text in sources)
    return any(f'"--{name}"' in text or name.replace("-", "_") in text for text in sources)


def main() -> int:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        print("vLLM is not installed", file=sys.stderr)
        return 1
    missing = missing_flags(Path(spec.submodule_search_locations[0]), sys.argv[1:])
    for flag in missing:
        print(f"pinned vLLM lacks {flag}", file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
