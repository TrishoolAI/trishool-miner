"""Image build check: the installed vLLM is the pinned version and defines every flag the engine
command needs (request and access logging off, media fetching closed). STDLIB ONLY; never imports
vLLM (its help screen must find a GPU, the build machine has none): it reads vLLM's installed
source.

    python3 check_vllm_flags.py --vllm-version 0.35.0 --no-enable-log-requests ...

The version is `__version__` in vLLM's generated `_version.py`. A flag counts when its `"--name"`
is in a vLLM source file or its field name (`name_with_underscores`, for options vLLM builds from a
dataclass); a `--no-name` form also needs that file to make `--name` a BooleanOptionalAction.
Exits 1 naming each problem.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

_VERSION_RE = re.compile(r"""^__version__\s*=\s*(?:version\s*=\s*)?['"]([^'"]+)['"]""", re.M)


def missing_flags(root: Path, flags: list[str]) -> list[str]:
    sources = [path.read_text(errors="replace") for path in root.rglob("*.py")]
    return [flag for flag in flags if not _defined(sources, flag.removeprefix("--"))]


def version_problems(root: Path, wanted: str) -> list[str]:
    path = root / "_version.py"
    found = _VERSION_RE.search(path.read_text()) if path.exists() else None
    if found is None:
        return ["vLLM version unknown"]
    if found.group(1) != wanted:
        return [f"vLLM {found.group(1)}, want {wanted}"]
    return []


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
    root = Path(spec.submodule_search_locations[0])
    args = sys.argv[1:]
    problems: list[str] = []
    if "--vllm-version" in args:
        at = args.index("--vllm-version")
        problems += version_problems(root, args[at + 1])
        del args[at : at + 2]
    problems += [f"pinned vLLM lacks {flag}" for flag in missing_flags(root, args)]
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
