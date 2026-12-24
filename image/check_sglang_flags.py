"""Image build check: the installed SGLang is the pinned version and defines every flag the
engine command passes (engine_cmd.SGLANG_IMAGE_CHECKED_FLAGS). STDLIB ONLY; never imports SGLang
(it needs a GPU to start, the build machine has none): it reads SGLang's installed source.

    python3 check_sglang_flags.py --sglang-version 1.0.1 --model-path --page-size ...

The version is the package metadata's (build label after `+` dropped). A flag counts when its
`"--name"` is in an SGLang source file, or its field `name_with_underscores:` is declared in
SGLang's server-argument fields (srt/arg_groups/fields), from which SGLang builds its flags.
Exits 1 naming each problem.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import re
import sys
from pathlib import Path


def installed_version() -> str | None:
    try:
        return importlib.metadata.version("sglang").split("+", 1)[0]
    except importlib.metadata.PackageNotFoundError:
        return None


def version_problems(found: str | None, wanted: str) -> list[str]:
    if found is None:
        return ["SGLang version unknown"]
    if found != wanted:
        return [f"SGLang {found}, want {wanted}"]
    return []


def missing_flags(root: Path, flags: list[str]) -> list[str]:
    fields = "\n".join(
        path.read_text(errors="replace")
        for path in (root / "srt" / "arg_groups" / "fields").glob("*.py")
    )
    sources = [path.read_text(errors="replace") for path in root.rglob("*.py")]
    return [flag for flag in flags if not _defined(fields, sources, flag.removeprefix("--"))]


def _defined(fields: str, sources: list[str], name: str) -> bool:
    field = name.replace("-", "_")
    if re.search(rf"^\s+{re.escape(field)}\s*:", fields, re.M):
        return True
    return any(f'"--{name}"' in text for text in sources)


def main() -> int:
    spec = importlib.util.find_spec("sglang")
    if spec is None or not spec.submodule_search_locations:
        print("SGLang is not installed", file=sys.stderr)
        return 1
    root = Path(next(iter(spec.submodule_search_locations)))
    args = sys.argv[1:]
    problems: list[str] = []
    if "--sglang-version" not in args:
        problems.append("--sglang-version missing: the image pins one SGLang")
    else:
        at = args.index("--sglang-version")
        problems += version_problems(installed_version(), args[at + 1])
        del args[at : at + 2]
    problems += [f"pinned SGLang lacks {flag}" for flag in missing_flags(root, args)]
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
