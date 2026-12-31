"""Image build check: the installed vLLM is the pinned version, has an audited engine-log ruleset
(engine_log_rules.py), and defines every flag the engine command needs (request
and access logging off, media fetching closed). STDLIB ONLY; never imports vLLM (its help screen
must find a GPU, the build machine has none): it reads vLLM's installed source.

    python3 check_vllm_flags.py --vllm-version 0.35.0 --log-rules engine_log_rules.py \\
        --no-enable-log-requests ...

`--rust-frontend` (an image profile that serves through vllm-rs) also checks the binary, its
audited log ruleset and that vLLM passes it the start-up limit.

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
from typing import Any

_VERSION_RE = re.compile(r"""^__version__\s*=\s*(?:version\s*=\s*)?['"]([^'"]+)['"]""", re.M)


def installed_version(root: Path) -> str | None:
    path = root / "_version.py"
    found = _VERSION_RE.search(path.read_text()) if path.exists() else None
    return found.group(1) if found else None


def _load_rules(rules_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("engine_log_rules", rules_path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot read {rules_path.name}")
    rules = importlib.util.module_from_spec(spec)
    # dataclasses look a class's module up in sys.modules while building it (Python 3.14, the
    # CPU engine's base, does so for every annotation): register it before it runs.
    sys.modules[spec.name] = rules
    spec.loader.exec_module(rules)
    return rules


def ruleset_problems(root: Path, rules_path: Path) -> list[str]:
    """The installed vLLM must have an audited ruleset: the engine log guards by it."""
    rules = _load_rules(rules_path)
    version = installed_version(root)
    if version is None:
        return ["vLLM version unknown"]
    if version not in rules.RULESETS:
        return [f"vLLM {version} has no audited engine-log ruleset in {rules_path.name}"]
    return []


def rust_frontend_problems(root: Path, rules_path: Path) -> list[str]:
    """An image profile with `rust_frontend`: vLLM serves through its vllm-rs binary. It must be
    there, its own log calls audited (engine_log_rules.RUST_FRONTEND_RULESETS), and vLLM must
    hand it the start-up limit: vllm-rs reads its options as JSON from vLLM, not from the
    environment, and otherwise gives up after 600 s (GLM-5.4 needs ~35 min, 24 Dec)."""
    problems = []
    binary = root / "vllm-rs"
    if not binary.is_file() or not binary.stat().st_mode & 0o111:
        problems.append("the installed vLLM has no executable vllm-rs")
    rules = _load_rules(rules_path)
    version = installed_version(root)
    if version not in rules.RUST_FRONTEND_RULESETS:
        problems.append(
            f"vLLM {version} has no audited Rust front-end log ruleset in {rules_path.name}"
        )
    if not any(
        "engine_ready_timeout_secs" in text and "VLLM_ENGINE_READY_TIMEOUT_S" in text
        for text in (path.read_text(errors="replace") for path in root.rglob("*.py"))
    ):
        problems.append("vLLM does not pass VLLM_ENGINE_READY_TIMEOUT_S to vllm-rs")
    return problems


def missing_flags(root: Path, flags: list[str]) -> list[str]:
    sources = [path.read_text(errors="replace") for path in root.rglob("*.py")]
    return [flag for flag in flags if not _defined(sources, flag.removeprefix("--"))]


def version_problems(root: Path, wanted: str) -> list[str]:
    found = installed_version(root)
    if found is None:
        return ["vLLM version unknown"]
    if found != wanted:
        return [f"vLLM {found}, want {wanted}"]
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
    rust_frontend = "--rust-frontend" in args
    if rust_frontend:
        args.remove("--rust-frontend")
    if "--log-rules" not in args:
        problems.append("--log-rules missing: every engine image checks its vLLM's log ruleset")
    else:
        at = args.index("--log-rules")
        problems += ruleset_problems(root, Path(args[at + 1]))
        if rust_frontend:
            problems += rust_frontend_problems(root, Path(args[at + 1]))
        del args[at : at + 2]
    problems += [f"pinned vLLM lacks {flag}" for flag in missing_flags(root, args)]
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
