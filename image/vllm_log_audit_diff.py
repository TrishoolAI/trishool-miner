"""The review for an engine upgrade (vLLM or SGLang): every log call, print, progress bar and
raise that is new or changed between two versions, as a markdown checklist. Calls that put
request-like values (prompt, messages, request, output ...) into their text come first: each
needs a drop pattern or a reason it is safe, in the new version's ruleset (engine_log_rules.py).
Raises with only fixed text are allow-list candidates. STDLIB ONLY; reads source, never imports
the engine.

    python3 image/vllm_log_audit_diff.py 0.35.0 0.36.0 -o audit-0.36.0.md
    python3 image/vllm_log_audit_diff.py --engine sglang sglang-1.0.1/ sglang-1.0.2/ -o audit.md

Each side is a vLLM version (its wheel is fetched with pip, no dependencies), a wheel file, or a
source folder (the package, a folder holding it, or an SGLang checkout holding python/sglang).
SGLang 1.x is not on PyPI: give a checkout of its release tag, or the image's
/sgl-workspace/sglang copied out.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

LOG_METHODS = frozenset(
    {
        "debug",
        "info",
        "warning",
        "warn",
        "error",
        "exception",
        "critical",
        "fatal",
        "log",
        "debug_once",
        "info_once",
        "warning_once",
        "error_once",
    }
)
# Words that, as one word of a name (`request_id`: request, id), hint the value is or holds a
# request, its prompt or its answer. `context_size` is not `text`; `requested` is not `request`.
REQUEST_WORDS = frozenset(
    {
        "prompt", "prompts", "request", "requests", "req", "message", "messages", "msg",
        "content", "contents", "completion", "completions", "output", "outputs", "response",
        "responses", "resp", "text", "texts", "input", "inputs", "body", "tool", "tools",
        "argument", "arguments", "schema", "grammar", "sampling", "url", "uri", "payload",
        "choice", "choices", "delta", "media", "image", "images", "audio", "video",
    }
)  # fmt: skip
REQUEST_SUFFIXES = ("token_ids", "input_ids", "embeds")
# A caught exception's text can quote any of them.
EXCEPTION_NAMES = frozenset({"e", "ex", "exc", "err", "error", "exception"})
WHEEL_PLATFORM = "manylinux_2_28_x86_64"
ENGINE_NAMES = {"vllm": "vLLM", "sglang": "SGLang"}


@dataclass(frozen=True)
class Site:
    path: str  # relative to the engine's package
    line: int
    kind: str  # log | print | progress | raise | unparsed
    code: str
    request_like: list[str] = field(default_factory=list)
    fixed_text: str | None = None


def changed_sites(old_root: Path, new_root: Path) -> list[Site]:
    """The new version's sites whose code is not found, as written, in the same file of the old."""
    old = {(site.path, site.kind, site.code) for site in _sites(old_root)}
    return [site for site in _sites(new_root) if (site.path, site.kind, site.code) not in old]


def removed_count(old_root: Path, new_root: Path) -> int:
    new = {(site.path, site.kind, site.code) for site in _sites(new_root)}
    return sum((site.path, site.kind, site.code) not in new for site in _sites(old_root))


def _sites(root: Path) -> list[Site]:
    out: list[Site] = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        try:
            tree = ast.parse(path.read_text(errors="replace"))
        except SyntaxError:
            out.append(Site(relative, 0, "unparsed", path.read_text(errors="replace")))
            continue
        out += [site for node in ast.walk(tree) if (site := _site(relative, node))]
    return out


def _site(path: str, node: ast.AST) -> Site | None:
    if isinstance(node, ast.Raise) and node.exc is not None:
        args = node.exc.args if isinstance(node.exc, ast.Call) else []
        return Site(
            path, node.lineno, "raise", ast.unparse(node), _request_like(args), _fixed(args)
        )
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Name) and func.id == "print":
        kind = "print"
    elif (func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)) == "tqdm":
        kind = "progress"  # its description is printed with every redraw
    elif isinstance(func, ast.Attribute) and func.attr in LOG_METHODS:
        kind = "log"
    else:
        return None
    values: list[ast.expr] = [*node.args, *(keyword.value for keyword in node.keywords)]
    return Site(path, node.lineno, kind, ast.unparse(node), _request_like(values))


def _request_like(values: list[ast.expr]) -> list[str]:
    names: set[str] = set()
    for value in values:
        for node in ast.walk(value):
            name = node.id if isinstance(node, ast.Name) else getattr(node, "attr", None)
            if isinstance(name, str) and _request_like_name(name):
                names.add(name)
    return sorted(names)


def _request_like_name(name: str) -> bool:
    if name.isupper():
        return False  # a module constant (`TOOL_SEARCH_TOOL_NAME`): fixed, not a value
    lower = name.lower()
    words = re.split(r"_+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower())
    return (
        lower in EXCEPTION_NAMES
        or lower.endswith(REQUEST_SUFFIXES)
        or any(word in REQUEST_WORDS for word in words)
    )


def _fixed(args: list[ast.expr]) -> str | None:
    """The exception's message when it is one string built only from constants."""
    if len(args) != 1:
        return None
    try:
        value = ast.literal_eval(args[0])
    except ValueError:
        return None
    return value if isinstance(value, str) else None


def checklist(sites: list[Site], old: str, new: str, removed: int, engine: str = "vllm") -> str:
    flagged = [site for site in sites if site.request_like or site.kind == "unparsed"]
    fixed = [site for site in sites if site not in flagged and site.fixed_text is not None]
    other = [site for site in sites if site not in flagged and site not in fixed]
    lines = [
        f"# {ENGINE_NAMES[engine]} log audit: {old} → {new}",
        "",
        f"{len(sites)} new or changed calls ({len(flagged)} flagged); {removed} gone.",
        "Tick each one. Section 1: add a drop pattern to the new ruleset, or write why it is safe.",
        "Section 2: add the text to safe_messages if staff need it. Section 3: read and confirm.",
        "",
        "## 1. Flagged: request-like values in the text",
        "",
    ]
    lines += [
        f"- [ ] `{site.path}:{site.line}` {site.kind}: "
        + (
            "file does not parse: read it by hand"
            if site.kind == "unparsed"
            else "request-like " + ", ".join(f"`{name}`" for name in site.request_like)
        )
        + ("" if site.kind == "unparsed" else f"\n  `{_short(site.code)}`")
        for site in flagged
    ] or ["None."]
    lines += ["", "## 2. Fixed-text raises (allow-list candidates)", ""]
    lines += [f"- [ ] `{site.path}:{site.line}` raise: `{site.fixed_text}`" for site in fixed] or [
        "None."
    ]
    lines += ["", "## 3. Other new or changed", ""]
    lines += [
        f"- [ ] `{site.path}:{site.line}` {site.kind}\n  `{_short(site.code)}`" for site in other
    ] or ["None."]
    return "\n".join(lines) + "\n"


def _short(code: str, limit: int = 300) -> str:
    flat = " ".join(code.split()).replace("`", "'")
    return flat if len(flat) <= limit else flat[:limit] + " …"


def source_root(spec: str, workdir: Path, engine: str = "vllm") -> Path:
    """The engine's package folder for a version (vLLM only), a wheel or a source folder."""
    path = Path(spec)
    if path.is_dir():
        for package in (path / engine, path / "python" / engine):
            if (package / "__init__.py").exists():
                return package
        return path
    if path.suffix != ".whl":
        if engine != "vllm":
            raise SystemExit(f"{ENGINE_NAMES[engine]}: give a source folder or a wheel, not {spec}")
        path = _download(spec, workdir)
    target = workdir / path.stem
    with zipfile.ZipFile(path) as wheel:
        members = [name for name in wheel.namelist() if name.startswith(f"{engine}/")]
        wheel.extractall(target, members)
    return target / engine


def _download(version: str, workdir: Path) -> Path:
    into = workdir / f"wheel-{version}"
    command = [
        sys.executable, "-m", "pip", "download", f"vllm=={version}", "--no-deps",
        "--only-binary=:all:", f"--platform={WHEEL_PLATFORM}", "--python-version=3.12",
        "-d", str(into),
    ]  # fmt: skip
    subprocess.run(command, check=True, timeout=1800)  # noqa: S603 - fixed argv, our own pip
    return next(into.glob("vllm-*.whl"))


def _label(spec: str) -> str:
    return Path(spec).name if Path(spec).exists() else spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("old", help="audited version: version (vLLM), wheel or source folder")
    parser.add_argument("new", help="version to review: version (vLLM), wheel or source folder")
    parser.add_argument("--engine", choices=sorted(ENGINE_NAMES), default="vllm")
    parser.add_argument("-o", "--out", type=Path, help="write the checklist here (else stdout)")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        old = source_root(args.old, Path(tmp), args.engine)
        new = source_root(args.new, Path(tmp), args.engine)
        report = checklist(
            changed_sites(old, new),
            _label(args.old),
            _label(args.new),
            removed_count(old, new),
            args.engine,
        )
    if args.out:
        args.out.write_text(report)
    else:
        sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
