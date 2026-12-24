"""The vLLM upgrade review: every log call, print and raise that is new or changed
between two vLLM versions, with the ones that put request-like values in their text flagged, as a
markdown checklist."""

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).parents[3] / "image" / "vllm_log_audit_diff.py"


def audit() -> Any:
    spec = importlib.util.spec_from_file_location("vllm_log_audit_diff", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclass looks its module up
    spec.loader.exec_module(module)
    return module


def tree(root: Path, files: dict[str, str]) -> Path:
    for name, source in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    return root


OLD = {
    "engine/core.py": (
        "import logging\n"
        "logger = logging.getLogger(__name__)\n"
        "def step(n):\n"
        "    logger.info('Engine step %d', n)\n"
        "    raise RuntimeError('Executor failed.')\n"
    ),
    "entrypoints/serving.py": (
        "def handle(request):\n    logger.warning('slow request %s', request.request_id)\n"
    ),
}

NEW = {
    "engine/core.py": (
        "import logging\n"
        "logger = logging.getLogger(__name__)\n"
        "def step(n):\n"
        "    logger.info('Engine step %d', n)\n"
        "    raise RuntimeError('Executor failed.')\n"
        "def fail(exc):\n"
        "    raise TimeoutError('RPC call timed out.')\n"
    ),
    "entrypoints/serving.py": (
        "def handle(request):\n"
        "    logger.warning('slow request %s, prompt %s', request.request_id, request.prompt)\n"
        "    print(f'got {len(request.messages)} messages')\n"
        "    logger.info_once('Using the new parser')\n"
        "    raise ValueError(f'bad input {request.prompt!r}')\n"
    ),
}


def test_an_unchanged_call_is_not_listed(tmp_path: Path) -> None:
    sites = audit().changed_sites(tree(tmp_path / "a", OLD), tree(tmp_path / "b", NEW))

    assert not [site for site in sites if "Engine step" in site.code]
    assert not [site for site in sites if "Executor failed." in site.code]


def test_new_and_changed_log_print_and_raise_calls_are_listed(tmp_path: Path) -> None:
    sites = audit().changed_sites(tree(tmp_path / "a", OLD), tree(tmp_path / "b", NEW))

    assert sorted((site.path, site.line, site.kind) for site in sites) == [
        ("engine/core.py", 7, "raise"),
        ("entrypoints/serving.py", 2, "log"),
        ("entrypoints/serving.py", 3, "print"),
        ("entrypoints/serving.py", 4, "log"),
        ("entrypoints/serving.py", 5, "raise"),
    ]


def test_request_like_values_in_the_text_are_flagged(tmp_path: Path) -> None:
    sites = audit().changed_sites(tree(tmp_path / "a", OLD), tree(tmp_path / "b", NEW))
    flags = {(site.path, site.line): site.request_like for site in sites}

    assert flags[("entrypoints/serving.py", 2)] == ["prompt", "request", "request_id"]
    assert flags[("entrypoints/serving.py", 3)] == ["messages", "request"]
    assert flags[("entrypoints/serving.py", 5)] == ["prompt", "request"]
    assert flags[("entrypoints/serving.py", 4)] == []
    assert flags[("engine/core.py", 7)] == []


def test_a_raise_with_only_fixed_text_is_an_allow_list_candidate(tmp_path: Path) -> None:
    sites = audit().changed_sites(tree(tmp_path / "a", OLD), tree(tmp_path / "b", NEW))
    fixed = {(site.path, site.line): site.fixed_text for site in sites if site.kind == "raise"}

    assert fixed == {
        ("engine/core.py", 7): "RPC call timed out.",
        ("entrypoints/serving.py", 5): None,
    }


def test_the_checklist_puts_flagged_calls_first_with_their_source(tmp_path: Path) -> None:
    module = audit()
    sites = module.changed_sites(tree(tmp_path / "a", OLD), tree(tmp_path / "b", NEW))

    report = module.checklist(sites, "0.35.0", "0.36.0", removed=0)

    assert report.startswith("# vLLM log audit: 0.35.0 → 0.36.0\n")
    flagged = report.index("## 1. Flagged")
    fixed = report.index("## 2. Fixed-text raises")
    other = report.index("## 3. Other new or changed")
    assert flagged < fixed < other
    assert (
        "- [ ] `entrypoints/serving.py:2` log: request-like `prompt`, `request`, `request_id`"
        in report[flagged:fixed]
    )
    assert "- [ ] `engine/core.py:7` raise: `RPC call timed out.`" in report[fixed:other]
    assert "- [ ] `entrypoints/serving.py:4` log" in report[other:]


def test_a_file_that_does_not_parse_is_listed_for_a_hand_read(tmp_path: Path) -> None:
    old = tree(tmp_path / "a", {})
    new = tree(tmp_path / "b", {"broken.py": "def (:\n"})

    sites = audit().changed_sites(old, new)

    assert [(site.path, site.kind) for site in sites] == [("broken.py", "unparsed")]


# SGLang: the same review, for the `sglang` package (its 1.x releases are not on PyPI).


def test_a_progress_bar_built_from_request_values_is_listed(tmp_path: Path) -> None:
    old = tree(tmp_path / "a", {"m.py": "x = 1\n"})
    new = tree(tmp_path / "b", {"m.py": "for r in tqdm(reqs, desc=f'{req.text}'):\n    pass\n"})

    sites = audit().changed_sites(old, new)

    assert [(site.kind, site.request_like) for site in sites] == [("progress", ["req", "text"])]


def test_the_sglang_package_is_found_in_a_source_checkout(tmp_path: Path) -> None:
    checkout = tree(tmp_path / "sglang-src", {"python/sglang/__init__.py": ""})

    root = audit().source_root(str(checkout), tmp_path, engine="sglang")

    assert root == checkout / "python" / "sglang"


def test_an_sglang_version_number_alone_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="SGLang: give a source folder or a wheel"):
        audit().source_root("1.0.2", tmp_path, engine="sglang")


def test_the_checklist_names_the_engine(tmp_path: Path) -> None:
    report = audit().checklist([], "1.0.1", "1.0.2", removed=0, engine="sglang")

    assert report.startswith("# SGLang log audit: 1.0.1 → 1.0.2\n")
