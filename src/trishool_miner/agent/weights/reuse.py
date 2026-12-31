"""Files another Hugging Face release already put on disk, found by content for a new release.

A renamed repo or a new commit that changed only a README gets a new `hf-<root>` folder; its
unchanged files sit in an older `hf-*` folder. Candidates are found by size here (stat only,
no reading); the loader hashes a candidate before it is used and never trusts a size alone.
A used file is hard-linked into the new folder (same inode: no copy, no extra space), so the
old folder stays whole until the cache deletes it. Links are never followed out of `models`.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from trishool_miner.protocol.objects import WeightsFile

from .cache import PARTIAL_SUFFIXES


def _donor_files(models_dir: Path, target: str) -> list[tuple[str, str, Path, int]]:
    """(folder, path inside it, file, size) of every finished regular file in the other `hf-*`
    folders, newest folder first."""
    if not models_dir.is_dir():
        return []
    folders = [
        p
        for p in models_dir.iterdir()
        if p.name.startswith("hf-") and p.name != target and p.is_dir() and not p.is_symlink()
    ]
    folders.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    found: list[tuple[str, str, Path, int]] = []
    for donor in folders:
        for path in donor.rglob("*"):
            if path.is_symlink() or not path.is_file() or path.name.endswith(PARTIAL_SUFFIXES):
                continue
            rel = path.relative_to(donor).as_posix()
            found.append((donor.name, rel, path, path.stat().st_size))
    return found


def find_candidates(
    models_dir: Path, target: str, files: Iterable[WeightsFile]
) -> dict[str, list[tuple[str, Path]]]:
    """For each wanted file, the (folder, file) pairs of the same size: the same path first,
    then any other path. Files with no candidate are left out."""
    donors = _donor_files(models_dir, target)
    by_size: dict[int, list[tuple[str, str, Path]]] = {}
    for folder, rel, path, size in donors:
        by_size.setdefault(size, []).append((folder, rel, path))
    found: dict[str, list[tuple[str, Path]]] = {}
    for f in files:
        same_size = by_size.get(f.size, [])
        same_path = [c for c in same_size if c[1] == f.path]
        other_path = [c for c in same_size if c[1] != f.path]
        ordered = same_path + other_path
        if ordered:
            found[f.path] = [(folder, path) for folder, _rel, path in ordered]
    return found


def donor_bytes(
    candidates: dict[str, list[tuple[str, Path]]], files: Iterable[WeightsFile]
) -> dict[str, int]:
    """{folder: bytes} the first candidate of each file would give."""
    given: dict[str, int] = {}
    for f in files:
        if f.path in candidates:
            folder = candidates[f.path][0][0]
            given[folder] = given.get(folder, 0) + f.size
    return given


def link_into(source: Path, final: Path) -> bool:
    """Hard-link `source` to `final` (through `final.partial`, so a crash leaves only a partial
    the next load checks). False when the disk cannot link (the file is downloaded instead)."""
    final.parent.mkdir(parents=True, exist_ok=True)
    temp = final.with_name(final.name + ".partial")
    temp.unlink(missing_ok=True)
    try:
        os.link(source, temp, follow_symlinks=False)
    except OSError:
        return False
    os.replace(temp, final)
    return True
