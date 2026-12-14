"""The one-container box's published `docker run` (TS6): read-only root with memory-only scratch, no
privilege gain, the strict seccomp profile, and every capability dropped except the few the root
supervisor needs to hand the data folders to the agent and start, stop and own its children."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from trishool_miner.bootstrap import hardening

ROOT = Path(__file__).resolve().parents[3]
DOCS = [ROOT / "README.md", ROOT / "image" / "README.md"]
# Docker takes one capability per --cap-add: a comma list is refused ("unknown capability").
SUPERVISOR_CAPS = ["CHOWN", "DAC_OVERRIDE", "FOWNER", "SETUID", "SETGID", "KILL"]


def run_command(doc: Path) -> str:
    text = doc.read_text()
    match = re.search(r"docker run -d --name trishool-box.*?(?<!\\)\n", text, re.DOTALL)
    assert match, f"no box docker run in {doc}"
    return match.group(0)


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d.parent.name)
@pytest.mark.parametrize(
    "flag",
    [
        "--read-only",
        "--tmpfs /tmp",
        "--tmpfs /root",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        f"--security-opt seccomp={hardening.SECCOMP_HOST_PATH}",
    ],
)
def test_the_box_run_command_is_hardened(doc: Path, flag: str) -> None:
    assert flag in run_command(doc)


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d.parent.name)
def test_the_docs_say_how_to_install_the_profile_from_the_image(doc: Path) -> None:
    text = doc.read_text()

    assert "--entrypoint cat" in text
    assert hardening.SECCOMP_HOST_PATH in text.split("docker run -d --name trishool-box")[0]


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d.parent.name)
def test_the_box_keeps_exactly_the_supervisor_capabilities(doc: Path) -> None:
    command = run_command(doc)

    assert re.findall(r"--cap-add (\S+)", command) == SUPERVISOR_CAPS
