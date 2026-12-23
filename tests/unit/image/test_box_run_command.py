"""The one-container box's published `docker run` (TS6): read-only root with memory-only scratch, no
privilege gain, the strict seccomp profile, and every capability dropped except the few the root
supervisor needs to hand the data folders to the agent and start, stop and own its children."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from trishool_miner.bootstrap import hardening

ROOT = Path(__file__).resolve().parents[3]
# The short root README (#180) no longer carries the box command; image/README.md publishes it.
DOCS = [ROOT / "image" / "README.md"]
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
        # Docker 29 brings a tmpfs with no options back as root 755 after a container restart,
        # and the agent (uid 10001) could no longer write /tmp: each one names its mode.
        "--tmpfs /tmp:mode=1777 ",
        "--tmpfs /root:mode=0700 ",
        "--tmpfs /run/trishool:mode=0700 ",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--security-opt seccomp=/dev/stdin",
    ],
)
def test_the_box_run_command_is_hardened(doc: Path, flag: str) -> None:
    assert flag in run_command(doc)


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d.parent.name)
def test_the_profile_is_piped_from_the_image_in_the_same_command(doc: Path) -> None:
    """One key, one command: no host file to install (checked from an empty /etc, also under
    sudo). The docker CLI reads the profile from its stdin, fed by the box image itself."""
    text = doc.read_text()
    pipeline = (
        r"docker run --rm --entrypoint cat .+? "
        + re.escape(hardening.SECCOMP_IMAGE_PATH)
        + r" \\\n\s*\| docker run -d --name trishool-box"
    )

    assert re.search(pipeline, text)
    assert not re.search(r"(^|\s)>\s*/etc/trishool|mkdir -p .*/etc/trishool", text)


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d.parent.name)
def test_the_box_keeps_exactly_the_supervisor_capabilities(doc: Path) -> None:
    command = run_command(doc)

    assert re.findall(r"--cap-add (\S+)", command) == SUPERVISOR_CAPS


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d.parent.name)
def test_every_box_tmpfs_names_its_mode(doc: Path) -> None:
    mounts = re.findall(r"--tmpfs (\S+)", run_command(doc))

    assert mounts
    assert all(":mode=" in mount for mount in mounts)


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d.parent.name)
def test_a_clean_host_needs_no_folder_made_first(doc: Path) -> None:
    """docker run makes a missing bind folder, and the box's root starter hands /data and
    /data/models to the agent (one_box.prepare_data): one key, one command."""
    assert "mkdir -p /data/trishool" not in doc.read_text()
