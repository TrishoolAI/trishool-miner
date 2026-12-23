"""release.json's `register` object: what the platform needs to admit a new box image in one
approval. It holds the compose hash and the exact app-compose text, every image the compose pins
with the commit, tag and Dockerfile it was built from, the agent + engine pair, the builds it
replaces and, on our own KMS, the dstack OS image hash it boots (from DSTACK_OS_IMAGE). With no
`--sources` file it is filled in: each image ref carries the tag it was pushed as
(`name:tag@sha256:…`, as `docker buildx build --push` prints it; the tag is cut before the
compose), the commit is the miner checkout's (only with no changes), build arguments follow from
the release.
Without any of that, or for a tag-only dev render, `register` is null and `register_missing` says
why. Nothing here is measured: the compose hash does not change."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

SOURCE_REPO = "https://github.com/TrishoolAI/trishool-miner"
HOSTS = ("own", "phala")
DOCKERFILES = {
    "trishool-agent": "image/agent.Dockerfile",
    "trishool-engine": "image/engine.Dockerfile",
    "trishool-training": "image/training.Dockerfile",
}
DIGEST_REF = re.compile(r"^([a-z0-9][a-z0-9./_-]*)@(sha256:[0-9a-f]{64})$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
TAG = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$")
BUILD_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
OS_IMAGE_HASH = re.compile(r"^(0x)?[0-9a-f]{64}$")
# Each dstack OS release's image hash: the hex in its digest.txt (GitHub releases
# mkosi-os-v0.6.6 and mkosi-os-v0.6.7 of Dstack-TEE/dstack). A new OS release adds its line here.
DSTACK_OS_IMAGES = {
    "dstack-0.6.6": "5aa762ee7cddc62174c13e1081d56f7ab2a9aebc513973a1d63b3775fda250ec",
    "dstack-0.6.7": "e6cd2f2dad00b90830f6e4b647d98056e580590adbf70b3449830c6e69de7ca5",
}
TAGGED_REF = re.compile(
    r"^([a-z0-9][a-z0-9./_-]*):([A-Za-z0-9_][A-Za-z0-9._-]{0,127})@(sha256:[0-9a-f]{64})$"
)
IMAGE_VALUES = ("AGENT_IMAGE", "ENGINE_IMAGE", "TRAINING_IMAGE")
# The CPU engine is built on vLLM's CPU image (the Dockerfile's default is the GPU one):
#   docker buildx build -f image/engine.Dockerfile --build-arg VLLM_IMAGE=<this> ...
CPU_ENGINE_BUILD_ARGS = {
    "VLLM_IMAGE": "vllm/vllm-openai-cpu:v0.35.0-x86_64"
    "@sha256:5af55dea0e78377c16e1c54d328e6a39134d62ea6c88374fd6bebe2918977a35",
}
GIT_TIMEOUT_S = 10


def pinned_images(compose: Mapping[str, Any]) -> list[str]:
    """Every service's image reference, in order, each once (what the platform reads back from
    the measured compose)."""
    refs = [service["image"] for service in compose["services"].values() if "image" in service]
    return list(dict.fromkeys(refs))


def _image_source(ref: str, given: Mapping[str, Any], missing: list[str]) -> dict[str, Any] | None:
    found = DIGEST_REF.match(ref)
    if found is None:
        missing.append(f"{ref} is not pinned by digest")
        return None
    name, digest = found.groups()
    short = name.rsplit("/", 1)[-1]
    source = given.get(name) or given.get(short)
    if not isinstance(source, Mapping):
        missing.append(f"no source for {short} in --sources")
        return None
    commit, tag = str(source.get("repo_commit", "")), str(source.get("tag", ""))
    if not COMMIT.match(commit):
        missing.append(f"{short}: repo_commit must be the full 40-hex commit")
        return None
    if not TAG.match(tag):
        missing.append(f"{short}: tag is missing or not a docker tag")
        return None
    return {
        "image": name,
        "digest": digest,
        "tag": tag,
        "repo_url": source.get("repo_url", SOURCE_REPO),
        "repo_commit": commit,
        "dockerfile": source.get("dockerfile", DOCKERFILES.get(short, "")),
        "build_args": dict(source.get("build_args", {})),
    }


def split_image_tags(values: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """(values with each `name:tag@digest` image as `name@digest`, {value key: tag})."""
    untagged, tags = dict(values), {}
    for key in IMAGE_VALUES:
        found = TAGGED_REF.match(str(values.get(key, "")))
        if found:
            name, tag, digest = found.groups()
            untagged[key], tags[key] = f"{name}@{digest}", tag
    return untagged, tags


Run = Callable[..., "subprocess.CompletedProcess[str]"]


def source_commit(root: Path, run: Run = subprocess.run) -> tuple[str | None, str]:
    """(the checkout's commit, "") or (None, why not). A checkout with changes to tracked files
    gives none: the images may not be that commit."""

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )

    try:
        head, status = (
            git("rev-parse", "HEAD"),
            git("status", "--porcelain", "--untracked-files=no"),
        )
    except (OSError, subprocess.SubprocessError) as error:
        return None, f"git could not read the miner checkout's commit ({error})"
    if head.returncode or status.returncode:
        return None, "git could not read the miner checkout's commit (not a git checkout?)"
    if status.stdout.strip():
        return None, "the miner checkout has changes: commit them so the images' source is a commit"
    return head.stdout.strip(), ""


def auto_sources(
    values: Mapping[str, Any],
    tags: Mapping[str, str],
    commit: str | None,
    commit_missing: str,
    host: str,
    gpu: bool,
) -> tuple[dict[str, Any] | None, list[str]]:
    """The `--sources` object, from the tagged refs and the checkout's commit (or why not)."""
    missing = []
    untagged = [key for key in IMAGE_VALUES if key not in tags]
    if untagged:
        missing.append(
            f"no --sources, and {', '.join(untagged)} carry no tag: give each as "
            "name:tag@sha256:… (as the push prints it)"
        )
    if commit is None:
        missing.append(f"no --sources, and no commit for the images: {commit_missing}")
    if missing:
        return None, missing
    build_args = {
        "ENGINE_IMAGE": {} if gpu else dict(CPU_ENGINE_BUILD_ARGS),
        "TRAINING_IMAGE": {"ENGINE_IMAGE": str(values["ENGINE_IMAGE"])},
    }
    images = {
        str(values[key]).split("@")[0].rsplit("/", 1)[-1]: {
            "repo_commit": commit,
            "tag": tags[key],
            "build_args": build_args.get(key, {}),
        }
        for key in IMAGE_VALUES
    }
    return {"host": host, "images": images, "retire": []}, []


def register_object(
    compose: Mapping[str, Any],
    release_id: str,
    agent_ref: str,
    engine_ref: str,
    compose_hash: str,
    app_compose: bytes,
    sources: Mapping[str, Any] | None,
    dstack_os_image: str = "",
) -> tuple[dict[str, Any] | None, list[str]]:
    """(the `register` object or None, the reasons it is None). On our own KMS it names the OS
    image hash DSTACK_OS_IMAGE stands for, so the one approval also admits a new OS."""
    if sources is None:
        return None, ["no --sources file: give each image's repo_commit and tag"]
    missing: list[str] = []
    host = sources.get("host", "own")
    if host not in HOSTS:
        missing.append(f"host must be one of {', '.join(HOSTS)}")
    if not BUILD_NAME.match(release_id):
        missing.append("BOX_RELEASE_ID must be lower-case letters, digits, . _ - (a build name)")
    given = sources.get("images", {})
    images = [_image_source(ref, given, missing) for ref in pinned_images(compose)]
    os_image = _os_image(dstack_os_image, missing) if host == "own" else None
    if missing:
        return None, missing
    register = {
        "host": host,
        "name": release_id,
        "compose_hash": compose_hash,
        "app_compose": app_compose.decode(),
        "images": images,
        "build": {
            "agent_digest": agent_ref.split("@")[1],
            "engine_digest": engine_ref.split("@")[1],
        },
        "retire": list(sources.get("retire", [])),
    }
    if os_image:
        register["os_image"] = os_image
    return register, []


def _os_image(named: str, missing: list[str]) -> str | None:
    """DSTACK_OS_IMAGE as a hash: a known OS release name, or the hash itself."""
    if not named:
        return None
    if named in DSTACK_OS_IMAGES:
        return DSTACK_OS_IMAGES[named]
    if OS_IMAGE_HASH.match(named.lower()):
        return named.lower().removeprefix("0x")
    missing.append(
        f"DSTACK_OS_IMAGE {named!r} is not a known dstack OS release ("
        f"{', '.join(DSTACK_OS_IMAGES)}) or a 64-hex OS image hash (its digest.txt)"
    )
    return None
