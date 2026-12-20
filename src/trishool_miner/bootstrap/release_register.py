"""release.json's `register` object: what the platform needs to admit a new box image in one
approval. It holds the compose hash and the exact app-compose text, every image the compose pins
with the commit, tag and Dockerfile it was built from, the agent + engine pair and the builds it
replaces. Commits come from the `--sources` file (a digest cannot say where it was built from);
without them, or for a tag-only dev render, `register` is null and `register_missing` says why.
Nothing here is measured: the compose hash does not change."""

from __future__ import annotations

import re
from collections.abc import Mapping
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


def register_object(
    compose: Mapping[str, Any],
    release_id: str,
    agent_ref: str,
    engine_ref: str,
    compose_hash: str,
    app_compose: bytes,
    sources: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """(the `register` object or None, the reasons it is None)."""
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
    if missing:
        return None, missing
    return {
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
    }, []
