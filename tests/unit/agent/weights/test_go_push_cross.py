"""Cross-test for the admin push tool (tools/trishool-weights, Go): Go pushes a release (wenc v1
encryption, manifest, Merkle root, data key wrapped to the key store), then the box's own Python
code unwraps the key, downloads and decrypts every file and recomputes the root. Skipped when
Go is not installed."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey

from trishool_miner.agent.weights import WeightsLoader, merkle_root
from trishool_miner.agent.weights.keywrap import _unwrap
from trishool_miner.protocol import signing

from .conftest import BASE, Server

TOOL = Path(__file__).parents[4] / "tools" / "trishool-weights"
KEYSTORE_INFO = b"trishool-keystore-v1|"

GO = shutil.which("go")

pytestmark = pytest.mark.skipif(GO is None, reason="Go is not installed")


@pytest.fixture(scope="module")
def pushed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("go-push")
    subprocess.run(  # noqa: S603 (our own Go tests, fixed arguments)
        [str(GO), "test", "-count=1", "-run", "^TestCrossOutput$", "./internal/push/"],
        cwd=TOOL,
        env={**os.environ, "TRISHOOL_CROSS_OUT": str(out)},
        check=True,
        capture_output=True,
        timeout=600,
    )
    return out


def release(pushed: Path) -> dict[str, Any]:
    return json.loads((pushed / "release.json").read_text())


def data_key(rel: dict[str, Any]) -> bytes:
    store = X25519PrivateKey.from_private_bytes(signing.from_text(rel["keystore_private_x"]))
    public = store.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    wrapped = rel["registration"]["wrapped_key"]

    def exchange(peer: bytes) -> bytes:
        return store.exchange(X25519PublicKey.from_public_bytes(peer))

    return _unwrap(wrapped, exchange, public, rel["release_id"], KEYSTORE_INFO)


def test_the_go_wrapped_key_opens_with_the_key_store_label(pushed: Path) -> None:
    assert len(data_key(release(pushed))) == 32


async def test_the_box_decrypts_every_file_the_go_tool_pushed(pushed: Path, tmp_path: Path) -> None:
    rel = release(pushed)
    reg = rel["registration"]
    manifest = {
        "model_release_id": rel["release_id"],
        "files": reg["manifest"]["files"],
        "chunk_size": reg["manifest"]["chunk_size"],
        "ciphertext_base_url": BASE,
        "engine_settings": {},
    }
    loader = WeightsLoader(tmp_path / "data", http=Server(pushed / "wenc").client())

    report = await loader.load(manifest, data_key(rel))

    for f in reg["manifest"]["files"]:
        got = (tmp_path / "data" / "models" / rel["release_id"] / f["path"]).read_bytes()
        assert got == (pushed / "plain" / f["path"]).read_bytes()
    assert report.files == {f["path"]: f["sha256"] for f in reg["manifest"]["files"]}


def test_the_go_root_is_the_box_root(pushed: Path) -> None:
    reg = release(pushed)["registration"]

    pairs = [(f["path"], f["sha256"]) for f in reg["manifest"]["files"]]

    assert merkle_root(pairs) == reg["merkle_root"]
