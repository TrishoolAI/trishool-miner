"""Publish-side tool: python -m trishool_miner.agent.weights.cli encrypt ... (dev/test)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from trishool_miner.protocol.signing import private_key_from_bytes

from .format import DEFAULT_CHUNK_SIZE, encrypt_file
from .manifest import sign_manifest


def _load_control_key(path: Path) -> object:
    raw = path.read_bytes()
    if len(raw) != 32:
        raw = bytes.fromhex(raw.decode().strip())
    return private_key_from_bytes(raw)


def encrypt_dir(
    src: Path,
    out: Path,
    release_id: str,
    base_url: str,
    chunk_size: int,
    data_key: bytes,
    control_key: Path | None,
) -> dict[str, object]:
    files = []
    for p in sorted(x for x in src.rglob("*") if x.is_file()):
        rel = p.relative_to(src).as_posix()
        files.append(encrypt_file(p, out / f"{rel}.wenc", data_key, release_id, rel, chunk_size))
    manifest: dict[str, object] = {
        "model_release_id": release_id,
        "files": files,
        "chunk_size": chunk_size,
        "ciphertext_base_url": base_url,
        "engine_settings": {},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    if control_key is not None:
        sig = sign_manifest(manifest, _load_control_key(control_key))  # type: ignore[arg-type]
        (out / "manifest.sig").write_text(sig)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="trishool_miner.agent.weights.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    enc = sub.add_parser("encrypt")
    enc.add_argument("--src", type=Path, required=True)
    enc.add_argument("--out", type=Path, required=True)
    enc.add_argument("--release-id", required=True)
    enc.add_argument("--base-url", required=True)
    enc.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    enc.add_argument("--control-key", type=Path, help="Ed25519 private key (32 raw bytes or hex)")
    enc.add_argument("--key-file", type=Path, help="write the data key (hex, mode 0600) here")
    enc.add_argument("--print-key", action="store_true", help="print data key hex (dev/test only)")
    a = ap.parse_args(argv)
    data_key = os.urandom(32)
    a.out.mkdir(parents=True, exist_ok=True)
    encrypt_dir(a.src, a.out, a.release_id, a.base_url, a.chunk_size, data_key, a.control_key)
    if a.key_file:
        fd = os.open(a.key_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(data_key.hex())
    if a.print_key:
        sys.stdout.write(data_key.hex() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
