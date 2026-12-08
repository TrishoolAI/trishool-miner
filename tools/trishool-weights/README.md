# trishool-weights

The admin push tool for model weights (CONTRACT §10). One static Go binary, standard library only.
It writes wenc v1 exactly as the box reads it (`src/trishool_miner/agent/weights/FORMAT.md`).

```bash
cd tools/trishool-weights && go build -o trishool-weights .
export TRISHOOL_ADMIN_KEY=...            # an admin key with weights.push; never a flag, never printed
export TRISHOOL_PLATFORM_URL=https://... # the platform API
./trishool-weights push --model <id> --from org/repo@<40-hex commit>   # or --from ./a-folder
./trishool-weights fingerprint --from org/repo@<commit> [--upload --model <id>]
./trishool-weights bench --size-mib 1024
```

**push**:
1. Lists the source. It skips `.gitattributes` and `.git/`.
2. Gets a release id and signed upload URLs from the platform.
3. Streams each file through SHA-256 and wenc v1 (one fresh data key per release) into its GCS
   resumable upload, 4 files at a time.
4. Wraps the data key to the platform key store's public key (`trishool-keystore-v1|`).
5. Registers the manifest, Merkle root and wrapped key, then prints `{release_id, merkle_root,
   files, bytes}`.

For Hugging Face LFS files, the bytes read must match the hash Hugging Face publishes.

**Resume:** a stopped push keeps its state in the user config folder
(`trishool-weights/state`, mode 0600), and the next identical command continues. Finished files
are not sent again, and a file in progress continues where storage stopped. The state file holds
the release's data key, because resumed files must use the same key. It is removed after
registration.

**fingerprint:** the manifest and root only. It uses Hugging Face's published LFS hashes (no
download) and hashes the real bytes of everything else.

Optional env: `HF_TOKEN` for a private repo (sent only to Hugging Face), `TRISHOOL_HF_BASE`.

Tests: `make tool-check`. The cross-test `tests/unit/agent/weights/test_go_push_cross.py` has Go
push a release and the box's Python code decrypt it.
