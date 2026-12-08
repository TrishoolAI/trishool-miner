# Weights manifest and Merkle root, version 1

Shared by the platform and the box (research/hf-weights/CONTRACT.md §1). The box copies this
file and `weights_manifest_v1.json` byte for byte. A change is a new version, never an edit.

## Manifest

A JSON list, one entry per file at the pinned commit:

```json
[{"path": "config.json", "size": 22, "sha256": "<64 lowercase hex>"}]
```

- Exactly the fields `path`, `size`, `sha256`. `size` is a whole number of bytes ≥ 0;
  `sha256` is the SHA-256 of the file's bytes, 64 lowercase hex characters.
- Sorted by the path's UTF-8 bytes, each path once.
- Paths are relative and `/`-separated, with no empty, `.` or `..` part, no backslash or NUL.
- **Excluded:** `.gitattributes` only. Every other file at the commit is listed, `README.md`
  and other `*.md` files included (decided 8 Dec 2026: the box downloads and checks
  everything the commit holds, so nothing unchecked lands on its disk).
- An empty manifest is invalid.

## Merkle root

```
leaf_i = SHA-256( b"trishool-weights-v1\x00" || path (UTF-8) || b"\x00" || sha256 (32 raw bytes) )
node   = SHA-256( left || right )
```

Leaves are in manifest order. Each level pairs nodes left to right; an odd node at the end of
a level is promoted to the next level as it is (never duplicated). One file: the root is its
leaf. `merkle_root` is the root as 64 lowercase hex characters.

## Vectors (`weights_manifest_v1.json`)

- `cases`: the files (path and UTF-8 content), the manifest made from them, each leaf, and the
  root: 1, 2, 3 (odd node promoted) and 7 files, and unicode + nested paths (sorted by bytes:
  `Z.json` before `a/b/c.txt` before `modèle/…`).
- `tamper`: a manifest and its root, and the same manifest with one file's `sha256` changed,
  whose root differs.
- `invalid`: manifests each side refuses (`manifest_invalid`).
- `weights_manifest_v1.py` writes the JSON, without either side's own code.
