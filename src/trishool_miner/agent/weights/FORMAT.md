# wenc v1

One ciphertext object per weight file at `{ciphertext_base_url}/{path}.wenc`.

## Header (64 bytes, big-endian)
`magic b'TWENC1\0\0'` (8) | `version u32 = 1` | `chunk_size u32` (default 67108864) |
`plaintext_size u64` | `file_salt` (16 random bytes) | zero padding to 64. Non-zero padding is rejected.

## Keys
`file_key = HKDF-SHA256(ikm=data_key(32), salt=file_salt, info=b'trishool-wenc-v1|' + release_id + b'|' + path)` -> 32 bytes.

## Chunks
Plaintext is split into `chunk_size` pieces (last shorter; an empty file has exactly one empty chunk).
Wire chunk = AES-256-GCM(`ct || 16-byte tag`), nonce = 8 zero bytes || `index u32`,
AAD = `b'trishool-wenc-v1' | u32(len)|release_id | u32(len)|path | index u32 | is_last u8`.
Chunk i starts at `64 + i*(chunk_size+16)`, so HTTP `Range: bytes=start-end` fetches any chunk.
Chunk count = `max(1, ceil(size/chunk_size))`; AAD binds release, path, position and the end of file.

## Manifest
`Manifest` (protocol/objects.py): `model_release_id`, `files[{path,size,sha256(plaintext),chunks}]`,
`chunk_size`, `ciphertext_base_url`, `engine_settings`.
`manifest_hash = sha256_hex(canonical_json(manifest))`.
`manifest_sig = b64url(Ed25519_control(b'trishool-manifest-v1\n' + canonical_json(manifest)))`, verified first.
Paths: relative, `/`-separated, no empty/`.`/`..` segments, no leading `/`, no backslash; unique.

## Key wrap
Ephemeral X25519 `eph`; `shared = X25519(eph, box_kex_pub)`;
`kek = HKDF-SHA256(shared, salt=eph_pub||box_kex_pub, info=b'trishool-weights-key-v1|' + release_id)`;
`ct = AES-256-GCM(kek, nonce=random 12, aad=release_id)(data_key)`. Wire: `epk`, `nonce`, `ct` (b64url) in the `weights_key` message.

## Client resume
Plaintext goes to `{path}.partial`; sidecar `{path}.partial.json` = `{chunks_done, file_salt(hex), plaintext_size, chunk_size}`
is rewritten atomically after each chunk is written and fsynced. On resume the remote header must match the sidecar,
the partial is truncated to the completed prefix and re-hashed. After the last chunk the plaintext sha256 must equal
the manifest; on mismatch (or GCM failure) the file is deleted and fetched once more, then `weights_hash_mismatch`.
