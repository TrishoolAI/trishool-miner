# trishool-verify

Check a Trishool box yourself, in one verdict. Nothing to trust on our side but the code here and
the public services it calls (Intel's PCCS through Phala's verifier, NVIDIA's attestation
service, the image registries, and this repository).

| Line | What it proves | By |
|---|---|---|
| `id-1` | the TDX quote verifies to Intel's root and binds `report_data` | `@phala/aci-verifier` |
| `id-2` | the keyset → digest → statement → `report_data`, recomputed for **our** nonce | `@phala/aci-verifier` |
| `id-3` | the keyset has not expired | `@phala/aci-verifier` |
| `id-4` | the running compose is measured into RTMR3 and is a release you accept | `@phala/aci-verifier` |
| `id-5` | key custody: **not checked** by any tool yet (shown, not counted) | `@phala/aci-verifier` |
| `id-6` | Phala's channel check knows TLS and X25519 only: shown as `N/A` | `@phala/aci-verifier` |
| `id-6.mlkem` | one real sealed chat to the attested ML-KEM-768 key: the box that answered opened it with that key, and its signed receipt binds this request and answer | this tool |
| `gpu.fresh` | with `--gpu fresh`: NVIDIA signed the GPUs' evidence over a nonce derived from ours (NRAS v3, ES384 under NVIDIA's JWKS), and they are the same GPUs (UEIDs) as the boot record measured into RTMR3 | this tool |
| `image:<name>` | each image the measured compose pins (and the engine the keyset names) is what its Dockerfile builds at the commit: see below | this tool |

`VERIFIED` only when every line that ran passed. Exit code 0 = verified, 1 = not, 2 = usage.

## Run it

Node 22.15 or later. For the engine image, also `python3` (it re-applies our vLLM patch).

```bash
cd tools/trishool-verify
npm ci
node bin/trishool-verify.mjs https://api.trishool.ai <model> --key-file ~/trishool-key.txt --gpu fresh \
  --accept-compose <compose hash you accept>
```

- `--key-file`: your API key, read from the file, never printed. One fresh nonce per run.
- `--accept-compose <hash>` (repeat): the releases you accept. Without it, the approved hashes on the
  platform's public list are used and the output says so: that trusts our list.
- `--gpu fresh`: also ask for fresh GPU evidence (rate-limited at 6 a minute per key).
- `--no-images`: skip the image check (it downloads our layers: a few MB to ~20 MB per image).
- `--json <file>` or `--json -`: the whole result as JSON: hashes and ids, never prompt or answer text.
- `--report <saved.json> --nonce <hex>`: check a report you saved earlier, with the nonce you asked it
  for. Everything but `id-6.mlkem` runs (it needs a box serving now); the verdict says so.

Only one image:

```bash
node bin/trishool-verify.mjs image ghcr.io/trishoolai/trishool-engine@sha256:<digest> [--commit <sha>]
```

## The image check

For each image, pinned by digest (every manifest and blob is checked against its digest):

1. **Which commit.** The platform's build record if it has one; else the image's own
   `org.opencontainers.image.revision` label; else a tag that names a commit (`d16-1f822ec`);
   else `--commit`. The output says which. Label and tag are only hints: step 4 is the proof.
2. **Base.** The image's first layers must be the pinned base image's layers, by diff id
   (`vllm/vllm-openai@sha256:626d…` for the engine, `python:3.12-slim@sha256:4a68…` for the agent,
   the engine image for training).
3. **History and config.** Each of our layers lines up with the Dockerfile instruction that made it.
   Environment, user, workdir, entrypoint, cmd, ports and labels are the base's plus what the
   Dockerfile sets, nothing else (the two labels our build adds must name this commit and repo).
4. **Every file in our layers**, one of:
   - **same**: byte-equal (sha256) to the repo file the `COPY` names at that commit;
     our own Python package in the agent's venv against `src/`; the vLLM file our patch changes,
     re-made here: vLLM's file at the revision the pinned base names, with
     `image/patch_hidden_states_cpu.py` from the commit run on it;
   - **explained**, with the reason, for example: a third-party Python file matching its package's
     `RECORD` (versions pinned in `uv.lock`; the wheel is not re-downloaded); a Debian/Ubuntu package
     file matching dpkg's `md5sums` (package name and version are reported; how Ubuntu compiled it
     cannot be checked); Python bytecode whose header names a source of the right size (the
     bytecode itself is not compared); dpkg/apt/debconf records; account files after `useradd`;
     removals the step's `rm` or `pip uninstall` asks for;
   - **differs**, **missing** or **unexplained**: the image fails, and each one is listed.

Run on 20 Dec 2026 against the dev and production images, every file was same or explained.
Two harmless leftovers are reported as notes: an empty `/tmp/uv-*.lock`, and bytecode the engine
build's flag check leaves in `/tmp`.

## What it does not prove

- **Key custody (`id-5`)** is not checked.
- **Third-party binaries** (vLLM's base, Python, Ubuntu packages, wheels) are checked to be the pinned
  upstream ones, not rebuilt from source.
- **Bytecode and package-manager records** are explained by rule, not byte-compared.
- **Images**: a pass means the bytes match the commit's sources and Dockerfile. It does not rebuild
  them; the website's "Rebuild it yourself" page covers that.

## Where the repository files come from

Inside a clone of this repository, the clone (`git`, no network); elsewhere, or with `--github`,
the public repository on GitHub. `--repo <dir>` picks another clone.

## Tests

```bash
npm test
```

Everything outside (registries, NVIDIA, the gateway, GitHub) is faked; the live runs are in the
pull request that added this tool. `@phala/aci-verifier` (Apache-2.0), `@noble/post-quantum` and
`@noble/ciphers` (MIT) are its only dependencies.
