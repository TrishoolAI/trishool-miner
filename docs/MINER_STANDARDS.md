# trishool-miner standards

Rules specific to this repo, on top of `docs/CODING_STANDARDS.md`.

## What runs where

Most of this code runs **inside a sealed virtual machine** (Intel TDX with
confidential GPUs) on a miner's server. Its exact build is **measured**: the
hardware proves which code is running, and the network only trusts a box whose
measurement is on the approved list. The `cli/` package is different: it runs
on the miner's own machine and is untrusted by design.

## Layout

```
trishool-miner/
├── src/trishool_miner/
│   ├── protocol/      # wire messages, receipt format, signing (public library, versioned by tag)
│   ├── bootstrap/     # runs first in the VM: attest → receive weight key → fetch and check weights → start
│   ├── agent/         # dial-out tunnel, load reports, request relay, receipts, challenges
│   ├── engine/        # sglang launch config and proof hooks
│   └── cli/           # on the miner's machine: register, launch a box, status
├── image/             # Dockerfiles and compose for the measured image
└── tests/{unit,integration,requirements}/
```

## Rules

- **Reproducible builds.** Base images pinned by digest (`@sha256:…`); Python
  dependencies installed from the hashed lock export; no `latest` tags; no
  unpinned network fetches at build time. The same commit must always produce
  the same measurement.
- **Minimal surface.** No debug endpoints, no shell, no SSH for miners, no
  packages "just in case".
- **Fail closed at boot.** If attestation, key release or any weight-file hash
  check fails, the VM stops. It never falls back to an unverified mode.
- **Never log or persist prompts or completions**, including on errors.
- **`cli/` never holds weight keys and never sees prompts.**
- **`protocol/` is a public contract.** Breaking changes need a new major tag
  and a note in the changelog; consumers pin by tag.
- **Any change inside the VM changes the measurement.** It ships only through
  a tagged release, never as a hot patch.
- **Requirement tests** cover every refusal at boot: wrong measurement, stale
  challenge, debug VM, wrong GPU mode, bad weight hash, revoked key.
