# seccomp — the strict profile for non-TEE box containers

- `docker-default.json`: Docker's default seccomp profile, copied from
  github.com/moby/profiles (`seccomp/default.json`, commit
  `a0fa70805f742f7da15b367770d802ea2a86c68b`), Apache-2.0 (only a final newline added).
- `trishool-strict.json`: **generated** from it by `make compose-template`
  (`src/trishool_miner/bootstrap/hardening.py`; a test keeps it in sync). Changes: no call is
  allowed because a capability is held, and `ptrace`, `process_vm_readv`, `process_vm_writev`,
  `name_to_handle_at` are refused.

The box image carries the profile at `/etc/trishool/trishool-strict.json`; the miner copies it to
the same host path once (README "Run a box"). The sealed (TEE) compose does not use it.
