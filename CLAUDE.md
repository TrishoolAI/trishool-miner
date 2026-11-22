# trishool-miner

Trishool miner for Bittensor subnet 23: the code that runs inside the sealed VM on a
miner's server (bootstrap, worker agent, engine config), the public wire protocol, and
the miner's own CLI. Python 3.12 + uv.

This repo is public. Keep private details (internal architecture, infrastructure,
internal IDs) out of code, comments, docs and commit messages.

## Commands

```bash
uv sync                 # install from the lock
make hooks              # install pre-commit hooks (once per clone)
make test               # unit + requirement tests
make test-integration   # integration tests (docker compose)
make check              # lock + ruff + format + tests: run before saying "done"
make fmt                # auto-format and auto-fix
```

## Standards

Test first (red, green, refactor). Follow both files below, especially the rules
for AI agents: no new dependency without the human's yes, right-sized changes,
no fluff, never bypass hooks, commit only when asked.

@docs/CODING_STANDARDS.md
@docs/MINER_STANDARDS.md
