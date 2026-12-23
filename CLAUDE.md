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

## Settled decisions: do not reverse or narrow

- **A sealed box streams its whole engine log to the platform, always: start-up and serving.**
  - vLLM runs with request logging off (`--no-enable-log-requests`, `--disable-uvicorn-access-log`, INFO level; locked by `tests/unit/agent/engine/test_engine_cmd.py`), so its log holds no prompts or answers.
  - Guard it: line and rate caps, drop lines a vLLM source audit shows can carry request text, and a canary test (a unique prompt must never appear in shipped logs).
  - Never discard engine output, and never cut it to a start-up tail or a "before the first request" window.
  - Why: a sealed box whose host hides container logs cannot be diagnosed if the supervisor discards vLLM's output.
