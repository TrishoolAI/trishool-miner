# Trishool coding standards

Version 4 · 25 Nov 2026

These are the general rules for every Trishool repository, public or private.
Each repository also has its own short file with rules specific to that codebase
(`docs/<REPO>_STANDARDS.md`). Every human and every AI agent (Claude Code or
others) follows both; each repo's `CLAUDE.md` loads them automatically.

The same copy of this file sits in every repo. Change it in one place, then copy
it to the others in the same week. Keep this file free of anything private
(internal architecture, private repo layouts, infrastructure): public repos carry it.

---

## 1. What "good" means here

Code is read far more often than it is written, mostly by people (and agents)
who did not write it. Write for them.

- **Clear beats clever.** Write what a new teammate understands on first read.
  Short is good when it stays clear. Don't compress with tricks (nested
  comprehensions, one-letter names, chained conditionals) just to save lines,
  and don't pad simple code to look thorough either.
- **One job per function, one topic per module.** If a name needs "and", split it.
- **Delete, don't disable.** No commented-out code, no dead flags, no unused
  helpers "for later". Git remembers.
- **No speculative abstraction.** Add a base class, plugin system or setting
  when the second real use arrives, not before.
- **No fluff.** No banner comments, no comments that restate the code, no
  docstrings that repeat the function name, no `print`, no `try/except: pass`,
  no `TODO` without an issue link.
- **Comments explain why, not what.** Good: `# NVIDIA nonce must be 32 bytes or
  the verifier rejects it silently`. Bad: `# increment i`.
- **Fail closed.** On anything security-sensitive (attestation, keys, signatures,
  scoring), any doubt means refuse, never "allow and log".
- **Names are full words.** `attestation_report`, not `att_rep`. Booleans read as
  questions: `is_active`, `has_quota`.
- **Every file starts with a header** saying, in plain words, what the file is for
  and anything a reader must know before changing it (a rule it enforces, what it
  must never do). One to five lines. A folder's `__init__.py` header is a map of the
  files in it. A test fails if any source file has no header.

  ```python
  """Staff sessions in Redis. Tokens are stored only as hashes; every key expires."""
  ```

## 1a. Errors and exceptions

- **Raise our own error types** with a stable `code` (e.g. `staff_not_found`);
  the app turns them into responses in one place. Every error answer has one
  JSON shape: `{"error": {"code", "message"}}`.
- **Catch only where you can do something useful**, in exactly three places:
  1. at the edge of an outside library or service, to turn its errors into
     ours (`httpx.HTTPError` → `provider_unavailable`), with `raise … from error`;
  2. at a loop over independent items (one job, one scheduled change), so one
     failure doesn't stop the rest: log it with `logger.exception` and record it;
  3. the app's single catch-all, which logs the traceback and answers
     `500 internal_error` without the error's text.
- **Never** `except Exception` anywhere else, never `except: pass`, never a
  bare `except`. Never return `None` to hide a failure. Unexpected errors go up.
- **Every outside call has a timeout** and a named failure the caller can show.
- **Security checks fail closed**: an error while checking means "refused".

## 1b. Fast and functional from the first commit

Speed is designed in, never cleaned up later. A slow first version is a bug, not a
starting point. Every change is built and reviewed with these questions answered:

- **How many round trips?** Every database query, cache call and outside request costs
  a network trip. A screen or API call uses a small, fixed number of them, whatever the
  amount of data: never one query per row, never calls one after another that could run
  together, never the same data fetched twice for one page.
- **How does it grow?** Picture the table at a million rows. Every lookup, join and sort
  is served by an index; lists are paged; nothing loads "everything".
- **What does it send?** Only the fields the caller shows. No large payloads, no
  unused libraries in a page's first load.
- **Budgets are tests.** Each repo states its speed budgets (queries per API call, page
  load times) and a test or CI check fails when one is broken. A new route or page adds
  its budget in the same change.
- **Measure, don't guess.** Before and after any speed change, measure and put the
  numbers in the pull request.
- **Fast never beats correct or safe.** Caching never serves one person's data to
  another, and never skips a permission or security check.

## 2. Test-driven development

We write the test first. Tests are the executable form of our requirements.

**The loop, for every behaviour:**

1. **Red:** write a test that states the requirement and fails.
2. **Green:** write the simplest code that makes it pass.
3. **Refactor:** clean the code and the test while everything stays green.

**Three kinds of test, three folders:**

| Kind | Folder | Checks | Rules |
|---|---|---|---|
| Unit | `tests/unit/` | one function or class | no network, no Docker, no disk; runs in milliseconds |
| Integration | `tests/integration/` | our code with real dependencies (database, cache, HTTP, chain test network) | marked `@pytest.mark.integration`; started with `docker compose`; run in CI |
| Requirement | `tests/requirements/` | a written requirement, end to end, from the outside | one file per requirement area; each test names its requirement ID in its docstring, e.g. `"""REQ-SCORE-004: a capped server's excess goes to the other classes."""` |

**Writing clean tests:**

- **Name = behaviour:** `test_refuses_attestation_from_debug_vm`, not `test_attest_2`.
- **Arrange, act, assert**, separated by a blank line; one behaviour per test.
- **No logic in tests** (no loops or ifs deciding what to assert); use
  `pytest.mark.parametrize` for tables of cases.
- **Deterministic:** no sleeps, no real clocks or randomness; inject them.
- **Fakes over mocks at boundaries.** Fake the outside service, not our own code.
- **Fixtures for shared setup**, in `conftest.py` next to the tests that use them.
- **Test the "no" cases first** for anything security-sensitive: stale challenge,
  wrong hash, replayed nonce, bad signature, wrong hardware.
- **Golden tests for maths:** fixed inputs, exact expected integer outputs.

**Rules:**

- Every requirement has at least one requirement test before its code is merged.
- Every bug fix starts with a test that reproduces the bug.
- No coverage percentage target; instead, every refusal branch on a
  security-sensitive path has a test.
- Exploratory spikes (e.g. first time on new hardware) may skip TDD on a
  `spike/` branch. The code is rewritten test-first before it merges.

## 3. Languages and tools

| Area | Language | Key tools |
|---|---|---|
| Services and libraries | Python 3.12 | uv, Ruff, pytest; FastAPI for HTTP services |
| Web front end | TypeScript (strict) | Next.js on Cloudflare Workers, pnpm |

Another language only when a measurement proves Python can't keep up. Using
libraries written in Rust or C (tokenizers, crypto, attestation verifiers) is fine.

### Python tooling

- **uv only.** `uv sync`, `uv add`, `uv run`. No `pip install`, no hand-written
  `requirements.txt` (container images use one exported with hashes:
  `uv export --frozen --no-dev --hashes > requirements.lock.txt`).
- **`pyproject.toml` is the single config file**: dependencies, Ruff, pytest.
- **`uv.lock` is committed.** CI runs `uv sync --frozen`.
- **Python version** pinned in `.python-version` and `requires-python`.
- **Ruff** for lint and format, line length 100. Nothing else (no black,
  isort, flake8).
- **Type hints** on every function signature. No type-checker gate in CI; run
  `uv run --with pyright pyright` locally if you want one.
- **`src/` layout**, hatchling build backend.

### Dependencies

- **Ask before adding one.** Every dependency is code we trust with keys and
  data. Say why in the pull request.
- **Bound every dependency from above** at the next major version, e.g.
  `httpx>=0.28,<1`. Software that auto-updates must not be broken by one
  upstream release.
- **Raise bounds on purpose**, after tests pass on staging.
- **Heavy or optional parts go in extras** (`[chain]`, `[gpu]`) so the default
  install stays light.
- **Never copy code** from other projects without its licence and a note.
- **Libraries must be open source and free to use commercially and to modify.**
  Allowed: MIT, BSD, Apache-2.0, ISC, PSF, MPL-2.0, and LGPL when used
  unchanged (e.g. psycopg). Not allowed in code we import: GPL, AGPL, and
  "source-available" licences (SSPL, BSL, RSAL, Elastic, Commons Clause).
  Check the licence before asking for a yes, and say it in the pull request.
- **Every service we run must be self-hostable.** We may use a managed version
  (Cloud SQL, Memorystore), but only of software we could run ourselves
  (Postgres, Redis), and our code talks to it through the standard protocol,
  never a vendor-only API. Approved outside services, which we don't self-host:
  Stripe, Google (sign-in), Clerk, the Bittensor chain, GPU providers, Discord,
  Telegram, Google Secret Manager and Cloud KMS. Each sits behind one module so
  it can be swapped. Any other outside service needs a human yes first.

### Web front end

- **TypeScript `strict: true`**; no `any` without a comment saying why.
- **pnpm**, lockfile committed; ESLint and Prettier with their defaults.
- **No secrets in client code.** Anything prefixed `NEXT_PUBLIC_` is public.
- **Server components by default**; client components only for interaction.
- **Keep Node-only APIs out of edge code** (Cloudflare Workers).

## 4. Layout principle

**One folder per feature, the same files inside every folder.** A new feature
is a new folder plus one line that registers it; nothing else moves. Each repo's
own standards file shows its exact layout. Folders are created when their first
real code lands, not before.

## 5. Data and money

- **Money, credits, token counts, scores and weights are integers**
  (micro-units or fixed-point). Never floats.
- **Timestamps in UTC.**
- **No prompt or completion text is ever stored or logged**, anywhere, by anyone:
  no tables, logs, metrics, traces or error reports. Only counts and metadata.

## 6. Security

- **Secrets come from environment variables or a secret manager.** `.env` is
  git-ignored; only `.env.example` with fake values is committed.
- **Pre-commit secret scanning is mandatory** (gitleaks, plus our own rules for
  Trishool keys and Bittensor wallet files). Never commit with `--no-verify`.
  If a secret is ever pushed, treat it as leaked: rotate it first, then clean history.
- **Trishool keys carry a prefix** (`trsk_` customer, `trsa_` staff, `trmk_` Miner Key) so scanners catch them; each prefix has a gitleaks rule.
- **Never log** prompts, completions, API keys, tokens, wallet files, mnemonics,
  private keys or full request bodies.
- **Crypto only through vetted libraries** (`cryptography`, `pynacl`, the
  Bittensor wallet, vendor attestation SDKs). Never write our own primitives.
  Compare secrets with `hmac.compare_digest`.
- **Security-sensitive changes need two reviewers, one of them human.**
- **Wallets and keys never live inside a repo folder.** `.gitignore` blocks
  `*.pem`, `*.key`, `wallets/`, `.bittensor/`.

## 7. Git and pull requests

- `main` is protected. Branches are named `<type>/<short-topic>`
  (e.g. `feat/receipt-signing`).
- **Commit messages**: Conventional Commits (`feat:`, `fix:`, `refactor:`,
  `test:`, `docs:`, `chore:`), subject under 72 characters, imperative mood.
- **Right-sized pull requests.** One coherent change that makes sense on its own:
  a feature slice with its tests, or a fix with its test. Not a week of work in
  one PR, and not one idea split into ten PRs that can't be reviewed alone.
  Rough guide: reviewable in one sitting, about 400 changed lines or fewer
  excluding tests and lock files.
- **Refactors go in their own PR**, not mixed into a feature.
- **Squash-merge.** CI must pass: lock check, Ruff, tests, secret scan.
- **CI is lean: Actions minutes are a budget** (GitHub bills each job rounded up to the
  whole minute). Cache tool installs (uv, pre-commit) keyed on their config; cancel a
  run when a newer push to the same branch or PR replaces it; build images only when
  code lands on `dev`/`main`; set `timeout-minutes`; pin actions by commit. A run that
  checks nothing (like a staged-only secret hook in CI) is worse than none: scan the
  commits themselves. Target: one Python repo's CI under 1 minute.
- No force-push to `main`. Nobody merges their own security-sensitive PR.
- **Delete the branch the moment its PR merges** (`gh pr merge --squash --delete-branch`),
  on GitHub and locally. Only `main` and `dev` live on. Before deleting any other branch,
  check its work is merged or pushed: a branch that exists only on one laptop is not stale.

## 8. Logging and metrics

- Structured (JSON) logs with a request ID. `debug` for developers, `info` for
  state changes, `warning` for recoverable problems, `error` for things a human
  must look at.
- Log facts, not stories: `attestation.refused reason=debug_td`.
- Every long-running service exposes Prometheus metrics: counts, latency, errors.

## 9. Rules for AI coding agents (Claude Code and others)

On top of everything above:

1. **Read `CLAUDE.md`, this file and the repo's own standards file first.**
2. **Test first.** Write or update the failing test, then the code (§2).
2a. **Design for speed first** (§1b): before writing a query, route or page, decide its
   round trips and indexes, and add its speed budget test with it.
3. **Follow the layout.** New feature = new folder with the standard files. No
   new top-level folders.
4. **No new dependency without the human's explicit yes.**
5. **Right-sized changes**: complete for the task, nothing unrelated. No renames
   or reformatting of code you weren't asked to touch.
6. **Run `make check` before saying a task is done**, and report failures as they are.
7. **No fluff**: no comments on obvious code, no docstring on every function,
   no defensive code for impossible cases, no logging "for visibility".
8. **Never** read, print or write real secrets, wallets or `.env` files; never
   bypass hooks; never weaken a security check to make a test pass.
9. **Ask when unsure** about security, money, or anything that changes what a
   miner, validator or customer sees.
10. **Commit only when asked**, with a Conventional Commit message.

## 10. Everyday commands

```bash
uv sync                      # install everything from the lock
make hooks                   # install pre-commit hooks (once per clone)
make test                    # unit + requirement tests (fast)
make test-integration        # integration tests (needs docker compose)
make check                   # lock + lint + format + fast tests: what CI runs
make fmt                     # auto-format and auto-fix
uv add "<pkg>>=x,<y"         # add an approved dependency with an upper bound
```
