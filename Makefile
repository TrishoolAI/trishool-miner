.PHONY: hooks fmt check test test-integration

hooks: ## install git hooks (once per clone)
	uv run pre-commit install

fmt: ## auto-format and auto-fix
	uv run ruff format .
	uv run ruff check --fix .

check: ## everything CI runs
	uv lock --check
	uv run ruff check .
	uv run ruff format --check .
	uv run pytest -q

test:
	uv run pytest -q

test-integration: ## needs docker compose services
	uv run pytest -q -m integration
