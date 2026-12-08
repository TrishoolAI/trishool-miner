.PHONY: hooks fmt check test test-integration compose-template compose-hash images tool-check

hooks: ## install git hooks (once per clone)
	uv run pre-commit install

fmt: ## auto-format and auto-fix
	uv run ruff format .
	uv run ruff check --fix .

check: ## everything CI runs (the Go push tool too, when Go is installed)
	uv lock --check
	uv run ruff check .
	uv run ruff format --check .
	uv run pytest -q
	@if command -v go >/dev/null; then $(MAKE) --no-print-directory tool-check; \
	else echo "go not installed: skipped tools/trishool-weights"; fi

tool-check: ## the admin push tool (Go): format, vet, guardrails G1/G2, tests with the race detector
	cd tools/trishool-weights && test -z "$$(gofmt -l .)" && go vet ./... && go test -count=1 . \
		&& go test -race -count=1 ./internal/...

test:
	uv run pytest -q

test-integration: ## needs docker compose services
	uv run pytest -q -m integration

compose-template: ## regenerate the compose templates under image/compose
	uv run python -m trishool_miner.bootstrap.release template --dir image/compose

# make compose-hash VALUES=image/values.dev.json OUT=image/out ALLOW_TAGS=--allow-tags
VALUES ?= image/values.dev.json
OUT ?= image/out
compose-hash: ## render the release compose + app-compose.json and print its hash
	uv run python -m trishool_miner.bootstrap.release render --values $(VALUES) --out $(OUT) $(ALLOW_TAGS)
	@cat $(OUT)/compose-hash.txt

images: ## local builds of the agent and engine images
	docker buildx build --platform linux/amd64 -f image/agent.Dockerfile -t trishool-agent:dev --load .
	docker buildx build --platform linux/amd64 -f image/engine.Dockerfile -t trishool-engine:dev --load .
