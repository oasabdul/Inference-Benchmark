.DEFAULT_GOAL := help

.PHONY: help install lint format typecheck test test-all demo build validate clean

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Create .venv and install runtime + dev dependencies
	uv venv
	uv pip install -e '.[dev]'

lint: ## Run ruff checks
	uv run ruff check .

format: ## Format Python code
	uv run ruff format .

typecheck: ## Run mypy over src
	uv run mypy src

test: ## Run unit/in-process tests, excluding integration and GPU
	uv run pytest -m "not integration and not gpu" -q

test-all: ## Run the entire suite (may require hardware/services)
	uv run pytest -q

demo: ## Run the offline mock demo
	./examples/demo.sh

validate: ## Validate every profile YAML
	@set -e; for profile in profiles/*.yaml; do \
		uv run inference-benchmark validate --config "$$profile" >/dev/null; \
		echo "validated $$profile"; \
	done

build: ## Build sdist and wheel
	uv build

clean: ## Remove local build, cache, and demo artifacts
	rm -rf .venv dist build .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +
	find . -type d -name '*.egg-info' -prune -exec rm -rf {} +
	rm -rf examples/demo-output demo-output runs