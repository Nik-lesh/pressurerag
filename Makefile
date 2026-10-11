# Run from the repo root. `make help` lists targets.
PY ?= python3
RUN ?=

.PHONY: help setup test lint format smoke tables

help:
	@awk -F ':.*## ' '/^[a-z]+:.*## / {printf "  %-8s %s\n", $$1, $$2}' Makefile

setup: ## create .venv and install core + dev dependencies (add extras: uv pip install -e ".[llm,retrieval]")
	@if command -v uv >/dev/null 2>&1; then uv venv && uv pip install -e ".[dev]"; \
	else python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"; fi
	@echo "Now run: source .venv/bin/activate"

test: ## unit tests + end-to-end smoke test on toy data
	pytest

lint: ## style and import checks
	ruff check src tests scripts

format: ## auto-format and fix what ruff can
	ruff format src tests scripts && ruff check --fix src tests scripts

smoke: ## full pipeline on toy data with the fake model (no GPU, no API keys)
	$(PY) scripts/run_experiment.py experiment=smoke

tables: ## result tables for a run folder: make tables RUN=results/smoke/<timestamp>
	$(PY) scripts/make_tables.py --run $(RUN)
