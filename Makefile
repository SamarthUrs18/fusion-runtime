# fusion-runtime Makefile

.PHONY: help install install-dev download-models run run-cpu test lint format clean release-build release-upload

help:
	@echo "fusion-runtime - Low-latency voice AI inference runtime"
	@echo ""
	@echo "Commands:"
	@echo "  install         Install production dependencies"
	@echo "  install-dev     Install with dev dependencies"
	@echo "  download-models Download the development profile's models (frun models pull)"
	@echo "  run             Run with Docker Compose (GPU)"
	@echo "  run-cpu         Run CPU-only with Docker Compose"
	@echo "  test            Run tests"
	@echo "  lint            Run ruff + mypy"
	@echo "  format          Format with ruff"
	@echo "  clean           Clean build artifacts"
	@echo "  release-build   Build both packages into dist/ and check their versions match"
	@echo "  release-upload  Upload fusion-runtime-core, then fusion-runtime, to PyPI"

# The core from this repo first: fusion-runtime pins it at the same version.
install:
	pip install -e ./core -e .

install-dev:
	pip install -e ./core -e ".[dev]"

download-models:
	frun models pull

run:
	cd docker && docker-compose up -d

run-cpu:
	cd docker && docker-compose up fusion-runtime-cpu

run-native:
	frun up

test:
	pytest -v

test-integration:
	pytest tests/ -v -m integration

lint:
	ruff check fusion_runtime/ core/
	mypy fusion_runtime/

format:
	ruff check --fix fusion_runtime/ core/
	ruff format fusion_runtime/ core/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .mypy_cache .ruff_cache dist build *.egg-info core/build core/*.egg-info

# Releasing: two packages, one version. fusion-runtime pins fusion-runtime-core exactly, so the
# core has to be on PyPI first, or `pip install fusion-runtime` fails for everyone in between.
release-build:
	pytest -q tests/test_versions.py
	rm -rf dist core/dist
	uvx --from build pyproject-build core --outdir dist
	uvx --from build pyproject-build . --outdir dist
	uvx twine check dist/*

release-upload:
	uvx twine upload dist/fusion_runtime_core-*
	uvx twine upload dist/fusion_runtime-*

# Development shortcuts
dev: install-dev download-models run-cpu

logs:
	cd docker && docker-compose logs -f fusion-runtime

shell:
	cd docker && docker-compose exec fusion-runtime bash

# Model shortcuts
download-whisper:
	frun models pull --whisper

download-llm:
	frun models pull --llm

download-kokoro:
	frun models pull --kokoro
