# Thin task runner. Everything here is also a copy-pasteable one-liner.
#
#   make install    # venv + dev dependencies
#   make check      # lint + format check + tests (what CI runs)
#   make run        # local server on :8000 with the fake provider
#   make up         # api + redis in containers

PY ?= python
IMAGE ?= ops-guardrails-llm:local

.DEFAULT_GOAL := help

.PHONY: help install lint format test check run demo docker-build up down logs clean

help:
	@echo "install      create .venv and install dev dependencies"
	@echo "lint         ruff check"
	@echo "format       ruff format + ruff check --fix"
	@echo "test         pytest"
	@echo "check        lint + format check + tests"
	@echo "run          uvicorn on :8000 (fake provider, memory store)"
	@echo "demo         drive a running instance through scripts/demo.py"
	@echo "docker-build build $(IMAGE)"
	@echo "up           docker compose up --build"
	@echo "down         docker compose down -v"
	@echo "logs         follow api logs"
	@echo "clean        remove caches"

install:
	$(PY) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements-dev.txt

lint:
	$(PY) -m ruff check app tests scripts

format:
	$(PY) -m ruff format app tests scripts
	$(PY) -m ruff check --fix app tests scripts

test:
	$(PY) -m pytest -q

check: lint
	$(PY) -m ruff format --check app tests scripts
	$(PY) -m pytest -q

run:
	$(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

demo:
	$(PY) scripts/demo.py

docker-build:
	docker build -t $(IMAGE) .

up:
	docker compose up --build

down:
	docker compose down -v

logs:
	docker compose logs -f api

clean:
	$(PY) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]; [shutil.rmtree(pathlib.Path(p), ignore_errors=True) for p in ('.pytest_cache', '.ruff_cache')]"
