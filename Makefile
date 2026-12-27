# Makefile: one command per job (constitution rule 16). Run `make help`.
PY ?= python

help:            ## show this help
	@grep -E '^[a-z-]+:.*##' Makefile | sed 's/:.*##/ -> /'

install:         ## install app + dev tools (uv if present, else pip)
	@command -v uv >/dev/null && uv pip install -e ".[dev,anthropic]" || $(PY) -m pip install -e ".[dev,anthropic]"
	pre-commit install

dev:             ## run the web UI on http://localhost:8000
	PYTHONPATH=src $(PY) -m uvicorn tripmate.web.app:app --reload --port 8000

demo:            ## run the Goa example in the terminal (works offline)
	PYTHONPATH=src $(PY) -m tripmate.cli "3 days in Goa from Pune, 9-11 Jan, under Rs 40000, beach hotel"

test:            ## unit + graph tests (offline, no keys needed)
	PYTHONPATH=src:. $(PY) -m pytest -q

eval:            ## offline eval suite + regression gate
	PYTHONPATH=src:. TRIPMATE_FORCE_MODEL=fake $(PY) -m evals.runner

eval-live:       ## same evals against your real models (uses free-tier quota!)
	PYTHONPATH=src:. $(PY) -m evals.runner --k 3 --record evals/fixtures/live.jsonl

eval-baseline:   ## accept current eval results as the new baseline
	PYTHONPATH=src:. TRIPMATE_FORCE_MODEL=fake $(PY) -m evals.runner --update-baseline

models-check:    ## show which models the router can use with your current .env
	PYTHONPATH=src $(PY) -m tripmate.harness.router

lint:            ## ruff lint
	ruff check src evals tests

typecheck:       ## optional: mypy (LangGraph's generic overloads make it noisy)
	mypy src

secrets-scan:    ## scan the full git history for leaked secrets
	gitleaks detect --source . --redact -v
