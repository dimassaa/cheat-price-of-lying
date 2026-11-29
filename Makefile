.PHONY: setup test smoke full verify report clean

PY := .venv/bin/python
export MPLBACKEND := Agg

setup:
	test -d .venv || uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e ".[dev]"

test:
	$(PY) -m pytest -q

smoke:
	$(PY) scripts/reproduce.py --smoke --workers 2 --out artifacts/smoke

full:
	$(PY) scripts/reproduce.py --full --workers $${WORKERS:-12} --out artifacts

verify:
	$(PY) scripts/verify.py

report:
	$(PY) scripts/report_only.py

clean:
	rm -rf artifacts/smoke artifacts/raw .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
