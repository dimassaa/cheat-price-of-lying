.PHONY: setup test smoke gate full verify report clean

PY := .venv/bin/python
export MPLBACKEND := Agg

setup:
	test -d .venv || uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e ".[dev]"

test:
	$(PY) -m pytest -q

smoke:
	$(PY) scripts/reproduce.py --smoke --workers 2 --out artifacts/smoke; status=$$?; \
	mkdir -p reports; \
	cp artifacts/smoke/reports/index.html artifacts/smoke/reports/explorer.html artifacts/smoke/reports/explorer_fallback.png reports/; \
	exit $$status

full:
	$(PY) scripts/reproduce.py --full --workers $${WORKERS:-12} --out artifacts

gate:
	$(PY) scripts/gate.py --workers 2 --out artifacts

verify:
	$(PY) scripts/verify.py

report:
	$(PY) scripts/report_only.py

clean:
	rm -rf artifacts/smoke artifacts/raw .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
