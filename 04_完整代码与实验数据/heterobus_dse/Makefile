.PHONY: check reproduce claims

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
MYPY := .venv/bin/mypy
HETEROBUS := .venv/bin/heterobus

check:
	ctest --test-dir build --output-on-failure
	ctest --test-dir build_release --output-on-failure
	$(RUFF) check python/ tests/ tools/ scripts/
	$(MYPY) --strict python/heterobus/
	$(PYTEST) tests/ -v --tb=short
	$(PYTHON) tools/forbid_fabrication.py
	$(HETEROBUS) doctor

reproduce:
	$(HETEROBUS) reproduce --out-dir results --budget 40 --seeds 11 22 33 44 55 66 77 88 99 101
	$(PYTHON) scripts/generate_paired_waveforms.py
	$(PYTHON) scripts/run_dual_workload_dse.py --workload all --budget 40 --seeds 11 22 33 44 55 66 77 88 99 101
	$(PYTHON) scripts/run_nl2template_benchmark.py
	$(PYTHON) -c "from pathlib import Path; from heterobus.viz.dashboard_builder import build_audit_dashboard; build_audit_dashboard(Path('results'), Path('results/dashboard.html'), embed_base64=False)"

claims:
	$(PYTHON) tools/forbid_fabrication.py
	$(PYTHON) tools/check_claims.py
