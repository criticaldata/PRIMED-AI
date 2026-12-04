install:
	pip install -e ".[dev]"

install-uv:
	uv pip install -e ".[dev]"

lint:
	pre-commit run --all-files

test:
	pytest tests/

smoke-ecg-fm:
	python scripts/smoke_test_ecg_fm.py --skip-download

reproduce-echo-hubert-local:
	python scripts/reproduce_echo_hubert_local.py

# E14b (#111): retrain + re-evaluate on the corrected 1,184-row manifest, re-export
# docs/results/, then verify SHA256SUMS and per-file manifest provenance.
results-bundle:
	python scripts/regenerate_result_bundle.py --manifest data/processed/echo_hubert_manifest.parquet
