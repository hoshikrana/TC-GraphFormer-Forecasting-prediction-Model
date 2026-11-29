.PHONY: help install install-dev test lint format pipeline pretrain train eval reproduce-val reproduce-report download-data clean

PYTHON ?= python

help:
	@echo "TC-GraphFormer Build and Execution Targets:"
	@echo "  make install           Install production dependencies"
	@echo "  make install-dev       Install development and testing dependencies"
	@echo "  make download-data     Verify NOAA TC-PRIMED dataset presence or show download guide"
	@echo "  make test              Run complete unit and integration test suite"
	@echo "  make lint              Run flake8 and code checks"
	@echo "  make pipeline          Run tcprimed_pipeline data processing on pilot dataset"
	@echo "  make pretrain          Run self-supervised Masked Feature Modeling pretraining"
	@echo "  make train             Run multi-task training on TC-GraphFormer"
	@echo "  make eval              Evaluate models and baselines on validation set"
	@echo "  make reproduce-val     Run canonical validation evaluation and generate comparison tables"
	@echo "  make reproduce-report  Re-generate all final report figures and robustness tables"
	@echo "  make clean             Remove build, cache, and temporary files"

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e .

download-data:
	@echo "Checking TC-PRIMED dataset presence..."
	@$(PYTHON) -c "import os; data_dir='data/tcprimed'; print('Dataset found at', data_dir) if os.path.exists(data_dir) else print('Dataset missing at', data_dir, '- Download via NOAA TC-PRIMED S3 bucket: aws s3 sync s3://noaa-tcprimed-pds/ data/tcprimed/ --no-sign-request')"

test:
	$(PYTHON) -m unittest discover tests

lint:
	flake8 tcprimed_pipeline src tests --max-line-length=120 --ignore=E203,W503

pipeline:
	$(PYTHON) -m tcprimed_pipeline --config configs/pilot.yaml

pretrain:
	$(PYTHON) src/training/pretrain.py --config configs/pretraining.yaml

train:
	$(PYTHON) src/training/train_multitask.py --config configs/multitask_training.yaml

eval:
	$(PYTHON) src/evaluation/canonical_eval.py

reproduce-val:
	$(PYTHON) src/evaluation/canonical_eval.py
	$(PYTHON) scripts/generate_baseline_comparison_reports.py
	$(PYTHON) scripts/generate_robustness_tables.py
	@echo "Validation benchmark tables reproduced successfully in reports/canonical and reports/final."

reproduce-report:
	$(PYTHON) scripts/generate_baseline_comparison_reports.py
	$(PYTHON) scripts/generate_robustness_tables.py
	$(PYTHON) scripts/export_explainability_maps.py
	@echo "All figures and final tables re-generated in reports/final/."

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	rm -rf .pytest_cache build dist *.egg-info
