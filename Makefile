# Makefile for Retention Campaign Optimizer - Module 1

PYTHON = .venv/bin/python
ifeq ($(OS),Windows_NT)
    PYTHON = .venv/Scripts/python.exe
endif

.PHONY: setup step1 step2 step3 step4 step5 step6 step7 step8 step9 step10 test lint module1 clean

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

step1:
	$(PYTHON) scripts/01_validate_rct.py

step2:
	@echo "Step 2 (EDA, Feature Engineering & Splitting) placeholder"
	$(PYTHON) scripts/02_eda_features.py

step3:
	@echo "Step 3 (Baseline Churn Models) stub"

step4:
	@echo "Step 4 (Causal Uplift Meta-Learners) stub"

step5:
	@echo "Step 5 (Uplift Evaluation & Qini/AUUC) stub"

step6:
	@echo "Step 6 (Policy Optimization & Profit Simulation) stub"

step7:
	@echo "Step 7 (Serving & Inference Pipeline) stub"

step8:
	@echo "Step 8 (Monitoring & Drift Detection) stub"

step9:
	@echo "Step 9 (Dashboard & Visualizations) stub"

step10:
	@echo "Step 10 (End-to-End MLOps Orchestration) stub"

test:
	$(PYTHON) -m pytest tests/ -v

lint:
	$(PYTHON) -m ruff check src/ scripts/ tests/

module1: step1 test lint
	@echo "Module 1 completed successfully!"

clean:
	rm -rf data/processed/* reports/figures/* reports/tables/*
