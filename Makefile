# Makefile for Retention Campaign Optimizer - Module 1

PYTHON = .venv/bin/python
ifeq ($(OS),Windows_NT)
    PYTHON = .venv/Scripts/python.exe
endif

.PHONY: setup step1 step2 test lint module1 clean

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

step1:
	$(PYTHON) scripts/01_validate_rct.py

step2:
	$(PYTHON) scripts/02_eda_features.py

test:
	$(PYTHON) -m pytest tests/ -v

lint:
	$(PYTHON) -m ruff check src/ scripts/ tests/

module1: step1 step2 test lint
	@echo "Module 1 completed successfully!"

clean:
	rm -rf data/processed/* reports/figures/* reports/tables/*
