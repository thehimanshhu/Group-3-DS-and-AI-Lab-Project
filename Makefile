# Reproducibility entry point. Run `make help` for the targets.
#
# PYTHON is the interpreter used by every target except `setup`. By default it is the one in .venv,
# created by `make setup`. To use another interpreter:  make test PYTHON=/path/to/python
# `setup` creates .venv with BOOTSTRAP_PYTHON (default: python3).

BOOTSTRAP_PYTHON ?= python3
VENV ?= .venv
PYTHON ?= $(VENV)/bin/python

DATA_DIR ?= data/m4
CHECKPOINTS ?= checkpoints
SCORES ?= runs/scores
RUN ?= F-01

NB_DIR := notebooks/Milestone-5
# Executed copies go to NB_OUT, so the committed notebooks stay unchanged; the notebooks still run in NB_DIR
NB_OUT ?= runs/reproduce-eval
NBCONVERT := $(PYTHON) -m jupyter nbconvert --to notebook --execute --output-dir $(NB_OUT) --ExecutePreprocessor.timeout=1800

.PHONY: help setup test data weights reproduce-eval score-full app all

help:
	@echo "make setup           create $(VENV) and install requirements.txt"
	@echo "make test            run the unit tests (CPU, about 1 min)"
	@echo "make data            download the data manifest to $(DATA_DIR)/manifests/"
	@echo "make weights         download the six released checkpoints to $(CHECKPOINTS)/<run>/best.pt"
	@echo "make reproduce-eval  rebuild the Milestone-5 tables and figures from results/ (CPU)"
	@echo "make score-full      how to score a model on the full test sets (needs the audio and a GPU)"
	@echo "make app             start the Gradio app on port 7860"
	@echo "make all             setup, test, data, reproduce-eval"

setup:
	$(BOOTSTRAP_PYTHON) -m venv $(VENV)
	$(VENV)/bin/python -m pip install --upgrade pip
	$(VENV)/bin/python -m pip install -r requirements.txt

test:
	$(PYTHON) -m unittest discover -s tests

data:
	$(PYTHON) scripts/download_release.py --what manifest --out $(DATA_DIR)/manifests

weights:
	$(PYTHON) scripts/download_release.py --what weights --out $(CHECKPOINTS)

reproduce-eval:
	$(PYTHON) scripts/regenerate_evaluation.py
	$(NBCONVERT) $(NB_DIR)/02_errors_and_calibration.ipynb
	$(NBCONVERT) $(NB_DIR)/03_configurations_and_sweeps.ipynb

score-full:
	@echo "Full-set scoring needs the processed audio (built by the data notebooks, see docs/technical_doc.md)"
	@echo "and a GPU: about 46 min per XLS-R model on 2 x T4. It is not run by this target. The command is:"
	@echo
	@echo "  $(PYTHON) -m src.score $(RUN) --full --data $(DATA_DIR) [<folder with the full English sets>] \\"
	@echo "      --checkpoints $(CHECKPOINTS) --out $(SCORES)"
	@echo
	@echo "On Kaggle, push one of the scripts in kaggle/m5-scoring/ instead."

app:
	$(PYTHON) app/app.py

all: setup test data reproduce-eval
