#!/usr/bin/env bash
# Runs the reproducible part of the pipeline in order: setup, test, data, weights, reproduce-eval.
# Works from any directory. Extra arguments are passed to make, e.g.
#     scripts/run_pipeline.sh PYTHON=/path/to/python
# (with PYTHON set, the setup step still creates .venv but the other steps use the given interpreter).
# Full-set scoring and training need the audio and a GPU and are not part of this script; see `make score-full`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

step() {
    echo
    echo "==> [$1/5] $2"
}

step 1 "Set up the virtual environment (Python 3.11, CPU PyTorch) and install the requirements"
make setup "$@"

step 2 "Run the unit tests"
make test "$@"

step 3 "Download the data manifest from the Hugging Face Hub"
make data "$@"

step 4 "Download the six released checkpoints (about 5 GB)"
make weights "$@"

step 5 "Rebuild the Milestone-5 and Milestone-6 tables and figures from results/"
make reproduce-eval "$@"

echo
echo "Done. Tables are in results/milestone5_*.csv, figures in assets/infographics/Milestone-5/,"
echo "and the executed notebooks in runs/reproduce-eval/."
