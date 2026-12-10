#!/usr/bin/env bash
# Smoke test of the whole pipeline in a few minutes: unit tests, two-epoch versions of every reproduction script
# (outputs in runs/smoke/ and logs/smoke/) and all figures and tables from the shipped run records.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf runs/smoke logs/smoke   # earlier smoke-test outputs would be skipped
python -m pytest tests -q
WORKERS=4 bash scripts/reproduce_chains.sh --quick
NOISE=0.01 WORKERS=4 bash scripts/reproduce_chains.sh --quick
WORKERS=4 bash scripts/reproduce_coordinates.sh --quick
WORKERS=4 bash scripts/reproduce_sympnets.sh --quick
bash scripts/make_figures.sh > /dev/null
echo "smoke test passed"
