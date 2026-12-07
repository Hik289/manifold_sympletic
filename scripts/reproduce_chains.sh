#!/usr/bin/env bash
# Mass-spring chains: 7 settings x 9 methods (and 6 ablations on 3 settings), 2000 epochs each.
# Exact data by default; NOISE=0.01 gives the runs with one percent observation noise.
set -euo pipefail
cd "$(dirname "$0")/../experiments"
python make_jobs.py chains --noise "${NOISE:-0}"
tag=$([ "${NOISE:-0}" = "0" ] && echo exact || echo noisy)
python run_jobs.py "jobs_chains_${tag}.txt" "${WORKERS:-8}"
