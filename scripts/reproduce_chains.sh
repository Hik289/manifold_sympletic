#!/usr/bin/env bash
# Mass-spring chains: 7 settings x 9 methods (and 6 ablations on 3 settings), 2000 epochs each, at the step sizes of
# the run records in results/ (add --grid base for the base grids only). Exact data by default; NOISE=0.01 gives the
# runs with one percent observation noise. WORKERS parallel processes, one CPU thread each; outputs in runs/.
# --quick: a two-epoch smoke test (one setting, three methods, two step sizes) in runs/smoke/.
# usage: [NOISE=0.01] [WORKERS=8] bash scripts/reproduce_chains.sh [--quick] [options of make_jobs.py]
set -euo pipefail
cd "$(dirname "$0")/../experiments"
tag=$([ "${NOISE:-0}" = "0" ] && echo exact || echo noisy)
jobs="jobs_chains_${tag}.txt"
logs=../logs
for a in "$@"; do
  if [ "$a" = "--quick" ]; then jobs="jobs_smoke_chains_${tag}.txt"; logs=../logs/smoke; fi
done
python make_jobs.py chains --noise "${NOISE:-0}" --out "$jobs" "$@"
python run_jobs.py "$jobs" "${WORKERS:-8}" --logs "$logs"
