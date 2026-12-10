#!/usr/bin/env bash
# Squeezed canonical coordinates: the balanced chain written in coordinates x' = A x, squeeze s = 0, 0.5, ..., 3,
# 9 methods, 2000 epochs each, at the step sizes of the run records in results/ (add --grid base for the base grids
# only). NOISE=0.01 gives noisy data. WORKERS parallel processes, one CPU thread each; outputs in runs/.
# --quick: a two-epoch smoke test (one setting, three methods, two step sizes) in runs/smoke/.
# usage: [NOISE=0.01] [WORKERS=8] bash scripts/reproduce_coordinates.sh [--quick] [options of make_jobs.py]
set -euo pipefail
cd "$(dirname "$0")/../experiments"
tag=$([ "${NOISE:-0}" = "0" ] && echo exact || echo noisy)
jobs="jobs_coordinates_${tag}.txt"
logs=../logs
for a in "$@"; do
  if [ "$a" = "--quick" ]; then jobs="jobs_smoke_coordinates_${tag}.txt"; logs=../logs/smoke; fi
done
python make_jobs.py coordinates --noise "${NOISE:-0}" --out "$jobs" "$@"
python run_jobs.py "$jobs" "${WORKERS:-8}" --logs "$logs"
