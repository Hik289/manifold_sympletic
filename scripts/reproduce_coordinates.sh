#!/usr/bin/env bash
# Squeezed canonical coordinates: the balanced chain written in coordinates x' = A x, squeeze s = 0, ..., 3.
set -euo pipefail
cd "$(dirname "$0")/../experiments"
python make_jobs.py coordinates --noise "${NOISE:-0}"
tag=$([ "${NOISE:-0}" = "0" ] && echo exact || echo noisy)
python run_jobs.py "jobs_coordinates_${tag}.txt" "${WORKERS:-8}"
