#!/usr/bin/env bash
# SympNets (six G-SympNet blocks) on nonlinear lattices (FPUT-alpha, Toda, Klein-Gordon with mass ratio 1e3; squeeze
# s = 0, 1, 2, 3) and on five classical systems (s = 0, 2, 3): 8 methods per setting, 2000 epochs, at the step sizes of
# the run records in results/ (add --grid base for the base grids only). The datasets are generated in data/ first
# (skipped if they exist). WORKERS parallel processes, one CPU thread each; DEVICE=cuda trains on a GPU.
# --quick: a two-epoch smoke test on tiny datasets (one system, three methods, two step sizes) in runs/smoke/.
# usage: [WORKERS=8] [DEVICE=cuda] bash scripts/reproduce_sympnets.sh [lattices|classic|all] [--quick] [options]
set -euo pipefail
cd "$(dirname "$0")/../experiments"
which=all
quick=0
args=()
for a in "$@"; do
  case "$a" in
    lattices|classic|all) which=$a ;;
    --quick) quick=1; args+=("$a") ;;
    *) args+=("$a") ;;
  esac
done
data=../data; logs=../logs; prefix=jobs
if [ "$quick" = 1 ]; then data=../runs/smoke/datasets; logs=../logs/smoke; prefix=jobs_smoke; fi
families=()
if [ "$which" != classic ]; then families+=(lattices); fi
if [ "$which" != lattices ]; then families+=(classic); fi
for fam in "${families[@]}"; do
  if [ "$fam" = lattices ]; then systems=fput_alpha_m1e3,toda_m1e3,klein_gordon_m1e3; quick_systems=toda_m1e3
  else systems=pendulum,double_pendulum,henon_heiles,three_body,fput; quick_systems=pendulum; fi
  if [ "$quick" = 1 ]; then
    python make_data.py "$data" "$quick_systems" --quick --missing
  else
    python make_data.py "$data" "$systems" --missing
  fi
  python make_jobs.py "sympnet_$fam" --data "$data" --device "${DEVICE:-cpu}" --out "${prefix}_sympnet_$fam.txt" \
    ${args[@]+"${args[@]}"}
  python run_jobs.py "${prefix}_sympnet_$fam.txt" "${WORKERS:-8}" --logs "$logs"
done
