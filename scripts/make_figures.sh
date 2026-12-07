#!/usr/bin/env bash
# Figures and tables from the run records in results/ (or from runs/ after a reproduction).
set -euo pipefail
cd "$(dirname "$0")/../analysis"
python main_figure.py
python fig_teacher.py
python fig_theory.py
python fig_noisy.py
python summarize.py
